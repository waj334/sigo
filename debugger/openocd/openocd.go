// Package openocd spawns and manages an OpenOCD GDB server bound to an
// ephemeral loopback port.
package openocd

import (
	"context"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strings"

	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

// Config configures a local OpenOCD GDB server spawner.
type Config struct {
	Binary         string
	InterfaceCfg   string
	TargetCfg      string
	DeviceOverride string
	Target         *elfimg.TargetMetadata
	Interface      string
	SpeedKHz       int
	ExplicitSpeed  bool
	Probe          string
	DeviceID       string
	SelectDevice   programmer.DeviceSelectorFunc
	Loaders        []flm.Loader
	ExtraArgs      []string
	Env            map[string]string
	LogWriter      io.Writer
}

// Spawner implements forward.Spawner for OpenOCD.
type Spawner struct {
	cfg           Config
	probeResolved bool
}

// New creates an OpenOCD GDB server spawner.
func New(cfg Config) *Spawner {
	return &Spawner{cfg: cfg}
}

func (s *Spawner) Name() string { return "openocd" }

// ResolveBinary locates the openocd executable.
func (s *Spawner) ResolveBinary() (string, error) {
	if s.cfg.Binary != "" {
		return s.cfg.Binary, nil
	}
	if drv, ok := programmer.LookupDriver("openocd"); ok {
		if bin, avail := drv.Available(s.cfg.Env); avail {
			return bin, nil
		}
	}
	return "", errors.New("openocd not found on PATH (install openocd or pass --remote)")
}

// ResolveProbe resolves connected debug probes via programmer.ResolveTargetDevice.
func (s *Spawner) ResolveProbe(ctx context.Context, dryRun bool) error {
	if s.probeResolved {
		return nil
	}
	req := &programmer.Request{
		Programmer:   "openocd",
		Target:       s.cfg.Target,
		Probe:        s.cfg.Probe,
		DeviceID:     s.cfg.DeviceID,
		SelectDevice: s.cfg.SelectDevice,
		DryRun:       dryRun,
		Env:          s.cfg.Env,
	}
	if err := programmer.ResolveTargetDevice(ctx, req); err != nil {
		return err
	}
	if req.Probe != "" {
		s.cfg.Probe = req.Probe
	}
	s.probeResolved = true
	return nil
}

// PlanCommand builds the planned openocd invocation for port.
func (s *Spawner) PlanCommand(port int) (programmer.CommandStep, error) {
	return s.plan(port, true)
}

func (s *Spawner) plan(port int, dryRun bool) (programmer.CommandStep, error) {
	bin := s.cfg.Binary
	if bin == "" {
		if resolved, err := s.ResolveBinary(); err == nil {
			bin = resolved
		} else if dryRun {
			bin = "openocd"
		} else {
			return programmer.CommandStep{}, err
		}
	}

	ocdTarget := s.cfg.DeviceOverride
	if ocdTarget == "" {
		ocdTarget = s.cfg.TargetCfg
	}
	if ocdTarget == "" && s.cfg.Target != nil {
		ocdTarget = s.cfg.Target.Flash.OpenOCDTarget
	}
	ocdTarget = programmer.NormalizeOpenOCDTargetCfg(ocdTarget)
	if ocdTarget == "" {
		return programmer.CommandStep{}, errors.New("missing OpenOCD target config (pass --device or set flash.openocd.target in target.yaml)")
	}

	probe := strings.TrimSpace(s.cfg.Probe)
	if probe == "" {
		probe = strings.TrimSpace(s.cfg.DeviceID)
	}

	ocdIface := s.cfg.InterfaceCfg
	if ocdIface == "" && s.cfg.Target != nil {
		ocdIface = s.cfg.Target.Flash.OpenOCDInterface
	}
	if ocdIface == "" {
		ocdIface = programmer.DefaultOpenOCDInterfaceCfgForProbe(s.cfg.Target, ocdTarget, probe)
	}

	iface := s.cfg.Interface
	if iface == "" && s.cfg.Target != nil && s.cfg.Target.Flash.DebugInterface != "" {
		iface = s.cfg.Target.Flash.DebugInterface
	}
	if iface == "" {
		iface = "swd"
	}

	args := []string{"-f", ocdIface}
	if !strings.Contains(strings.ToLower(ocdIface), "esp_usb_jtag") {
		if strings.EqualFold(iface, "swd") {
			args = append(args, "-c", "transport select swd")
		} else if strings.EqualFold(iface, "jtag") {
			args = append(args, "-c", "transport select jtag")
		}
	}
	if serial := programmer.OpenOCDAdapterSerial(probe); serial != "" {
		args = append(args, "-c", fmt.Sprintf("adapter serial %s", serial))
	}
	if isEspressifTargetCfg(ocdTarget) {
		// Espressif's target configs default to FreeRTOS awareness, which
		// finds no FreeRTOS in a SiGo image: it logs an error on every stop
		// and reports thread 0. Each core as a thread instead: without, GDB
		// sees core 0 alone, and a breakpoint hit on core 1 reaches it as
		// core 0's SIGINT (halted by the cross-core break). The goroutine
		// middleware lists the goroutines as the threads.
		args = append(args, "-c", "set ESP_RTOS hwthread")
	}
	args = append(args, "-f", ocdTarget)

	speed := s.cfg.SpeedKHz
	hasDefaultSpeed := s.cfg.Target != nil && s.cfg.Target.Flash.DefaultSpeedKHz > 0
	if speed <= 0 && hasDefaultSpeed {
		speed = s.cfg.Target.Flash.DefaultSpeedKHz
	}
	if (s.cfg.ExplicitSpeed || hasDefaultSpeed) && speed > 0 {
		args = append(args, "-c", fmt.Sprintf("adapter speed %d", speed))
	} else if strings.Contains(strings.ToLower(ocdIface), "esp_usb_jtag") {
		// The interface config sets no speed, and OpenOCD then runs it at
		// 156 kHz; Espressif's board configs use 40 MHz.
		args = append(args, "-c", "adapter speed 40000")
	}

	for _, ldr := range s.cfg.Loaders {
		args = append(args, "-c", fmt.Sprintf(
			"flash bank %s cmsis_flash 0x%08x 0x%08x 1 1 $_TARGETNAME {%s}",
			ldr.RangeName(), ldr.BaseAddr, ldr.Size, filepath.ToSlash(ldr.Path),
		))
	}
	args = append(args, s.cfg.ExtraArgs...)

	args = append(args,
		"-c", "bindto 127.0.0.1",
		"-c", "tcl_port disabled",
		"-c", "telnet_port disabled",
		"-c", fmt.Sprintf("gdb_port %d", port),
	)

	return programmer.CommandStep{
		Binary: bin,
		Args:   args,
	}, nil
}

// Start resolves probes, allocates an ephemeral port, and launches openocd.
func (s *Spawner) Start(ctx context.Context) (forward.ChildProcess, error) {
	if err := s.ResolveProbe(ctx, false); err != nil {
		return nil, err
	}
	port, err := forward.AllocEphemeralPort()
	if err != nil {
		return nil, err
	}
	step, err := s.plan(port, false)
	if err != nil {
		return nil, err
	}
	addr := fmt.Sprintf("127.0.0.1:%d", port)
	proc, err := forward.StartProcess(step, addr, s.cfg.LogWriter, nil)
	if err != nil {
		return nil, fmt.Errorf("starting OpenOCD GDB server: %w", err)
	}
	return proc, nil
}

// isEspressifTargetCfg reports whether an OpenOCD target config is one of
// Espressif's (target/esp32s3.cfg, board/esp32c3-builtin.cfg, ...).
func isEspressifTargetCfg(cfg string) bool {
	return strings.HasPrefix(strings.ToLower(filepath.Base(cfg)), "esp32")
}
