// Package probers spawns and manages `probe-rs gdb` bound to an ephemeral
// loopback port.
package probers

import (
	"context"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// Config configures a local `probe-rs gdb` spawner.
type Config struct {
	Binary          string
	Chip            string
	ChipDescription string
	Target          *elfimg.TargetMetadata
	Interface       string
	SpeedKHz        int
	ExplicitSpeed   bool
	Probe           string
	DeviceID        string
	SelectDevice    programmer.DeviceSelectorFunc
	ResetHalt       bool
	Env             map[string]string
	LogWriter       io.Writer
}

// Spawner implements forward.Spawner for `probe-rs gdb`.
type Spawner struct {
	cfg           Config
	probeResolved bool
}

// New creates a probe-rs GDB server spawner.
func New(cfg Config) *Spawner {
	return &Spawner{cfg: cfg}
}

func (s *Spawner) Name() string { return "probe-rs" }

// ResolveBinary locates the probe-rs executable.
func (s *Spawner) ResolveBinary() (string, error) {
	if s.cfg.Binary != "" {
		return s.cfg.Binary, nil
	}
	if drv, ok := programmer.LookupDriver("probe-rs"); ok {
		if bin, avail := drv.Available(s.cfg.Env); avail {
			return bin, nil
		}
	}
	return "", errors.New("probe-rs not found on PATH (install probe-rs or pass --remote)")
}

// ResolveProbe resolves connected debug probes via programmer.ResolveTargetDevice.
func (s *Spawner) ResolveProbe(ctx context.Context, dryRun bool) error {
	if s.probeResolved {
		return nil
	}
	req := &programmer.Request{
		Programmer:   "probe-rs",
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

// PlanCommand builds the planned `probe-rs gdb` invocation for port.
func (s *Spawner) PlanCommand(port int) (programmer.CommandStep, error) {
	return s.plan(port, true)
}

func (s *Spawner) plan(port int, dryRun bool) (programmer.CommandStep, error) {
	bin := s.cfg.Binary
	if bin == "" {
		if resolved, err := s.ResolveBinary(); err == nil {
			bin = resolved
		} else if dryRun {
			bin = "probe-rs"
		} else {
			return programmer.CommandStep{}, err
		}
	}

	chip := s.cfg.Chip
	if chip == "" && s.cfg.Target != nil {
		chip = s.cfg.Target.Flash.ProbeRsChip
	}
	if chip == "" && s.cfg.Target != nil && s.cfg.Target.CPU != "" {
		chip = strings.ToUpper(s.cfg.Target.CPU)
	}
	if chip == "" {
		return programmer.CommandStep{}, errors.New("missing probe-rs chip name (pass --device or set flash.probeRs.chip in target.yaml)")
	}

	args := []string{
		"gdb",
		"--chip", chip,
		"--gdb-connection-string", fmt.Sprintf("127.0.0.1:%d", port),
	}
	if s.cfg.ChipDescription != "" {
		absDesc, err := filepath.Abs(s.cfg.ChipDescription)
		if err != nil {
			absDesc = s.cfg.ChipDescription
		}
		args = append(args, "--chip-description-path", absDesc)
	}
	if s.cfg.ResetHalt {
		args = append(args, "--reset-halt")
	}

	iface := s.cfg.Interface
	if iface == "" && s.cfg.Target != nil && s.cfg.Target.Flash.DebugInterface != "" {
		iface = s.cfg.Target.Flash.DebugInterface
	}
	if iface != "" {
		args = append(args, "--protocol", strings.ToLower(iface))
	}

	speed := s.cfg.SpeedKHz
	hasDefaultSpeed := s.cfg.Target != nil && s.cfg.Target.Flash.DefaultSpeedKHz > 0
	if speed <= 0 && hasDefaultSpeed {
		speed = s.cfg.Target.Flash.DefaultSpeedKHz
	}
	if (s.cfg.ExplicitSpeed || hasDefaultSpeed) && speed > 0 {
		args = append(args, "--speed", strconv.Itoa(speed))
	}

	probe := strings.TrimSpace(s.cfg.Probe)
	if probe == "" {
		probe = strings.TrimSpace(s.cfg.DeviceID)
	}
	if probe = programmer.ProbeRsSelector(probe); probe != "" {
		args = append(args, "--probe", probe)
	}

	return programmer.CommandStep{
		Binary: bin,
		Args:   args,
	}, nil
}

// Start resolves probes, allocates an ephemeral port, and launches `probe-rs gdb`.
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
		return nil, fmt.Errorf("starting probe-rs GDB server: %w", err)
	}
	return proc, nil
}
