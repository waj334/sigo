// Package jlink spawns and manages SEGGER JLinkGDBServerCLExe on an ephemeral
// port with probe serial resolution, CMSIS .FLM / JLinkDevices.xml staging, and
// optional RTT/SWO output forwarding.
package jlink

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

// Config configures a local JLinkGDBServerCLExe spawner.
type Config struct {
	Binary       string
	Device       string
	Target       *elfimg.TargetMetadata
	Interface    string
	SpeedKHz     int
	Probe        string
	DeviceID     string
	SelectDevice programmer.DeviceSelectorFunc
	JLinkScript  string
	Loaders      []flm.Loader
	WorkDir      string
	Env          map[string]string
	LogWriter    io.Writer

	// Optional RTT / SWO forwarding:
	RTTPort   int
	RTTWriter io.Writer
	SWOPort   int
	SWOWriter io.Writer

	// HaltOnStart halts the target when the server starts. J-Link then
	// leaves it halted when GDB disconnects, even after a detach, with the
	// breakpoints it removes lazily still armed. GDB's connection halts the
	// target either way.
	HaltOnStart bool
}

// Spawner implements forward.Spawner for JLinkGDBServerCLExe.
type Spawner struct {
	cfg           Config
	probeResolved bool
	stagedXMLDir  string
}

// New creates a J-Link GDB server spawner.
func New(cfg Config) *Spawner {
	return &Spawner{cfg: cfg}
}

func (s *Spawner) Name() string { return "jlink" }

// ResolveBinary returns the JLinkGDBServerCLExe binary path.
func (s *Spawner) ResolveBinary() (string, error) {
	if s.cfg.Binary != "" {
		return s.cfg.Binary, nil
	}
	if bin, ok := programmer.FindJLinkGDBServer(s.cfg.Env); ok {
		return bin, nil
	}
	return "", errors.New("JLinkGDBServerCLExe not found on PATH (install SEGGER J-Link tools or pass --remote)")
}

// ResolveDevice returns the J-Link target device identifier.
func (s *Spawner) ResolveDevice() (string, error) {
	if s.cfg.Device != "" {
		return s.cfg.Device, nil
	}
	if s.cfg.Target != nil && s.cfg.Target.Flash.JLinkDevice != "" {
		return s.cfg.Target.Flash.JLinkDevice, nil
	}
	if s.cfg.Target != nil && s.cfg.Target.CPU != "" {
		return strings.ToUpper(s.cfg.Target.CPU), nil
	}
	return "", errors.New("missing J-Link device name (pass --device or set flash.jlink.device in target.yaml)")
}

// ResolveProbe discovers or disambiguates connected J-Link probes (VID 1366) via
// programmer.ResolveTargetDevice when not in dry-run mode.
func (s *Spawner) ResolveProbe(ctx context.Context, dryRun bool) error {
	if s.probeResolved {
		return nil
	}
	req := &programmer.Request{
		Programmer:   "jlink",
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

func (s *Spawner) ensureStagedDevicesXML(device string) (string, error) {
	if len(s.cfg.Loaders) == 0 || s.cfg.WorkDir == "" {
		return "", nil
	}
	if s.stagedXMLDir != "" {
		return s.stagedXMLDir, nil
	}
	core := programmer.ResolveJLinkCoreForTarget(s.cfg.Target)
	vendor := programmer.ResolveJLinkVendorForTarget(s.cfg.Target, device)
	devRoot, _, err := programmer.StageJLinkDevicesXML(s.cfg.WorkDir, device, core, vendor, s.cfg.Loaders)
	if err != nil {
		return "", err
	}
	s.stagedXMLDir = devRoot
	return devRoot, nil
}

// PlanCommand builds the planned JLinkGDBServerCLExe invocation for port (used
// by --dry-run and tests).
func (s *Spawner) PlanCommand(port int) (programmer.CommandStep, error) {
	return s.planWithPorts(port, s.cfg.SWOPort, 0, s.cfg.RTTPort, true)
}

func (s *Spawner) planWithPorts(gdbPort, swoPort, telnetPort, rttPort int, dryRun bool) (programmer.CommandStep, error) {
	dev, err := s.ResolveDevice()
	if err != nil {
		return programmer.CommandStep{}, err
	}

	bin := s.cfg.Binary
	if bin == "" {
		if resolved, bErr := s.ResolveBinary(); bErr == nil {
			bin = resolved
		} else if dryRun {
			bin = "JLinkGDBServerCLExe"
		} else {
			return programmer.CommandStep{}, bErr
		}
	}

	iface := s.cfg.Interface
	if iface == "" && s.cfg.Target != nil && s.cfg.Target.Flash.DebugInterface != "" {
		iface = s.cfg.Target.Flash.DebugInterface
	}
	if iface == "" {
		iface = "SWD"
	} else {
		iface = strings.ToUpper(iface)
	}

	speed := s.cfg.SpeedKHz
	if speed <= 0 && s.cfg.Target != nil && s.cfg.Target.Flash.DefaultSpeedKHz > 0 {
		speed = s.cfg.Target.Flash.DefaultSpeedKHz
	}
	if speed <= 0 {
		speed = 4000
	}

	probe := strings.TrimSpace(s.cfg.Probe)
	if probe == "" {
		probe = strings.TrimSpace(s.cfg.DeviceID)
	}
	sel := "USB"
	if probe != "" {
		// Trim leading zeros if a 12-digit USB iSerialNumber was passed directly.
		if trimmed := strings.TrimLeft(probe, "0"); trimmed != "" && isAllDigits(probe) {
			probe = trimmed
		}
		sel = "USB=" + probe
	}

	var args []string
	if devRoot, err := s.ensureStagedDevicesXML(dev); err != nil {
		return programmer.CommandStep{}, err
	} else if devRoot != "" {
		// J-Link concatenates "JLinkDevices.xml" directly onto the path, so a
		// trailing slash is required.
		args = append(args, "-JLinkDevicesXMLPath", filepath.ToSlash(devRoot)+"/")
	}

	args = append(args,
		"-select", sel,
		"-device", dev,
		"-if", iface,
		"-speed", strconv.Itoa(speed),
		"-port", strconv.Itoa(gdbPort),
	)
	if swoPort > 0 {
		args = append(args, "-SWOPort", strconv.Itoa(swoPort))
	}
	if telnetPort > 0 {
		args = append(args, "-TelnetPort", strconv.Itoa(telnetPort))
	}
	if rttPort > 0 {
		args = append(args, "-RTTTelnetPort", strconv.Itoa(rttPort))
	}
	args = append(args, "-noir", "-nogui", "-LocalhostOnly")
	if !s.cfg.HaltOnStart {
		args = append(args, "-nohalt")
	}
	if s.cfg.JLinkScript != "" {
		absScript, aErr := filepath.Abs(s.cfg.JLinkScript)
		if aErr != nil {
			absScript = s.cfg.JLinkScript
		}
		args = append(args, "-jlinkscriptfile", absScript)
	}

	return programmer.CommandStep{
		Binary: bin,
		Args:   args,
	}, nil
}

// Start resolves any connected J-Link probe, allocates conflict-free ephemeral
// loopback ports for GDB/SWO/Telnet/RTT, and starts JLinkGDBServerCLExe.
func (s *Spawner) Start(ctx context.Context) (forward.ChildProcess, error) {
	if err := s.ResolveProbe(ctx, false); err != nil {
		return nil, err
	}

	ports, err := forward.AllocDistinctEphemeralPorts(4)
	if err != nil {
		return nil, err
	}
	gdbPort := ports[0]
	swoPort := ports[1]
	telnetPort := ports[2]
	rttPort := ports[3]
	if s.cfg.SWOPort > 0 {
		swoPort = s.cfg.SWOPort
	}
	if s.cfg.RTTPort > 0 {
		rttPort = s.cfg.RTTPort
	}

	step, err := s.planWithPorts(gdbPort, swoPort, telnetPort, rttPort, false)
	if err != nil {
		return nil, err
	}

	auxCtx, auxCancel := context.WithCancel(context.Background())
	addr := fmt.Sprintf("127.0.0.1:%d", gdbPort)
	proc, err := forward.StartProcess(step, addr, s.cfg.LogWriter, auxCancel)
	if err != nil {
		auxCancel()
		return nil, fmt.Errorf("starting J-Link GDB server: %w", err)
	}

	if s.cfg.RTTWriter != nil {
		go streamAuxTCP(auxCtx, fmt.Sprintf("127.0.0.1:%d", rttPort), s.cfg.RTTWriter, proc.Done())
	}
	if s.cfg.SWOWriter != nil {
		go streamAuxTCP(auxCtx, fmt.Sprintf("127.0.0.1:%d", swoPort), s.cfg.SWOWriter, proc.Done())
	}

	return proc, nil
}

func streamAuxTCP(ctx context.Context, addr string, dst io.Writer, procDone <-chan error) {
	dialer := net.Dialer{Timeout: 200 * time.Millisecond}
	var conn net.Conn
	for range 50 {
		select {
		case <-ctx.Done():
			return
		case <-procDone:
			return
		default:
		}
		c, err := dialer.DialContext(ctx, "tcp", addr)
		if err == nil {
			conn = c
			break
		}
		select {
		case <-ctx.Done():
			return
		case <-procDone:
			return
		case <-time.After(100 * time.Millisecond):
		}
	}
	if conn == nil {
		return
	}
	go func() {
		<-ctx.Done()
		_ = conn.Close()
	}()
	_, _ = io.Copy(dst, conn)
	_ = conn.Close()
}

func isAllDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}
