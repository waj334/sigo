// Package qemu spawns and manages `qemu-system-*` in halted GDB stub mode bound
// to an ephemeral loopback port.
package qemu

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// Config configures a local QEMU GDB stub spawner.
type Config struct {
	Binary        string
	Machine       string
	CPU           string
	ELFPath       string
	SecondaryELFs []string
	Target        *elfimg.TargetMetadata
	ExtraArgs     []string
	Env           map[string]string
	LogWriter     io.Writer
}

// Spawner implements forward.Spawner for `qemu-system-<arch>`.
type Spawner struct {
	cfg Config
}

// New creates a QEMU GDB server spawner.
func New(cfg Config) *Spawner {
	return &Spawner{cfg: cfg}
}

func (s *Spawner) Name() string { return "qemu" }

// BinaryNameForTarget returns the expected qemu-system-<arch> executable name
// (respecting QEMU_SYSTEM_<ARCH> environment overrides).
func BinaryNameForTarget(meta *elfimg.TargetMetadata, env map[string]string) string {
	arch := "arm"
	if meta != nil {
		switch strings.ToLower(meta.Arch) {
		case "riscv32", "riscv64", "avr", "xtensa":
			arch = strings.ToLower(meta.Arch)
		}
	}
	envKey := "QEMU_SYSTEM_" + strings.ToUpper(arch)
	if env != nil {
		if v := env[envKey]; v != "" {
			return v
		}
	}
	if v := os.Getenv(envKey); v != "" {
		return v
	}
	return "qemu-system-" + arch
}

// ResolveBinary locates the qemu-system-<arch> executable on PATH.
func (s *Spawner) ResolveBinary() (string, error) {
	if s.cfg.Binary != "" {
		return exec.LookPath(s.cfg.Binary)
	}
	name := BinaryNameForTarget(s.cfg.Target, s.cfg.Env)
	p, err := exec.LookPath(name)
	if err != nil {
		return "", fmt.Errorf("%s not found on PATH (install QEMU or pass --remote)", name)
	}
	return p, nil
}

// PlanCommand builds the planned qemu-system-* invocation for port.
func (s *Spawner) PlanCommand(port int) (programmer.CommandStep, error) {
	return s.plan(port, true)
}

func (s *Spawner) plan(port int, dryRun bool) (programmer.CommandStep, error) {
	if s.cfg.ELFPath == "" {
		return programmer.CommandStep{}, errors.New("qemu GDB server requires an ELF kernel path")
	}

	bin := s.cfg.Binary
	if bin == "" {
		if resolved, err := s.ResolveBinary(); err == nil {
			bin = resolved
		} else if dryRun {
			bin = BinaryNameForTarget(s.cfg.Target, s.cfg.Env)
		} else {
			return programmer.CommandStep{}, err
		}
	}

	machine := s.cfg.Machine
	if machine == "" && s.cfg.Target != nil {
		machine = s.cfg.Target.Flash.QEMUMachine
	}
	if machine == "" {
		machine = "mps2-an500"
	}

	cpu := s.cfg.CPU
	if cpu == "" && s.cfg.Target != nil {
		cpu = s.cfg.Target.Flash.QEMUCPU
	}

	absELF, err := filepath.Abs(s.cfg.ELFPath)
	if err != nil {
		absELF = s.cfg.ELFPath
	}

	var args []string
	if cpu != "" {
		args = append(args, "-cpu", cpu)
	}
	if s.cfg.Target != nil &&
		(strings.EqualFold(s.cfg.Target.Arch, "riscv32") || strings.EqualFold(s.cfg.Target.Arch, "riscv64")) &&
		!containsArg(s.cfg.ExtraArgs, "-bios") {
		args = append(args, "-bios", "none")
	}
	args = append(args,
		"-machine", machine,
		"-nographic",
		"-monitor", "none",
		"-serial", "none",
		"-semihosting-config", "enable=on,target=native",
	)
	for idx, sec := range s.cfg.SecondaryELFs {
		absSec, sErr := filepath.Abs(sec)
		if sErr != nil {
			absSec = sec
		}
		args = append(args, "-device", fmt.Sprintf("loader,file=%s,cpu-num=%d", absSec, idx+1))
	}
	args = append(args, s.cfg.ExtraArgs...)
	args = append(args,
		"-S",
		"-gdb", fmt.Sprintf("tcp:127.0.0.1:%d", port),
		"-kernel", absELF,
	)

	return programmer.CommandStep{
		Binary: bin,
		Args:   args,
	}, nil
}

// Start allocates an ephemeral port and launches qemu-system-* halted at entry.
func (s *Spawner) Start(_ context.Context) (forward.ChildProcess, error) {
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
		return nil, fmt.Errorf("starting QEMU GDB server: %w", err)
	}
	return proc, nil
}

func containsArg(args []string, flag string) bool {
	for _, a := range args {
		if a == flag {
			return true
		}
	}
	return false
}
