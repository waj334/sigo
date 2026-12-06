package programmer

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

type qemuDriver struct{}

func init() {
	registerDriver(&qemuDriver{})
}

func (d *qemuDriver) Name() string { return "qemu" }

// binaryArch is the qemu-system-<arch> suffix for the target.
func (d *qemuDriver) binaryArch(req *Request) string {
	if req != nil && req.Target != nil {
		switch strings.ToLower(req.Target.Arch) {
		case "riscv32", "riscv64", "avr", "xtensa":
			return strings.ToLower(req.Target.Arch)
		}
	}
	return "arm"
}

func hasArg(args []string, name string) bool {
	for _, a := range args {
		if a == name {
			return true
		}
	}
	return false
}

func (d *qemuDriver) binaryName(req *Request) string {
	arch := d.binaryArch(req)
	envKey := "QEMU_SYSTEM_" + strings.ToUpper(arch)
	if req != nil {
		if v := req.Env[envKey]; v != "" {
			return v
		}
	}
	if v := os.Getenv(envKey); v != "" {
		return v
	}
	return "qemu-system-" + arch
}

func (d *qemuDriver) Available(env map[string]string) (string, bool) {
	req := &Request{Env: env}
	bin := d.binaryName(req)
	p, err := lookPathWithEnv(bin, env)
	return p, err == nil
}

func (d *qemuDriver) Plan(req *Request) (*Plan, error) {
	if req.Image.Format != elfimg.FormatELF && req.Image.Format != elfimg.FormatBin {
		return nil, fmt.Errorf("qemu programmer requires an ELF or .bin image (got %s)", req.Image.Format)
	}

	machine := req.QEMUConfig.Machine
	if machine == "" && req.DeviceOverride != "" {
		machine = req.DeviceOverride
	}
	if machine == "" && req.Target != nil {
		machine = req.Target.Flash.QEMUMachine
	}
	if machine == "" {
		return nil, errors.New("qemu programmer requires a machine type (--device <machine>, --cpu, or flash.qemu.machine in target.yaml)")
	}

	cpu := req.QEMUConfig.CPU
	if cpu == "" && req.Target != nil {
		cpu = req.Target.Flash.QEMUCPU
	}

	bin := d.binaryName(req)
	if resolved, err := lookPathWithEnv(bin, req.Env); err == nil {
		bin = resolved
	}

	absImg, err := filepath.Abs(req.Image.Path)
	if err != nil {
		absImg = req.Image.Path
	}

	args := []string{
		"-machine", machine,
		"-nographic",
		"-monitor", "none",
		"-semihosting-config", "enable=on,target=native",
	}
	if cpu != "" {
		args = append(args, "-cpu", cpu)
	}
	// RISC-V machines boot firmware (OpenSBI) by default, which owns the
	// start of DRAM and machine mode. SiGo images run bare-metal in machine
	// mode, so boot them directly unless the target asks for a BIOS.
	if arch := d.binaryArch(req); (arch == "riscv32" || arch == "riscv64") && !hasArg(req.QEMUConfig.ExtraArgs, "-bios") {
		args = append(args, "-bios", "none")
	}
	for idx, sec := range req.SecondaryImages {
		absSec, sErr := filepath.Abs(sec.Path)
		if sErr != nil {
			absSec = sec.Path
		}
		args = append(args, "-device", fmt.Sprintf("loader,file=%s,cpu-num=%d", absSec, idx+1))
	}
	args = append(args, req.QEMUConfig.ExtraArgs...)
	args = append(args, "-kernel", absImg)

	return &Plan{
		Driver:     d.Name(),
		TargetDesc: machine,
		Steps:      []CommandStep{{Binary: bin, Args: args}},
	}, nil
}

func (d *qemuDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	return runSteps(ctx, req, plan.Steps)
}
