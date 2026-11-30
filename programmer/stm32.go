package programmer

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// --- STM32CubeProgrammer (STM32_Programmer_CLI) ---

type cubeProgDriver struct{}

func init() {
	registerDriver(&cubeProgDriver{})
	registerDriver(&stlinkDriver{})
}

func (d *cubeProgDriver) Name() string { return "cubeprog" }

func (d *cubeProgDriver) Available(env map[string]string) (string, bool) {
	bin := "STM32_Programmer_CLI"
	if v := env["STM32_PROGRAMMER_CLI"]; v != "" {
		bin = v
	}
	p, err := lookPathWithEnv(bin, env)
	return p, err == nil
}

func (d *cubeProgDriver) Plan(req *Request) (*Plan, error) {
	bin := "STM32_Programmer_CLI"
	if resolved, ok := d.Available(req.Env); ok {
		bin = resolved
	}

	port := "SWD"
	if strings.EqualFold(req.Interface, "jtag") {
		port = "JTAG"
	} else if strings.EqualFold(req.Interface, "usb") || strings.EqualFold(req.Interface, "dfu") {
		port = "USB1"
	}

	connArgs := []string{"-c", "port=" + port}
	if req.Probe != "" {
		connArgs = append(connArgs, "sn="+req.Probe)
	}
	if req.SpeedKHz > 0 && (port == "SWD" || port == "JTAG") {
		connArgs = append(connArgs, "freq="+strconv.Itoa(req.SpeedKHz))
	}

	var args []string
	args = append(args, connArgs...)

	// Stage .FLM files as .stldr external loaders (identical CMSIS ELF format).
	for _, ldr := range req.Loaders {
		stldrPath := filepath.Join(req.WorkDir, ldr.RangeName()+".stldr")
		if err := stageFileOrCopy(ldr.Path, stldrPath); err != nil {
			return nil, fmt.Errorf("staging external loader %s: %w", ldr.Path, err)
		}
		args = append(args, "-el", stldrPath)
	}

	if req.EraseMode == EraseChip {
		args = append(args, "-e", "all")
	}

	switch req.Image.Format {
	case elfimg.FormatELF, elfimg.FormatHex:
		absImg, err := filepath.Abs(req.Image.Path)
		if err != nil {
			absImg = req.Image.Path
		}
		args = append(args, "-w", absImg)
	case elfimg.FormatBin:
		segPaths, err := writeSegmentBins(req.WorkDir, req.Image.Segments)
		if err != nil {
			return nil, err
		}
		for i, seg := range req.Image.Segments {
			args = append(args, "-w", segPaths[i], fmt.Sprintf("0x%08X", seg.Addr))
		}
	default:
		return nil, fmt.Errorf("cubeprog programmer does not support %s images directly", req.Image.Format)
	}

	if req.Verify {
		args = append(args, "-v")
	}
	if req.Reset {
		args = append(args, "-rst")
	}

	desc := port
	if req.Target != nil && req.Target.CPU != "" {
		desc = req.Target.CPU + " (" + port + ")"
	}

	return &Plan{
		Driver:     d.Name(),
		TargetDesc: desc,
		Steps:      []CommandStep{{Binary: bin, Args: args}},
	}, nil
}

func (d *cubeProgDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	return runSteps(ctx, req, plan.Steps)
}

// --- Open-source stlink (st-flash) ---

type stlinkDriver struct{}

func (d *stlinkDriver) Name() string { return "stlink" }

func (d *stlinkDriver) Available(env map[string]string) (string, bool) {
	bin := "st-flash"
	if v := env["ST_FLASH"]; v != "" {
		bin = v
	}
	p, err := lookPathWithEnv(bin, env)
	return p, err == nil
}

func (d *stlinkDriver) Plan(req *Request) (*Plan, error) {
	for _, seg := range req.Image.Segments {
		if seg.External {
			return nil, fmt.Errorf("stlink (st-flash) cannot program external flash segment at 0x%08x; use jlink, probe-rs, openocd, cubeprog, or dfu", seg.Addr)
		}
	}

	bin := "st-flash"
	if resolved, ok := d.Available(req.Env); ok {
		bin = resolved
	}

	var commonFlags []string
	if req.Probe != "" {
		commonFlags = append(commonFlags, "--serial", req.Probe)
	}
	if req.SpeedKHz > 0 {
		commonFlags = append(commonFlags, fmt.Sprintf("--freq=%dk", req.SpeedKHz))
	}

	var steps []CommandStep
	if req.EraseMode == EraseChip {
		eraseArgs := append([]string(nil), commonFlags...)
		eraseArgs = append(eraseArgs, "erase")
		steps = append(steps, CommandStep{Binary: bin, Args: eraseArgs})
	}

	switch req.Image.Format {
	case elfimg.FormatHex:
		absImg, err := filepath.Abs(req.Image.Path)
		if err != nil {
			absImg = req.Image.Path
		}
		args := append([]string(nil), commonFlags...)
		if req.Reset {
			args = append(args, "--reset")
		}
		args = append(args, "--format", "ihex", "write", absImg)
		steps = append(steps, CommandStep{Binary: bin, Args: args})
	case elfimg.FormatELF, elfimg.FormatBin:
		if len(req.Image.Segments) == 0 {
			return nil, errors.New("no loadable segments found for st-flash")
		}
		segPaths, err := writeSegmentBins(req.WorkDir, req.Image.Segments)
		if err != nil {
			return nil, err
		}
		for i, seg := range req.Image.Segments {
			args := append([]string(nil), commonFlags...)
			if req.Reset && i == len(req.Image.Segments)-1 {
				args = append(args, "--reset")
			}
			args = append(args, "write", segPaths[i], fmt.Sprintf("0x%08x", seg.Addr))
			steps = append(steps, CommandStep{Binary: bin, Args: args})
		}
	default:
		return nil, fmt.Errorf("stlink programmer does not support %s images", req.Image.Format)
	}

	return &Plan{
		Driver: d.Name(),
		Steps:  steps,
	}, nil
}

func (d *stlinkDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	return runSteps(ctx, req, plan.Steps)
}
