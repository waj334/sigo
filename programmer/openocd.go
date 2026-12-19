package programmer

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

type openocdDriver struct{}

func init() {
	registerDriver(&openocdDriver{})
}

func (d *openocdDriver) Name() string { return "openocd" }

func (d *openocdDriver) Available(env map[string]string) (string, bool) {
	bin := "openocd"
	if v := env["OPENOCD"]; v != "" {
		bin = v
	}
	if p, err := lookPathWithEnv(bin, env); err == nil {
		return p, true
	}
	if env["OPENOCD"] == "" {
		return findArduinoTool("openocd", "openocd", env)
	}
	return "", false
}

func (d *openocdDriver) resolveTargetCfg(req *Request) string {
	if req.OpenOCDConfig.Target != "" {
		return NormalizeOpenOCDTargetCfg(req.OpenOCDConfig.Target)
	}
	if req.DeviceOverride != "" {
		return NormalizeOpenOCDTargetCfg(req.DeviceOverride)
	}
	if req.Target != nil && req.Target.Flash.OpenOCDTarget != "" {
		return NormalizeOpenOCDTargetCfg(req.Target.Flash.OpenOCDTarget)
	}
	return ""
}

func (d *openocdDriver) resolveInterfaceCfg(req *Request, targetCfg string) string {
	if req.OpenOCDConfig.Interface != "" {
		return req.OpenOCDConfig.Interface
	}
	if req.Target != nil && req.Target.Flash.OpenOCDInterface != "" {
		return req.Target.Flash.OpenOCDInterface
	}
	return DefaultOpenOCDInterfaceCfgForProbe(req.Target, targetCfg, req.Probe)
}

func (d *openocdDriver) Plan(req *Request) (*Plan, error) {
	targetCfg := d.resolveTargetCfg(req)
	if targetCfg == "" {
		return nil, errors.New("openocd programmer requires a target config (--device <target.cfg>, --cpu, or flash.openocd.target in target.yaml)")
	}
	ifaceCfg := d.resolveInterfaceCfg(req, targetCfg)

	bin := "openocd"
	if resolved, ok := OpenOCDForTarget(req.Target, req.Env); ok {
		bin = resolved
	}
	if espChipForRequest(req) != "" && req.Image.Format == elfimg.FormatELF && req.Env["OPENOCD"] == "" && !req.DryRun && !isEspressifOpenOCD(bin) {
		return nil, fmt.Errorf(
			"programming %s with OpenOCD needs Espressif's OpenOCD (openocd-esp32), which has program_esp; %s isn't it. "+
				"Install it with ESP-IDF or the Arduino esp32 core, set OPENOCD to it, or flash with -p espserial",
			req.Target.CPU, bin,
		)
	}

	var args []string
	args = append(args, "-f", ifaceCfg)
	if !strings.Contains(strings.ToLower(ifaceCfg), "esp_usb_jtag") {
		if strings.EqualFold(req.Interface, "swd") {
			args = append(args, "-c", "transport select swd")
		} else if strings.EqualFold(req.Interface, "jtag") {
			args = append(args, "-c", "transport select jtag")
		}
	}
	if serial := OpenOCDAdapterSerial(req.Probe); serial != "" {
		args = append(args, "-c", fmt.Sprintf("adapter serial %s", serial))
	}
	args = append(args, "-f", targetCfg)
	if req.SpeedKHz > 0 {
		args = append(args, "-c", fmt.Sprintf("adapter speed %d", req.SpeedKHz))
	}

	// Register any CMSIS .FLM external flash banks with a cmsis_flash driver.
	// Upstream OpenOCD has none: this needs an OpenOCD build that adds one.
	for _, ldr := range req.Loaders {
		args = append(args, "-c", fmt.Sprintf(
			"flash bank %s cmsis_flash 0x%08x 0x%08x 1 1 $_TARGETNAME {%s}",
			ldr.RangeName(), ldr.BaseAddr, ldr.Size, filepath.ToSlash(ldr.Path),
		))
	}
	args = append(args, req.OpenOCDConfig.ExtraArgs...)

	var progSuffix []string
	if req.Verify {
		progSuffix = append(progSuffix, "verify")
	}
	if req.Reset {
		progSuffix = append(progSuffix, "reset")
	}
	progSuffix = append(progSuffix, "exit")
	suffixStr := strings.Join(progSuffix, " ")

	var staged []StagedFile
	espChip := espChipForRequest(req)

	switch {
	case espChip != "" && req.Image.Format == elfimg.FormatELF:
		regions, espStaged, err := planESPStagedRegions(req, espChip)
		if err != nil {
			return nil, err
		}
		staged = append(staged, espStaged...)
		for i, r := range regions {
			var flags []string
			if req.Verify {
				flags = append(flags, "verify")
			}
			if i == len(regions)-1 {
				if req.Reset {
					flags = append(flags, "reset")
				}
				flags = append(flags, "exit")
			}
			tail := strings.Join(flags, " ")
			if tail != "" {
				tail = " " + tail
			}
			args = append(args, "-c", fmt.Sprintf("program_esp {%s} 0x%x%s", filepath.ToSlash(r.Path), r.Offset, tail))
		}
	case req.Image.Format == elfimg.FormatELF || req.Image.Format == elfimg.FormatHex:
		absImg, err := filepath.Abs(req.Image.Path)
		if err != nil {
			absImg = req.Image.Path
		}
		args = append(args, "-c", fmt.Sprintf("program {%s} %s", filepath.ToSlash(absImg), suffixStr))
	case req.Image.Format == elfimg.FormatBin:
		segPaths, err := writeSegmentBins(req.WorkDir, req.Image.Segments)
		if err != nil {
			return nil, err
		}
		args = append(args, "-c", "init; reset halt")
		for i, seg := range req.Image.Segments {
			cmd := fmt.Sprintf("flash write_image erase {%s} 0x%08x bin", filepath.ToSlash(segPaths[i]), seg.Addr)
			args = append(args, "-c", cmd)
			if req.Verify {
				args = append(args, "-c", fmt.Sprintf("verify_image {%s} 0x%08x bin", filepath.ToSlash(segPaths[i]), seg.Addr))
			}
		}
		if req.Reset {
			args = append(args, "-c", "reset run")
		}
		args = append(args, "-c", "shutdown")
	default:
		return nil, fmt.Errorf("openocd programmer does not support %s images directly", req.Image.Format)
	}

	return &Plan{
		Driver:      d.Name(),
		TargetDesc:  targetCfg,
		StagedFiles: staged,
		Steps:       []CommandStep{{Binary: bin, Args: args}},
	}, nil
}

func (d *openocdDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	if espChip := espChipForRequest(req); espChip != "" && req.Image.Format == elfimg.FormatELF {
		if err := writeESPStagedRegions(req, espChip); err != nil {
			return fmt.Errorf("openocd: staging ESP image: %w", err)
		}
	}
	return runSteps(ctx, req, plan.Steps)
}
