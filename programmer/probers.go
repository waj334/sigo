package programmer

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

type probeRsDriver struct{}

func init() {
	registerDriver(&probeRsDriver{})
}

func (d *probeRsDriver) Name() string { return "probe-rs" }

func (d *probeRsDriver) Available(env map[string]string) (string, bool) {
	if v := env["PROBE_RS"]; v != "" {
		p, err := lookPathWithEnv(v, env)
		return p, err == nil
	}
	if p, err := lookPathWithEnv("probe-rs", env); err == nil {
		return p, true
	}
	if home, err := os.UserHomeDir(); err == nil {
		cargoBin := filepath.Join(home, ".cargo", "bin", "probe-rs")
		if info, statErr := os.Stat(cargoBin); statErr == nil && !info.IsDir() {
			return cargoBin, true
		}
	}
	return "", false
}

func (d *probeRsDriver) resolveChip(req *Request) string {
	if req.DeviceOverride != "" {
		return req.DeviceOverride
	}
	if req.Target != nil && req.Target.Flash.ProbeRsChip != "" {
		return req.Target.Flash.ProbeRsChip
	}
	if req.Target != nil && req.Target.CPU != "" {
		return strings.ToUpper(req.Target.CPU)
	}
	return ""
}

func (d *probeRsDriver) Plan(req *Request) (*Plan, error) {
	chip := d.resolveChip(req)
	if chip == "" {
		return nil, errors.New("probe-rs programmer requires a chip name (--device, --cpu, or target.yaml)")
	}

	bin := "probe-rs"
	if resolved, ok := d.Available(req.Env); ok {
		bin = resolved
	}

	plan := &Plan{
		Driver:     d.Name(),
		TargetDesc: chip,
	}

	chipDescPath := req.ChipDescription
	// externalChip names the target synthesized for the .FLM loaders: a chip
	// of its own, so probe-rs's built-in definition of chip, with its
	// internal-flash algorithm, still programs everything else.
	externalChip := ""
	externalDescPath := ""
	if chipDescPath == "" && len(req.Loaders) > 0 && req.Target != nil {
		// Synthesize a temporary probe-rs target description YAML from TargetMetadata + .FLM loaders.
		externalChip = chip + "-external"
		yamlText, err := d.synthesizeTargetYAML(externalChip, req)
		if err != nil {
			return nil, err
		}
		stagedYAML := filepath.Join(req.WorkDir, "probe_rs_target.yaml")
		if err := os.WriteFile(stagedYAML, []byte(yamlText), 0o644); err != nil {
			return nil, err
		}
		externalDescPath, _ = filepath.Abs(stagedYAML)
		plan.StagedFiles = append(plan.StagedFiles, StagedFile{
			Description: "probe-rs target description YAML",
			Path:        stagedYAML,
			Content:     yamlText,
		})
	}

	var commonArgs []string
	commonArgs = append(commonArgs, "--non-interactive", "--chip", chip)
	if chipDescPath != "" {
		absDesc, err := filepath.Abs(chipDescPath)
		if err != nil {
			absDesc = chipDescPath
		}
		commonArgs = append(commonArgs, "--chip-description-path", absDesc)
	}
	if req.Interface != "" {
		commonArgs = append(commonArgs, "--protocol", strings.ToLower(req.Interface))
	}
	if req.SpeedKHz > 0 {
		commonArgs = append(commonArgs, "--speed", strconv.Itoa(req.SpeedKHz))
	}
	if probe := ProbeRsSelector(req.Probe); probe != "" {
		commonArgs = append(commonArgs, "--probe", probe)
	}

	espChip := espChipForRequest(req)
	if espChip != "" && req.Image.Format == elfimg.FormatELF {
		regions, espStaged, err := planESPStagedRegions(req, espChip)
		if err != nil {
			return nil, err
		}
		plan.StagedFiles = append(plan.StagedFiles, espStaged...)
		for i, r := range regions {
			var stepArgs []string
			stepArgs = append(stepArgs, "download")
			stepArgs = append(stepArgs, commonArgs...)
			stepArgs = append(stepArgs, "--binary-format", "bin", "--base-address", fmt.Sprintf("0x%x", r.Offset))
			if i == 0 && req.EraseMode == EraseChip {
				stepArgs = append(stepArgs, "--chip-erase")
			}
			if req.Verify {
				stepArgs = append(stepArgs, "--verify")
			}
			stepArgs = append(stepArgs, r.Path)
			plan.Steps = append(plan.Steps, CommandStep{
				Binary: bin,
				Args:   stepArgs,
			})
		}
		if req.Reset {
			resetArgs := append([]string{"reset"}, commonArgs...)
			plan.Steps = append(plan.Steps, CommandStep{
				Binary: bin,
				Args:   resetArgs,
			})
		}
		return plan, nil
	}

	if externalChip != "" {
		steps, err := d.splitDownload(bin, chip, externalChip, externalDescPath, commonArgs, req)
		if err != nil {
			return nil, err
		}
		plan.Steps = append(plan.Steps, steps...)
		if req.Reset {
			resetArgs := append([]string{"reset"}, commonArgs...)
			plan.Steps = append(plan.Steps, CommandStep{
				Binary: bin,
				Args:   resetArgs,
			})
		}
		return plan, nil
	}

	var dlArgs []string
	dlArgs = append(dlArgs, "download")
	dlArgs = append(dlArgs, commonArgs...)

	switch req.Image.Format {
	case elfimg.FormatELF:
		dlArgs = append(dlArgs, "--binary-format", "elf")
	case elfimg.FormatHex:
		dlArgs = append(dlArgs, "--binary-format", "hex")
	case elfimg.FormatUF2:
		dlArgs = append(dlArgs, "--binary-format", "uf2")
	case elfimg.FormatBin:
		dlArgs = append(dlArgs, "--binary-format", "bin")
		if len(req.Image.Segments) > 0 {
			dlArgs = append(dlArgs, "--base-address", fmt.Sprintf("0x%08x", req.Image.Segments[0].Addr))
		}
	}

	if req.EraseMode == EraseChip {
		dlArgs = append(dlArgs, "--chip-erase")
	}
	if req.Verify {
		dlArgs = append(dlArgs, "--verify")
	}

	absImg, err := filepath.Abs(req.Image.Path)
	if err != nil {
		absImg = req.Image.Path
	}
	dlArgs = append(dlArgs, absImg)

	plan.Steps = append(plan.Steps, CommandStep{
		Binary: bin,
		Args:   dlArgs,
	})

	if req.Reset {
		resetArgs := append([]string{"reset"}, commonArgs...)
		plan.Steps = append(plan.Steps, CommandStep{
			Binary: bin,
			Args:   resetArgs,
		})
	}

	return plan, nil
}

func (d *probeRsDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	if espChip := espChipForRequest(req); espChip != "" && req.Image.Format == elfimg.FormatELF {
		if err := writeESPStagedRegions(req, espChip); err != nil {
			return fmt.Errorf("probe-rs: staging ESP image: %w", err)
		}
	}
	return runSteps(ctx, req, plan.Steps)
}

// splitDownload programs each of the image's segments with its own download:
// a segment in a loader's range through externalChip, described by descPath,
// and every other one through probe-rs's built-in chip.
func (d *probeRsDriver) splitDownload(bin, chip, externalChip, descPath string, commonArgs []string, req *Request) ([]CommandStep, error) {
	if len(req.Image.Segments) == 0 {
		return nil, errors.New("probe-rs: no loadable segments to program")
	}
	paths, err := writeSegmentBins(req.WorkDir, req.Image.Segments)
	if err != nil {
		return nil, err
	}
	// commonArgs starts with --non-interactive --chip <chip>.
	rest := commonArgs[3:]
	var steps []CommandStep
	for i, seg := range req.Image.Segments {
		args := []string{"download", "--non-interactive"}
		if inLoaderRange(req.Loaders, seg.Addr, uint64(len(seg.Data))) {
			args = append(args, "--chip", externalChip, "--chip-description-path", descPath)
		} else {
			args = append(args, "--chip", chip)
		}
		args = append(args, rest...)
		args = append(args, "--binary-format", "bin", "--base-address", fmt.Sprintf("0x%08x", seg.Addr))
		if i == 0 && req.EraseMode == EraseChip {
			args = append(args, "--chip-erase")
		}
		if req.Verify {
			args = append(args, "--verify")
		}
		args = append(args, paths[i])
		steps = append(steps, CommandStep{Binary: bin, Args: args})
	}
	return steps, nil
}

// inLoaderRange reports whether [addr, addr+size) lies in one loader's range.
func inLoaderRange(loaders []flm.Loader, addr, size uint64) bool {
	for _, ldr := range loaders {
		if addr >= ldr.BaseAddr && addr+size <= ldr.BaseAddr+ldr.Size {
			return true
		}
	}
	return false
}

// synthesizeTargetYAML describes chip to probe-rs with the target's RAM, for
// the algorithms to run in, and the loaders' ranges as its only flash.
func (d *probeRsDriver) synthesizeTargetYAML(chip string, req *Request) (string, error) {
	coreType := "armv7em"
	if req.Target != nil {
		switch strings.ToLower(req.Target.CPUType) {
		case "cortex-m0", "cortex-m0plus", "cortex-m0+":
			coreType = "armv6m"
		case "cortex-m3":
			coreType = "armv7m"
		case "cortex-m33":
			coreType = "armv8m"
		}
	}

	var b strings.Builder
	fmt.Fprintf(&b, "name: %s Family\nvariants:\n  - name: %s\n    cores:\n      - name: main\n        type: %s\n        core_access_options: !Arm\n          ap: !v1 0\n    memory_map:\n", chip, chip, coreType)
	if req.Target != nil {
		for _, m := range req.Target.Memories {
			if m.NonVolatile {
				continue
			}
			tag := "!Ram"
			fmt.Fprintf(&b, "      - %s\n        name: %s\n        range:\n          start: 0x%x\n          end: 0x%x\n        cores:\n          - main\n", tag, m.Name, m.Origin, m.Origin+m.Size)
		}
	}
	var algoNames []string
	for _, ldr := range req.Loaders {
		if ldr.InstructionsB64 == "" {
			return "", errors.New("loader has no extracted instructions")
		}
		fmt.Fprintf(&b, "      - !Nvm\n        name: %s\n        range:\n          start: 0x%x\n          end: 0x%x\n        cores:\n          - main\n", ldr.RangeName(), ldr.BaseAddr, ldr.BaseAddr+ldr.Size)
		algoNames = append(algoNames, ldr.RangeName())
	}
	if len(algoNames) == 0 {
		return "", nil
	}
	b.WriteString("    flash_algorithms:\n")
	for _, n := range algoNames {
		fmt.Fprintf(&b, "      - %s\n", n)
	}
	b.WriteString("flash_algorithms:\n")
	for _, ldr := range req.Loaders {
		fmt.Fprintf(&b, "  - name: %s\n    description: %q\n    default: false\n    instructions: %s\n", ldr.RangeName(), ldr.Name, ldr.InstructionsB64)
		if ldr.CodeLoadAddr != 0 {
			fmt.Fprintf(&b, "    load_address: 0x%x\n", ldr.CodeLoadAddr)
		}
		fmt.Fprintf(&b, "    pc_init: 0x%x\n    pc_uninit: 0x%x\n    pc_program_page: 0x%x\n    pc_erase_sector: 0x%x\n", ldr.PCInit, ldr.PCUnInit, ldr.PCProgramPage, ldr.PCEraseSector)
		if ldr.PCEraseAll != nil {
			fmt.Fprintf(&b, "    pc_erase_all: 0x%x\n", *ldr.PCEraseAll)
		}
		if ldr.PCVerify != nil {
			fmt.Fprintf(&b, "    pc_verify: 0x%x\n", *ldr.PCVerify)
		}
		if ldr.PCBlankCheck != nil {
			fmt.Fprintf(&b, "    pc_blank_check: 0x%x\n", *ldr.PCBlankCheck)
		}
		fmt.Fprintf(&b, "    data_section_offset: 0x%x\n", ldr.DataSectionOffset)
		fmt.Fprintf(&b, "    flash_properties:\n      address_range:\n        start: 0x%x\n        end: 0x%x\n      page_size: 0x%x\n      erased_byte_value: 0x%x\n      program_page_timeout: %d\n      erase_sector_timeout: %d\n      sectors:\n",
			ldr.BaseAddr, ldr.BaseAddr+ldr.Size, ldr.PageSize, ldr.EmptyValue, ldr.ProgTimeoutMs, ldr.EraseTimeout)
		for _, s := range ldr.Sectors {
			fmt.Fprintf(&b, "        - size: 0x%x\n          address: 0x%x\n", s.Size, s.Offset)
		}
	}
	return b.String(), nil
}
