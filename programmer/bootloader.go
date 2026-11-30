package programmer

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func init() {
	registerDriver(&dfuDriver{})
	registerDriver(&bossacDriver{})
	registerDriver(&uf2Driver{})
}

// --- USB DFU (dfu-util) ---

type dfuDriver struct{}

func (d *dfuDriver) Name() string { return "dfu" }

func (d *dfuDriver) Available(env map[string]string) (string, bool) {
	bin := "dfu-util"
	if v := env["DFU_UTIL"]; v != "" {
		bin = v
	}
	p, err := lookPathWithEnv(bin, env)
	return p, err == nil
}

func (d *dfuDriver) Plan(req *Request) (*Plan, error) {
	if len(req.Image.Segments) == 0 {
		return nil, errors.New("dfu programmer requires an ELF or .bin image with at least one loadable segment")
	}

	bin := "dfu-util"
	if resolved, ok := d.Available(req.Env); ok {
		bin = resolved
	}

	vidPid := req.DFUConfig.VidPid
	if vidPid == "" && req.Target != nil {
		vidPid = req.Target.Flash.DFUVidPid
	}

	segPaths, err := writeSegmentBins(req.WorkDir, req.Image.Segments)
	if err != nil {
		return nil, err
	}

	var steps []CommandStep
	for i, seg := range req.Image.Segments {
		var args []string
		if vidPid != "" {
			args = append(args, "-d", vidPid)
		}
		if req.Probe != "" {
			if strings.Contains(req.Probe, ":") && vidPid == "" {
				args = append(args, "-d", req.Probe)
			} else {
				args = append(args, "-S", req.Probe)
			}
		}

		alt := d.resolveAltSetting(req, seg)
		args = append(args, "-a", strconv.Itoa(alt))

		dfuseSpec := fmt.Sprintf("0x%08x", seg.Addr)
		if req.EraseMode == EraseChip && i == 0 {
			dfuseSpec += ":mass-erase:force"
		}
		if req.Reset && i == len(req.Image.Segments)-1 {
			dfuseSpec += ":leave"
		}
		args = append(args, "-s", dfuseSpec, "-D", segPaths[i])
		steps = append(steps, CommandStep{Binary: bin, Args: args})
	}

	return &Plan{
		Driver:     d.Name(),
		TargetDesc: vidPid,
		Steps:      steps,
	}, nil
}

func (d *dfuDriver) resolveAltSetting(req *Request, seg elfimg.Segment) int {
	if len(req.DFUConfig.AltSettings) > 0 {
		if alt, ok := req.DFUConfig.AltSettings[seg.Addr]; ok {
			return alt
		}
		// Match containing base address (e.g. segment inside 0x90000000 QSPI bank).
		var bestBase uint64
		bestAlt := 0
		found := false
		for base, alt := range req.DFUConfig.AltSettings {
			if seg.Addr >= base && (!found || base > bestBase) {
				bestBase = base
				bestAlt = alt
				found = true
			}
		}
		if found {
			return bestAlt
		}
	}
	if seg.External {
		return 1
	}
	return 0
}

func (d *dfuDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	return runSteps(ctx, req, plan.Steps)
}

// --- BOSSA (bossac) for Microchip SAMD / SAMx5x ---

type bossacDriver struct{}

func (d *bossacDriver) Name() string { return "bossac" }

func (d *bossacDriver) Available(env map[string]string) (string, bool) {
	bin := "bossac"
	if v := env["BOSSAC"]; v != "" {
		bin = v
	}
	p, err := lookPathWithEnv(bin, env)
	return p, err == nil
}

func (d *bossacDriver) Plan(req *Request) (*Plan, error) {
	if len(req.Image.Segments) == 0 {
		return nil, errors.New("bossac requires an ELF or .bin image with loadable segments")
	}
	for _, seg := range req.Image.Segments {
		if seg.External {
			return nil, fmt.Errorf("bossac cannot program external flash segment at 0x%08x", seg.Addr)
		}
	}

	bin := "bossac"
	if resolved, ok := d.Available(req.Env); ok {
		bin = resolved
	}

	segPaths, err := writeSegmentBins(req.WorkDir, req.Image.Segments)
	if err != nil {
		return nil, err
	}

	var args []string
	if req.Probe != "" {
		port := strings.TrimPrefix(req.Probe, "/dev/")
		args = append(args, "--port="+port)
	}
	if req.EraseMode != EraseNone {
		args = append(args, "-e")
	}
	args = append(args, "-w")
	if req.Verify {
		args = append(args, "-v")
	}
	if seg0 := req.Image.Segments[0]; seg0.Addr > 0 {
		args = append(args, fmt.Sprintf("-o0x%x", seg0.Addr))
	}
	args = append(args, "-b")
	if req.Reset {
		args = append(args, "-R")
	}
	args = append(args, segPaths[0])

	return &Plan{
		Driver: d.Name(),
		Steps:  []CommandStep{{Binary: bin, Args: args}},
	}, nil
}

func (d *bossacDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	return runSteps(ctx, req, plan.Steps)
}

// --- UF2 Mass-Storage Bootloader ---

type uf2Driver struct{}

func (d *uf2Driver) Name() string { return "uf2" }

func (d *uf2Driver) Available(_ map[string]string) (string, bool) {
	// Native pure-Go UF2 encoder + filesystem copy; requires no external host binary.
	return "builtin-uf2", true
}

func (d *uf2Driver) Plan(req *Request) (*Plan, error) {
	var uf2Path string
	if req.Image.Format == elfimg.FormatUF2 {
		uf2Path = req.Image.Path
	} else {
		if len(req.Image.Segments) == 0 {
			return nil, errors.New("no loadable segments available for UF2 conversion")
		}
		var familyID uint32
		if req.Target != nil {
			familyID = req.Target.Flash.UF2FamilyID
		}
		uf2Bytes, err := elfimg.EncodeUF2(req.Image.Segments, familyID)
		if err != nil {
			return nil, err
		}
		uf2Path = filepath.Join(req.WorkDir, "firmware.uf2")
		if err := os.WriteFile(uf2Path, uf2Bytes, 0o644); err != nil {
			return nil, err
		}
	}

	mountDir := req.Probe
	if mountDir == "" {
		detected, _ := detectUF2Mount()
		mountDir = detected
	}
	if mountDir == "" && req.DryRun {
		mountDir = "<auto-detected-uf2-volume>"
	}
	if mountDir == "" {
		return nil, errors.New("no UF2 bootloader volume (containing INFO_UF2.TXT) detected; put the board in bootloader mode or pass --probe <mount-dir>")
	}

	dstFile := filepath.Join(mountDir, "firmware.uf2")
	return &Plan{
		Driver:     d.Name(),
		TargetDesc: mountDir,
		Steps: []CommandStep{{
			Binary: "cp",
			Args:   []string{uf2Path, dstFile},
		}},
	}, nil
}

func (d *uf2Driver) Execute(_ context.Context, req *Request, plan *Plan) error {
	if len(plan.Steps) == 0 || len(plan.Steps[0].Args) != 2 {
		return errors.New("invalid UF2 copy plan")
	}
	src, dst := plan.Steps[0].Args[0], plan.Steps[0].Args[1]
	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	fmt.Fprintf(req.Stdout, "Copying UF2 image (%d bytes) to %s...\n", len(data), dst)
	return os.WriteFile(dst, data, 0o644)
}

func detectUF2Mount() (string, error) {
	var roots []string
	switch runtime.GOOS {
	case "darwin":
		roots = []string{"/Volumes"}
	case "linux":
		if u := os.Getenv("USER"); u != "" {
			roots = append(roots, filepath.Join("/run/media", u), filepath.Join("/media", u))
		}
		roots = append(roots, "/media", "/mnt")
	}
	for _, root := range roots {
		entries, err := os.ReadDir(root)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if !e.IsDir() {
				continue
			}
			cand := filepath.Join(root, e.Name())
			if info, statErr := os.Stat(filepath.Join(cand, "INFO_UF2.TXT")); statErr == nil && !info.IsDir() {
				return cand, nil
			}
		}
	}
	return "", os.ErrNotExist
}
