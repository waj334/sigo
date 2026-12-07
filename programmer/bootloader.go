package programmer

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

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
	if p, err := lookPathWithEnv(bin, env); err == nil {
		return p, true
	}
	if env["DFU_UTIL"] == "" {
		return findArduinoTool("dfu-util", "dfu-util", env)
	}
	return "", false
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

func probeDFUDevice(ctx context.Context, dfuBin, vidPid string) bool {
	probeCtx, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
	defer cancel()
	args := []string{"-l"}
	if vidPid != "" {
		args = append(args, "-d", vidPid)
	}
	out, err := exec.CommandContext(probeCtx, dfuBin, args...).CombinedOutput()
	return err == nil && strings.Contains(string(out), "Found DFU:")
}

func (d *dfuDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	if len(plan.Steps) > 0 && !probeDFUDevice(ctx, plan.Steps[0].Binary, plan.TargetDesc) {
		if ports := listCandidateBossacPorts(); len(ports) > 0 {
			if req.Stdout != nil {
				fmt.Fprintf(req.Stdout, "Triggering 1200-bps DFU bootloader reset on %s...\n", ports[0])
			}
			_ = touchSerial1200bps(ports[0])
			deadline := time.Now().Add(4500 * time.Millisecond)
			for time.Now().Before(deadline) {
				select {
				case <-ctx.Done():
					return ctx.Err()
				case <-time.After(200 * time.Millisecond):
				}
				if probeDFUDevice(ctx, plan.Steps[0].Binary, plan.TargetDesc) {
					break
				}
			}
		}
	}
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
	if p, err := lookPathWithEnv(bin, env); err == nil {
		return p, true
	}
	if env["BOSSAC"] == "" {
		return findArduinoTool("bossac", "bossac", env)
	}
	return "", false
}

func normalizeBossacPortArg(port string) string {
	return strings.TrimPrefix(strings.TrimSpace(port), "/dev/")
}

func requiredBootloaderOffset(meta *elfimg.TargetMetadata) uint64 {
	if meta == nil {
		return 0
	}
	cpu := strings.ToLower(meta.CPU)
	series := strings.ToLower(meta.Series)
	switch {
	case series == "atsamd21" || strings.HasPrefix(cpu, "atsamd21"):
		return 0x2000
	case series == "atsamx5x" || strings.HasPrefix(cpu, "atsamd51") || strings.HasPrefix(cpu, "atsame5"):
		return 0x4000
	default:
		return 0
	}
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
	if minOff := requiredBootloaderOffset(req.Target); minOff > 0 && req.Image.Segments[0].Addr < minOff {
		return nil, fmt.Errorf(
			"image starts at 0x%08x which overlaps the SAM-BA bootloader region (< 0x%x); rebuild with --text-offset=0x%x (or run 'sigoc flash -p bossac <package>' directly)",
			req.Image.Segments[0].Addr, minOff, minOff,
		)
	}

	bin := "bossac"
	if resolved, ok := d.Available(req.Env); ok {
		bin = resolved
	}

	segPaths, err := writeSegmentBins(req.WorkDir, req.Image.Segments)
	if err != nil {
		return nil, err
	}

	probe := req.Probe
	if probe == "" {
		if ports := listCandidateBossacPorts(); len(ports) > 0 {
			probe = ports[0]
		}
	}

	var args []string
	if probe != "" {
		args = append(args, "--port="+normalizeBossacPortArg(probe))
	}
	args = append(args, "-U")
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
		Driver:     d.Name(),
		TargetDesc: probe,
		Steps:      []CommandStep{{Binary: bin, Args: args}},
	}, nil
}

func probeBossacBootloader(ctx context.Context, bossacBin, port string) bool {
	portArg := normalizeBossacPortArg(port)
	if portArg == "" {
		return false
	}
	probeCtx, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
	defer cancel()
	cmd := exec.CommandContext(probeCtx, bossacBin, "--port="+portArg, "-U", "-i")
	return cmd.Run() == nil
}

func replaceBossacPortArg(args []string, newPort string) []string {
	portFlag := "--port=" + normalizeBossacPortArg(newPort)
	out := make([]string, 0, len(args)+1)
	replaced := false
	for _, a := range args {
		if strings.HasPrefix(a, "--port=") {
			out = append(out, portFlag)
			replaced = true
		} else {
			out = append(out, a)
		}
	}
	if !replaced && normalizeBossacPortArg(newPort) != "" {
		out = append([]string{portFlag}, out...)
	}
	return out
}

func (d *bossacDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	if len(plan.Steps) == 0 {
		return errors.New("empty bossac plan")
	}

	step := plan.Steps[0]
	port := req.Probe
	if port == "" {
		port = plan.TargetDesc
	}
	if port == "" {
		if ports := listCandidateBossacPorts(); len(ports) > 0 {
			port = ports[0]
		}
	}

	// If a serial port is present and not already responding to SAM-BA (`bossac -i`),
	// perform the Arduino/Adafruit 1200-bps DTR touch to reset user firmware into
	// the SAM-BA bootloader and wait for the bootloader port to enumerate.
	if port != "" && !probeBossacBootloader(ctx, step.Binary, port) {
		beforePorts := map[string]bool{}
		for _, p := range listCandidateBossacPorts() {
			beforePorts[p] = true
		}

		if req.Stdout != nil {
			fmt.Fprintf(req.Stdout, "Triggering 1200-bps bootloader reset on %s...\n", port)
		}
		_ = touchSerial1200bps(port)

		// Give the running USB CDC device time to detach before polling for SAM-BA.
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(350 * time.Millisecond):
		}

		deadline := time.Now().Add(4500 * time.Millisecond)
		bootPort := ""
		for time.Now().Before(deadline) {
			current := listCandidateBossacPorts()
			// Check newly appeared ports first (in case the OS assigned ttyACM1 while ttyACM0 closed).
			var ordered []string
			for _, p := range current {
				if !beforePorts[p] {
					ordered = append(ordered, p)
				}
			}
			for _, p := range current {
				if beforePorts[p] {
					ordered = append(ordered, p)
				}
			}
			if len(ordered) == 0 {
				ordered = []string{port}
			}
			for _, cand := range ordered {
				if probeBossacBootloader(ctx, step.Binary, cand) {
					bootPort = cand
					break
				}
			}
			if bootPort != "" {
				break
			}
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(150 * time.Millisecond):
			}
		}

		if bootPort != "" {
			step.Args = replaceBossacPortArg(step.Args, bootPort)
			plan.Steps[0] = step
		}
	}

	return runSteps(ctx, req, plan.Steps)
}

// --- UF2 Mass-Storage Bootloader ---

type uf2Driver struct{}

func (d *uf2Driver) Name() string { return "uf2" }

func (d *uf2Driver) Available(_ map[string]string) (string, bool) {
	// Native pure-Go UF2 encoder + filesystem copy; requires no external host binary.
	return "builtin-uf2", true
}

const uf2AutoVolumePlaceholder = "<auto-detected-uf2-volume>"

func (d *uf2Driver) Plan(req *Request) (*Plan, error) {
	var uf2Path string
	if req.Image.Format == elfimg.FormatUF2 {
		uf2Path = req.Image.Path
	} else {
		if len(req.Image.Segments) == 0 {
			return nil, errors.New("no loadable segments available for UF2 conversion")
		}
		if minOff := requiredBootloaderOffset(req.Target); minOff > 0 && req.Image.Segments[0].Addr < minOff {
			return nil, fmt.Errorf(
				"image starts at 0x%08x which overlaps the bootloader region (< 0x%x); import your board package or rebuild with --text-offset=0x%x",
				req.Image.Segments[0].Addr, minOff, minOff,
			)
		}
		if isNRF52Target(req.Target) && req.Image.Segments[0].Addr < 0x1000 {
			return nil, fmt.Errorf(
				"image starts at 0x%08x which overlaps the nRF52 MBR/SoftDevice region (< 0x1000); import your board package or rebuild with --text-offset",
				req.Image.Segments[0].Addr,
			)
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
	if mountDir == "" {
		// Allow Execute() to trigger a 1200-bps USB CDC bootloader reset and wait
		// for the UF2 mass-storage volume to appear and mount.
		mountDir = uf2AutoVolumePlaceholder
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

func tryMountUF2BlockByLabel(ctx context.Context) string {
	if runtime.GOOS != "linux" {
		return ""
	}
	for _, label := range []string{"RPI-RP2", "RP2350", "XIAO-SENSE", "XIAO-BOOT", "NRF52BOOT", "FTHR840BOOT", "FEATHERBOOT", "ADAFRUIT"} {
		devPath := filepath.Join("/dev/disk/by-label", label)
		if _, err := os.Stat(devPath); err != nil {
			continue
		}
		if udisks, uErr := exec.LookPath("udisksctl"); uErr == nil {
			mCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
			_ = exec.CommandContext(mCtx, udisks, "mount", "--no-user-interaction", "-b", devPath).Run()
			cancel()
		}
		if mounted, mErr := detectUF2Mount(); mErr == nil && mounted != "" {
			return mounted
		}
	}
	return ""
}

func resolveOrResetUF2Mount(ctx context.Context, req *Request) (string, error) {
	if req.Probe != "" {
		if info, err := os.Stat(req.Probe); err == nil && info.IsDir() {
			return req.Probe, nil
		}
		return "", fmt.Errorf("UF2 mount path %q does not exist", req.Probe)
	}
	if mounted, err := detectUF2Mount(); err == nil && mounted != "" {
		return mounted, nil
	}
	if mounted := tryMountUF2BlockByLabel(ctx); mounted != "" {
		return mounted, nil
	}

	// Attempt 1200-bps USB CDC auto-reset into UF2 bootloader (e.g. RP2040 / Adafruit UF2).
	if ports := listCandidateSerialPortsForTarget(req.Target); len(ports) > 0 {
		if req.Stdout != nil {
			fmt.Fprintf(req.Stdout, "Triggering 1200-bps UF2 bootloader reset on %s...\n", ports[0])
		}
		_ = touchSerial1200bps(ports[0])
		deadline := time.Now().Add(10 * time.Second)
		for time.Now().Before(deadline) {
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(250 * time.Millisecond):
			}
			if mounted, err := detectUF2Mount(); err == nil && mounted != "" {
				return mounted, nil
			}
			if mounted := tryMountUF2BlockByLabel(ctx); mounted != "" {
				return mounted, nil
			}
		}
	}

	return "", errors.New("no UF2 bootloader volume (containing INFO_UF2.TXT) detected; hold BOOTSEL while plugging in USB or pass --probe <mount-dir>")
}

func (d *uf2Driver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	if len(plan.Steps) == 0 || len(plan.Steps[0].Args) != 2 {
		return errors.New("invalid UF2 copy plan")
	}
	src, dst := plan.Steps[0].Args[0], plan.Steps[0].Args[1]
	if strings.HasPrefix(dst, uf2AutoVolumePlaceholder) {
		mountDir, err := resolveOrResetUF2Mount(ctx, req)
		if err != nil {
			// Adafruit_nRF52_Bootloader enters Serial-Only DFU mode (no UF2 volume)
			// when Arduino/mbed firmware responds to a 1200-bps touch with GPREGRET=0x4E.
			// Transparently stream the image over Serial DFU when detected.
			if isNRF52Target(req.Target) && len(req.Image.Segments) > 0 && findNRFSerialDFUPort() != "" {
				return executeNRFSerialDFU(ctx, req)
			}
			return err
		}
		dst = filepath.Join(mountDir, "firmware.uf2")
		plan.TargetDesc = mountDir
		plan.Steps[0].Args[1] = dst
	}

	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	if req.Stdout != nil {
		fmt.Fprintf(req.Stdout, "Copying UF2 image (%d bytes) to %s...\n", len(data), dst)
	}
	f, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, wErr := f.Write(data); wErr != nil {
		_ = f.Close()
		return wErr
	}
	_ = f.Sync()
	return f.Close()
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
