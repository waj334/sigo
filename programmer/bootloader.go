package programmer

import (
	"context"
	"encoding/binary"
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

// --- USB DFU (built-in native USB DFU 1.1 / ST DfuSe 1.1a, optional DFU_UTIL override) ---

type dfuDriver struct{}

func (d *dfuDriver) Name() string { return "dfu" }

func (d *dfuDriver) useExternalTool(env map[string]string) (string, bool) {
	if explicit := envLookupCI(env, "DFU_UTIL"); explicit != "" {
		p, err := lookPathWithEnv(explicit, env)
		return p, err == nil
	}
	if nativeDFUSupported() {
		return "", false
	}
	if p, err := lookPathWithEnv("dfu-util", env); err == nil {
		return p, true
	}
	return findArduinoTool("dfu-util", "dfu-util", env)
}

func (d *dfuDriver) Available(env map[string]string) (string, bool) {
	if explicit := envLookupCI(env, "DFU_UTIL"); explicit != "" {
		p, err := lookPathWithEnv(explicit, env)
		return p, err == nil
	}
	if nativeDFUSupported() {
		return "dfu (built-in)", true
	}
	if p, err := lookPathWithEnv("dfu-util", env); err == nil {
		return p, true
	}
	return findArduinoTool("dfu-util", "dfu-util", env)
}

func (d *dfuDriver) Plan(req *Request) (*Plan, error) {
	if len(req.Image.Segments) == 0 {
		return nil, errors.New("dfu programmer requires an ELF or .bin image with at least one loadable segment")
	}

	bin := "dfu"
	if extBin, useExt := d.useExternalTool(req.Env); useExt {
		bin = extBin
	} else if envLookupCI(req.Env, "DFU_UTIL") != "" {
		bin = envLookupCI(req.Env, "DFU_UTIL")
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
			} else if bin == "dfu" || !strings.Contains(req.Probe, `\`) {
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
	if len(plan.Steps) > 0 && plan.Steps[0].Binary == "dfu" {
		return executeNativeDFU(ctx, req, plan, d)
	}
	if len(plan.Steps) > 0 && !probeDFUDevice(ctx, plan.Steps[0].Binary, plan.TargetDesc) {
		var touchPort string
		if req.resolvedDevice != nil && req.resolvedDevice.Kind == "serial" {
			touchPort = req.resolvedDevice.Port
		} else if ports := listCandidateDFUPortsForTarget(req.Target, plan.TargetDesc); len(ports) > 0 {
			touchPort = ports[0]
		}
		if touchPort != "" {
			if req.Stdout != nil {
				fmt.Fprintf(req.Stdout, "Triggering 1200-bps DFU bootloader reset on %s...\n", touchPort)
			}
			_ = touchSerial1200bps(touchPort)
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
	explicit := envLookupCI(env, "BOSSAC")
	if explicit != "" {
		bin = explicit
	}
	if p, err := lookPathWithEnv(bin, env); err == nil {
		return p, true
	}
	if explicit == "" {
		return findBossacTool(env)
	}
	return "", false
}

func normalizeBossacPortArg(port string) string {
	p := strings.TrimSpace(port)
	p = strings.TrimPrefix(p, "/dev/")
	p = strings.TrimPrefix(p, `\\.\`)
	p = strings.TrimSuffix(p, ":")
	return p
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
		if ports := listCandidateBossacPortsForTarget(req.Target); len(ports) > 0 {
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

func waitBossacBootloaderReady(ctx context.Context, bossacBin, port string, maxWait time.Duration) {
	if bossacBin == "" || normalizeBossacPortArg(port) == "" {
		return
	}
	deadline := time.Now().Add(maxWait)
	for {
		if probeBossacBootloader(ctx, bossacBin, port) {
			return
		}
		if time.Now().After(deadline) || ctx.Err() != nil {
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(200 * time.Millisecond):
		}
	}
}

func findUniqueActiveSAMBAPort(ports []serialPortInfo) string {
	var matches []string
	for _, p := range ports {
		if isKnownSAMBABootloaderPort(p.VID, p.PID) {
			matches = append(matches, p.Name)
		}
	}
	if len(matches) == 1 {
		return matches[0]
	}
	return ""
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
		if ports := listCandidateBossacPortsForTarget(req.Target); len(ports) > 0 {
			port = ports[0]
		}
	}

	initialPorts := enumerateSerialPortsFn()
	beforePorts := map[string]serialPortInfo{}
	for _, p := range initialPorts {
		beforePorts[normalizeSerialPortPath(p.Name)] = p
	}
	origKey := normalizeSerialPortPath(port)
	origInfo, origExists := beforePorts[origKey]

	// If the requested application port (e.g. COM6) is no longer present because
	// the board already reset into its SAM-BA bootloader on another COM number
	// (e.g. COM10), switch to the active SAM-BA bootloader port when unambiguous.
	if port != "" && !origExists {
		if activeBoot := findUniqueActiveSAMBAPort(initialPorts); activeBoot != "" {
			if req.Stdout != nil && normalizeBossacPortArg(activeBoot) != normalizeBossacPortArg(port) {
				fmt.Fprintf(req.Stdout, "Detected SAM-BA bootloader on %s\n", activeBoot)
			}
			port = activeBoot
			origKey = normalizeSerialPortPath(port)
			origInfo, origExists = beforePorts[origKey]
			step.Args = replaceBossacPortArg(step.Args, port)
			plan.TargetDesc = port
			plan.Steps[0] = step
		}
	}

	// Unless the port already enumerates with a known SAM-BA bootloader USB
	// VID:PID (e.g. after a manual double-tap reset), trigger the 1200-bps DTR
	// touch and watch serial port enumeration for the SAM-BA port (which often
	// gets a different COM number on Windows, such as COM6 -> COM10) without
	// probing the running port with bossac first (which can cancel Arduino's
	// 250 ms reset timer or block on non-SAM-BA ports on Windows).
	initVID, initPID := origInfo.VID, origInfo.PID
	if port != "" && origExists && !isKnownSAMBABootloaderPort(initVID, initPID) {
		if req.Stdout != nil {
			fmt.Fprintf(req.Stdout, "Triggering 1200-bps bootloader reset on %s...\n", port)
		}
		_ = touchSerial1200bps(port)

		// Give the running USB CDC device a brief window to fire its reset timer
		// (25 ms on SiGo CDC, 250 ms on Arduino cores) without opening any port.
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(350 * time.Millisecond):
		}

		touchTime := time.Now()
		deadline := touchTime.Add(10 * time.Second)
		sawDetach := false
		bootPort := ""

		for time.Now().Before(deadline) {
			current := enumerateSerialPortsFn()
			stillThere := false
			for _, p := range current {
				if normalizeSerialPortPath(p.Name) == origKey {
					stillThere = true
					if (p.VID != "" || p.PID != "") && (p.VID != origInfo.VID || p.PID != origInfo.PID) {
						sawDetach = true
					}
					break
				}
			}
			if !stillThere {
				sawDetach = true
			}

			bootPort = selectReenumeratedSAMBAPort(beforePorts, current, port, origKey, initVID, sawDetach, stillThere)
			if bootPort != "" {
				// Wait until the OS serial driver (e.g. Windows usbser.sys on COM10)
				// finishes binding and responds to SAM-BA (`bossac -i`).
				waitBossacBootloaderReady(ctx, step.Binary, bootPort, 2500*time.Millisecond)
				break
			}

			// If the port never detached after 3 s, the board may already be
			// sitting in SAM-BA bootloader mode under a custom VID:PID.
			if !sawDetach && time.Since(touchTime) > 3*time.Second {
				break
			}

			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(150 * time.Millisecond):
			}
		}

		if bootPort != "" {
			if req.Stdout != nil && normalizeBossacPortArg(bootPort) != normalizeBossacPortArg(port) {
				fmt.Fprintf(req.Stdout, "Detected SAM-BA bootloader on %s\n", bootPort)
			}
			step.Args = replaceBossacPortArg(step.Args, bootPort)
			plan.TargetDesc = bootPort
			plan.Steps[0] = step
		}
	}

	return runSteps(ctx, req, plan.Steps)
}

func selectReenumeratedSAMBAPort(
	beforePorts map[string]serialPortInfo,
	current []serialPortInfo,
	origPort, origKey, initVID string,
	sawDetach, stillThere bool,
) string {
	anyUSB := false
	for _, p := range current {
		if p.IsUSB || p.VID != "" {
			anyUSB = true
			break
		}
	}

	best := ""
	bestRank := 99
	var origCurr *serialPortInfo

	for i := range current {
		p := current[i]
		key := normalizeSerialPortPath(p.Name)
		if key == origKey {
			origCurr = &current[i]
		}
		prev, existed := beforePorts[key]

		// Filter out known non-USB ports (like pre-existing Windows Bluetooth COM
		// ports), while still accepting a brand-new port (!existed) even if the OS
		// temporarily returned fallback enumeration without USB VID:PID metadata.
		if !p.IsUSB && p.VID == "" && anyUSB && existed {
			continue
		}

		fam := classifyUSBPortFamily(p.VID, p.PID)
		if fam != portFamilySAMD && fam != portFamilyUnknown {
			continue
		}

		changed := !existed || ((p.VID != "" || p.PID != "") && (p.VID != prev.VID || p.PID != prev.PID))
		isSAMBA := isKnownSAMBABootloaderPort(p.VID, p.PID)

		// Ignore pre-existing ports that did not change across the 1200-bps touch.
		if !changed && !(isSAMBA && key == origKey) {
			continue
		}

		sameVID := initVID != "" && p.VID == initVID
		rank := 4
		switch {
		case isSAMBA && sameVID:
			rank = 0
		case isSAMBA:
			rank = 1
		case !existed && sameVID:
			rank = 2
		case !existed:
			rank = 3
		}
		if rank < bestRank {
			bestRank = rank
			best = p.Name
		}
	}

	if best != "" {
		return best
	}
	// Only fall back to origPort re-appearing under the same name when USB
	// VID:PID metadata is unavailable (e.g. POSIX fallback without udev/IOKit).
	// If origPort still advertises its original non-SAM-BA application VID:PID,
	// it bounced back into user firmware rather than entering SAM-BA mode.
	if sawDetach && stillThere && origCurr != nil && origCurr.VID == "" && origCurr.PID == "" {
		return origPort
	}
	return ""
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

	uf2Target := effectiveUF2Target(req)
	mountDir := ""
	if req.resolvedDevice != nil {
		if req.resolvedDevice.Kind == "uf2" {
			mountDir = req.resolvedDevice.Port
		}
	} else if req.Probe != "" {
		if req.DryRun {
			mountDir = req.Probe
		} else if info, err := os.Stat(req.Probe); err == nil && info.IsDir() {
			mountDir = req.Probe
		}
	} else {
		detected, _ := detectUF2MountForTarget(uf2Target)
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

func peekUF2FileFamilyID(path string) uint32 {
	f, err := os.Open(path)
	if err != nil {
		return 0
	}
	defer f.Close()
	var hdr [32]byte
	if _, err := f.Read(hdr[:]); err != nil {
		return 0
	}
	if binary.LittleEndian.Uint32(hdr[0:4]) != 0x0A324655 ||
		binary.LittleEndian.Uint32(hdr[4:8]) != 0x9E5D5157 {
		return 0
	}
	if binary.LittleEndian.Uint32(hdr[8:12])&0x00002000 == 0 {
		return 0
	}
	return binary.LittleEndian.Uint32(hdr[28:32])
}

func effectiveUF2Target(req *Request) *elfimg.TargetMetadata {
	if req == nil {
		return nil
	}
	if req.Target != nil {
		return req.Target
	}
	if req.Image.Format == elfimg.FormatUF2 && req.Image.Path != "" {
		if famID := peekUF2FileFamilyID(req.Image.Path); famID != 0 {
			return &elfimg.TargetMetadata{
				Flash: elfimg.FlashSpec{UF2FamilyID: famID},
			}
		}
	}
	return nil
}

func tryMountUF2BlockByLabel(ctx context.Context, meta *elfimg.TargetMetadata) string {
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
		if mounted, mErr := detectUF2MountForTarget(meta); mErr == nil && mounted != "" {
			return mounted
		}
	}
	return ""
}

func isLikelySerialPortName(s string) bool {
	s = strings.TrimSpace(s)
	if s == "" {
		return false
	}
	up := strings.ToUpper(strings.TrimPrefix(s, `\\.\`))
	if strings.HasPrefix(up, "COM") && len(up) > 3 {
		return true
	}
	return strings.HasPrefix(s, "/dev/tty") || strings.HasPrefix(s, "/dev/cu.")
}

func resolveOrResetUF2Mount(ctx context.Context, req *Request) (string, error) {
	uf2Target := effectiveUF2Target(req)
	var resetPort string

	if req.resolvedDevice != nil {
		switch req.resolvedDevice.Kind {
		case "uf2":
			if info, err := os.Stat(req.resolvedDevice.Port); err == nil && info.IsDir() {
				return req.resolvedDevice.Port, nil
			}
			return "", fmt.Errorf("UF2 mount path %q does not exist", req.resolvedDevice.Port)
		case "serial":
			resetPort = req.resolvedDevice.Port
		}
	} else if req.Probe != "" {
		if info, err := os.Stat(req.Probe); err == nil && info.IsDir() {
			return req.Probe, nil
		}
		if isLikelySerialPortName(req.Probe) {
			resetPort = req.Probe
		} else {
			return "", fmt.Errorf("UF2 mount path %q does not exist", req.Probe)
		}
	}

	if resetPort == "" {
		if mounted, err := detectUF2MountForTarget(uf2Target); err == nil && mounted != "" {
			return mounted, nil
		}
		if mounted := tryMountUF2BlockByLabel(ctx, uf2Target); mounted != "" {
			return mounted, nil
		}
		if ports := listCandidateSerialPortsForTarget(uf2Target); len(ports) > 0 {
			resetPort = ports[0]
		}
	}

	// Attempt 1200-bps USB CDC auto-reset into UF2 bootloader (e.g. RP2040 / Adafruit UF2).
	if resetPort != "" {
		beforeMounts := map[string]bool{}
		for _, m := range enumerateUF2MountsFn() {
			beforeMounts[m] = true
		}
		if req.Stdout != nil {
			fmt.Fprintf(req.Stdout, "Triggering 1200-bps UF2 bootloader reset on %s...\n", resetPort)
		}
		_ = touchSerial1200bps(resetPort)
		deadline := time.Now().Add(10 * time.Second)
		for time.Now().Before(deadline) {
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(250 * time.Millisecond):
			}
			for _, m := range enumerateUF2MountsFn() {
				if !beforeMounts[m] {
					return m, nil
				}
			}
			if len(beforeMounts) == 0 {
				if mounted, err := detectUF2MountForTarget(uf2Target); err == nil && mounted != "" {
					return mounted, nil
				}
			}
			if mounted := tryMountUF2BlockByLabel(ctx, uf2Target); mounted != "" && !beforeMounts[mounted] {
				return mounted, nil
			}
		}
	}

	return "", errors.New("no UF2 bootloader volume (containing INFO_UF2.TXT) detected; hold BOOTSEL while plugging in USB or pass --device-id / --probe <mount-dir>")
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
			if isNRF52Target(req.Target) && len(req.Image.Segments) > 0 {
				if dfuPort := findNRFSerialDFUPortForTarget(req.Target); dfuPort != "" {
					dfuReq := *req
					dfuReq.Probe = dfuPort
					return executeNRFSerialDFU(ctx, &dfuReq)
				}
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
	n, wErr := f.Write(data)
	if wErr != nil {
		_ = f.Close()
		return wErr
	}
	syncErr := f.Sync()
	closeErr := f.Close()
	if (syncErr != nil || closeErr != nil) && n == len(data) {
		// UF2 bootloaders (such as RP2040/RP2350 BootROM) immediately reset off
		// the USB bus upon receiving the final UF2 block, which can cause
		// Windows fastfat.sys to report a disconnect error during Flush/Close.
		time.Sleep(250 * time.Millisecond)
		if _, statErr := os.Stat(filepath.Join(filepath.Dir(dst), "INFO_UF2.TXT")); statErr != nil {
			return nil
		}
		if closeErr != nil {
			return closeErr
		}
		return syncErr
	}
	return closeErr
}

func classifyUF2InfoFamily(infoText string) usbPortFamily {
	s := strings.ToLower(infoText)
	switch {
	case strings.Contains(s, "rpi-rp2") || strings.Contains(s, "raspberry pi rp2") ||
		strings.Contains(s, "rp2040") || strings.Contains(s, "rp2350"):
		return portFamilyRP
	case strings.Contains(s, "nrf52") || strings.Contains(s, "lib/nrfx"):
		return portFamilyNRF52
	case strings.Contains(s, "samd21") || strings.Contains(s, "samd51") || strings.Contains(s, "same5") ||
		strings.Contains(s, "feather m0") || strings.Contains(s, "feather m4") ||
		strings.Contains(s, "itsybitsy m0") || strings.Contains(s, "itsybitsy m4") ||
		strings.Contains(s, "trinket m0") || strings.Contains(s, "qt py m0"):
		return portFamilySAMD
	case strings.Contains(s, "esp32"):
		return portFamilyESP
	case strings.Contains(s, "stm32"):
		return portFamilySTM32
	default:
		return portFamilyUnknown
	}
}

func listUF2Mounts() []string {
	var mounts []string
	seen := map[string]bool{}
	add := func(p string) {
		if p != "" && !seen[p] {
			seen[p] = true
			mounts = append(mounts, p)
		}
	}
	for _, m := range listPlatformUF2Mounts() {
		add(m)
	}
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
				add(cand)
			}
		}
	}
	return mounts
}

func selectUF2MountForTarget(mounts []string, readInfo func(string) string, meta *elfimg.TargetMetadata) string {
	if len(mounts) == 0 {
		return ""
	}
	wantFamily := targetPortFamily(meta)
	if wantFamily == portFamilyUnknown {
		return mounts[0]
	}
	fallback := ""
	for _, m := range mounts {
		volFamily := classifyUF2InfoFamily(readInfo(m))
		if volFamily == wantFamily {
			return m
		}
		if volFamily == portFamilyUnknown && fallback == "" {
			fallback = m
		}
	}
	return fallback
}

func detectUF2MountForTarget(meta *elfimg.TargetMetadata) (string, error) {
	mounts := listUF2Mounts()
	chosen := selectUF2MountForTarget(mounts, func(dir string) string {
		b, err := os.ReadFile(filepath.Join(dir, "INFO_UF2.TXT"))
		if err != nil {
			return ""
		}
		return string(b)
	}, meta)
	if chosen == "" {
		return "", os.ErrNotExist
	}
	return chosen, nil
}
