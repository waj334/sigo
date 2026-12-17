package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

type gdbFlagValues struct {
	buildFlagValues

	imagePath      string
	programmerName string
	probe          string
	deviceID       string
	device         string
	iface          string
	speed          int
	port           int
	gdbBin         string
	jlinkScript    string
	serverOnly     bool
	halt           bool
	dryRun         bool
	extraEx        []string
}

var (
	gdbOpts gdbFlagValues

	gdbCmd = &cobra.Command{
		Use:     "gdb [flags] [target.yaml] [package | image.elf]",
		Aliases: []string{"debug"},
		Short:   "Launch a GDB server and attach GDB with SiGo runtime support",
		Long: `Build (with debug symbols enabled) or load an existing ELF image, launch the
target's GDB server (J-Link, OpenOCD, probe-rs, or QEMU), and attach GDB with
SiGo's gdb.py runtime pretty-printers preloaded.`,
		Run: func(cmd *cobra.Command, args []string) {
			if err := runGDBCommand(cmd, args); err != nil {
				fmt.Fprintf(os.Stderr, "GDB error: %v\n", err)
				os.Exit(1)
			}
		},
	}
)

func init() {
	bindBuildFlags(gdbCmd, &gdbOpts.buildFlagValues)
	gdbCmd.Flags().StringVar(&gdbOpts.imagePath, "image", "", "prebuilt ELF image with DWARF debug info")
	gdbCmd.Flags().StringVarP(&gdbOpts.programmerName, "programmer", "p", "auto", "debug backend (auto, jlink, openocd, probe-rs, qemu)")
	gdbCmd.Flags().StringVarP(&gdbOpts.deviceID, "device-id", "d", "", "target debug probe / device identifier (serial number or VID:PID)")
	gdbCmd.Flags().StringVar(&gdbOpts.probe, "probe", "", "probe selector (serial number or VID:PID)")
	gdbCmd.Flags().StringVar(&gdbOpts.device, "device", "", "override target device/chip name")
	gdbCmd.Flags().StringVar(&gdbOpts.iface, "interface", "", "debug interface (swd, jtag)")
	gdbCmd.Flags().IntVar(&gdbOpts.speed, "speed", 0, "interface clock speed in kHz")
	gdbCmd.Flags().IntVar(&gdbOpts.port, "port", 0, "GDB server TCP port (default: 2331 for jlink, 3333 otherwise)")
	gdbCmd.Flags().StringVar(&gdbOpts.gdbBin, "gdb", "", "GDB client executable (default: $GDB, gdb-multiarch, or arm-none-eabi-gdb)")
	gdbCmd.Flags().StringVar(&gdbOpts.jlinkScript, "jlink-script", "", "J-Link script file (.jlinkscript)")
	gdbCmd.Flags().BoolVar(&gdbOpts.serverOnly, "server-only", false, "start the GDB server and wait without launching a GDB client")
	gdbCmd.Flags().BoolVar(&gdbOpts.halt, "halt", true, "halt target at entry/attach")
	gdbCmd.Flags().BoolVar(&gdbOpts.dryRun, "dry-run", false, "print planned GDB server and client commands without executing")
	gdbCmd.Flags().StringArrayVar(&gdbOpts.extraEx, "ex", nil, "additional GDB command to execute on attach (repeatable)")
}

func qemuBinaryForTarget(meta *elfimg.TargetMetadata) string {
	arch := "arm"
	if meta != nil {
		switch strings.ToLower(meta.Arch) {
		case "riscv32", "riscv64", "avr", "xtensa":
			arch = strings.ToLower(meta.Arch)
		}
	}
	if v := os.Getenv("QEMU_SYSTEM_" + strings.ToUpper(arch)); v != "" {
		return v
	}
	return "qemu-system-" + arch
}

func findGDBClient(explicit string, meta *elfimg.TargetMetadata) (string, error) {
	if explicit != "" {
		return exec.LookPath(explicit)
	}
	if envGDB := os.Getenv("GDB"); envGDB != "" {
		return exec.LookPath(envGDB)
	}
	candidates := []string{"gdb-multiarch", "arm-none-eabi-gdb", "gdb"}
	if meta != nil && strings.HasPrefix(strings.ToLower(meta.Arch), "riscv") {
		candidates = []string{"gdb-multiarch", "riscv32-esp-elf-gdb", "riscv32-unknown-elf-gdb", "riscv64-unknown-elf-gdb", "gdb"}
	}
	if meta != nil && strings.EqualFold(meta.Arch, "xtensa") {
		// Xtensa GDB builds are configured per core; Espressif ships one per
		// chip and a combined xtensa-esp-elf-gdb. Prefer the target chip's own
		// GDB first so core registers (e.g. FPUless ESP32-S2 vs ESP32-S3) match.
		candidates = []string{"xtensa-esp32s3-elf-gdb", "xtensa-esp32s2-elf-gdb", "xtensa-esp32-elf-gdb", "xtensa-esp-elf-gdb", "gdb-multiarch"}
		chip := strings.ToLower(strings.TrimSpace(meta.Flash.ESPChip))
		if chip == "" {
			chip = strings.ToLower(strings.TrimSpace(meta.CPU))
		}
		if strings.HasPrefix(chip, "esp32") {
			preferred := "xtensa-" + chip + "-elf-gdb"
			ordered := []string{preferred}
			for _, c := range candidates {
				if c != preferred {
					ordered = append(ordered, c)
				}
			}
			candidates = ordered
		}
	}
	for _, cand := range candidates {
		if p, err := exec.LookPath(cand); err == nil {
			return p, nil
		}
	}
	return "", errors.New("no GDB client found on PATH (install gdb-multiarch, or pass --gdb)")
}

func selectDebugBackend(requested string, meta *elfimg.TargetMetadata) (string, string, error) {
	req := strings.ToLower(strings.TrimSpace(requested))
	if req == "" {
		req = "auto"
	}

	candidates := []string{req}
	if req == "auto" {
		if meta != nil && strings.EqualFold(meta.Flash.DefaultProgrammer, "qemu") {
			candidates = []string{"qemu"}
		} else {
			candidates = []string{"jlink", "probe-rs", "openocd", "qemu"}
		}
	}

	for _, c := range candidates {
		switch c {
		case "jlink":
			for _, bin := range []string{"JLinkGDBServerCLExe", "JLinkGDBServerCL.exe", "JLinkGDBServer"} {
				if p, err := exec.LookPath(bin); err == nil {
					if req != "auto" || (meta != nil && meta.Flash.JLinkDevice != "") {
						return "jlink", p, nil
					}
				}
			}
		case "probe-rs":
			if p, err := exec.LookPath("probe-rs"); err == nil {
				if req != "auto" || (meta != nil && meta.Flash.ProbeRsChip != "") {
					return "probe-rs", p, nil
				}
			}
		case "openocd":
			if p, err := exec.LookPath("openocd"); err == nil {
				if req != "auto" || (meta != nil && meta.Flash.OpenOCDTarget != "") {
					return "openocd", p, nil
				}
			}
		case "qemu":
			if p, err := exec.LookPath(qemuBinaryForTarget(meta)); err == nil {
				if req != "auto" || (meta != nil && meta.Flash.QEMUMachine != "") {
					return "qemu", p, nil
				}
			}
		default:
			return "", "", fmt.Errorf("unsupported GDB backend %q (expected jlink, openocd, probe-rs, or qemu)", c)
		}
	}
	return "", "", errors.New("no compatible GDB server found on PATH (install JLinkGDBServerCLExe, probe-rs, openocd, or qemu-system-arm)")
}

func waitForTCPPort(port int, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	addr := fmt.Sprintf("127.0.0.1:%d", port)
	for time.Now().Before(deadline) {
		conn, err := net.DialTimeout("tcp", addr, 150*time.Millisecond)
		if err == nil {
			_ = conn.Close()
			return nil
		}
		time.Sleep(100 * time.Millisecond)
	}
	return fmt.Errorf("timed out waiting for GDB server on %s", addr)
}

func runGDBCommand(cmd *cobra.Command, args []string) error {
	ctx := context.Background()

	env, err := builder.Environment()
	if err != nil {
		return err
	}

	yamlPath, remainingArgs, err := extractYAMLArg(&gdbOpts.buildFlagValues, args)
	if err != nil {
		return err
	}
	cfg, err := loadOptionalTargetYAML(yamlPath, remainingArgs)
	if err != nil {
		return err
	}
	if cfg != nil && cfg.IsMultiCore() {
		cores, cErr := cfg.ExpandCores(gdbOpts.coreName)
		if cErr != nil {
			return cErr
		}
		if len(cores) > 0 {
			cfg = cores[0]
		}
	}

	workDir, err := os.MkdirTemp("", "sigo-gdb-*")
	if err != nil {
		return err
	}
	if !gdbOpts.keepWorkDir {
		defer os.RemoveAll(workDir)
	}

	elfPath := gdbOpts.imagePath
	if elfPath == "" && len(remainingArgs) == 1 && isELFFileArg(remainingArgs[0]) {
		elfPath = remainingArgs[0]
	}
	if elfPath == "" && len(remainingArgs) == 0 && cfg != nil && cfg.Flash.Image != "" && isELFFileArg(cfg.ResolvePath(cfg.Flash.Image)) {
		elfPath = cfg.ResolvePath(cfg.Flash.Image)
	}

	if elfPath == "" {
		buildOptions, bErr := resolveBuildOptions(cmd, &gdbOpts.buildFlagValues, remainingArgs, cfg, env)
		if bErr != nil {
			return bErr
		}
		// Force DWARF debug info on unless explicitly disabled with --debug=false.
		if !cmd.Flags().Changed("debug") {
			buildOptions.GenerateDebugInfo = true
		}
		if !cmd.Flags().Changed("output") && (cfg == nil || cfg.Output == "") {
			buildOptions.Output = filepath.Join(workDir, "firmware.elf")
		} else if info, statErr := os.Stat(buildOptions.Output); statErr == nil && info.IsDir() {
			buildOptions.Output = filepath.Join(buildOptions.Output, "firmware.elf")
		}
		if err := builder.BuildPackages(ctx, buildOptions); err != nil {
			return err
		}
		elfPath = buildOptions.Output
	}

	targetMeta, err := elfimg.ReadTargetMetadata(elfPath)
	if err != nil {
		return err
	}
	effectiveCPU := gdbOpts.cpu
	if !cmd.Flags().Changed("cpu") && effectiveCPU == "" && cfg != nil && cfg.CPU != "" {
		effectiveCPU = cfg.CPU
	}
	if targetMeta == nil && effectiveCPU != "" {
		modDir := ""
		if cfg != nil && cfg.FallbackDir != "" {
			modDir = cfg.FallbackDir
		}
		floatMode := gdbOpts.float
		if !cmd.Flags().Changed("float") && cfg != nil && cfg.Float != "" {
			floatMode = cfg.Float
		}
		if resolved, rErr := builder.ResolveTargetMetadata(ctx, modDir, ".", effectiveCPU, floatMode, nil, env); rErr == nil {
			targetMeta = resolved
		}
	}
	if cfg != nil && targetMeta != nil {
		yamlFlash := elfimg.FlashSpec{
			DefaultProgrammer: cfg.Flash.Programmer,
			DebugInterface:    cfg.Flash.Interface,
			DefaultSpeedKHz:   cfg.Flash.Speed,
			JLinkDevice:       cfg.Flash.JLink.Device,
			ProbeRsChip:       cfg.Flash.ProbeRs.Chip,
			OpenOCDInterface:  cfg.Flash.OpenOCD.Interface,
			OpenOCDTarget:     cfg.Flash.OpenOCD.Target,
			QEMUMachine:       cfg.Flash.QEMU.Machine,
			QEMUCPU:           cfg.Flash.QEMU.CPU,
		}
		targetMeta.Flash = targetMeta.Flash.Merge(yamlFlash)
	}

	requestedBackend := gdbOpts.programmerName
	if !cmd.Flags().Changed("programmer") && cfg != nil && cfg.Flash.Programmer != "" {
		requestedBackend = cfg.Flash.Programmer
	}

	var backend, serverBin string
	if gdbOpts.dryRun && requestedBackend != "" && requestedBackend != "auto" {
		backend = strings.ToLower(requestedBackend)
		switch backend {
		case "jlink":
			serverBin = "JLinkGDBServerCLExe"
		case "openocd":
			serverBin = "openocd"
		case "probe-rs":
			serverBin = "probe-rs"
		case "qemu":
			serverBin = qemuBinaryForTarget(targetMeta)
		default:
			return fmt.Errorf("unsupported GDB backend %q", backend)
		}
		if lookedUp, lErr := exec.LookPath(serverBin); lErr == nil {
			serverBin = lookedUp
		}
	} else {
		backend, serverBin, err = selectDebugBackend(requestedBackend, targetMeta)
		if err != nil {
			return err
		}
	}

	port := gdbOpts.port
	if port == 0 {
		if backend == "jlink" {
			port = 2331
		} else {
			port = 3333
		}
	}

	iface := gdbOpts.iface
	if iface == "" && cfg != nil && cfg.Flash.Interface != "" {
		iface = cfg.Flash.Interface
	}
	if iface == "" && targetMeta != nil && targetMeta.Flash.DebugInterface != "" {
		iface = targetMeta.Flash.DebugInterface
	}
	if iface == "" {
		iface = "swd"
	}

	speed := gdbOpts.speed
	if speed == 0 && cfg != nil && cfg.Flash.Speed > 0 {
		speed = cfg.Flash.Speed
	}
	if speed == 0 && targetMeta != nil && targetMeta.Flash.DefaultSpeedKHz > 0 {
		speed = targetMeta.Flash.DefaultSpeedKHz
	}
	if speed == 0 {
		speed = 4000
	}

	probe := gdbOpts.deviceID
	if probe == "" {
		probe = gdbOpts.probe
	}
	if probe == "" && cfg != nil {
		if cfg.Flash.DeviceID != "" {
			probe = cfg.Flash.DeviceID
		} else {
			probe = cfg.Flash.Probe
		}
	}

	var serverArgs []string
	switch backend {
	case "jlink":
		dev := gdbOpts.device
		if dev == "" && cfg != nil && cfg.Flash.Device != "" {
			dev = cfg.Flash.Device
		}
		if dev == "" && targetMeta != nil {
			dev = targetMeta.Flash.JLinkDevice
		}
		if dev == "" {
			return errors.New("missing J-Link device name (pass --device or set flash.jlink.device in target.yaml)")
		}
		sel := "USB"
		if probe != "" {
			sel = "USB=" + probe
		}
		serverArgs = []string{
			"-select", sel,
			"-device", dev,
			"-if", strings.ToUpper(iface),
			"-speed", strconv.Itoa(speed),
			"-port", strconv.Itoa(port),
			"-noir",
		}
		script := gdbOpts.jlinkScript
		if script == "" && cfg != nil && cfg.Flash.JLink.Script != "" {
			script = cfg.ResolvePath(cfg.Flash.JLink.Script)
		}
		if script != "" {
			serverArgs = append(serverArgs, "-jlinkscriptfile", script)
		}
	case "openocd":
		ocdIface := ""
		ocdTarget := gdbOpts.device
		if cfg != nil {
			ocdIface = cfg.Flash.OpenOCD.Interface
			if ocdTarget == "" {
				ocdTarget = cfg.Flash.OpenOCD.Target
			}
		}
		if targetMeta != nil {
			if ocdIface == "" {
				ocdIface = targetMeta.Flash.OpenOCDInterface
			}
			if ocdTarget == "" {
				ocdTarget = targetMeta.Flash.OpenOCDTarget
			}
		}
		ocdTarget = programmer.NormalizeOpenOCDTargetCfg(ocdTarget)
		if ocdIface == "" {
			ocdIface = programmer.DefaultOpenOCDInterfaceCfgForProbe(targetMeta, ocdTarget, probe)
		}
		if ocdTarget == "" {
			return errors.New("missing OpenOCD target config (pass --device or set flash.openocd.target in target.yaml)")
		}
		serverArgs = []string{"-f", ocdIface}
		if !strings.Contains(strings.ToLower(ocdIface), "esp_usb_jtag") {
			if strings.EqualFold(iface, "swd") {
				serverArgs = append(serverArgs, "-c", "transport select swd")
			} else if strings.EqualFold(iface, "jtag") {
				serverArgs = append(serverArgs, "-c", "transport select jtag")
			}
		}
		if serial := programmer.OpenOCDAdapterSerial(probe); serial != "" {
			serverArgs = append(serverArgs, "-c", fmt.Sprintf("adapter serial %s", serial))
		}
		serverArgs = append(serverArgs, "-f", ocdTarget)
		if cmd.Flags().Changed("speed") || (cfg != nil && cfg.Flash.Speed > 0) || (targetMeta != nil && targetMeta.Flash.DefaultSpeedKHz > 0) {
			serverArgs = append(serverArgs, "-c", fmt.Sprintf("adapter speed %d", speed))
		}
		serverArgs = append(serverArgs, "-c", fmt.Sprintf("gdb_port %d", port))
	case "probe-rs":
		chip := gdbOpts.device
		if chip == "" && targetMeta != nil {
			chip = targetMeta.Flash.ProbeRsChip
		}
		if chip == "" {
			return errors.New("missing probe-rs chip name (pass --device or set flash.probeRs.chip in target.yaml)")
		}
		serverArgs = []string{"gdb", "--chip", chip, "--gdb-connection-string", fmt.Sprintf("127.0.0.1:%d", port)}
		if iface != "" {
			serverArgs = append(serverArgs, "--protocol", strings.ToLower(iface))
		}
		if cmd.Flags().Changed("speed") || (cfg != nil && cfg.Flash.Speed > 0) || (targetMeta != nil && targetMeta.Flash.DefaultSpeedKHz > 0) {
			serverArgs = append(serverArgs, "--speed", strconv.Itoa(speed))
		}
		if probe != "" {
			serverArgs = append(serverArgs, "--probe", probe)
		}
	case "qemu":
		machine := gdbOpts.device
		if machine == "" && targetMeta != nil {
			machine = targetMeta.Flash.QEMUMachine
		}
		if machine == "" {
			machine = "mps2-an500"
		}
		serverArgs = []string{
			"-machine", machine,
			"-nographic", "-monitor", "none", "-serial", "none",
			"-semihosting-config", "enable=on,target=native",
			"-S", "-gdb", fmt.Sprintf("tcp::%d", port),
			"-kernel", elfPath,
		}
		if targetMeta != nil && (strings.EqualFold(targetMeta.Arch, "riscv32") || strings.EqualFold(targetMeta.Arch, "riscv64")) {
			serverArgs = append([]string{"-bios", "none"}, serverArgs...)
		}
		if targetMeta != nil && targetMeta.Flash.QEMUCPU != "" {
			serverArgs = append([]string{"-cpu", targetMeta.Flash.QEMUCPU}, serverArgs...)
		}
	}

	var gdbBin string
	var gdbArgs []string
	if !gdbOpts.serverOnly {
		gdbBin, err = findGDBClient(gdbOpts.gdbBin, targetMeta)
		if err != nil {
			if gdbOpts.dryRun {
				gdbBin = "gdb-multiarch"
			} else {
				return err
			}
		}
		sigoRoot := env.Value("SIGOROOT")
		gdbPy := filepath.Join(sigoRoot, "gdb.py")
		if _, statErr := os.Stat(gdbPy); statErr == nil {
			gdbArgs = append(gdbArgs, "-iex", fmt.Sprintf("add-auto-load-safe-path %s", gdbPy))
			gdbArgs = append(gdbArgs, "-ex", fmt.Sprintf("source %s", gdbPy))
		}
		gdbArgs = append(gdbArgs, "-ex", fmt.Sprintf("target extended-remote 127.0.0.1:%d", port))
		if gdbOpts.halt && backend == "jlink" {
			gdbArgs = append(gdbArgs, "-ex", "monitor halt")
		}
		for _, ex := range gdbOpts.extraEx {
			gdbArgs = append(gdbArgs, "-ex", ex)
		}
		gdbArgs = append(gdbArgs, elfPath)
	}

	if gdbOpts.dryRun {
		fmt.Printf("Backend:    %s\n", backend)
		fmt.Printf("GDB Server: %s\n", (programmer.CommandStep{Binary: serverBin, Args: serverArgs}).String())
		if !gdbOpts.serverOnly {
			fmt.Printf("GDB Client: %s\n", (programmer.CommandStep{Binary: gdbBin, Args: gdbArgs}).String())
		}
		return nil
	}

	serverCmd := exec.Command(serverBin, serverArgs...)
	if gdbOpts.serverOnly {
		serverCmd.Stdout = os.Stdout
		serverCmd.Stderr = os.Stderr
		serverCmd.Stdin = os.Stdin
		fmt.Printf("Starting %s GDB server on 127.0.0.1:%d...\n", backend, port)
		return serverCmd.Run()
	}

	// Keep server output quiet unless startup fails so interactive GDB TUI/CLI isn't garbled.
	logPath := filepath.Join(workDir, "gdbserver.log")
	logFile, err := os.Create(logPath)
	if err != nil {
		return err
	}
	defer logFile.Close()
	serverCmd.Stdout = logFile
	serverCmd.Stderr = logFile

	if err := serverCmd.Start(); err != nil {
		return fmt.Errorf("starting %s GDB server: %w", backend, err)
	}
	defer func() {
		if serverCmd.Process != nil {
			if serverCmd.Process.Signal(syscall.SIGTERM) != nil {
				_ = serverCmd.Process.Kill()
				_ = serverCmd.Wait()
				return
			}
			done := make(chan struct{})
			go func() {
				_ = serverCmd.Wait()
				close(done)
			}()
			select {
			case <-done:
			case <-time.After(1 * time.Second):
				_ = serverCmd.Process.Kill()
			}
		}
	}()

	if err := waitForTCPPort(port, 5*time.Second); err != nil {
		logBytes, _ := os.ReadFile(logPath)
		return fmt.Errorf("%w\n--- GDB server log ---\n%s", err, strings.TrimSpace(string(logBytes)))
	}

	// Forward Ctrl+C to GDB rather than killing sigoc & the GDB server mid-debug!
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt)
	defer signal.Stop(sigCh)

	gdbClient := exec.Command(gdbBin, gdbArgs...)
	gdbClient.Stdin = os.Stdin
	gdbClient.Stdout = os.Stdout
	gdbClient.Stderr = os.Stderr
	return gdbClient.Run()
}
