package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/internal/tui"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

type flashFlagValues struct {
	buildFlagValues

	imagePath       string
	programmerName  string
	probe           string
	deviceID        string
	device          string
	iface           string
	speed           int
	address         uint64
	erase           string
	verify          bool
	reset           bool
	writeBootloader bool
	dryRun          bool
	flashLoaders    []string
	skipRegions     []string
	jlinkScript     string
	chipDescription string
}

var (
	flashOpts flashFlagValues

	flashCmd = &cobra.Command{
		Use:   "flash [flags] [target.yaml] [package | image.(elf|bin|hex|uf2)]",
		Short: "Build and program a target device, or program a prebuilt firmware image",
		Long: `Program a target device (or launch an emulated target in QEMU).

A custom target YAML configuration file can be specified with -c / --config,
--target, or directly as a positional .yaml / .yml argument. When omitted, sigoc
automatically discovers target.yaml (or target.yml) in the package directory or
Go module root.

If an existing firmware image (.elf, .bin, .hex, .uf2) is passed positionally,
via --image, or via 'flash.image' in the YAML file, sigoc programs that file
directly without compiling. SiGo-built ELF images carry embedded .sigo.target
metadata; raw binaries and external ELFs require --cpu / --device or a YAML file.

Otherwise, sigoc compiles the specified Go package (defaulting to 'package' in
the YAML file, or ".") using the same flags as 'sigoc build' and immediately
programs the resulting image.`,
		Run: func(cmd *cobra.Command, args []string) {
			if flashOpts.jsonEvents {
				flashEvents = newEventStream("flash")
			}
			err := runFlashCommand(cmd, args)
			if flashEvents != nil {
				flashEvents.finish("", err)
			} else if err != nil {
				fmt.Fprintf(os.Stderr, "Flash error: %v\n", err)
			}
			if err != nil {
				os.Exit(1)
			}
		},
	}
)

// flashEvents reports 'sigoc flash --json' as JSON events; nil otherwise.
var flashEvents *eventStream

func init() {
	bindBuildFlags(flashCmd, &flashOpts.buildFlagValues)
	flashCmd.Flags().BoolVar(&flashOpts.jsonEvents, "json", false, "report progress, diagnostics and outputs as JSON lines on stdout (never prompts: an ambiguous device fails, listing the candidates)")

	flashCmd.Flags().StringVar(&flashOpts.imagePath, "image", "", "prebuilt firmware image (.elf, .bin, .hex, .uf2) to flash without building")
	flashCmd.Flags().StringVarP(&flashOpts.programmerName, "programmer", "p", "auto", "programmer backend ("+strings.Join(programmer.DriverNames(), ", ")+")")
	flashCmd.Flags().StringVarP(&flashOpts.deviceID, "device-id", "d", "", "target device identifier when multiple devices are connected (serial port, USB serial number, VID:PID, or UF2 mount path)")
	flashCmd.Flags().StringVar(&flashOpts.probe, "probe", "", "probe selector (serial number, VID:PID, serial port, or UF2 mount path)")
	flashCmd.Flags().StringVar(&flashOpts.device, "device", "", "override target device/chip name for programmer")
	flashCmd.Flags().StringVar(&flashOpts.iface, "interface", "", "debug interface (swd, jtag)")
	flashCmd.Flags().IntVar(&flashOpts.speed, "speed", 0, "interface clock speed in kHz")
	flashCmd.Flags().Uint64Var(&flashOpts.address, "address", 0, "load address when flashing a raw .bin file")
	flashCmd.Flags().StringVar(&flashOpts.erase, "erase", "sector", "flash erase mode (sector, chip, none)")
	flashCmd.Flags().BoolVar(&flashOpts.verify, "verify", true, "verify flash contents after programming")
	flashCmd.Flags().BoolVar(&flashOpts.reset, "reset", true, "reset and run target after programming")
	flashCmd.Flags().BoolVar(&flashOpts.writeBootloader, "write-bootloader", false, "write bundled bootloader and default partition table (opt-in, for blank ESP chips)")
	flashCmd.Flags().BoolVar(&flashOpts.dryRun, "dry-run", false, "print planned programmer config and commands without executing")
	flashCmd.Flags().StringArrayVar(&flashOpts.flashLoaders, "flash-loader", nil, "CMSIS .FLM external flash loader path[@base[:size]] (repeatable)")
	flashCmd.Flags().StringArrayVar(&flashOpts.skipRegions, "skip-region", nil, "skip ELF section, region, or base address (e.g. .qspi_flash or 0x90000000)")
	flashCmd.Flags().StringVar(&flashOpts.jlinkScript, "jlink-script", "", "J-Link script file (.jlinkscript)")
	flashCmd.Flags().StringVar(&flashOpts.chipDescription, "chip-description", "", "probe-rs target description YAML file")
}

func isPrebuiltImageArg(arg string) bool {
	info, err := os.Stat(arg)
	if err != nil || info.IsDir() {
		return false
	}
	ext := strings.ToLower(filepath.Ext(arg))
	if ext == ".go" {
		return false
	}
	switch ext {
	case ".elf", ".bin", ".hex", ".ihex", ".uf2", ".axf", ".out":
		return true
	}
	fmtType, detectErr := elfimg.DetectFormat(arg)
	return detectErr == nil && (fmtType == elfimg.FormatELF || fmtType == elfimg.FormatUF2)
}

func runFlashCommand(cmd *cobra.Command, args []string) error {
	ctx := context.Background()

	env, err := builder.Environment()
	if err != nil {
		return fmt.Errorf("toolchain environment: %w", err)
	}

	yamlPath, remainingArgs, err := extractYAMLArg(&flashOpts.buildFlagValues, args)
	if err != nil {
		return err
	}

	cfg, err := loadOptionalTargetYAML(yamlPath, remainingArgs)
	if err != nil {
		return err
	}

	workDir, err := os.MkdirTemp("", "sigo-flash-*")
	if err != nil {
		return err
	}
	if !flashOpts.keepWorkDir {
		defer os.RemoveAll(workDir)
	} else {
		fmt.Printf("Flash work directory: %s\n", workDir)
	}

	flashMultiCore = cfg != nil && cfg.IsMultiCore()
	if cfg != nil && cfg.IsMultiCore() && flashOpts.imagePath == "" && !(len(remainingArgs) == 1 && isPrebuiltImageArg(remainingArgs[0])) {
		return runMultiCoreFlash(ctx, cmd, cfg, remainingArgs, workDir, env)
	}

	return runSingleCoreFlash(ctx, cmd, cfg, remainingArgs, workDir, env, nil, nil)
}

func runMultiCoreFlash(
	ctx context.Context,
	cmd *cobra.Command,
	cfg *programmer.TargetConfigFile,
	remainingArgs []string,
	workDir string,
	env builder.Env,
) error {
	cores, err := cfg.ExpandCores(flashOpts.coreName)
	if err != nil {
		return err
	}
	if len(cores) == 1 {
		return runSingleCoreFlash(ctx, cmd, cores[0], remainingArgs, workDir, env, nil, nil)
	}

	// The combined image, as 'sigoc build' writes it: -o when given (each core
	// then keeps its own output), else the top-level 'output:'.
	combinedOut := cfg.CombinedOutput()
	if cmd.Flags().Changed("output") {
		combinedOut = flashOpts.output
	}

	// Build or resolve every core's image first so compilation errors fail before touching flash.
	coreImagePaths := make([]string, len(cores))
	for i, coreCfg := range cores {
		if coreCfg.Flash.Image != "" {
			imgP := coreCfg.ResolvePath(coreCfg.Flash.Image)
			if _, sErr := os.Stat(imgP); sErr != nil {
				return sErr
			}
			coreImagePaths[i] = imgP
			continue
		}
		buildOptions, bErr := resolveBuildOptions(cmd, &flashOpts.buildFlagValues, remainingArgs, coreCfg, env)
		if bErr != nil {
			return bErr
		}
		if coreCfg.Output == "" {
			buildOptions.Output = filepath.Join(workDir, coreCfg.Name+".elf")
		} else if cmd.Flags().Changed("output") {
			buildOptions.Output = coreCfg.ResolveOutputPath(coreCfg.Output)
		}
		bErr = runBuild(ctx, flashEvents, "BUILD ["+coreCfg.Name+"]", coreCfg.Name, buildOptions, !flashOpts.dryRun)
		if bErr != nil {
			return fmt.Errorf("build failed (%s): %w", coreCfg.Name, bErr)
		}
		coreImagePaths[i] = buildOptions.Output
	}

	// Check if primary core uses QEMU: launch a single QEMU session with -device loader for secondary cores.
	primaryMeta, _ := elfimg.ReadTargetMetadata(coreImagePaths[0])
	progName := strings.ToLower(strings.TrimSpace(flashOpts.programmerName))
	if !cmd.Flags().Changed("programmer") && cores[0].Flash.Programmer != "" {
		progName = strings.ToLower(strings.TrimSpace(cores[0].Flash.Programmer))
	}
	isQEMU := progName == "qemu" || (progName == "auto" && primaryMeta != nil && strings.EqualFold(primaryMeta.Flash.DefaultProgrammer, "qemu"))
	if isQEMU {
		secImgs := make([]programmer.Image, 0, len(cores)-1)
		for i := 1; i < len(cores); i++ {
			secFmt, dErr := elfimg.DetectFormat(coreImagePaths[i])
			if dErr != nil {
				return dErr
			}
			secImgs = append(secImgs, programmer.Image{Path: coreImagePaths[i], Format: secFmt})
		}
		return runSingleCoreFlash(ctx, cmd, cores[0], []string{coreImagePaths[0]}, workDir, env, secImgs, nil)
	}

	// With a combined output, merge the images and program that one file, so
	// the device is programmed in a single pass. Only ELF images (not raw
	// prebuilt flash.image files) can be merged.
	if combinedOut != "" && allELF(coreImagePaths) {
		inputs := make([]elfimg.CombineInput, len(cores))
		for i, coreCfg := range cores {
			inputs[i] = elfimg.CombineInput{Name: coreCfg.Name, Path: coreImagePaths[i]}
		}
		if err := elfimg.CombineELF(combinedOut, inputs); err != nil {
			return err
		}
		fmt.Printf("Combined %s -> %s\n", combineInputNames(inputs), combinedOut)
		if flashEvents != nil {
			flashEvents.artifact("", combinedOut, true)
		}
		return runSingleCoreFlash(ctx, cmd, cores[0], []string{combinedOut}, workDir, env, nil, nil)
	}

	// Hardware multi-core flash: program secondary core(s) with reset=false first,
	// then program primary core (cores[0]) last with reset=true.
	noReset := false
	for i := len(cores) - 1; i >= 1; i-- {
		coreWork := filepath.Join(workDir, fmt.Sprintf("core-%d", i))
		_ = os.MkdirAll(coreWork, 0o755)
		if err := runSingleCoreFlash(ctx, cmd, cores[i], []string{coreImagePaths[i]}, coreWork, env, nil, &noReset); err != nil {
			return fmt.Errorf("flashing core %s: %w", cores[i].Name, err)
		}
	}
	primaryWork := filepath.Join(workDir, "core-0")
	_ = os.MkdirAll(primaryWork, 0o755)
	return runSingleCoreFlash(ctx, cmd, cores[0], []string{coreImagePaths[0]}, primaryWork, env, nil, nil)
}

// allELF reports whether every path is an ELF image.
func allELF(paths []string) bool {
	for _, p := range paths {
		if f, err := elfimg.DetectFormat(p); err != nil || f != elfimg.FormatELF {
			return false
		}
	}
	return true
}

func runSingleCoreFlash(
	ctx context.Context,
	cmd *cobra.Command,
	cfg *programmer.TargetConfigFile,
	remainingArgs []string,
	workDir string,
	env builder.Env,
	secondaryImages []programmer.Image,
	forceReset *bool,
) (err error) {
	var programmed string
	defer func() {
		if err == nil && programmed != "" {
			rememberProgrammed(cfg, programmed)
		}
	}()

	// Determine whether we are flashing a prebuilt image or building first.
	prebuiltImage := flashOpts.imagePath
	if prebuiltImage == "" && len(remainingArgs) == 1 && isPrebuiltImageArg(remainingArgs[0]) {
		prebuiltImage = remainingArgs[0]
	}
	if prebuiltImage == "" && len(remainingArgs) == 0 && cfg != nil && cfg.Flash.Image != "" {
		prebuiltImage = cfg.ResolvePath(cfg.Flash.Image)
	}

	var imagePath string
	if prebuiltImage != "" {
		if _, statErr := os.Stat(prebuiltImage); statErr != nil {
			return statErr
		}
		imagePath = prebuiltImage
	} else {
		buildOptions, bErr := resolveBuildOptions(cmd, &flashOpts.buildFlagValues, remainingArgs, cfg, env)
		if bErr != nil {
			return bErr
		}
		// If output was left at default "." (a directory), build into workDir/firmware.elf.
		if !cmd.Flags().Changed("output") && (cfg == nil || cfg.Output == "") {
			buildOptions.Output = filepath.Join(workDir, "firmware.elf")
		} else if info, statErr := os.Stat(buildOptions.Output); statErr == nil && info.IsDir() {
			buildOptions.Output = filepath.Join(buildOptions.Output, "firmware.elf")
		}

		err = runBuild(ctx, flashEvents, "BUILD", flashCoreName(cfg), buildOptions, !flashOpts.dryRun)
		if err != nil {
			if errors.Is(err, builder.ErrParserError) {
				return fmt.Errorf("build failed: %w", err)
			}
			return err
		}
		imagePath = buildOptions.Output
	}

	// Resolve target metadata:
	// 1. Embedded .sigo.target section if imagePath is a SiGo ELF.
	var targetMeta *elfimg.TargetMetadata
	imgFormat, err := elfimg.DetectFormat(imagePath)
	if err != nil {
		return err
	}
	if imgFormat == elfimg.FormatELF {
		targetMeta, err = elfimg.ReadTargetMetadata(imagePath)
		if err != nil {
			return err
		}
	}

	// 2. If --cpu was explicitly passed (or targetMeta is still nil and cpu is set in target.yaml),
	//    resolve TableGen metadata so non-SiGo ELFs and raw .bin files get full chip defaults.
	effectiveCPU := flashOpts.cpu
	if !cmd.Flags().Changed("cpu") && effectiveCPU == "" && cfg != nil && cfg.CPU != "" {
		effectiveCPU = cfg.CPU
	}
	if effectiveCPU != "" && (targetMeta == nil || cmd.Flags().Changed("cpu") || !strings.EqualFold(targetMeta.CPU, effectiveCPU)) {
		modDir := ""
		if cfg != nil && cfg.FallbackDir != "" {
			modDir = cfg.FallbackDir
		} else if cfg != nil && cfg.BaseDir != "" {
			if found, mErr := findModuleRoot(cfg.BaseDir); mErr == nil {
				modDir = found
			}
		}
		if modDir == "" {
			if cwd, cErr := os.Getwd(); cErr == nil {
				if found, mErr := findModuleRoot(cwd); mErr == nil {
					modDir = found
				}
			}
		}
		floatMode := flashOpts.float
		if !cmd.Flags().Changed("float") && cfg != nil && cfg.Float != "" {
			floatMode = cfg.Float
		}
		var tags []string
		if cfg != nil {
			tags = append(tags, cfg.Tags...)
		}
		if resolvedMeta, rErr := builder.ResolveTargetMetadata(ctx, modDir, ".", effectiveCPU, floatMode, tags, env); rErr == nil {
			if targetMeta != nil && resolvedMeta.Optimization == "" {
				resolvedMeta.Optimization = targetMeta.Optimization
			}
			targetMeta = resolvedMeta
		} else if targetMeta == nil {
			// Keep CPU name if user also supplied explicit --device / target.yaml programmer config.
			targetMeta = &elfimg.TargetMetadata{CPU: strings.ToLower(effectiveCPU)}
		}
	}

	// Apply target.yaml flash-level chip overrides onto targetMeta if present.
	if cfg != nil {
		if targetMeta == nil && cfg.CPU != "" {
			targetMeta = &elfimg.TargetMetadata{CPU: strings.ToLower(cfg.CPU)}
		}
		if targetMeta != nil {
			yamlFlash := elfimg.FlashSpec{
				DefaultProgrammer: cfg.Flash.Programmer,
				DebugInterface:    cfg.Flash.Interface,
				DefaultSpeedKHz:   cfg.Flash.Speed,
				JLinkDevice:       cfg.Flash.JLink.Device,
				JLinkCore:         cfg.Flash.JLink.Core,
				JLinkVendor:       cfg.Flash.JLink.Vendor,
				ProbeRsChip:       cfg.Flash.ProbeRs.Chip,
				OpenOCDInterface:  cfg.Flash.OpenOCD.Interface,
				OpenOCDTarget:     cfg.Flash.OpenOCD.Target,
				DFUVidPid:         cfg.Flash.DFU.VidPid,
				UF2FamilyID:       cfg.Flash.UF2.FamilyID,
				QEMUMachine:       cfg.Flash.QEMU.Machine,
				QEMUCPU:           cfg.Flash.QEMU.CPU,
			}
			targetMeta.Flash = targetMeta.Flash.Merge(yamlFlash)
		}
	}

	noBootloader := flashOpts.noBootloader
	if !cmd.Flags().Changed("no-bootloader") && cfg != nil && cfg.Bootloader != nil {
		noBootloader = !*cfg.Bootloader
	}

	// Build Request by merging target.yaml -> CLI flags.
	if !flashOpts.dryRun {
		programmed = imagePath
	}
	req := &programmer.Request{
		Programmer: flashOpts.programmerName,
		Image: programmer.Image{
			Path:   imagePath,
			Format: imgFormat,
		},
		SecondaryImages: secondaryImages,
		Target:          targetMeta,
		Verify:          flashOpts.verify,
		Reset:           flashOpts.reset,
		NoBootloader:    noBootloader,
		WriteBootloader: flashOpts.writeBootloader,
		DryRun:          flashOpts.dryRun,
		WorkDir:         workDir,
		Env:             env,
		Stdout:          os.Stdout,
		Stderr:          os.Stderr,
	}

	if cfg != nil {
		f := cfg.Flash
		if !cmd.Flags().Changed("programmer") && f.Programmer != "" {
			req.Programmer = f.Programmer
		}
		if f.Probe != "" {
			req.Probe = f.Probe
		}
		if f.DeviceID != "" {
			req.DeviceID = f.DeviceID
		}
		if f.Device != "" {
			req.DeviceOverride = f.Device
		}
		if f.Interface != "" {
			req.Interface = f.Interface
		}
		if f.Speed > 0 {
			req.SpeedKHz = f.Speed
		}
		if f.Address != nil {
			addr := *f.Address
			req.BaseAddress = &addr
		}
		if f.Erase != "" {
			mode, mErr := programmer.ParseEraseMode(f.Erase)
			if mErr != nil {
				return mErr
			}
			req.EraseMode = mode
		}
		if !cmd.Flags().Changed("verify") && f.Verify != nil {
			req.Verify = *f.Verify
		}
		if !cmd.Flags().Changed("reset") && f.Reset != nil {
			req.Reset = *f.Reset
		}
		if !cmd.Flags().Changed("write-bootloader") && f.WriteBootloader != nil {
			req.WriteBootloader = *f.WriteBootloader
		}
		req.SkipRegions = append(req.SkipRegions, f.SkipRegion...)
		if f.JLink.Script != "" {
			req.JLinkScript = cfg.ResolvePath(f.JLink.Script)
		}
		if f.ProbeRs.ChipDescription != "" {
			req.ChipDescription = cfg.ResolvePath(f.ProbeRs.ChipDescription)
		}
		req.OpenOCDConfig = f.OpenOCD
		req.DFUConfig = f.DFU
		req.QEMUConfig = f.QEMU

		for _, lcfg := range f.Loaders {
			ldrPath := cfg.ResolvePath(lcfg.Path)
			ldr, lErr := flm.ParseFile(ldrPath)
			if lErr != nil {
				return lErr
			}
			if lcfg.Name != "" {
				ldr.Name = lcfg.Name
			}
			if lcfg.Base != nil {
				ldr.BaseAddr = *lcfg.Base
			}
			if lcfg.Size != nil {
				ldr.Size = *lcfg.Size
			}
			if lcfg.AlwaysPresent != nil {
				ldr.AlwaysPresent = *lcfg.AlwaysPresent
			}
			req.Loaders = append(req.Loaders, ldr)
		}
	}

	// CLI flags have highest precedence.
	if cmd.Flags().Changed("programmer") {
		req.Programmer = flashOpts.programmerName
	}
	if cmd.Flags().Changed("probe") {
		req.Probe = flashOpts.probe
	}
	if cmd.Flags().Changed("device-id") {
		req.DeviceID = flashOpts.deviceID
	} else if flashOpts.deviceID != "" && req.DeviceID == "" {
		req.DeviceID = flashOpts.deviceID
	}
	if cmd.Flags().Changed("device") {
		req.DeviceOverride = flashOpts.device
	}
	if cmd.Flags().Changed("interface") {
		req.Interface = flashOpts.iface
	}
	if cmd.Flags().Changed("speed") {
		req.SpeedKHz = flashOpts.speed
	}
	if cmd.Flags().Changed("address") {
		addr := flashOpts.address
		req.BaseAddress = &addr
	}
	if cmd.Flags().Changed("erase") {
		mode, mErr := programmer.ParseEraseMode(flashOpts.erase)
		if mErr != nil {
			return mErr
		}
		req.EraseMode = mode
	}
	if cmd.Flags().Changed("verify") {
		req.Verify = flashOpts.verify
	}
	if cmd.Flags().Changed("reset") {
		req.Reset = flashOpts.reset
	}
	if cmd.Flags().Changed("write-bootloader") {
		req.WriteBootloader = flashOpts.writeBootloader
	}
	if forceReset != nil {
		req.Reset = *forceReset
	}
	if cmd.Flags().Changed("jlink-script") {
		req.JLinkScript = flashOpts.jlinkScript
	}
	if cmd.Flags().Changed("chip-description") {
		req.ChipDescription = flashOpts.chipDescription
	}
	if len(flashOpts.skipRegions) > 0 {
		req.SkipRegions = append(req.SkipRegions, flashOpts.skipRegions...)
	}
	for _, spec := range flashOpts.flashLoaders {
		ldr, lErr := flm.ParseSpec(spec)
		if lErr != nil {
			return lErr
		}
		req.Loaders = append(req.Loaders, ldr)
	}

	isQEMU := strings.EqualFold(req.Programmer, "qemu") ||
		(strings.EqualFold(req.Programmer, "auto") && targetMeta != nil && strings.EqualFold(targetMeta.Flash.DefaultProgrammer, "qemu"))

	if flashEvents != nil {
		return programWithEvents(ctx, flashEvents, flashCoreName(cfg), req)
	}

	if tuiEnabled() && !req.DryRun && !isQEMU {
		// Resolve target device (prompting interactively if multiple candidate
		// devices are connected) before entering the non-input pipeline view.
		req.SelectDevice = func(selCtx context.Context, drv string, cands []programmer.CandidateDevice) (programmer.CandidateDevice, error) {
			chosen, sErr := tui.PromptDeviceSelection(selCtx, drv, cands)
			if sErr == nil && flashOpts.deviceID == "" {
				// Reuse selection across remaining cores of a multi-core flash.
				flashOpts.deviceID = chosen.ID
			}
			return chosen, sErr
		}
		if err := programmer.ResolveTargetDevice(ctx, req); err != nil {
			return err
		}

		cpuLabel := ""
		if targetMeta != nil {
			cpuLabel = targetMeta.CPU
		}
		return tui.RunPipeline(ctx, tui.PipelineConfig{
			Action: "FLASH",
			Target: filepath.Base(imagePath),
			CPU:    cpuLabel,
		}, func(fCtx context.Context, sink tui.PipelineSink) error {
			lw := tui.NewLogWriter(sink)
			defer lw.Flush()
			req.Stdout = lw
			req.Stderr = lw

			start := time.Now()
			sink.Stage(tui.StageUpdate{
				Name:   "Programming device",
				Status: "started",
				Detail: req.Programmer,
			})
			plan, pErr := programHeld(fCtx, req)
			lw.Flush()
			if pErr != nil {
				sink.Stage(tui.StageUpdate{
					Name:     "Programming device",
					Status:   "failed",
					Duration: time.Since(start),
				})
				return pErr
			}
			sink.Stage(tui.StageUpdate{
				Name:     "Programming device",
				Status:   "done",
				Duration: time.Since(start),
				Detail:   plan.Driver,
			})
			return nil
		})
	}

	if !req.DryRun && !isQEMU {
		fmt.Printf("Programming device (%s)...\n", filepath.Base(imagePath))
	}
	if _, err := programHeld(ctx, req); err != nil {
		return err
	}
	return nil
}

// flashMultiCore reports that the flash command's target.yaml lists cores.
var flashMultiCore bool

// flashCoreName is the core a flash configuration programs, for event
// reports: the name of a core expanded from a multi-core target.yaml.
func flashCoreName(cfg *programmer.TargetConfigFile) string {
	if !flashMultiCore || cfg == nil {
		return ""
	}
	return cfg.Name
}

// programWithEvents programs the device for 'sigoc flash --json', reporting
// the programmer's output as log events. It never prompts: several matching
// devices fail with an AmbiguousDeviceError, which the done event lists.
func programWithEvents(ctx context.Context, ev *eventStream, core string, req *programmer.Request) error {
	lw := &lineWriter{s: ev, core: core, stream: "flash"}
	defer lw.Flush()
	req.Stdout = lw
	req.Stderr = lw
	start := time.Now()
	ev.progress(core, "Programming device", "started", 0, req.Programmer)
	plan, err := programHeld(ctx, req)
	lw.Flush()
	if err != nil {
		ev.progress(core, "Programming device", "failed", time.Since(start), "")
		return err
	}
	detail := ""
	if plan != nil {
		detail = plan.Driver
	}
	ev.progress(core, "Programming device", "done", time.Since(start), detail)
	return nil
}
