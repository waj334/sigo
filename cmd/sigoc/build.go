package main

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/internal/tui"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

type buildFlagValues struct {
	output        string
	verbose       string
	debug         bool
	dumpIR        bool
	cpu           string
	float         string
	tags          string
	gc            string
	safety        string
	jobs          int
	optimize      string
	stackSize     int
	coroStackSize int
	textOffset    uint64
	textRegion    string
	ramRegion     string
	heapRegion    string
	stackRegion   string
	defines       []string
	noBootloader  bool
	keepWorkDir   bool
	debugLowering bool
	verifyIR      bool
	incremental   bool
	noCache       bool
	printSize     bool
	configPath    string
	targetPath    string
	coreName      string
	jsonEvents    bool
}

var (
	buildOpts buildFlagValues

	buildCmd = &cobra.Command{
		Use:   "build [flags] [target.yaml] [package...]",
		Short: "Build a package or .go file",
		Long:  "Build a package or .go file and output a flashable image for a target system",
		Run: func(cmd *cobra.Command, args []string) {
			var ev *eventStream
			if buildOpts.jsonEvents {
				ev = newEventStream("build")
			}
			err := runBuildCommand(cmd, args, ev)
			if ev != nil {
				ev.finish("", err)
			} else if err != nil {
				fmt.Fprintln(os.Stderr, err)
				var uErr usageError
				if errors.As(err, &uErr) {
					_ = cmd.Help()
				}
			}
			if err != nil {
				os.Exit(1)
			}
		},
	}
)

// usageError is a command-line error after which the command's help is shown.
type usageError struct{ error }

func (e usageError) Unwrap() error { return e.error }

func runBuildCommand(cmd *cobra.Command, args []string, ev *eventStream) error {
	ctx := context.Background()
	env, err := builder.Environment()
	if err != nil {
		return fmt.Errorf("Toolchain error: %w", err)
	}

	yamlPath, pkgArgs, err := extractYAMLArg(&buildOpts, args)
	if err != nil {
		return fmt.Errorf("Configuration error: %w", err)
	}

	cfg, err := loadOptionalTargetYAML(yamlPath, pkgArgs)
	if err != nil {
		return fmt.Errorf("Configuration error: %w", err)
	}

	// A flash loader (.flm output) is one freestanding build of the
	// named package for --cpu, never a per-core build.
	loader := builder.IsFlashLoaderOutput(buildOpts.output)
	if cfg != nil && cfg.IsMultiCore() && !loader {
		cores, cErr := cfg.ExpandCores(buildOpts.coreName)
		if cErr != nil {
			return fmt.Errorf("Configuration error: %w", cErr)
		}
		// Building every core also writes the combined image: -o when
		// given (each core keeps its own output), else the top-level
		// 'output:'.
		combinedOut := ""
		if buildOpts.coreName == "" && len(cores) > 1 {
			if cmd.Flags().Changed("output") {
				combinedOut = buildOpts.output
			} else {
				combinedOut = cfg.CombinedOutput()
			}
		}
		combineInputs := make([]elfimg.CombineInput, 0, len(cores))
		for _, coreCfg := range cores {
			coreBuildOpts, bErr := resolveBuildOptions(cmd, &buildOpts, pkgArgs, coreCfg, env)
			if bErr != nil {
				return bErr
			}
			if combinedOut != "" && cmd.Flags().Changed("output") {
				coreBuildOpts.Output = coreCfg.ResolveOutputPath(coreCfg.Output)
			}
			combineInputs = append(combineInputs, elfimg.CombineInput{Name: coreCfg.Name, Path: coreBuildOpts.Output})
			if ev == nil && !useBuildTUI(coreBuildOpts, true) && !coreBuildOpts.Quiet {
				fmt.Printf("=== Building core %s (%s -> %s) ===\n", coreCfg.Name, coreBuildOpts.Cpu, coreBuildOpts.Output)
			}
			if err := runBuild(ctx, ev, "BUILD ["+coreCfg.Name+"]", coreCfg.Name, coreBuildOpts, true); err != nil {
				return buildError(err, coreCfg.Name)
			}
		}
		if combinedOut != "" {
			if err := elfimg.CombineELF(combinedOut, combineInputs); err != nil {
				return fmt.Errorf("Combine error: %w", err)
			}
			fmt.Printf("Combined %s -> %s\n", combineInputNames(combineInputs), combinedOut)
			if ev != nil {
				ev.artifact("", combinedOut, true)
			}
		}
		return nil
	}

	builderOptions, err := resolveBuildOptions(cmd, &buildOpts, pkgArgs, cfg, env)
	if err != nil {
		return usageError{err}
	}
	if err := runBuild(ctx, ev, "BUILD", "", builderOptions, true); err != nil {
		return buildError(err, "")
	}
	return nil
}

// buildError labels a failed build as the build command reports it.
func buildError(err error, core string) error {
	label := "Compiler error"
	if errors.Is(err, builder.ErrParserError) {
		label = "Build error"
	}
	if core != "" {
		label += " (" + core + ")"
	}
	return fmt.Errorf("%s: %w", label, err)
}

// useBuildTUI reports whether a build shows the TUI pipeline view.
func useBuildTUI(opts builder.BuildOptions, allowTUI bool) bool {
	return allowTUI && tuiEnabled() && !opts.DebugLowering
}

// runBuild runs one build, reporting it as JSON events when ev is set, else
// in the TUI pipeline view when allowed and interactive, else plainly.
func runBuild(ctx context.Context, ev *eventStream, action, core string, opts builder.BuildOptions, allowTUI bool) error {
	if ev != nil {
		return ev.build(ctx, core, opts)
	}
	if !useBuildTUI(opts, allowTUI) {
		return builder.BuildPackages(ctx, opts)
	}
	return tui.RunPipeline(ctx, tui.PipelineConfig{
		Action:   action,
		Target:   packageDisplayLabel(opts.Packages),
		CPU:      opts.Cpu,
		Float:    opts.Float,
		Opt:      opts.Optimization,
		Output:   opts.Output,
		ShowSize: opts.PrintSize,
	}, func(pCtx context.Context, sink tui.PipelineSink) error {
		lw := attachSinkToBuildOptions(&opts, sink, nil)
		defer lw.Flush()
		return builder.BuildPackages(pCtx, opts)
	})
}

func init() {
	bindBuildFlags(buildCmd, &buildOpts)
	buildCmd.Flags().BoolVar(&buildOpts.jsonEvents, "json", false, "report progress, diagnostics and outputs as JSON lines on stdout")
}

func bindBuildFlags(cmd *cobra.Command, opts *buildFlagValues) {
	cmd.Flags().StringVarP(&opts.output, "output", "o", ".", "output file")
	cmd.Flags().StringVarP(&opts.verbose, "verbose", "v", "", "verbosity level")
	cmd.Flags().StringVar(&opts.cpu, "cpu", "", "target cpu")
	cmd.Flags().StringVar(&opts.float, "float", "softfp", "floating-point mode (softfp, hardfp)")
	cmd.Flags().BoolVarP(&opts.debug, "debug", "g", false, "generate debug information")
	cmd.Flags().BoolVar(&opts.dumpIR, "dump-ir", false, "dump the IR")
	cmd.Flags().StringVarP(&opts.tags, "tags", "t", "", "build tags")
	cmd.Flags().StringVar(&opts.gc, "gc", "default", "garbage collector mode (default, none)")
	cmd.Flags().StringVar(&opts.safety, "safety", "off", "borrow-checker safety mode (off, check, strict)")
	cmd.Flags().IntVarP(&opts.jobs, "jobs", "j", runtime.NumCPU(), "number of concurrent builds")
	cmd.Flags().StringVarP(&opts.optimize, "opt", "O", "0", "optimization level")
	// fmt formats numbers through picolibc's snprintf, which needs about 3KB of
	// goroutine stack at -O0; 2KB overflowed into a HardFault.
	cmd.Flags().IntVarP(&opts.stackSize, "stack-size", "s", 4096, "stack size of each goroutine")
	cmd.Flags().IntVar(&opts.coroStackSize, "coro-stack-size", 512, "default stack size of each coroutine (iter.Pull)")
	cmd.Flags().Uint64Var(&opts.textOffset, "text-offset", 0, "byte offset from start of TEXT flash region (e.g. 0x2000 for SAM-BA bootloader)")
	cmd.Flags().StringVar(&opts.textRegion, "text-region", "", "memory region for code and read-only data (TEXT_REGION), from the chip's memory map")
	cmd.Flags().StringVar(&opts.ramRegion, "ram-region", "", "memory region for data and bss (RAM_REGION)")
	cmd.Flags().StringVar(&opts.heapRegion, "heap-region", "", "memory region for the heap (HEAP_REGION)")
	cmd.Flags().StringVar(&opts.stackRegion, "stack-region", "", "memory region for the main stack (STACK_REGION)")
	cmd.Flags().StringArrayVarP(&opts.defines, "define", "D", nil, "linker-script and assembler define NAME=value (repeatable)")
	cmd.Flags().BoolVar(&opts.noBootloader, "no-bootloader", false, "ignore board/package bootloader text offset and build for bare flash origin (0x0)")
	cmd.Flags().BoolVar(&opts.keepWorkDir, "work", false, "do not delete the work directory upon build")
	cmd.Flags().BoolVar(&opts.debugLowering, "debug-lowering", false, "output the IR before and after each lowering pass")
	cmd.Flags().BoolVar(&opts.verifyIR, "verify-ir", false, "run MLIR IR verification after every lowering pass")
	cmd.Flags().BoolVar(&opts.incremental, "incremental", false, "enable partitioned LLVM object caching for faster iterative rebuilds")
	cmd.Flags().BoolVar(&opts.noCache, "no-cache", false, "disable persistent GOROOT, GoIR bytecode, and object caches")
	cmd.Flags().BoolVar(&opts.printSize, "size", false, "print Flash and RAM memory usage summary after linking")
	cmd.Flags().StringVarP(&opts.configPath, "config", "c", "", "path to target YAML configuration file")
	cmd.Flags().StringVar(&opts.targetPath, "target", "", "path to target YAML configuration file (alias for --config)")
	cmd.Flags().StringVar(&opts.coreName, "core", "", "select a single core by name from a multi-core target.yaml")
}

func isYAMLFileArg(arg string) bool {
	ext := strings.ToLower(filepath.Ext(arg))
	return ext == ".yaml" || ext == ".yml"
}

func extractYAMLArg(opts *buildFlagValues, args []string) (string, []string, error) {
	var explicit string
	if opts.configPath != "" && opts.targetPath != "" {
		if filepath.Clean(opts.configPath) != filepath.Clean(opts.targetPath) {
			return "", nil, fmt.Errorf("conflicting YAML configuration flags: --config=%q and --target=%q", opts.configPath, opts.targetPath)
		}
		explicit = opts.configPath
	} else if opts.configPath != "" {
		explicit = opts.configPath
	} else if opts.targetPath != "" {
		explicit = opts.targetPath
	}

	remaining := make([]string, 0, len(args))
	for _, arg := range args {
		if isYAMLFileArg(arg) {
			if explicit != "" && filepath.Clean(explicit) != filepath.Clean(arg) {
				return "", nil, fmt.Errorf("multiple target YAML files specified: %q and %q", explicit, arg)
			}
			explicit = arg
			continue
		}
		remaining = append(remaining, arg)
	}
	return explicit, remaining, nil
}

func resolveFallbackModuleRoot(baseDir string, args []string) string {
	for _, arg := range args {
		if modRoot, err := findModuleRoot(arg); err == nil {
			return modRoot
		}
	}
	if baseDir != "" {
		if modRoot, err := findModuleRoot(baseDir); err == nil {
			return modRoot
		}
	}
	if cwd, err := os.Getwd(); err == nil && cwd != "" {
		if modRoot, mErr := findModuleRoot(cwd); mErr == nil {
			return modRoot
		}
	}
	return ""
}

func loadOptionalTargetYAML(explicitYAML string, args []string) (*programmer.TargetConfigFile, error) {
	if explicitYAML != "" {
		cfg, err := programmer.LoadTargetConfig(explicitYAML)
		if err != nil {
			return nil, err
		}
		cfg.FallbackDir = resolveFallbackModuleRoot(cfg.BaseDir, args)
		return cfg, nil
	}

	cwd, _ := os.Getwd()
	var searchDirs []string
	for _, arg := range args {
		info, err := os.Stat(arg)
		if err == nil {
			if info.IsDir() {
				searchDirs = append(searchDirs, arg)
				if modRoot, mErr := findModuleRoot(arg); mErr == nil {
					searchDirs = append(searchDirs, modRoot)
				}
			} else {
				dir := filepath.Dir(arg)
				searchDirs = append(searchDirs, dir)
				if modRoot, mErr := findModuleRoot(dir); mErr == nil {
					searchDirs = append(searchDirs, modRoot)
				}
			}
		}
	}
	if cwd != "" {
		searchDirs = append(searchDirs, cwd)
		if modRoot, mErr := findModuleRoot(cwd); mErr == nil {
			searchDirs = append(searchDirs, modRoot)
		}
	}

	cfgPath, err := programmer.DiscoverTargetConfig(searchDirs...)
	if err != nil || cfgPath == "" {
		return nil, err
	}
	cfg, err := programmer.LoadTargetConfig(cfgPath)
	if err != nil {
		return nil, err
	}
	cfg.FallbackDir = resolveFallbackModuleRoot(cfg.BaseDir, args)
	return cfg, nil
}

func resolveBuildOptions(
	cmd *cobra.Command,
	opts *buildFlagValues,
	args []string,
	cfg *programmer.TargetConfigFile,
	env builder.Env,
) (builder.BuildOptions, error) {
	cwd, err := os.Getwd()
	if err != nil {
		return builder.BuildOptions{}, err
	}

	cpu := opts.cpu
	if !cmd.Flags().Changed("cpu") && cfg != nil && cfg.CPU != "" {
		cpu = cfg.CPU
	}
	if len(cpu) == 0 {
		return builder.BuildOptions{}, errors.New("no target CPU specified.\nExample:\n  --cpu=stm32h747xi\n  (or set 'cpu:' in target.yaml)")
	}

	floatMode := opts.float
	if !cmd.Flags().Changed("float") && cfg != nil && cfg.Float != "" {
		floatMode = cfg.Float
	}
	if floatMode != "softfp" && floatMode != "hardfp" {
		return builder.BuildOptions{}, fmt.Errorf("invalid floating-point mode %q specified", floatMode)
	}

	output := opts.output
	if !cmd.Flags().Changed("output") && cfg != nil && cfg.Output != "" {
		output = cfg.ResolveOutputPath(cfg.Output)
	}

	debugInfo := opts.debug
	if !cmd.Flags().Changed("debug") && cfg != nil && cfg.Debug != nil {
		debugInfo = *cfg.Debug
	}

	optimizeLevel := opts.optimize
	if !cmd.Flags().Changed("opt") && cfg != nil && cfg.Optimization != "" {
		optimizeLevel = cfg.Optimization
	}

	stackSize := opts.stackSize
	if !cmd.Flags().Changed("stack-size") && cfg != nil && cfg.StackSize > 0 {
		stackSize = int(cfg.StackSize)
	}

	coroStackSize := opts.coroStackSize
	if !cmd.Flags().Changed("coro-stack-size") && cfg != nil && cfg.CoroStackSize > 0 {
		coroStackSize = int(cfg.CoroStackSize)
	}

	noBootloader := false
	if cfg != nil && cfg.Bootloader != nil {
		noBootloader = !*cfg.Bootloader
	}
	if cmd.Flags().Changed("no-bootloader") {
		noBootloader = opts.noBootloader
	}

	builderOptions := builder.BuildOptions{
		Output:            output,
		DumpIR:            opts.dumpIR,
		Environment:       env,
		GenerateDebugInfo: debugInfo,
		Cpu:               strings.ToLower(cpu),
		Float:             floatMode,
		NumJobs:           opts.jobs,
		Optimization:      optimizeLevel,
		StackSize:         stackSize,
		CoroStackSize:     coroStackSize,
		NoBootloader:      noBootloader,
		KeepWorkDir:       opts.keepWorkDir,
		Packages:          map[string]string{},
		DebugLowering:     opts.debugLowering,
		VerifyIR:          opts.verifyIR,
		Incremental:       opts.incremental,
		NoCache:           opts.noCache,
		PrintSize:         opts.printSize,
		ExtraRegions:      extraRegionsFromConfig(cfg, nil),
		LinkerDefines:     map[string]string{},
		CModules:          cModulesFromConfig(cfg),
	}

	if cmd.Flags().Changed("text-offset") {
		builderOptions.LinkerDefines["TEXT_OFFSET"] = fmt.Sprintf("0x%x", opts.textOffset)
	} else if cfg != nil && cfg.TextOffset != nil {
		builderOptions.LinkerDefines["TEXT_OFFSET"] = fmt.Sprintf("0x%x", *cfg.TextOffset)
	}

	if err := applyLinkerOverrides(opts, cfg, builderOptions.LinkerDefines); err != nil {
		return builder.BuildOptions{}, err
	}

	if cmd.Flags().Changed("tags") {
		if len(opts.tags) > 0 {
			for _, tag := range strings.Split(opts.tags, ",") {
				if trimmed := strings.TrimSpace(tag); trimmed != "" {
					builderOptions.BuildTags = append(builderOptions.BuildTags, strings.ToLower(trimmed))
				}
			}
		}
	} else if cfg != nil && len(cfg.Tags) > 0 {
		for _, tag := range cfg.Tags {
			if trimmed := strings.TrimSpace(tag); trimmed != "" {
				builderOptions.BuildTags = append(builderOptions.BuildTags, strings.ToLower(trimmed))
			}
		}
	}

	gcMode := ""
	if cmd.Flags().Changed("gc") {
		gcMode = opts.gc
	} else if cfg != nil && cfg.GC != "" {
		gcMode = cfg.GC
	}

	switch strings.ToLower(strings.TrimSpace(gcMode)) {
	case "", "default":
	case "none":
		hasNoGC := false
		for _, t := range builderOptions.BuildTags {
			if t == "nogc" {
				hasNoGC = true
				break
			}
		}
		if !hasNoGC {
			builderOptions.BuildTags = append(builderOptions.BuildTags, "nogc")
		}
	default:
		return builder.BuildOptions{}, fmt.Errorf("invalid --gc mode %q (expected \"default\" or \"none\")", gcMode)
	}

	safetyMode := ""
	if cmd.Flags().Changed("safety") {
		safetyMode = opts.safety
	} else if cfg != nil && cfg.Safety != "" {
		safetyMode = cfg.Safety
	}
	safetyMode = strings.ToLower(strings.TrimSpace(safetyMode))
	switch safetyMode {
	case "", "off":
		builderOptions.SafetyMode = "off"
	case "check", "strict":
		builderOptions.SafetyMode = safetyMode
	default:
		return builder.BuildOptions{}, fmt.Errorf("invalid --safety mode %q (expected \"off\", \"check\", or \"strict\")", safetyMode)
	}

	effectiveArgs := args
	if len(effectiveArgs) == 0 && cfg != nil && cfg.Package != "" {
		effectiveArgs = []string{cfg.ResolvePackagePath(cfg.Package)}
	}

	if len(effectiveArgs) == 0 {
		modRoot := cwd
		rel := "."
		if found, mErr := findModuleRoot(cwd); mErr == nil {
			modRoot = found
			if rPath, rErr := filepath.Rel(modRoot, cwd); rErr == nil && rPath != "" && rPath != "." && !strings.HasPrefix(rPath, ".") {
				rel = "./" + filepath.ToSlash(rPath)
			}
		} else if cfg != nil && cfg.FallbackDir != "" {
			modRoot = cfg.FallbackDir
		}
		builderOptions.Packages[modRoot] = rel
	} else {
		for _, arg := range effectiveArgs {
			modulePath, mErr := findModuleRoot(arg)
			if mErr != nil {
				return builder.BuildOptions{}, fmt.Errorf("Build error: %w", mErr)
			}
			rel := arg
			if absArg, aErr := filepath.Abs(arg); aErr == nil {
				if relPath, rErr := filepath.Rel(modulePath, absArg); rErr == nil {
					if relPath == "." {
						rel = "."
					} else {
						rel = "./" + filepath.ToSlash(relPath)
					}
				}
			}
			builderOptions.Packages[modulePath] = rel
		}
	}

	return builderOptions, nil
}

func cModulesFromConfig(cfg *programmer.TargetConfigFile) []cimport.CModuleConfig {
	if cfg == nil || len(cfg.CModules) == 0 {
		return nil
	}
	out := make([]cimport.CModuleConfig, 0, len(cfg.CModules))
	for _, m := range cfg.CModules {
		incDirs := make([]string, 0, len(m.IncludeDirs))
		for _, dir := range m.IncludeDirs {
			incDirs = append(incDirs, cfg.ResolvePath(dir))
		}
		out = append(out, cimport.CModuleConfig{
			Name:        m.Name,
			IncludeDirs: incDirs,
			Defines:     append([]string(nil), m.Defines...),
			CFlags:      append([]string(nil), m.CFlags...),
			Libs:        append([]string(nil), m.Libs...),
			LDFlags:     append([]string(nil), m.LDFlags...),
		})
	}
	return out
}

func findModuleRoot(start string) (string, error) {
	absStart, err := filepath.Abs(start)
	if err != nil {
		absStart = filepath.Clean(start)
	}
	dir := absStart
	if info, statErr := os.Stat(dir); statErr == nil && !info.IsDir() {
		dir = filepath.Dir(dir)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("go.mod not found starting from %s", start)
		}
		dir = parent
	}
}

// applyLinkerOverrides adds the linker-script defines set by target.yaml's
// regions and linkerDefines, then by the --*-region and -D flags, which win.
// A name set both by a region and by a define, at the same level, is an error.
func applyLinkerOverrides(opts *buildFlagValues, cfg *programmer.TargetConfigFile, defines map[string]string) error {
	fromConfig, err := cfg.LinkerOverrides()
	if err != nil {
		return err
	}
	maps.Copy(defines, fromConfig)

	regions := programmer.RegionsYAMLConfig{
		Text:  opts.textRegion,
		RAM:   opts.ramRegion,
		Heap:  opts.heapRegion,
		Stack: opts.stackRegion,
	}.Defines()
	for _, def := range opts.defines {
		name, value, _ := strings.Cut(def, "=")
		name = strings.TrimSpace(name)
		if name == "" {
			return fmt.Errorf("-D %q: expected NAME=value", def)
		}
		if _, ok := regions[name]; ok {
			return fmt.Errorf("%s is set by both a --*-region flag and -D; keep one", name)
		}
		defines[name] = value
	}
	maps.Copy(defines, regions)
	return nil
}
