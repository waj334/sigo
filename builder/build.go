package builder

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"maps"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"pkg.si-go.dev/sigo/internal/go/types"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"golang.org/x/tools/go/packages"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/compiler/ssa"
	"pkg.si-go.dev/sigo/goir/binding/goir"
	"pkg.si-go.dev/sigo/llvm/tablegen"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

type (
	optionsContextKey struct{}
)

func BuildPackages(ctx context.Context, options BuildOptions) error {
	// Add the options to the context
	ctx = context.WithValue(ctx, optionsContextKey{}, options)

	// Check output path with respect to the number of input packages
	if info, err := os.Stat(options.Output); err == nil && !info.IsDir() && len(options.Packages) > 1 {
		// Output must be a path if multiple packages were specified
		return ErrUnexpectedOutputPath
	}

	// Build each package
	for moduleRoot, pkgDir := range options.Packages {
		statPath := pkgDir
		if !filepath.IsAbs(statPath) && moduleRoot != "" {
			statPath = filepath.Join(moduleRoot, statPath)
		}
		info, err := os.Stat(statPath)
		if err != nil {
			return errors.Join(ErrParserError, err)
		} else if info.IsDir() {
			// An output directory (the default is ".") receives the image as
			// <package directory name>.elf.
			if outInfo, oErr := os.Stat(options.Output); oErr == nil && outInfo.IsDir() {
				absPkg, aErr := filepath.Abs(statPath)
				if aErr != nil {
					return aErr
				}
				pkgOptions := options
				pkgOptions.Output = filepath.Join(options.Output, filepath.Base(absPkg)+".elf")
				ctx = context.WithValue(ctx, optionsContextKey{}, pkgOptions)
			}
			return Build(ctx, moduleRoot, pkgDir)
		} else {
			return errors.Join(ErrParserError, fmt.Errorf("building individual .go files is not supported yet; pass package directory %q", filepath.Dir(statPath)))
		}
	}

	return nil
}

// OutputPath returns the file BuildPackages writes for options: Output, or
// <Output>/<package directory name>.elf when Output is a directory.
func OutputPath(options BuildOptions) string {
	outInfo, err := os.Stat(options.Output)
	if err != nil || !outInfo.IsDir() {
		return options.Output
	}
	for moduleRoot, pkgDir := range options.Packages {
		if !filepath.IsAbs(pkgDir) && moduleRoot != "" {
			pkgDir = filepath.Join(moduleRoot, pkgDir)
		}
		if abs, aErr := filepath.Abs(pkgDir); aErr == nil {
			return filepath.Join(options.Output, filepath.Base(abs)+".elf")
		}
	}
	return options.Output
}

func Build(ctx context.Context, moduleDir, packageDir string) (retErr error) {
	// Get the options from the context and clone Environment so GOROOT/GOARCH/GOOS
	// staging mutations do not leak across sequential multi-core or multi-package builds.
	options := ctx.Value(optionsContextKey{}).(BuildOptions)
	clonedEnv := make(Env, len(options.Environment)+4)
	for k, v := range options.Environment {
		clonedEnv[k] = v
	}
	options.Environment = clonedEnv

	// A .flm output is a CMSIS flash loader: a package without main, built
	// freestanding. The extension changes compilation, not just the final
	// conversion, so it is read before anything else. Loaders are soft-float:
	// hosts call them without setting up the FPU.
	freestanding := IsFlashLoaderOutput(options.Output)
	if freestanding {
		options.Float = "softfp"
	}

	t := time.Now()
	defer func() {
		total := time.Since(t)
		if !options.Quiet {
			fmt.Printf("Build duration: %3fsec\n", total.Seconds())
		}
		status := PhaseDone
		if retErr != nil {
			status = PhaseFailed
		}
		options.emit(BuildEvent{
			Phase:    "Build",
			Status:   status,
			Duration: total,
		})
	}()

	// Warn early if the project's chip/board/drivers modules declare a newer
	// minimum sigoc version or newer release series than this binary.
	for _, w := range CheckModuleCompatibility(moduleDir, options.Environment) {
		fmt.Fprintf(os.Stderr, "warning: %s\n", w.Message)
	}

	// The target description is read from the chip module the program
	// imports. One that does not match this sigoc can lack a field it reads,
	// which the TableGen getters report by panicking.
	var platformModule string
	defer func() {
		if r := recover(); r != nil {
			missing, ok := r.(*tablegen.MissingFieldError)
			if !ok {
				panic(r)
			}
			chipTarget := ChipModule + "@latest"
			if pinned := RecommendedModules(options.Environment)[ChipModule]; pinned != "" {
				chipTarget = ChipModule + "@" + pinned
			}
			retErr = fmt.Errorf("the target description in %s does not match this sigoc (%w); "+
				"update the module with `go get %s`", platformModule, missing, chipTarget)
		}
	}()

	pathMappings := map[string]string{}

	// Create the build directory
	if len(options.BuildDir) == 0 {
		// Create a random build directory
		options.BuildDir = filepath.Join(options.Environment.Value("SIGOCACHE"), fmt.Sprintf("sigo-build-%d", rand.Int()))
		if err := os.MkdirAll(options.BuildDir, os.ModePerm); err != nil {
			return err
		}
		// Delete the build directory when done
		if !options.KeepWorkDir {
			defer os.RemoveAll(options.BuildDir)
		} else if !options.Quiet {
			fmt.Printf("Work directory: %s\n", options.BuildDir)
		}
	} else {
		stat, err := os.Stat(options.BuildDir)
		if os.IsNotExist(err) {
			if err = os.MkdirAll(options.BuildDir, os.ModePerm); err != nil {
				return err
			}
		} else if !stat.IsDir() {
			return errors.Join(ErrUnexpectedOutputPath, errors.New("specified build directory is not a directory"))
		}
	}

	// Create the temporary directory required by the package loader
	if _, err := os.Stat(options.Environment.Value("GOTMPDIR")); os.IsNotExist(err) {
		if err = os.MkdirAll(options.Environment.Value("GOTMPDIR"), os.ModePerm); err != nil {
			panic(err)
		}
	}

	resolveStart := time.Now()
	options.emit(BuildEvent{Phase: "Resolving target platform", Status: PhaseStarted})

	// Resolve the staged GOROOT for parsing packages. Reuse a persistent
	// stamped GOROOT under $SIGOCACHE/goroot-v1/ by default so go/packages
	// hits Go's GOCACHE across invocations; fall back to a per-build temp dir
	// when caching is disabled or staging fails.
	var goRootStaging string
	removeGoRootStaging := false
	if !cacheDisabled(options) {
		if persistentDir, pErr := EnsurePersistentGoRoot(options.Environment); pErr == nil {
			goRootStaging = persistentDir
		}
	}
	if goRootStaging == "" {
		goRootStaging = filepath.Join(options.Environment.Value("GOTMPDIR"), fmt.Sprintf("goroot-%d", rand.Int()))
		if err := os.MkdirAll(goRootStaging, os.ModePerm); err != nil {
			panic(err)
		}
		if err := StageGoRoot(goRootStaging, options.Environment); err != nil {
			panic(err)
		}
		removeGoRootStaging = true
	}

	// Delete temporary per-build staging directories when the build is done.
	if removeGoRootStaging && !options.KeepWorkDir {
		defer os.RemoveAll(goRootStaging)
	} else if options.KeepWorkDir && !options.Quiet {
		fmt.Printf("GOROOT staging directory: %s\n", goRootStaging)
	}

	// Now modify the GOROOT value in the environment
	origGoRoot := options.Environment.Value("GOROOT")
	options.Environment["GOROOT"] = goRootStaging

	// Create a path mapping from the staged goroot to sigoroot
	// so file paths are correct in any debug info generated
	// later.
	pathMappings[goRootStaging] = options.Environment.Value("SIGOROOT")

	// Perform an import analysis to locate the chip series TableGen file and
	// discover dependency directories for CGo scanning.
	initTags := []string{"baremetal"}
	if options.Cpu != "" {
		initTags = append(initTags, strings.ReplaceAll(strings.ToLower(options.Cpu), "-", "_"))
	}
	initTags = append(initTags, options.BuildTags...)
	if options.NoBootloader {
		initTags = append(initTags, "no_bootloader")
	}
	// Pre-populate bootstrap architecture/series tags from --cpu when known so
	// multi-architecture packages (e.g. rp2350 vs rp2350-riscv) select the
	// right GOARCH and arch-gated init files on the very first load.
	initLoadEnv := options.Environment.List()
	initBuildFlag := "-tags=" + strings.Join(initTags, ",")
	if options.Cpu != "" {
		if extraTags, inferredArch := inferBootstrapTagsForCPU(moduleDir, options.Environment, options.Cpu); len(extraTags) > 0 {
			initTags = append(initTags, extraTags...)
			bootEnv := make(Env, len(options.Environment)+2)
			for k, v := range options.Environment {
				bootEnv[k] = v
			}
			if ga := goarch(inferredArch); ga != "" {
				bootEnv["GOARCH"] = ga
				bootEnv["GOOS"] = "linux"
			}
			listEnv, listTags := ssa.GoListConfig(bootEnv.List(), initTags)
			initLoadEnv = listEnv
			initBuildFlag = ssa.GoListTagsFlag(listTags)
		}
	}
	importCfg := &packages.Config{
		Context:    ctx,
		Dir:        moduleDir,
		Mode:       packages.NeedName | packages.NeedFiles | packages.NeedImports | packages.NeedDeps | packages.NeedModule,
		BuildFlags: []string{initBuildFlag},
		Env:        initLoadEnv,
	}

	pkgs, err := packages.Load(importCfg, packageDir)
	if err != nil {
		return rewriteStagedGoRootError(err, goRootStaging, options.Environment.Value("SIGOROOT"), origGoRoot)
	}

	if len(pkgs) == 0 {
		return errors.New("there was a problem analyzing imports")
	}

	allPkgs := collectAllPackages(pkgs)

	hasPlatformTD := func(list []*packages.Package) bool {
		for _, pkg := range list {
			if _, sErr := os.Stat(filepath.Join(pkg.Dir, "platform.td")); sErr == nil {
				return true
			}
		}
		return false
	}

	// If root package files are gated on series/architecture build tags (e.g.
	// //go:build atsamd21), infer bootstrap tags from --cpu and reload imports.
	if !hasPlatformTD(allPkgs) && options.Cpu != "" {
		if extraTags, inferredArch := inferBootstrapTagsForCPU(moduleDir, options.Environment, options.Cpu); len(extraTags) > 0 {
			initTags = append(initTags, extraTags...)
			retryEnv := make(Env, len(options.Environment)+2)
			for k, v := range options.Environment {
				retryEnv[k] = v
			}
			if ga := goarch(inferredArch); ga != "" {
				retryEnv["GOARCH"] = ga
				retryEnv["GOOS"] = "linux"
			}
			listEnv, listTags := ssa.GoListConfig(retryEnv.List(), initTags)
			importCfg.BuildFlags = []string{ssa.GoListTagsFlag(listTags)}
			importCfg.Env = listEnv
			if retryPkgs, rErr := packages.Load(importCfg, packageDir); rErr == nil && len(retryPkgs) > 0 {
				pkgs = retryPkgs
				allPkgs = collectAllPackages(pkgs)
			}
		}
	}

	// Find the platform TableGen file.
	platformFound := false
	tags := append([]string{"baremetal"}, options.BuildTags...)
	if options.NoBootloader {
		tags = append(tags, "no_bootloader")
	}
	pointerAlignment := int64(4)
	stackAlignment := int64(8)
	fpuEnabled := false

	var features []string
	var archCFlags []string
	var archSysroot string
	var triplet string
	var archType string
	var cpuType string
	var fpuType string
	var machine mlir.LLVMTargetMachineRef
	var newTargetMachine func() mlir.LLVMTargetMachineRef
	var targetMeta *elfimg.TargetMetadata

	for _, pkg := range allPkgs {
		fname := filepath.Join(pkg.Dir, "platform.td")
		_, err := os.Stat(fname)
		if os.IsNotExist(err) {
			continue
		}

		platformFound = true
		platformModule = pkg.Module.Path
		if pkg.Module.Version != "" {
			platformModule += "@" + pkg.Module.Version
		}

		// Found the platform TableGen file. Parse it.
		rk := tablegen.NewRecordKeeper()

		// NOTE: The base TableGen definitions are next to go.mod in pkg.si-go.dev/chip.
		if !tablegen.ParseTableGenFile(fname, rk, []string{pkg.Module.Dir, filepath.Dir(fname)}) {
			return errors.New("failed to parse platform.td")
		}

		// Get the series def.
		allSeries := rk.GetDerivedRecords("Series")
		if len(allSeries) == 0 {
			return errors.New("no chip series defined")
		} else if len(allSeries) > 1 {
			return errors.New("multiple chip series encountered")
		}

		series := allSeries[0]
		variants := series.GetValueAsListOfDefs("variants")

		// Find the variant matching the series.
		var matchedVariant *tablegen.Record
		variantExists := false
		for _, variant := range variants {
			variantName := strings.ToLower(variant.GetValueAsString("name"))
			if options.Cpu == variantName {
				variantExists = true
				matchedVariant = variant
				break
			}
		}

		if !variantExists {
			return errors.New("this variant is not valid for the imported platform package")
		}

		// Get the architecture information.
		arch := resolveVariantArch(series, matchedVariant)
		// smp is added below, where tags from target.yaml can say nosmp.
		platform := platformTags(series, matchedVariant, arch, options.Cpu, options.Float, 0)
		fpuType = platform.FPUType
		fpuEnabled = platform.FPUEnabled
		targetMeta = extractTargetMetadata(series, matchedVariant, arch, options.Cpu, platform.Float)
		targetMeta.Optimization = normalizeOptimizationLevel(options.Optimization)
		if targetMeta.Flash.USBVidPid == "" {
			targetMeta.Flash.USBVidPid = extractBoardUSBVidPid(allPkgs)
		}

		archType = arch.GetValueAsString("arch")
		cpuType = arch.GetValueAsString("name")
		features = arch.GetValueAsListOfStrings("features")
		archCFlags = arch.GetValueAsListOfStrings("cflags")
		archSysroot = arch.GetValueAsString("sysroot")
		triplet = arch.GetValueAsString("triple")
		pointerAlignment = arch.GetValueAsInt("pointerAlignment")
		stackAlignment = arch.GetValueAsInt("stackAlignment")

		features = append(features, platform.FPUFeatures...)
		tags, targetMeta.NumCores = targetTags(options.BuildTags, options.NoBootloader, platform.Tags, targetMeta.NumCores)

		// Set GOARCH and GOOS so that go/packages.Load() correctly
		// evaluates file-name suffixes and //go:build constraints
		// for the target architecture.
		options.Environment["GOARCH"] = goarch(archType)
		options.Environment["GOOS"] = "linux"

		featureStr := formatTargetFeatures(features)

		// Get the target from the triple
		target, err := mlir.NewTargetFromTriple(triplet)
		if err != nil {
			return errors.Join(ErrCodeGeneratorError, err)
		}

		// Map user optimization level to LLVM CodeGen optimization level.
		var codeGenLevel mlir.LLVMCodeGenOptLevel
		switch options.Optimization {
		case "1":
			codeGenLevel = mlir.LLVMCodeGenLevelLess
		case "2", "s":
			codeGenLevel = mlir.LLVMCodeGenLevelDefault
		case "3":
			codeGenLevel = mlir.LLVMCodeGenLevelAggressive
		case "z":
			codeGenLevel = mlir.LLVMCodeGenLevelDefault
		default:
			codeGenLevel = mlir.LLVMCodeGenLevelNone
		}

		// A loader runs wherever the host loads it: code and read-only data
		// are PC-relative, and writable data is addressed from r9, which the
		// host sets to the PrgData base.
		// CMSIS loaders are an ARM format: elsewhere a .flm still builds,
		// but at fixed addresses, and no flasher there takes one.
		relocMode := mlir.LLVMRelocStatic
		if freestanding && archFamily(arch) == "arm" {
			relocMode = mlir.LLVMRelocROPIRWPI
		}

		newTargetMachine = func() mlir.LLVMTargetMachineRef {
			tm := mlir.NewTargetMachine(
				target,
				triplet,
				cpuType,
				featureStr,
				codeGenLevel,
				relocMode,
				mlir.LLVMCodeModelDefault)
			goir.EnableTargetSectionGC(tm)
			return tm
		}
		machine = newTargetMachine()
		// Everything the build needs from the platform's records is copied
		// out by now: free the parsed definitions instead of carrying them
		// through code generation.
		rk.Dispose()
		break
	}

	if !platformFound {
		for _, p := range pkgs {
			if len(p.Errors) > 0 {
				return rewriteStagedGoRootError(
					fmt.Errorf("no target platform could be determined: %v", p.Errors[0]),
					goRootStaging,
					options.Environment.Value("SIGOROOT"),
					origGoRoot,
				)
			}
		}
		return errors.New("no target platform could be determined")
	}
	defer machine.Dispose()

	targetLayout := mlir.NewTargetDataLayout(machine)
	defer targetLayout.Dispose()

	// Set up sizes.
	sizes := types.StdSizes{
		WordSize: int64(targetLayout.PointerSize()),
		MaxAlign: pointerAlignment,
	}

	// The go command rejects the cgo overlays for packages in the module
	// cache, so build those modules from writable copies.
	cgoWork, stagedMods, err := stageCgoModules(allPkgs, options.Environment, moduleDir,
		options.BuildDir, options.Environment.Value("SIGOCACHE"))
	if err != nil {
		return err
	}
	if cgoWork != "" {
		options.Environment["GOWORK"] = cgoWork
		for _, m := range stagedMods {
			pathMappings[m.staged] = m.dir
		}
	}

	// Collect dependency directories from the first packages.Load so that
	// scanCGoFiles can process import "C" in dependency packages too.
	depDirs := make(map[string]string, len(allPkgs))
	for _, pkg := range allPkgs {
		if pkg.PkgPath != "" && pkg.Dir != "" {
			dir := pkg.Dir
			for _, m := range stagedMods {
				if rel, rErr := filepath.Rel(m.dir, dir); rErr == nil && !strings.HasPrefix(rel, "..") {
					dir = filepath.Join(m.staged, rel)
					break
				}
			}
			depDirs[pkg.PkgPath] = dir
		}
	}

	// Compute sysroot include path for CGo preprocessing.
	sigoRoot := options.Environment.Value("SIGOROOT")
	var cIncludePaths []string
	sysrootInclude := filepath.Join(sigoRoot, "sysroots", sysrootName(triplet, fpuEnabled, archSysroot), "include")
	if _, err := os.Stat(sysrootInclude); err == nil {
		cIncludePaths = append(cIncludePaths, sysrootInclude)
	}

	// Ask the C compiler for its resource directory so we can find builtin
	// headers like stddef.h and stdarg.h.
	var clangPath string
	if cc, err := findToolchain(options.Environment); err == nil {
		clangPath = cc.CC
		if builtinInclude := cachedClangBuiltinInclude(cc.CC); builtinInclude != "" {
			cIncludePaths = append(cIncludePaths, builtinInclude)
		}
	}

	var additionalPackages []string
	if slices.Contains(tags, "gdbstub") && slices.Contains(tags, "thumb2") {
		for _, pkg := range allPkgs {
			if strings.HasPrefix(pkg.PkgPath, "pkg.si-go.dev/chip/") {
				additionalPackages = append(additionalPackages, "pkg.si-go.dev/chip/arm/cortexm/gdbstub/usbinit")
				break
			}
		}
	}

	// Create a new program.
	cTargetFlags := clangTargetFlags(triplet, cpuType, fpuType, options.Float, archCFlags)
	var cimportCacheDir string
	if !cacheDisabled(options) {
		cimportCacheDir = filepath.Join(sigoCacheRoot(options.Environment), "cimport-v1")
	}
	program := ssa.NewProgram(&ssa.ProgramConfig{
		Tags:               tags,
		KnownTags:          knownTargetTags(allPkgs),
		AdditionalPackages: additionalPackages,
		Environment:        options.Environment.List(),
		PackagePath:        packageDir,
		ModuleRoot:         moduleDir,
		GoRoot:             options.Environment.Value("GOROOT"),
		Sizes:              &sizes,
		DependencyDirs:     depDirs,
		TargetTriplet:      triplet,
		ClangPath:          clangPath,
		TargetFlags:        cTargetFlags,
		CModules:           options.CModules,
		CImportCacheDir:    cimportCacheDir,
		CpuName:            options.Cpu,
		NoBootloader:       options.NoBootloader,
		IncludePaths:       cIncludePaths,
	})

	// Parse the package.
	options.emit(BuildEvent{
		Phase:    "Resolving target platform",
		Status:   PhaseDone,
		Duration: time.Since(resolveStart),
		Detail:   fmt.Sprintf("%s (%s)", options.Cpu, triplet),
	})
	if err := ctx.Err(); err != nil {
		return err
	}

	if !options.Quiet {
		fmt.Print("Parsing packages...")
	}
	phaseStart := time.Now()
	options.emit(BuildEvent{Phase: "Parsing packages", Status: PhaseStarted})
	if err := program.Parse(ctx); err != nil {
		options.emit(BuildEvent{Phase: "Parsing packages", Status: PhaseFailed, Duration: time.Since(phaseStart)})
		return rewriteStagedGoRootError(err, goRootStaging, sigoRoot, origGoRoot)
	}
	if root := program.RootPackage; root != nil {
		switch {
		case freestanding && root.Name == "main":
			options.emit(BuildEvent{Phase: "Parsing packages", Status: PhaseFailed, Duration: time.Since(phaseStart)})
			return fmt.Errorf("%s: a flash loader (.flm) is a package without main; package %s declares main", options.Output, root.PkgPath)
		case !freestanding && root.Name != "main":
			options.emit(BuildEvent{Phase: "Parsing packages", Status: PhaseFailed, Duration: time.Since(phaseStart)})
			return fmt.Errorf("package %s is not a main package; only a flash loader (.flm output) is built from a package without main", root.PkgPath)
		}
	}

	if targetMeta != nil && targetMeta.NumCores > 1 {
		if program.Defines == nil {
			program.Defines = map[string]string{}
		}
		program.Defines["SIGO_SMP"] = "1"
		program.Defines["SIGO_NUM_CORES"] = strconv.Itoa(targetMeta.NumCores)
	}
	parseDur := time.Since(phaseStart)
	if !options.Quiet {
		fmt.Printf("done (%.2fs)\n", parseDur.Seconds())
	}
	options.emit(BuildEvent{Phase: "Parsing packages", Status: PhaseDone, Duration: parseDur})
	if err := ctx.Err(); err != nil {
		return err
	}

	// Initialize MLIR.
	mlirCtx := mlir.NewContext()
	if options.Environment.Value("SIGO_DISABLE_MLIR_THREADS") == "1" || os.Getenv("SIGO_DISABLE_MLIR_THREADS") == "1" {
		mlirCtx.EnableMultithreading(false)
	}
	// The Go IR is freed once it's translated to LLVM IR (mlirReleased);
	// these free it on the paths that return before.
	mlirReleased := false
	defer func() {
		if !mlirReleased {
			mlirCtx.Destroy()
		}
	}()
	goir.InitModuleTranslation(mlirCtx)
	goir.DialectHandle().RegisterDialect(mlirCtx)
	mlirCtx.LoadAllAvailableDialects()

	// Create the MLIR module.
	mlirModule := mlir.NewModule(mlir.NewUnknownLoc(mlirCtx))
	defer func() {
		if !mlirReleased {
			mlirModule.Destroy()
		}
	}()

	// Set module attributes before creating the SSA builder.
	goir.SetTargetDataLayout(mlirModule, targetLayout)
	goir.SetTargetTriple(mlirModule, triplet)

	// Generate `_cgo_export.h` headers for any packages using `//export FuncName`.
	cgoExportDirs, cgoExportIncList, err := writeCGoExportHeaders(options.BuildDir, program, sizes.WordSize)
	if err != nil {
		return errors.Join(ErrCodeGeneratorError, fmt.Errorf("generating _cgo_export.h: %w", err))
	}

	// Compile C preamble to an object file using clang -c.
	// Preambles were extracted during Parse via the CGo overlay pre-scan.
	var preambleObjFile string
	var preambleBuf strings.Builder
	// Prepend #define directives from #cgo CFLAGS: -D... pragmas.
	for _, def := range program.CGODefines {
		eqIdx := strings.IndexByte(def, '=')
		if eqIdx >= 0 {
			fmt.Fprintf(&preambleBuf, "#define %s %s\n", def[:eqIdx], def[eqIdx+1:])
		} else {
			fmt.Fprintf(&preambleBuf, "#define %s\n", def)
		}
	}

	for _, p := range program.CGoPreambles {
		if p.GoFile != "" {
			preambleBuf.WriteString(ssa.FormatCLineDirective(p.GoLine, p.GoFile))
		}
		preambleBuf.WriteString(p.Text)
		preambleBuf.WriteByte('\n')
	}

	if preamble := preambleBuf.String(); strings.TrimSpace(preamble) != "" {
		if !options.Quiet {
			fmt.Print("Compiling C preamble...")
		}
		cgoStart := time.Now()
		options.emit(BuildEvent{Phase: "Compiling C preamble", Status: PhaseStarted})

		// Append non-static wrappers for any static inline functions
		// referenced from Go code.
		if len(program.CGOStaticFuncs) > 0 {
			preamble += ssa.GenerateStaticWrappers(program.CGOStaticFuncs, program.CGOFuncNames)
		}

		// Write preamble to a temp .c file and compile (or reuse cached preamble.o).
		preambleC := filepath.Join(options.BuildDir, "preamble.c")
		preambleObjFile = filepath.Join(options.BuildDir, "preamble.o")
		preambleIncludePaths := append(append([]string(nil), cIncludePaths...), program.CGOIncludePaths...)
		preambleIncludePaths = append(preambleIncludePaths, cgoExportIncList...)

		clangArgs := clangTargetFlags(
			triplet,
			cpuType,
			fpuType,
			options.Float,
			archCFlags,
		)
		clangArgs = append(
			clangArgs,
			"-fno-builtin",
			"-ffunction-sections",
			"-fdata-sections",
		)
		for _, inc := range preambleIncludePaths {
			clangArgs = append(clangArgs, "-I"+inc)
		}
		clangArgs = append(clangArgs, program.CGOCFlags...)
		if options.GenerateDebugInfo {
			clangArgs = append(clangArgs, "-g")
		}

		tc, err := findToolchain(options.Environment)
		if err != nil {
			options.emit(BuildEvent{Phase: "Compiling C preamble", Status: PhaseFailed, Duration: time.Since(cgoStart)})
			return errors.Join(ErrCodeGeneratorError, fmt.Errorf("finding toolchain for preamble: %w", err))
		}
		if err := compileOrCacheCPreamble(options, tc.CC, clangArgs, preamble, preambleC, preambleObjFile); err != nil {
			options.emit(BuildEvent{Phase: "Compiling C preamble", Status: PhaseFailed, Duration: time.Since(cgoStart)})
			return errors.Join(ErrCodeGeneratorError, err)
		}
		if !options.Quiet {
			fmt.Println("done")
		}
		options.emit(BuildEvent{Phase: "Compiling C preamble", Status: PhaseDone, Duration: time.Since(cgoStart)})
	}

	// Generate the SSA (per-package cached .goir.bc merged into mlirModule by
	// default, or direct monolithic GeneratePackages when --no-cache is set).
	if !options.Quiet {
		fmt.Print("Building Go IR...")
	}
	phaseStart = time.Now()
	options.emit(BuildEvent{Phase: "Building Go IR", Status: PhaseStarted})
	var genErr error
	if !cacheDisabled(options) {
		targetCfgHash := computeGoIRTargetCfgHash(
			triplet,
			cpuType,
			fpuType,
			options.Float,
			features,
			pointerAlignment,
			stackAlignment,
			freestanding,
			options.SafetyMode,
			options.GenerateDebugInfo,
			tags,
		)
		genErr = generatePackagesWithCache(ctx, goirCacheConfig{
			mlirCtx:           mlirCtx,
			mlirModule:        mlirModule,
			targetLayout:      targetLayout,
			triplet:           triplet,
			sizes:             &sizes,
			program:           program,
			pathMappings:      pathMappings,
			options:           options,
			targetCfgHash:     targetCfgHash,
			generateDebugInfo: options.GenerateDebugInfo,
		})
	} else {
		ssaBuilder := ssa.NewBuilder(ssa.Config{
			NumWorkers:   options.NumJobs,
			Fset:         program.FileSet,
			Ctx:          mlirCtx,
			Sizes:        &sizes,
			Module:       mlirModule,
			Program:      program,
			PathMappings: pathMappings,
			SafetyMode:   options.SafetyMode,
			NoDebugInfo:  !options.GenerateDebugInfo,
		})
		genErr = ssaBuilder.GeneratePackages(ctx, program.OrderedPackages)
	}
	if genErr != nil {
		dur := time.Since(phaseStart)
		if !options.Quiet {
			fmt.Printf("fail (%.2fs)\n", dur.Seconds())
		}
		options.emit(BuildEvent{Phase: "Building Go IR", Status: PhaseFailed, Duration: dur})
		return errors.Join(ErrCodeGeneratorError, fmt.Errorf("SSA generation failed: %w", genErr))
	}
	goirDur := time.Since(phaseStart)
	if !options.Quiet {
		fmt.Printf("done (%.2fs)\n", goirDur.Seconds())
	}
	options.emit(BuildEvent{Phase: "Building Go IR", Status: PhaseDone, Duration: goirDur})
	if err := ctx.Err(); err != nil {
		return err
	}

	// Create the output directory.
	outputDir := filepath.Dir(options.Output)
	if _, err := os.Stat(outputDir); errors.Is(err, os.ErrNotExist) {
		if err := os.MkdirAll(outputDir, os.ModePerm); err != nil {
			return err
		}
	}

	// Post IR generation:
	if options.DumpIR {
		filename := options.Output + ".dump.mlir"
		err := dumpMLIRModuleToFile(mlirModule, filename)
		if err != nil {
			return err
		}
	}

	// Select freestanding mode: only the loader package's exports stay public.
	if freestanding {
		roots := program.Symbols.ExportedSymbols(program.RootPackage.PkgPath)
		if len(roots) == 0 {
			return fmt.Errorf("%s: package %s exports nothing; mark the flash loader entry points with //sigo:export", options.Output, program.RootPackage.PkgPath)
		}
		pipeline.SetFreestanding(mlirModule, roots)
	}

	// A nilguard platform makes accesses to the first 4 KB fault, so nil
	// checks before an access within them are left to it (runtime.nilGuardSize).
	if slices.Contains(tags, "nilguard") {
		pipeline.SetNilGuard(mlirModule, nilGuardSize)
	}

	if slices.Contains(tags, "nogc") {
		pipeline.SetNoGC(mlirModule)
	}

	if slices.Contains(tags, "smp") {
		pipeline.SetSMP(mlirModule)
	}

	if !freestanding {
		pipeline.SetWholeProgram(mlirModule)
	}

	if options.VerifyIR {
		pipeline.SetVerifyIR(mlirModule)
	}

	if !options.GenerateDebugInfo {
		pipeline.SetNoDebugInfo(mlirModule)
	}

	usePartitionedLLVM := !freestanding &&
		!cacheDisabled(options) &&
		(normalizeOptimizationLevel(options.Optimization) == "0" || options.Incremental)
	if usePartitionedLLVM {
		pipeline.SetPartitioned(mlirModule)
	}

	if options.SafetyMode != "" {
		pipeline.SetSafetyMode(mlirModule, options.SafetyMode)
	}

	pipeline.SetOptimizationLevel(mlirModule, targetMeta.Optimization)

	emitCapturedDiags := func(diags []goir.Diagnostic) {
		rewriteDiagnosticPaths(diags, goRootStaging, sigoRoot, origGoRoot)
		for _, d := range diags {
			if options.OnDiagnostic != nil {
				options.OnDiagnostic(d)
			}
			fmt.Fprint(options.stderr(), FormatDiagnostic(d))
		}
	}

	// Verify the initial IR.
	verifyCap := goir.BeginDiagnosticCapture(mlirCtx)
	verifyOK := mlirModule.Operation().Verify()
	verifyDiags := verifyCap.End()
	if !verifyOK {
		emitCapturedDiags(verifyDiags)
		fmt.Fprintf(options.stderr(), "\n\nThe compiler produced invalid IR. The resulting binary may not be valid!\n"+
			"Please submit a bug ticket.\n\n")
		return ErrCodeGeneratorError
	}

	// Run the optimization passes
	if !options.Quiet {
		fmt.Print("Optimizing Go IR...")
	}
	phaseStart = time.Now()
	options.emit(BuildEvent{Phase: "Optimizing Go IR", Status: PhaseStarted})
	optCap := goir.BeginDiagnosticCapture(mlirCtx)
	optFailed := runOptimizerPass(mlirModule, options.DebugLowering).IsFailure()
	optDiags := optCap.End()
	if optFailed {
		if !options.Quiet {
			fmt.Println()
		}
		emitCapturedDiags(optDiags)
		options.emit(BuildEvent{Phase: "Optimizing Go IR", Status: PhaseFailed, Duration: time.Since(phaseStart)})
		return errors.Join(ErrCodeGeneratorError, err, errors.New("optimization passes failed"))
	}
	if len(optDiags) > 0 {
		emitCapturedDiags(optDiags)
	}
	optGoIRDur := time.Since(phaseStart)
	if !options.Quiet {
		fmt.Printf("done (%.2fs)\n", optGoIRDur.Seconds())
	}
	options.emit(BuildEvent{Phase: "Optimizing Go IR", Status: PhaseDone, Duration: optGoIRDur})
	if err := ctx.Err(); err != nil {
		return err
	}

	if options.DumpIR {
		filename := options.Output + ".dump.llvm.mlir"
		err := dumpMLIRModuleToFile(mlirModule, filename)
		if err != nil {
			return err
		}
	}

	// Generate the LLVM module
	llvmContext := mlir.NewLLVMContext()
	defer llvmContext.Dispose()
	if !options.Quiet {
		fmt.Print("Translating Go IR to LLVM IR...")
	}
	phaseStart = time.Now()
	options.emit(BuildEvent{Phase: "Translating Go IR to LLVM IR", Status: PhaseStarted})
	llvmModule := mlir.TranslateModuleToLLVMIR(mlirModule.Operation(), llvmContext)
	if llvmModule.IsNil() {
		if !options.Quiet {
			fmt.Println()
		}
		options.emit(BuildEvent{Phase: "Translating Go IR to LLVM IR", Status: PhaseFailed, Duration: time.Since(phaseStart)})
		return errors.Join(ErrCodeGeneratorError, errors.New("translation of Go IR to LLVM IR failed"))
	}
	defer llvmModule.Dispose()
	// Nothing reads the Go IR after translation: free it now, rather than
	// carry it through LLVM's optimization and code generation, where the
	// build's memory use peaks.
	mlirModule.Destroy()
	mlirCtx.Destroy()
	mlirReleased = true

	if !options.GenerateDebugInfo {
		// Strip debug info
		llvmModule.StripModuleDebugInfo()
	}
	transDur := time.Since(phaseStart)
	if !options.Quiet {
		fmt.Printf("done (%.2fs)\n", transDur.Seconds())
	}
	options.emit(BuildEvent{Phase: "Translating Go IR to LLVM IR", Status: PhaseDone, Duration: transDur})
	if err := ctx.Err(); err != nil {
		return err
	}

	// Add required constant globals to the LLVM module directly
	numCores := uint(1)
	if targetMeta != nil && targetMeta.NumCores > 1 {
		numCores = uint(targetMeta.NumCores)
	}
	if !freestanding {
		// The runtime's start-up and scheduler read these; a loader has neither.
		addConstantGlobals(llvmModule, options, fpuEnabled, uint(stackAlignment), numCores, targetLayout)
	}

	// Stamp target CPU and feature attributes on Go-generated functions before
	// merging C bitcode or running optimization passes so ThinLTO/ld.lld
	// bitcode codegen and C-helper inlining use the exact target subtarget/FPU.
	applyTargetFunctionAttributes(llvmModule, cpuType, formatTargetFeatures(features))

	// Compile & merge per-package C inline helpers and co-located `.c` files
	// into the LLVM module BEFORE running LLVM optimization passes so LLVM
	// inlines `static inline` C functions directly into Go callers.
	if err := mergeCBitcodeModules(options, program, llvmModule, clangPath, cTargetFlags, cIncludePaths, cgoExportDirs); err != nil {
		return errors.Join(ErrCodeGeneratorError, err)
	}

	if options.DumpIR {
		err := dumpModule(llvmModule, options.Output+".dump.ll")
		if err != nil {
			return err
		}
	}

	// Optimize modules
	if !options.Quiet {
		fmt.Print("Optimizing LLVM IR...")
	}
	phaseStart = time.Now()
	options.emit(BuildEvent{Phase: "Optimizing LLVM IR", Status: PhaseStarted})
	// A nilguard platform traps accesses near address 0, and runtime.nilcheck
	// leaves those to it: LLVM must not treat them as undefined behavior.
	if slices.Contains(tags, "nilguard") {
		applyNullPointerIsValid(llvmModule)
	}

	// Determine sysroot and whether this build will link via ThinLTO bitcode
	// sysroots BEFORE running LLVM optimization so we can run LLVM's
	// thinlto-pre-link<O*> pipeline once instead of running full default<O*>
	// twice (once in sigoc and again inside ld.lld). Partitioned -O0 /
	// --incremental builds and freestanding .flm loaders always use native
	// multilibs.
	sysroot := filepath.Join(sigoRoot, "sysroots", sysrootName(triplet, fpuEnabled, archSysroot))
	var (
		sysrootLibDir    string
		isBitcodeSysroot bool
	)
	if _, statErr := os.Stat(sysroot); statErr == nil {
		if usePartitionedLLVM || freestanding {
			sysrootLibDir, _ = resolveSysrootLibDir(sysroot, options.Optimization)
		} else {
			sysrootLibDir, isBitcodeSysroot, _ = resolveSysrootLibDirWithLTO(sysroot, options.Optimization, triplet)
		}
	}

	var prebuiltObjects []string
	if usePartitionedLLVM {
		prebuiltObjects, err = compilePartitionedLLVMObjects(partitionedLLVMConfig{
			llvmModule:       llvmModule,
			targetMachine:    machine,
			newTargetMachine: newTargetMachine,
			triplet:          triplet,
			archType:         archType,
			cpuType:          cpuType,
			fpuType:          fpuType,
			features:         features,
			tags:             tags,
			options:          options,
		})
		if err != nil {
			if !options.Quiet {
				fmt.Println()
			}
			options.emit(BuildEvent{Phase: "Optimizing LLVM IR", Status: PhaseFailed, Duration: time.Since(phaseStart)})
			return err
		}
	} else {
		if err = optimizeForLink(llvmModule, options.Optimization, machine, isBitcodeSysroot); err != nil {
			if !options.Quiet {
				fmt.Println()
			}
			options.emit(BuildEvent{Phase: "Optimizing LLVM IR", Status: PhaseFailed, Duration: time.Since(phaseStart)})
			return errors.Join(ErrCodeGeneratorError, err)
		}
		ensureARMFramePointers(llvmModule, targetLayout, archType)
	}
	optLLVMDur := time.Since(phaseStart)
	if !options.Quiet {
		fmt.Printf("done (%.2fs)\n", optLLVMDur.Seconds())
	}
	options.emit(BuildEvent{Phase: "Optimizing LLVM IR", Status: PhaseDone, Duration: optLLVMDur})
	if err := ctx.Err(); err != nil {
		return err
	}

	if options.DumpIR && !usePartitionedLLVM {
		err := dumpModule(llvmModule, options.Output+".dump.opt.ll")
		if err != nil {
			return err
		}
	}

	if !options.Quiet {
		fmt.Print("Linking firmware image...")
	}
	phaseStart = time.Now()
	options.emit(BuildEvent{Phase: "Linking firmware image", Status: PhaseStarted})
	var sizeReport *elfimg.SizeReport
	if err := link(linkOptions{
		triplet:          triplet,
		arch:             archType,
		cpu:              cpuType,
		fpu:              fpuType,
		floatEnabled:     fpuEnabled,
		features:         features,
		cflags:           archCFlags,
		sysroot:          archSysroot,
		resolvedSysroot:  sysroot,
		sysrootLibDir:    sysrootLibDir,
		isBitcodeSysroot: isBitcodeSysroot,
		prog:             program,
		targetMachine:    machine,
		module:           llvmModule,
		prebuiltObjects:  prebuiltObjects,
		preambleObj:      preambleObjFile,
		targetMeta:       targetMeta,
		linkerDefines:    withNilGuardDefine(options.LinkerDefines, tags),
		tags:             tags,
		outSizeReport:    &sizeReport,
		freestanding:     freestanding,
	}, options,
	); err != nil {
		if !options.Quiet {
			fmt.Println()
		}
		options.emit(BuildEvent{Phase: "Linking firmware image", Status: PhaseFailed, Duration: time.Since(phaseStart)})
		return err
	}
	linkDur := time.Since(phaseStart)
	if !options.Quiet {
		fmt.Printf("done (%.2fs)\n", linkDur.Seconds())
	}
	options.emit(BuildEvent{
		Phase:      "Linking firmware image",
		Status:     PhaseDone,
		Duration:   linkDur,
		SizeReport: sizeReport,
	})

	return nil
}

type linkOptions struct {
	triplet          string
	arch             string
	cpu              string
	fpu              string
	floatEnabled     bool
	features         []string
	cflags           []string // Architecture.cflags: clang target flags
	sysroot          string   // Architecture.sysroot: sysroot name override
	resolvedSysroot  string   // pre-resolved sysroot root path
	sysrootLibDir    string   // pre-resolved sysroot library directory
	isBitcodeSysroot bool     // whether sysrootLibDir contains ThinLTO bitcode archives
	prog             *ssa.Program
	targetMachine    mlir.LLVMTargetMachineRef
	module           mlir.LLVMModuleRef
	prebuiltObjects  []string // partitioned .o files (replaces monolithic firmware.o when non-empty)
	preambleObj      string   // path to compiled C preamble object file (empty if none)
	targetMeta       *elfimg.TargetMetadata
	linkerDefines    map[string]string
	tags             []string // build tags, defined as _GO_BUILD_TAG_<tag>
	outSizeReport    **elfimg.SizeReport
	freestanding     bool // a CMSIS flash loader (.flm output)
}

func link(options linkOptions, buildOptions BuildOptions) error {
	sigoRoot := buildOptions.Environment.Value("SIGOROOT")

	// Determine sysroot and library directory (reusing Build()'s pre-resolved
	// ThinLTO decision so optimize() and link() always stay in sync).
	sysroot := options.resolvedSysroot
	if sysroot == "" {
		sysroot = filepath.Join(sigoRoot, "sysroots", sysrootName(options.triplet, options.floatEnabled, options.sysroot))
	}
	if _, err := os.Stat(sysroot); errors.Is(err, os.ErrNotExist) {
		return errors.Join(ErrCompilerFailed, fmt.Errorf("sysroot not found: %s", sysroot))
	}
	sysrootLibDir := options.sysrootLibDir
	isBitcodeSysroot := options.isBitcodeSysroot
	if sysrootLibDir == "" {
		var err error
		if len(options.prebuiltObjects) > 0 || options.freestanding {
			sysrootLibDir, err = resolveSysrootLibDir(sysroot, buildOptions.Optimization)
			isBitcodeSysroot = false
		} else {
			sysrootLibDir, isBitcodeSysroot, err = resolveSysrootLibDirWithLTO(sysroot, buildOptions.Optimization, options.triplet)
		}
		if err != nil {
			return errors.Join(ErrCompilerFailed, err)
		}
	}

	// Get the toolchain.
	toolchain, err := findToolchain(buildOptions.Environment)
	if err != nil {
		return err
	}

	objectOut := filepath.Join(buildOptions.BuildDir, "firmware.o")
	if isBitcodeSysroot && !options.freestanding {
		objectOut = filepath.Join(buildOptions.BuildDir, "firmware.bc")
	}
	if options.freestanding {
		if err := options.targetMachine.EmitToFile(
			options.module,
			objectOut,
			mlir.LLVMObjectFile,
		); err != nil {
			return errors.Join(ErrCodeGeneratorError, err)
		}
		return linkFlashLoader(options, buildOptions, toolchain, sysroot, sysrootLibDir, objectOut)
	}

	if len(options.prog.LinkerScript) == 0 {
		return errors.New("no linker script found")
	}

	defines := collectLinkerDefines(options)
	if err := applyRegionDefines(defines, options.targetMeta); err != nil {
		return err
	}

	// Build deterministic sorted -D flags for assembly compilation.
	defineKeys := make([]string, 0, len(defines))
	for def := range defines {
		defineKeys = append(defineKeys, def)
	}
	sort.Strings(defineKeys)
	defineFlags := make([]string, 0, len(defineKeys))
	for _, def := range defineKeys {
		if val := defines[def]; val == "" {
			defineFlags = append(defineFlags, "-D"+def)
		} else {
			defineFlags = append(defineFlags, fmt.Sprintf("-D%s=%s", def, val))
		}
	}

	asmFiles := append([]string(nil), options.prog.Files[".s"]...)
	asmFiles = append(asmFiles, options.prog.Files[".asm"]...)
	asmObjs := make([]string, len(asmFiles))
	asmErrs := make([]error, len(asmFiles))
	asmCmdStrs := make([]string, len(asmFiles))
	asmStderrs := make([]bytes.Buffer, len(asmFiles))

	linkerFilePath := filepath.Join(buildOptions.BuildDir, "linker.ld")
	var (
		emitErr       error
		preprocessErr error
		preprocessBuf bytes.Buffer
		wg            sync.WaitGroup
	)

	workers := buildOptions.NumJobs
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	if workers < 1 {
		workers = 1
	}
	sem := make(chan struct{}, workers)

	// Emit firmware.o (or firmware.bc when linking against ThinLTO bitcode
	// sysroots) concurrently with linker script preprocessing and .S assembly.
	if len(options.prebuiltObjects) == 0 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if isBitcodeSysroot {
				if err := goir.WriteBitcodeFile(options.module, objectOut); err != nil {
					emitErr = errors.Join(ErrCodeGeneratorError, err)
				}
			} else if err := options.targetMachine.EmitToFile(
				options.module,
				objectOut,
				mlir.LLVMObjectFile,
			); err != nil {
				emitErr = errors.Join(ErrCodeGeneratorError, err)
			}
		}()
	}

	wg.Add(1)
	go func() {
		defer wg.Done()
		sem <- struct{}{}
		defer func() { <-sem }()
		preprocessErr = preprocess(preprocessParameters{
			toolchain:    toolchain,
			triplet:      options.triplet,
			includePaths: collectLinkerIncludePaths(options),
			defines:      defines,
			input:        options.prog.LinkerScript,
			output:       linkerFilePath,
			stderr:       &preprocessBuf,
		})
	}()

	baseAsmFlags := clangTargetFlags(
		options.triplet,
		options.cpu,
		options.fpu,
		buildOptions.Float,
		options.cflags,
	)

	for i, asm := range asmFiles {
		wg.Add(1)
		go func(idx int, asmPath string) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			fname, err := filepath.EvalSymlinks(asmPath)
			if err != nil {
				asmErrs[idx] = errors.Join(ErrCompilerFailed, err)
				return
			}

			objFile := filepath.Join(
				buildOptions.BuildDir,
				fmt.Sprintf("%s-%d.o", filepath.Base(asmPath), idx),
			)

			assemblerArgs := make([]string, 0, len(baseAsmFlags)+len(defineFlags)+6)
			assemblerArgs = append(assemblerArgs, baseAsmFlags...)
			if strings.HasSuffix(filepath.Base(asmPath), ".S") || strings.HasSuffix(filepath.Base(fname), ".S") {
				assemblerArgs = append(assemblerArgs, "-x", "assembler-with-cpp")
			}
			assemblerArgs = append(assemblerArgs, "-c", fname, "-o", objFile)
			if buildOptions.GenerateDebugInfo {
				assemblerArgs = append(assemblerArgs, "-g")
			}
			assemblerArgs = append(assemblerArgs, defineFlags...)

			clangCmd := exec.Command(toolchain.CC, assemblerArgs...)
			clangCmd.Stderr = &asmStderrs[idx]
			if err := clangCmd.Run(); err != nil {
				asmCmdStrs[idx] = clangCmd.String()
				asmErrs[idx] = errors.Join(ErrCompilerFailed, err)
				return
			}
			asmObjs[idx] = objFile
		}(i, asm)
	}

	wg.Wait()

	// Flush captured stderr in deterministic order.
	if preprocessBuf.Len() > 0 {
		_, _ = buildOptions.stderr().Write(preprocessBuf.Bytes())
	}
	for i := range asmFiles {
		if asmStderrs[i].Len() > 0 {
			_, _ = buildOptions.stderr().Write(asmStderrs[i].Bytes())
		}
	}

	if emitErr != nil {
		return emitErr
	}
	if preprocessErr != nil {
		return preprocessErr
	}
	for i, aErr := range asmErrs {
		if aErr != nil {
			if !buildOptions.Quiet && asmCmdStrs[i] != "" {
				fmt.Println()
				fmt.Println("Command failed:", asmCmdStrs[i])
			}
			return aErr
		}
	}

	// Other arguments
	elfOut := filepath.Join(buildOptions.BuildDir, "package.elf")
	args := []string{
		"--sysroot=" + sysroot,
		"--defsym=sigo_headGoroutine=runtime.headGoroutine",
		"--defsym=sigo_currentGoroutine=runtime.cpus",
		"--defsym=sigo_cpus=runtime.cpus",
		"--defsym=sigo_goroutineStackSize=runtime._goroutineStackSize",
		"--defsym=sigo_coroStackSize=runtime._coroStackSize",
		// Debuggers (Ozone, IDE launch configs) stop at "main" by default;
		// alias it to the Go entry point. lld copies main.main's type, so
		// it is a Thumb function symbol at the same address.
		"--defsym=main=main.main",
		"-v",
		"--gc-sections",
		"-o", elfOut,
		"-nostdlib",
		"-L" + sysrootLibDir,
		"-L" + filepath.Join(sigoRoot, "runtime"),
		"-L" + filepath.Dir(options.prog.LinkerScript),
		"-T" + linkerFilePath,
	}

	if buildOptions.GenerateDebugInfo {
		args = append(args, "-g")
	}
	args = append(args, deadDebugRelocArgs...)

	if isBitcodeSysroot {
		args = append(args,
			"--lto-O"+lldLTOOptLevel(buildOptions.Optimization),
			"--lto-CGO"+lldLTOCodeGenOptLevel(buildOptions.Optimization),
		)
		if options.cpu != "" {
			args = append(args, "--plugin-opt=mcpu="+options.cpu)
		}
		if featureStr := formatTargetFeatures(options.features); featureStr != "" {
			args = append(args, "--plugin-opt=-mattr="+featureStr)
		}
		if goarch(options.arch) == "arm" {
			if options.floatEnabled {
				args = append(args, "--plugin-opt=-float-abi=hard")
			} else {
				args = append(args, "--plugin-opt=-float-abi=soft")
			}
		}
		if !cacheDisabled(buildOptions) {
			ltoCache := filepath.Join(sigoCacheRoot(buildOptions.Environment), "thinlto-v1")
			if err := os.MkdirAll(ltoCache, 0o755); err == nil {
				args = append(args, "--thinlto-cache-dir="+ltoCache)
			}
		}
	}

	// Fold identical functions and read-only data whose addresses no one
	// observes: the object files carry address-significance tables. Not on
	// Xtensa, where a folded function's L32R loads can end up out of reach of
	// the literal pool it uses.
	if !strings.HasPrefix(options.triplet, "xtensa") {
		args = append(args, "--icf=safe")
	}

	// Add all linker files
	for _, ld := range append(options.prog.Files[".ld"], options.prog.Files[".linker"]...) {
		args = append(args, "-L"+filepath.Dir(ld))
	}

	// Add the main firmware compiled object(s).
	if len(options.prebuiltObjects) > 0 {
		args = append(args, options.prebuiltObjects...)
	} else {
		args = append(args, objectOut)
	}

	if options.preambleObj != "" {
		args = append(args, options.preambleObj)
	}

	// Append assembled object files in deterministic input order before libraries.
	args = append(args, asmObjs...)

	// CGo archives come after object files and before libc/compiler-rt so
	// static libraries (e.g. liblwip, libsigo_tls, libmbed*) can resolve
	// libc and compiler-rt symbols. Since we invoke ld.lld directly rather
	// than the clang driver, unwrap any -Wl,a,b driver flags into raw
	// linker arguments.
	for _, flag := range options.prog.CGOLDFlags {
		if strings.HasPrefix(flag, "-Wl,") {
			for _, part := range strings.Split(flag[4:], ",") {
				if part != "" {
					args = append(args, part)
				}
			}
		} else {
			args = append(args, flag)
		}
	}

	// Standard libraries come last.
	args = append(args, "-lc", "-lclang_rt.builtins")

	// Invoke ld.lld to link the final binary image. LD may name lld's
	// generic driver (e.g. LD=lld), which needs the flavor given.
	lldCmd := exec.Command(toolchain.LD, append(linkerFlavorArgs(toolchain.LD), args...)...)
	lldCmd.Stdout = nil
	lldCmd.Stderr = buildOptions.stderr()
	if err := lldCmd.Run(); err != nil {
		if !buildOptions.Quiet {
			fmt.Println()
			fmt.Println("Command failed: ", lldCmd.String())
		}
		return errors.Join(ErrCompilerFailed, err)
	}

	// Embed non-alloc .sigo.target metadata section into the ELF before conversion.
	if err := embedTargetMetadata(toolchain.ObjCopy, buildOptions.BuildDir, elfOut, options.targetMeta); err != nil {
		return errors.Join(ErrCompilerFailed, err)
	}

	if buildOptions.PrintSize || buildOptions.OnEvent != nil {
		if report, sErr := elfimg.AnalyzeSize(elfOut, options.targetMeta, buildOptions.ExtraRegions); sErr == nil {
			report.Path = buildOptions.Output
			if options.outSizeReport != nil {
				*options.outSizeReport = report
			}
			if buildOptions.PrintSize && !buildOptions.Quiet {
				fmt.Println()
				report.PrintTable(os.Stdout, false)
			}
		}
	}

	// Convert the final binary image to the specified output binary type
	switch strings.ToLower(filepath.Ext(buildOptions.Output)) {
	case ".bin":
		objCopyCmd := exec.Command(toolchain.ObjCopy, "-O", "binary", elfOut, buildOptions.Output)
		if err := objCopyCmd.Run(); err != nil {
			output, _ := lldCmd.Output()
			return errors.Join(ErrCompilerFailed, err, errors.New(string(output)))
		}
	case ".hex":
		objCopyCmd := exec.Command(toolchain.ObjCopy, "-O", "ihex", elfOut, buildOptions.Output)
		if err := objCopyCmd.Run(); err != nil {
			output, _ := lldCmd.Output()
			return errors.Join(ErrCompilerFailed, err, errors.New(string(output)))
		}
	case ".uf2":
		var memories []elfimg.MemoryRegion
		var familyID uint32
		if options.targetMeta != nil {
			memories = options.targetMeta.Memories
			familyID = options.targetMeta.Flash.UF2FamilyID
		}
		inspected, err := elfimg.InspectELF(elfOut, memories, nil, nil)
		if err != nil {
			return errors.Join(ErrCompilerFailed, err)
		}
		segments := append(inspected.Segments, inspected.Unmapped...)
		uf2Bytes, err := elfimg.EncodeUF2(segments, familyID)
		if err != nil {
			return errors.Join(ErrCompilerFailed, err)
		}
		if err := os.WriteFile(buildOptions.Output, uf2Bytes, 0644); err != nil {
			return err
		}
	default:
		// Load the ELF into memory
		elfBytes, err := os.ReadFile(elfOut)
		if err != nil {
			return err
		}

		// Write the ELF as is to the output file
		if err = os.WriteFile(buildOptions.Output, elfBytes, 0644); err != nil {
			return err
		}
	}
	return nil
}

func dumpModule(module mlir.LLVMModuleRef, filename string) error {
	return os.WriteFile(filename, []byte(module.String()), 0644)
}

func symbolName(pkg *types.Package, name string) string {
	path := "_"
	// pkg is nil for objects in Universe scope and possibly types
	// introduced via Eval (see also comment in object.sameId)
	if pkg != nil && pkg.Path() != "" {
		path = pkg.Path()
	}
	return path + "." + name
}

func formatTargetFeatures(features []string) string {
	if len(features) == 0 {
		return ""
	}
	formatted := make([]string, len(features))
	for i, feature := range features {
		if strings.HasPrefix(feature, "+") || strings.HasPrefix(feature, "-") {
			formatted[i] = feature
		} else {
			formatted[i] = "+" + feature
		}
	}
	return strings.Join(formatted, ",")
}

// applyTargetFunctionAttributes stamps "target-cpu" and "target-features"
// function attributes onto defined LLVM functions that do not already carry
// them so bitcode emission (ThinLTO/ld.lld) and cross-language C bitcode
// inlining preserve the target subtarget and hardware FPU configuration.
func applyTargetFunctionAttributes(module mlir.LLVMModuleRef, cpu, featureStr string) {
	if module.IsNil() || (cpu == "" && featureStr == "") {
		return
	}
	ctx := module.Context()
	var cpuAttr, featAttr mlir.LLVMAttributeRef
	if cpu != "" {
		cpuAttr = ctx.CreateStringAttribute("target-cpu", cpu)
	}
	if featureStr != "" {
		featAttr = ctx.CreateStringAttribute("target-features", featureStr)
	}

	for fn := module.FirstFunction(); !fn.IsNil(); fn = fn.NextFunction() {
		if fn.IsDeclaration() {
			continue
		}
		if cpu != "" && fn.StringAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, "target-cpu").IsNil() {
			fn.AddAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, cpuAttr)
		}
		if featureStr != "" && fn.StringAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, "target-features").IsNil() {
			fn.AddAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, featAttr)
		}
	}
}

func applySizeOptimizationAttributes(module mlir.LLVMModuleRef, minSize bool) {
	if module.IsNil() {
		return
	}
	ctx := module.Context()
	optNoneKind := mlir.EnumAttributeKindForName("optnone")
	optSizeKind := mlir.EnumAttributeKindForName("optsize")
	minSizeKind := mlir.EnumAttributeKindForName("minsize")
	if optSizeKind == 0 {
		return
	}
	optSizeAttr := ctx.CreateEnumAttribute(optSizeKind, 0)
	var minSizeAttr mlir.LLVMAttributeRef
	if minSize && minSizeKind != 0 {
		minSizeAttr = ctx.CreateEnumAttribute(minSizeKind, 0)
	}

	for fn := module.FirstFunction(); !fn.IsNil(); fn = fn.NextFunction() {
		if fn.IsDeclaration() {
			continue
		}
		if optNoneKind != 0 && !fn.EnumAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, optNoneKind).IsNil() {
			continue
		}
		if fn.EnumAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, optSizeKind).IsNil() {
			fn.AddAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, optSizeAttr)
		}
		if minSize && !minSizeAttr.IsNil() && fn.EnumAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, minSizeKind).IsNil() {
			fn.AddAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, minSizeAttr)
		}
	}
}

// nilGuardSize is the size of the region at address 0 whose accesses fault
// in a nilguard build. It matches runtime.nilGuardSize and the chip's MPU
// region.
const nilGuardSize = 4096

// withNilGuardDefine adds NIL_GUARD_SIZE, the size of the region at address 0
// whose accesses fault, to a nilguard build's linker defines, so linker
// scripts keep code and data out of it. Defines the user gave take
// precedence.
func withNilGuardDefine(defines map[string]string, tags []string) map[string]string {
	if !slices.Contains(tags, "nilguard") {
		return defines
	}
	out := map[string]string{"NIL_GUARD_SIZE": fmt.Sprintf("%#x", nilGuardSize)}
	maps.Copy(out, defines)
	return out
}

// applyNullPointerIsValid marks every function null_pointer_is_valid, so
// optimizations keep loads and stores through a nil pointer instead of
// treating them as unreachable.
func applyNullPointerIsValid(module mlir.LLVMModuleRef) {
	kind := mlir.EnumAttributeKindForName("null_pointer_is_valid")
	if module.IsNil() || kind == 0 {
		return
	}
	attr := module.Context().CreateEnumAttribute(kind, 0)
	for fn := module.FirstFunction(); !fn.IsNil(); fn = fn.NextFunction() {
		if !fn.IsDeclaration() {
			fn.AddAttributeAtIndex(mlir.LLVMAttributeFunctionIndex, attr)
		}
	}
}

func optimize(module mlir.LLVMModuleRef, level string, machine mlir.LLVMTargetMachineRef) error {
	return optimizeForLink(module, level, machine, false)
}

func optimizeForLink(module mlir.LLVMModuleRef, level string, machine mlir.LLVMTargetMachineRef, thinLTOPreLink bool) (err error) {
	var passes string

	// Create the pass builder options
	opts := mlir.NewPassBuilderOptions()
	defer opts.Dispose()

	// Match Clang's optimization settings. LLVM 23+ drives size optimization
	// via optsize/minsize function attributes paired with the O2 pipeline.
	// When emitting ThinLTO bitcode for ld.lld, run thinlto-pre-link<O*> so
	// loop unrolling, vectorization, and codegen run once after ThinLTO import.
	pipelineName := "default"
	if thinLTOPreLink {
		pipelineName = "thinlto-pre-link"
	}
	switch level {
	case "1":
		passes = pipelineName + "<O1>"
	case "2":
		passes = pipelineName + "<O2>"
	case "3":
		passes = pipelineName + "<O3>"
	case "s":
		applySizeOptimizationAttributes(module, false)
		passes = pipelineName + "<O2>"
	case "z":
		applySizeOptimizationAttributes(module, true)
		passes = pipelineName + "<O2>"
	case "d":
		return nil
	default:
		passes = "default<O0>"
	}

	// Run the passes
	err = mlir.LLVMRunPasses(module, passes, machine, opts)
	if err != nil {
		return err
	}

	// Verify the IR
	err = module.Verify(mlir.LLVMReturnStatusAction)
	if err != nil {
		return err
	}

	return nil
}

func addConstantGlobals(module mlir.LLVMModuleRef, options BuildOptions, floatEnabled bool, stackAlignment uint, numCores uint, dataLayout mlir.LLVMTargetDataRef) {
	ctx := module.Context()
	intPtrType := ctx.IntPtrType(dataLayout)
	boolType := ctx.Int1Type()

	// Hardware CPU core count for scheduler/GOMAXPROCS
	if numCores == 0 {
		numCores = 1
	}
	globalNumCores := findOrCreateGlobal(module, intPtrType, "runtime._numCores")
	constNumCores := mlir.NewConstInt(intPtrType, uint64(numCores), false)
	globalNumCores.SetAlignment(uint(dataLayout.PreferredAlignmentOfGlobal(globalNumCores)))
	globalNumCores.SetInitializer(constNumCores)
	globalNumCores.SetLinkage(mlir.LLVMLinkageExternal)
	globalNumCores.SetGlobalConstant(true)

	// Stack size for goroutines
	globalGoroutineStackSize := findOrCreateGlobal(module, intPtrType, "runtime._goroutineStackSize")
	constGoroutineStackSize := mlir.NewConstInt(intPtrType, uint64(alignUp(uint(options.StackSize), stackAlignment)), false)
	globalGoroutineStackSize.SetAlignment(stackAlignment)
	globalGoroutineStackSize.SetInitializer(constGoroutineStackSize)
	globalGoroutineStackSize.SetLinkage(mlir.LLVMLinkageExternal)
	globalGoroutineStackSize.SetGlobalConstant(true)

	// Default stack size for coroutines (used by iter.Pull / runtime.newcoro).
	coroStackSize := options.CoroStackSize
	if coroStackSize <= 0 {
		coroStackSize = options.StackSize
	}
	globalCoroStackSize := findOrCreateGlobal(module, intPtrType, "runtime._coroStackSize")
	constCoroStackSize := mlir.NewConstInt(intPtrType, uint64(alignUp(uint(coroStackSize), stackAlignment)), false)
	globalCoroStackSize.SetAlignment(stackAlignment)
	globalCoroStackSize.SetInitializer(constCoroStackSize)
	globalCoroStackSize.SetLinkage(mlir.LLVMLinkageExternal)
	globalCoroStackSize.SetGlobalConstant(true)

	// FPU enable flag.
	globalFpuEnableFlag := findOrCreateGlobal(module, boolType, "runtime._fpuEnabled")
	alignment := dataLayout.PreferredAlignmentOfGlobal(globalFpuEnableFlag)

	var constFpuEnableFlag mlir.LLVMValueRef
	if floatEnabled {
		constFpuEnableFlag = mlir.NewConstInt(boolType, 1, false)
	} else {
		constFpuEnableFlag = mlir.NewConstInt(boolType, 0, false)
	}

	globalFpuEnableFlag.SetAlignment(alignment)
	globalFpuEnableFlag.SetInitializer(constFpuEnableFlag)
	globalFpuEnableFlag.SetLinkage(mlir.LLVMLinkageExternal)
	globalFpuEnableFlag.SetGlobalConstant(true)
}

func findOrCreateGlobal(module mlir.LLVMModuleRef, ty mlir.LLVMTypeRef, name string) mlir.LLVMValueRef {
	// Attempt to find the global value first
	for value := module.FirstGlobal(); !value.IsNull(); value = value.NextGlobal() {
		if value.Name() == name {
			if value.GlobalValueType() != ty {
				panic("global value type mismatch")
			}
			return value
		}
	}

	// Create the global value
	return module.AddGlobal(ty, name)
}

func alignUp(n, alignment uint) uint {
	if alignment == 0 {
		panic("alignment must be nonzero")
	}

	remainder := n % alignment
	if remainder == 0 {
		return n
	}

	return n + alignment - remainder
}

func collectAllPackages(pkgs []*packages.Package) []*packages.Package {
	seen := make(map[*packages.Package]bool)
	var all []*packages.Package

	var visit func(pkg *packages.Package)
	visit = func(pkg *packages.Package) {
		if seen[pkg] {
			return
		}
		seen[pkg] = true
		all = append(all, pkg)
		for _, imp := range pkg.Imports {
			visit(imp)
		}
	}

	for _, pkg := range pkgs {
		visit(pkg)
	}
	return all
}

func dumpMLIRModuleToFile(module mlir.Module, filename string) error {
	_ = os.MkdirAll(filepath.Dir(filename), 0755)
	file, err := os.OpenFile(filename, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0666)
	if err != nil {
		return err
	}

	defer file.Close()

	// Locations in the parseable form (not pretty), so go-opt can load the
	// dump back.
	flags := mlir.NewOpPrintingFlags().
		WithEnableDebugInfo(true, false).
		WithPrintNameLocAsPrefix()
	defer flags.Destroy()

	dumpStr := module.Operation().StringWithFlags(flags)
	_, err = file.WriteString(dumpStr)
	if err != nil {
		return err
	}
	return nil
}

// GoArch returns the GOARCH the build loads packages with for a .td arch
// value (GOOS is always linux). Go tooling, IDEs included, needs the same
// pair to select the files the build does: it matches GOARCH file name
// suffixes such as _arm.go against GOARCH alone.
func GoArch(arch string) string { return goarch(arch) }

// goarch maps a .td arch value to a valid Go GOARCH value.
// The .td files use LLVM-oriented names (e.g. "thumb2") that don't
// correspond to Go's architecture identifiers.
// sysrootName names the directory under sysroots/ for a target: the
// architecture's sysroot override when it sets one, otherwise the triple's
// architecture plus -fp or -nofp (the Cortex-M sysroots in sysroot.mk).
func sysrootName(triple string, floatEnabled bool, override string) string {
	if override != "" {
		return override
	}
	abi := strings.Split(triple, "-")[0]
	if floatEnabled {
		return abi + "-fp"
	}
	return abi + "-nofp"
}

// sysrootOptDir maps a normalized SiGo optimization level ("0", "d", "1", "2",
// "3", "s", "z") to its multilib subdirectory under sysroots/<abi>/lib/.
func sysrootOptDir(optLevel string) string {
	switch normalizeOptimizationLevel(optLevel) {
	case "1":
		return "O1"
	case "2":
		return "O2"
	case "3":
		return "O3"
	case "s":
		return "Os"
	case "z":
		return "Oz"
	default: // "0", "d", ""
		return "O0"
	}
}

// resolveSysrootLibDirWithLTO checks for ThinLTO bitcode sysroots
// (`sysroots/<abi>/lib/bc` or `bc-size` for -Os/-Oz) when present for
// optimized non-Xtensa builds, falling back to per-opt-level native multilibs
// (including -O0 / -Od dev builds so partitioned .o links stay fast).
func resolveSysrootLibDirWithLTO(sysroot, optLevel, triplet string) (libDir string, isBitcode bool, err error) {
	norm := normalizeOptimizationLevel(optLevel)
	if norm != "0" && norm != "d" && !strings.HasPrefix(triplet, "xtensa") && os.Getenv("SIGO_DISABLE_BITCODE_SYSROOT") != "1" {
		bcName := "bc"
		if norm == "s" || norm == "z" {
			bcName = "bc-size"
		}
		bcDir := filepath.Join(sysroot, "lib", bcName)
		if _, lcErr := os.Stat(filepath.Join(bcDir, "libc.a")); lcErr == nil {
			return bcDir, true, nil
		}
	}
	dir, err := resolveSysrootLibDir(sysroot, optLevel)
	return dir, false, err
}

func lldLTOOptLevel(optLevel string) string {
	switch normalizeOptimizationLevel(optLevel) {
	case "0", "d", "":
		return "0"
	case "1":
		return "1"
	case "3":
		return "3"
	default: // "2", "s", "z"
		return "2"
	}
}

func lldLTOCodeGenOptLevel(optLevel string) string {
	return lldLTOOptLevel(optLevel)
}

// resolveSysrootLibDir returns sysroots/<abi>/lib/<opt> matching optLevel,
// falling back to a legacy flat sysroots/<abi>/lib directory if present.
func resolveSysrootLibDir(sysroot, optLevel string) (string, error) {
	optDir := filepath.Join(sysroot, "lib", sysrootOptDir(optLevel))
	if info, err := os.Stat(optDir); err == nil && info.IsDir() {
		if _, lcErr := os.Stat(filepath.Join(optDir, "libc.a")); lcErr == nil {
			return optDir, nil
		}
	}
	flatDir := filepath.Join(sysroot, "lib")
	if _, lcErr := os.Stat(filepath.Join(flatDir, "libc.a")); lcErr == nil {
		return flatDir, nil
	}
	return "", fmt.Errorf("sysroot libraries for -O%s not found: %s (run `make sysroots`)",
		normalizeOptimizationLevel(optLevel), optDir)
}

func goarch(arch string) string {
	switch strings.ToLower(arch) {
	case "arm", "thumb", "thumb2":
		return "arm"
	case "riscv", "riscv32":
		return "riscv"
	case "riscv64":
		return "riscv64"
	case "xtensa":
		return "xtensa"
	default:
		return strings.ToLower(arch)
	}
}

// extractCGoPreambles collects the C preamble text from all import "C"
// declarations across the ordered package list. Multiple preambles are
// concatenated so they can be compiled together in a single CIR pass.

// deadDebugRelocArgs mark the debug info of functions --gc-sections removed
// with the tombstone address 0xffffffff. lld writes 0 by default, which on a
// chip whose code starts at address 0 (QEMU's mps2, nRF52, SAMD) puts the
// removed functions' DWARF on top of live code: a debugger then names frames,
// lines and unwinds after functions that aren't in the image. .debug_ranges
// and .debug_loc keep lld's own tombstones: 0xffffffff selects a base address
// there.
var clangResourceDirCache sync.Map

func cachedClangBuiltinInclude(clangPath string) string {
	if clangPath == "" {
		return ""
	}
	cacheKey := clangPath
	if info, err := os.Stat(clangPath); err == nil {
		cacheKey = fmt.Sprintf("%s\x00%d\x00%d", clangPath, info.Size(), info.ModTime().UnixNano())
	}
	if v, ok := clangResourceDirCache.Load(cacheKey); ok {
		return v.(string)
	}
	builtinInclude := ""
	if out, err := exec.Command(clangPath, "-print-resource-dir").Output(); err == nil {
		cand := filepath.Join(strings.TrimSpace(string(out)), "include")
		if _, err := os.Stat(cand); err == nil {
			builtinInclude = cand
		}
	}
	clangResourceDirCache.Store(cacheKey, builtinInclude)
	return builtinInclude
}

var deadDebugRelocArgs = []string{
	"-z", "dead-reloc-in-nonalloc=.debug_info=0xffffffff",
	"-z", "dead-reloc-in-nonalloc=.debug_line=0xffffffff",
	"-z", "dead-reloc-in-nonalloc=.debug_frame=0xffffffff",
	"-z", "dead-reloc-in-nonalloc=.debug_aranges=0xffffffff",
	"-z", "dead-reloc-in-nonalloc=.debug_addr=0xffffffff",
}
