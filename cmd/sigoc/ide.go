package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/compiler/ssa"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/goroot"
	"pkg.si-go.dev/sigo/internal/version"
	"pkg.si-go.dev/sigo/programmer"
)

// ideInterfaceVersion is the version of the machine-readable interface IDE
// plugins use: the 'sigoc ide' commands and the --json output of root,
// devices, schema, build and flash. Raise it on any incompatible change to
// that output; adding a field is compatible.
const ideInterfaceVersion = 1

// writeJSON prints v to stdout as one indented JSON document.
func writeJSON(v any) {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}

// writeJSONError prints {"error": "..."} to stdout, for --json commands to
// report a failure before exiting non-zero.
func writeJSONError(err error) {
	writeJSON(struct {
		Error string `json:"error"`
	}{err.Error()})
}

// runJSON runs fn and prints its result as JSON, or {"error": ...} with exit
// status 1 if it fails.
func runJSON(fn func() (any, error)) {
	v, err := fn()
	if err != nil {
		writeJSONError(err)
		os.Exit(1)
	}
	writeJSON(v)
}

var ideCmd = &cobra.Command{
	Use:   "ide",
	Short: "Machine-readable project information for IDE plugins",
	Long: `Commands an IDE plugin runs to configure itself. Each prints one JSON
document to stdout; on failure it prints {"error": "..."} and exits non-zero.
--json is accepted for uniformity with other commands' JSON output.`,
}

var ideVersionCmd = &cobra.Command{
	Use:   "version",
	Short: "Print the sigoc version and IDE interface version",
	Args:  cobra.NoArgs,
	Run: func(cmd *cobra.Command, args []string) {
		runJSON(func() (any, error) {
			var recommended map[string]string
			if env, err := builder.Environment(); err == nil {
				recommended = builder.RecommendedModules(env)
			}
			return ideVersionResult{
				Sigoc:              version.Short(),
				IDEInterface:       ideInterfaceVersion,
				Capabilities:       []string{"lsp", "fmt", "cimport", "cstubs"},
				Version:            version.Resolve(),
				RecommendedModules: recommended,
			}, nil
		})
	},
}

type ideVersionResult struct {
	Sigoc              string            `json:"sigoc"`
	IDEInterface       int               `json:"ideInterface"`
	Capabilities       []string          `json:"capabilities,omitempty"`
	Version            version.Info      `json:"version"`
	RecommendedModules map[string]string `json:"recommendedModules,omitempty"`
}

var ideDirectivesCmd = &cobra.Command{
	Use:   "directives",
	Short: "List the //sigo: and //go: compiler directives",
	Args:  cobra.NoArgs,
	Run: func(cmd *cobra.Command, args []string) {
		runJSON(func() (any, error) {
			return struct {
				Directives []ssa.DirectiveInfo `json:"directives"`
			}{ssa.Directives}, nil
		})
	},
}

var (
	ideInfoOpts buildFlagValues

	ideInfoCmd = &cobra.Command{
		Use:   "info [target.yaml] [package]",
		Short: "Describe the SDK and the active target: build tags, output, programmer and debug backends",
		Long: `Describe what an IDE needs to mirror a build: the Go SDK directory to use
(from 'sigoc root') and whether it is up to date, and for each core of the
target its CPU, float mode, build tags, output ELF, programmer and debug
backends.

The target comes from target.yaml (given, or found as 'sigoc build' finds it)
or from --cpu and --float. --core selects the core whose tags are reported
at the top level; every core is listed under "cores".`,
		Args: cobra.MaximumNArgs(2),
		Run: func(cmd *cobra.Command, args []string) {
			runJSON(func() (any, error) { return resolveIDEInfo(cmd, args) })
		},
	}

	ideOwnershipOpts struct {
		buildFlagValues
		allPackages bool
	}

	ideCStubsOpts struct {
		buildFlagValues
		pkgDir string
	}

	ideCStubsCmd = &cobra.Command{
		Use:   "cstubs [c-import-path...]",
		Short: "Generate Go stub packages for native \"C/...\" header imports for IDE resolution",
		Long: `Resolve one or more native "C/..." header imports (or discover all "C/..."
imports in --dir) using the active target's Clang and sysroot configuration,
write standard-Go-parseable stub files into the SiGo cache, and emit their
locations as JSON so IDEs such as GoLand/IntelliJ can resolve C packages
natively.`,
		Run: func(cmd *cobra.Command, args []string) {
			runJSON(func() (any, error) { return resolveIDECStubs(cmd, args) })
		},
	}

	ideOwnershipCmd = &cobra.Command{
		Use:   "ownership [target.yaml] [package]",
		Short: "Report inferred and explicit lifetimes, receiver mutability, and affine/drop types",
		Long: `Analyze a package through GoIR's BorrowCheckPass (without running LLVM
lowering or linking) and emit per-function lifetimes, pointer-receiver
mutability (ro vs mut), affine/copy type classifications, drop methods,
and any borrow-checker diagnostics as JSON for IDE inlay hints and quick docs.`,
		Args: cobra.MaximumNArgs(2),
		Run: func(cmd *cobra.Command, args []string) {
			runJSON(func() (any, error) { return resolveIDEOwnership(cmd, args) })
		},
	}
)

type ideOwnershipResult struct {
	IDEInterface int `json:"ideInterface"`
	*builder.OwnershipReport
}

func resolveIDEOwnership(cmd *cobra.Command, args []string) (*ideOwnershipResult, error) {
	env, err := builder.Environment()
	if err != nil {
		return nil, fmt.Errorf("toolchain error: %w", err)
	}
	opts := &ideOwnershipOpts.buildFlagValues
	yamlPath, pkgArgs, err := extractYAMLArg(opts, args)
	if err != nil {
		return nil, err
	}
	cfg, err := loadOptionalTargetYAML(yamlPath, pkgArgs)
	if err != nil {
		return nil, err
	}
	var coreCfg *programmer.TargetConfigFile
	if cfg != nil {
		cores, err := cfg.ExpandCores(opts.coreName)
		if err != nil {
			return nil, err
		}
		if len(cores) > 0 {
			coreCfg = cores[0]
		}
	}

	changed := cmd.Flags().Changed
	cpu := opts.cpu
	if !changed("cpu") && coreCfg != nil && coreCfg.CPU != "" {
		cpu = coreCfg.CPU
	}
	floatMode := opts.float
	if !changed("float") && coreCfg != nil && coreCfg.Float != "" {
		floatMode = coreCfg.Float
	}
	var tags []string
	if changed("tags") {
		for _, t := range strings.Split(opts.tags, ",") {
			if tr := strings.TrimSpace(t); tr != "" {
				tags = append(tags, strings.ToLower(tr))
			}
		}
	} else if coreCfg != nil {
		for _, t := range coreCfg.Tags {
			if tr := strings.TrimSpace(t); tr != "" {
				tags = append(tags, strings.ToLower(tr))
			}
		}
	}
	gcMode := ""
	if changed("gc") {
		gcMode = opts.gc
	} else if coreCfg != nil && coreCfg.GC != "" {
		gcMode = coreCfg.GC
	}
	if strings.EqualFold(strings.TrimSpace(gcMode), "none") {
		tags = append(tags, "nogc")
	}
	safetyMode := ""
	if changed("safety") {
		safetyMode = opts.safety
	} else if coreCfg != nil && coreCfg.Safety != "" {
		safetyMode = coreCfg.Safety
	}
	safetyMode = strings.ToLower(strings.TrimSpace(safetyMode))
	switch safetyMode {
	case "", "off", "check", "strict":
	default:
		return nil, fmt.Errorf("invalid --safety mode %q (expected \"off\", \"check\", or \"strict\")", safetyMode)
	}
	noBootloader := coreCfg != nil && coreCfg.Bootloader != nil && !*coreCfg.Bootloader
	if changed("no-bootloader") {
		noBootloader = opts.noBootloader
	}

	pkgDir := ""
	switch {
	case len(pkgArgs) > 0:
		pkgDir = pkgArgs[0]
	case coreCfg != nil && coreCfg.Package != "":
		pkgDir = coreCfg.ResolvePackagePath(coreCfg.Package)
	case coreCfg != nil && coreCfg.FallbackDir != "":
		pkgDir = coreCfg.FallbackDir
	default:
		pkgDir, _ = os.Getwd()
	}
	if abs, aErr := filepath.Abs(pkgDir); aErr == nil {
		pkgDir = abs
	}
	moduleDir, err := findModuleRoot(pkgDir)
	if err != nil {
		moduleDir = pkgDir
	}
	relPkg := "."
	if rel, rErr := filepath.Rel(moduleDir, pkgDir); rErr == nil && rel != "" && rel != "." && !strings.HasPrefix(rel, "..") {
		relPkg = "./" + filepath.ToSlash(rel)
	}

	report, err := builder.AnalyzeOwnership(context.Background(), builder.OwnershipAnalysisOptions{
		ModuleDir:    moduleDir,
		PackageDir:   relPkg,
		Environment:  env,
		Cpu:          cpu,
		Float:        floatMode,
		BuildTags:    tags,
		NoBootloader: noBootloader,
		SafetyMode:   safetyMode,
		AllPackages:  ideOwnershipOpts.allPackages,
	})
	if err != nil {
		return nil, err
	}
	return &ideOwnershipResult{
		IDEInterface:    ideInterfaceVersion,
		OwnershipReport: report,
	}, nil
}

// ideInfo is what 'sigoc ide info' prints.
type ideInfo struct {
	IDEInterface int    `json:"ideInterface"`
	Sigoc        string `json:"sigoc"`
	SigoRoot     string `json:"sigoRoot"`
	// HostGoRoot is the host Go installation SiGo merges over.
	HostGoRoot string `json:"hostGoRoot"`
	// SDKRoot is the directory to use as the IDE's Go SDK (GOROOT), staged
	// by 'sigoc root'. SDKStatus is ok, missing or stale; run 'sigoc root
	// --if-stale' unless it is ok.
	SDKRoot   string `json:"sdkRoot"`
	SDKStatus string `json:"sdkStatus"`
	// TargetConfig is the target.yaml in effect, if any.
	TargetConfig string `json:"targetConfig,omitempty"`
	// Core is the selected core's name ("" for a single-core target).
	Core string `json:"core,omitempty"`
	// ActiveTags are the selected core's build tags: the IDE's custom build
	// tags.
	ActiveTags []string `json:"activeTags"`
	// GOOS and GOARCH are the selected core's: the IDE's OS and
	// architecture, which select GOOS/GOARCH-suffixed files (_arm.go).
	GOOS   string        `json:"goos,omitempty"`
	GOARCH string        `json:"goarch,omitempty"`
	Safety string        `json:"safety,omitempty"`
	Cores  []ideCoreInfo `json:"cores"`
	// TargetError says why no target resolved, such as no cpu given or a
	// broken target.yaml; the fields above it are still valid.
	TargetError string `json:"targetError,omitempty"`
}

type ideCoreInfo struct {
	Name string `json:"name,omitempty"`
	// PackageDir is the directory of the package the core builds.
	PackageDir string `json:"packageDir,omitempty"`
	CPU        string `json:"cpu"`
	Series     string `json:"series"`
	Arch       string `json:"arch"`
	// GOOS and GOARCH are what sigoc loads the core's packages with.
	GOOS   string `json:"goos"`
	GOARCH string `json:"goarch"`
	// Float is the float mode in effect: softfp on a part without an FPU.
	Float      string           `json:"float"`
	Safety     string           `json:"safety,omitempty"`
	ActiveTags []string         `json:"activeTags"`
	OutputELF  string           `json:"outputElf,omitempty"`
	Programmer string           `json:"programmer,omitempty"`
	GDB        []gdbBackendInfo `json:"gdbBackends"`
}

func resolveIDEInfo(cmd *cobra.Command, args []string) (*ideInfo, error) {
	env, err := builder.Environment()
	if err != nil {
		return nil, fmt.Errorf("toolchain error: %w", err)
	}
	info := &ideInfo{
		IDEInterface: ideInterfaceVersion,
		Sigoc:        version.Short(),
		SigoRoot:     env.Value("SIGOROOT"),
		HostGoRoot:   env.Value("GOROOT"),
	}
	info.SDKRoot = defaultSDKRoot(info.SigoRoot)
	status, _, err := goroot.CheckStamp(info.SDKRoot, info.SigoRoot, info.HostGoRoot, version.Short())
	if err != nil {
		return nil, fmt.Errorf("checking %s: %w", info.SDKRoot, err)
	}
	info.SDKStatus = status
	info.ActiveTags, info.Cores = []string{}, []ideCoreInfo{}
	if err := resolveIDETargets(cmd, args, env, info); err != nil {
		info.TargetError = err.Error()
	}
	return info, nil
}

// resolveIDETargets fills in info's target fields.
func resolveIDETargets(cmd *cobra.Command, args []string, env builder.Env, info *ideInfo) error {
	opts := &ideInfoOpts
	yamlPath, pkgArgs, err := extractYAMLArg(opts, args)
	if err != nil {
		return err
	}
	cfg, err := loadOptionalTargetYAML(yamlPath, pkgArgs)
	if err != nil {
		return err
	}
	if cfg != nil {
		info.TargetConfig = cfg.Path
	}

	cores := []*programmer.TargetConfigFile{nil}
	if cfg != nil {
		if cores, err = cfg.ExpandCores(""); err != nil {
			return err
		}
	}

	var resolved []ideCoreInfo
	for _, coreCfg := range cores {
		core, err := resolveIDECore(cmd, opts, env, coreCfg, pkgArgs)
		if err != nil {
			if coreCfg != nil && coreCfg.Name != "" && len(cores) > 1 {
				return fmt.Errorf("core %s: %w", coreCfg.Name, err)
			}
			return err
		}
		resolved = append(resolved, core)
	}
	info.Cores = resolved

	selected := 0
	if opts.coreName != "" {
		selected = -1
		for i, c := range info.Cores {
			if strings.EqualFold(c.Name, opts.coreName) || strings.EqualFold(c.CPU, opts.coreName) {
				selected = i
				break
			}
		}
		if selected < 0 {
			return fmt.Errorf("core %q not found", opts.coreName)
		}
	}
	info.Core = info.Cores[selected].Name
	info.ActiveTags = info.Cores[selected].ActiveTags
	info.GOOS = info.Cores[selected].GOOS
	info.GOARCH = info.Cores[selected].GOARCH
	info.Safety = info.Cores[selected].Safety
	return nil
}

// resolveIDECore resolves one core (or the whole target, single-core) the
// way 'sigoc build' would: flags win over target.yaml.
func resolveIDECore(cmd *cobra.Command, opts *buildFlagValues, env builder.Env, cfg *programmer.TargetConfigFile, pkgArgs []string) (ideCoreInfo, error) {
	changed := cmd.Flags().Changed
	core := ideCoreInfo{}
	if cfg != nil {
		core.Name = cfg.Name
	}

	cpu := opts.cpu
	if !changed("cpu") && cfg != nil && cfg.CPU != "" {
		cpu = cfg.CPU
	}
	if cpu == "" {
		return core, errors.New("no target CPU specified: pass --cpu or a target.yaml with 'cpu:'")
	}
	floatMode := opts.float
	if !changed("float") && cfg != nil && cfg.Float != "" {
		floatMode = cfg.Float
	}
	if floatMode != "softfp" && floatMode != "hardfp" {
		return core, fmt.Errorf("invalid floating-point mode %q", floatMode)
	}
	var tags []string
	if changed("tags") {
		tags = strings.Split(opts.tags, ",")
	} else if cfg != nil {
		tags = append([]string(nil), cfg.Tags...)
	}
	gcMode := ""
	if changed("gc") {
		gcMode = opts.gc
	} else if cfg != nil && cfg.GC != "" {
		gcMode = cfg.GC
	}
	if strings.EqualFold(strings.TrimSpace(gcMode), "none") {
		tags = append(tags, "nogc")
	}
	safetyMode := ""
	if changed("safety") {
		safetyMode = opts.safety
	} else if cfg != nil && cfg.Safety != "" {
		safetyMode = cfg.Safety
	}
	safetyMode = strings.ToLower(strings.TrimSpace(safetyMode))
	switch safetyMode {
	case "", "off":
		core.Safety = "off"
	case "check", "strict":
		core.Safety = safetyMode
	default:
		return core, fmt.Errorf("invalid --safety mode %q (expected \"off\", \"check\", or \"strict\")", safetyMode)
	}
	noBootloader := cfg != nil && cfg.Bootloader != nil && !*cfg.Bootloader
	if changed("no-bootloader") {
		noBootloader = opts.noBootloader
	}

	switch {
	case len(pkgArgs) > 0:
		core.PackageDir = pkgArgs[0]
	case cfg != nil && cfg.Package != "":
		core.PackageDir = cfg.ResolvePackagePath(cfg.Package)
	case cfg != nil && cfg.FallbackDir != "":
		core.PackageDir = cfg.FallbackDir
	default:
		core.PackageDir, _ = os.Getwd()
	}
	if abs, err := filepath.Abs(core.PackageDir); err == nil {
		core.PackageDir = abs
	}
	moduleDir, _ := findModuleRoot(core.PackageDir)

	active, err := builder.ResolveActiveTarget(moduleDir, env, cpu, floatMode, tags, noBootloader)
	if err != nil {
		return core, err
	}
	core.CPU = active.CPU
	core.Series = active.Series
	core.Arch = active.Arch
	core.GOOS = "linux"
	core.GOARCH = builder.GoArch(active.Arch)
	core.Float = active.Float
	core.ActiveTags = active.Tags

	switch {
	case changed("output"):
		core.OutputELF = opts.output
	case cfg != nil && cfg.Output != "":
		core.OutputELF = cfg.ResolveOutputPath(cfg.Output)
	}
	if core.OutputELF != "" {
		if abs, err := filepath.Abs(core.OutputELF); err == nil {
			core.OutputELF = abs
		}
	}

	meta := active.Metadata
	if meta != nil && cfg != nil {
		m := *meta
		m.Flash = m.Flash.Merge(flashSpecFromYAML(cfg.Flash))
		meta = &m
	}
	if cfg != nil && cfg.Flash.Programmer != "" {
		core.Programmer = cfg.Flash.Programmer
	} else if meta != nil {
		core.Programmer = meta.Flash.DefaultProgrammer
	}
	core.GDB = gdbBackendSupport(meta, env)
	return core, nil
}

type ideCStubEntry struct {
	ImportPath  string `json:"importPath"`
	PackageName string `json:"packageName"`
	StubDir     string `json:"stubDir"`
	StubFile    string `json:"stubFile"`
	HeaderFile  string `json:"headerFile,omitempty"`
}

type ideCStubsResult struct {
	IDEInterface int             `json:"ideInterface"`
	StubsRoot    string          `json:"stubsRoot"`
	Stubs        []ideCStubEntry `json:"stubs"`
}

func resolveIDECStubs(cmd *cobra.Command, args []string) (*ideCStubsResult, error) {
	env, err := builder.Environment()
	if err != nil {
		return nil, fmt.Errorf("toolchain error: %w", err)
	}
	opts := &ideCStubsOpts.buildFlagValues

	pkgDir := strings.TrimSpace(ideCStubsOpts.pkgDir)
	if pkgDir == "" {
		pkgDir, _ = os.Getwd()
	}
	if abs, err := filepath.Abs(pkgDir); err == nil {
		pkgDir = abs
	}

	yamlPath := opts.configPath
	if yamlPath == "" {
		yamlPath = opts.targetPath
	}
	cfg, err := loadOptionalTargetYAML(yamlPath, []string{pkgDir})
	if err != nil {
		// Ignore broken/missing target.yaml when caller passed --cpu or wants defaults.
		cfg = nil
	}
	var coreCfg *programmer.TargetConfigFile
	if cfg != nil {
		if cores, cErr := cfg.ExpandCores(opts.coreName); cErr == nil && len(cores) > 0 {
			coreCfg = cores[0]
		} else {
			coreCfg = cfg
		}
	}

	changed := cmd.Flags().Changed
	cpu := opts.cpu
	if !changed("cpu") && coreCfg != nil && coreCfg.CPU != "" {
		cpu = coreCfg.CPU
	}
	floatMode := opts.float
	if !changed("float") && coreCfg != nil && coreCfg.Float != "" {
		floatMode = coreCfg.Float
	}
	var tags []string
	if changed("tags") {
		for _, t := range strings.Split(opts.tags, ",") {
			if tr := strings.TrimSpace(t); tr != "" {
				tags = append(tags, strings.ToLower(tr))
			}
		}
	} else if coreCfg != nil {
		tags = append(tags, coreCfg.Tags...)
	}
	gcMode := ""
	if changed("gc") {
		gcMode = opts.gc
	} else if coreCfg != nil && coreCfg.GC != "" {
		gcMode = coreCfg.GC
	}
	if strings.EqualFold(strings.TrimSpace(gcMode), "none") {
		tags = append(tags, "nogc")
	}
	noBootloader := coreCfg != nil && coreCfg.Bootloader != nil && !*coreCfg.Bootloader
	if changed("no-bootloader") {
		noBootloader = opts.noBootloader
	}

	var cModules []cimport.CModuleConfig
	if coreCfg != nil {
		for _, m := range coreCfg.CModules {
			cModules = append(cModules, cimport.CModuleConfig{
				Name:        m.Name,
				IncludeDirs: m.IncludeDirs,
				Defines:     m.Defines,
				CFlags:      m.CFlags,
				Libs:        m.Libs,
				LDFlags:     m.LDFlags,
			})
		}
	}

	moduleDir, err := findModuleRoot(pkgDir)
	if err != nil {
		moduleDir = pkgDir
	}

	ideEnv, err := builder.ResolveIDECImportEnv(moduleDir, env, cpu, floatMode, tags, noBootloader, cModules)
	if err != nil {
		return nil, err
	}

	// Scan .go files in pkgDir for `//sigo:cflag` directives and (if no
	// positional import paths were given) discover all `"C/..."` imports.
	var extraCFlags []string
	discovered := make(map[string]bool)
	if entries, readErr := os.ReadDir(pkgDir); readErr == nil {
		fset := token.NewFileSet()
		for _, e := range entries {
			if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") {
				continue
			}
			full := filepath.Join(pkgDir, e.Name())
			f, pErr := parser.ParseFile(fset, full, nil, parser.ImportsOnly|parser.ParseComments)
			if f == nil || pErr != nil {
				continue
			}
			if dirs := cimport.ExtractFileDirectives(f, pkgDir); len(dirs.CFlags) > 0 {
				extraCFlags = append(extraCFlags, dirs.CFlags...)
			}
			for _, impSpec := range f.Imports {
				if impSpec == nil || impSpec.Path == nil {
					continue
				}
				p, uErr := strconv.Unquote(impSpec.Path.Value)
				if uErr == nil && cimport.IsCImportPath(p) {
					discovered[p] = true
				}
			}
		}
	}

	var importPaths []string
	if len(args) > 0 {
		for _, a := range args {
			if cimport.IsCImportPath(a) {
				importPaths = append(importPaths, a)
			}
		}
	} else {
		for p := range discovered {
			importPaths = append(importPaths, p)
		}
		sort.Strings(importPaths)
	}

	if err := os.MkdirAll(ideEnv.StubsRoot, 0o755); err != nil {
		return nil, fmt.Errorf("creating stub root %s: %w", ideEnv.StubsRoot, err)
	}

	imp := cimport.NewImporter(ideEnv.CImport)
	stubs := make([]ideCStubEntry, 0, len(importPaths))
	for _, impPath := range importPaths {
		_, ip, impErr := imp.ImportHeader(impPath, pkgDir, extraCFlags)
		if impErr != nil {
			return nil, fmt.Errorf("importing %s: %w", impPath, impErr)
		}
		stubSrc, stubErr := cimport.EmitGoStub(ip)
		if stubErr != nil {
			return nil, fmt.Errorf("emitting Go stub for %s: %w", impPath, stubErr)
		}

		pkgName := cimport.SanitizeGoPackageName(ip.PkgName)
		h := sha256.New()
		h.Write([]byte(impPath))
		h.Write([]byte{0})
		h.Write(stubSrc)
		key := hex.EncodeToString(h.Sum(nil))[:16]

		stubDir := filepath.Join(ideEnv.StubsRoot, key, pkgName)
		stubFile := filepath.Join(stubDir, "cstub_generated.go")
		if err := writeStubFileIfMissing(stubDir, stubFile, stubSrc); err != nil {
			return nil, err
		}

		stubs = append(stubs, ideCStubEntry{
			ImportPath:  impPath,
			PackageName: pkgName,
			StubDir:     stubDir,
			StubFile:    stubFile,
			HeaderFile:  resolvePrimaryHeaderFile(impPath, pkgDir, ip),
		})
	}

	return &ideCStubsResult{
		IDEInterface: ideInterfaceVersion,
		StubsRoot:    ideEnv.StubsRoot,
		Stubs:        stubs,
	}, nil
}

func writeStubFileIfMissing(stubDir, stubFile string, content []byte) error {
	if existing, err := os.ReadFile(stubFile); err == nil && string(existing) == string(content) {
		return nil
	}
	if err := os.MkdirAll(stubDir, 0o755); err != nil {
		return fmt.Errorf("creating stub dir %s: %w", stubDir, err)
	}
	tmp, err := os.CreateTemp(stubDir, ".cstub-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	if _, err := tmp.Write(content); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if err := os.Rename(tmpPath, stubFile); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	return nil
}

func resolvePrimaryHeaderFile(impPath, pkgDir string, ip *cimport.ImportedPackage) string {
	rel := strings.TrimPrefix(impPath, "C/")
	header := rel
	if !strings.HasSuffix(header, ".h") && !strings.HasSuffix(header, ".hh") && !strings.HasSuffix(header, ".hpp") {
		header += ".h"
	}
	if strings.HasPrefix(rel, "./") || strings.HasPrefix(rel, "../") {
		cand := filepath.Clean(filepath.Join(pkgDir, filepath.FromSlash(header)))
		if st, err := os.Stat(cand); err == nil && !st.IsDir() {
			return cand
		}
	}
	suffix := "/" + filepath.ToSlash(header)
	if ip != nil {
		for _, dep := range ip.Deps {
			if strings.HasSuffix(filepath.ToSlash(dep.Path), suffix) {
				return dep.Path
			}
		}
		for _, t := range ip.Types {
			if t.HeaderFile != "" {
				return t.HeaderFile
			}
		}
		for _, fn := range ip.Funcs {
			if fn.HeaderFile != "" {
				return fn.HeaderFile
			}
		}
		for _, c := range ip.Consts {
			if c.HeaderFile != "" {
				return c.HeaderFile
			}
		}
	}
	return ""
}

func init() {
	for _, c := range []*cobra.Command{ideVersionCmd, ideDirectivesCmd, ideInfoCmd, ideOwnershipCmd, ideCStubsCmd} {
		c.Flags().Bool("json", true, "print JSON (always on)")
		ideCmd.AddCommand(c)
	}
	f := ideInfoCmd.Flags()
	f.StringVar(&ideInfoOpts.cpu, "cpu", "", "target cpu (overrides target.yaml)")
	f.StringVar(&ideInfoOpts.float, "float", "softfp", "floating-point mode (softfp, hardfp)")
	f.StringVarP(&ideInfoOpts.tags, "tags", "t", "", "build tags (overrides target.yaml)")
	f.StringVar(&ideInfoOpts.gc, "gc", "default", "garbage collector mode (default, none)")
	f.StringVar(&ideInfoOpts.safety, "safety", "off", "borrow-checker safety mode (off, check, strict)")
	f.StringVarP(&ideInfoOpts.output, "output", "o", "", "output file (overrides target.yaml)")
	f.BoolVar(&ideInfoOpts.noBootloader, "no-bootloader", false, "build for bare flash origin (adds the no_bootloader tag)")
	f.StringVarP(&ideInfoOpts.configPath, "config", "c", "", "path to target YAML configuration file")
	f.StringVar(&ideInfoOpts.targetPath, "target", "", "path to target YAML configuration file (alias for --config)")
	f.StringVar(&ideInfoOpts.coreName, "core", "", "core whose tags to report at the top level (multi-core target.yaml)")

	of := ideOwnershipCmd.Flags()
	of.StringVar(&ideOwnershipOpts.cpu, "cpu", "", "target cpu (overrides target.yaml)")
	of.StringVar(&ideOwnershipOpts.float, "float", "softfp", "floating-point mode (softfp, hardfp)")
	of.StringVarP(&ideOwnershipOpts.tags, "tags", "t", "", "build tags (overrides target.yaml)")
	of.StringVar(&ideOwnershipOpts.gc, "gc", "default", "garbage collector mode (default, none)")
	of.StringVar(&ideOwnershipOpts.safety, "safety", "check", "borrow-checker safety mode (off, check, strict)")
	of.BoolVar(&ideOwnershipOpts.noBootloader, "no-bootloader", false, "build for bare flash origin (adds the no_bootloader tag)")
	of.StringVarP(&ideOwnershipOpts.configPath, "config", "c", "", "path to target YAML configuration file")
	of.StringVar(&ideOwnershipOpts.targetPath, "target", "", "path to target YAML configuration file (alias for --config)")
	of.StringVar(&ideOwnershipOpts.coreName, "core", "", "select a single core by name from a multi-core target.yaml")
	of.BoolVar(&ideOwnershipOpts.allPackages, "all-packages", false, "include imported packages in ownership output")

	cf := ideCStubsCmd.Flags()
	cf.StringVar(&ideCStubsOpts.cpu, "cpu", "", "target cpu (overrides target.yaml)")
	cf.StringVar(&ideCStubsOpts.float, "float", "hardfp", "floating-point mode (softfp, hardfp)")
	cf.StringVarP(&ideCStubsOpts.tags, "tags", "t", "", "build tags (overrides target.yaml)")
	cf.StringVar(&ideCStubsOpts.gc, "gc", "default", "garbage collector mode (default, none)")
	cf.BoolVar(&ideCStubsOpts.noBootloader, "no-bootloader", false, "build for bare flash origin (adds the no_bootloader tag)")
	cf.StringVarP(&ideCStubsOpts.configPath, "config", "c", "", "path to target YAML configuration file")
	cf.StringVar(&ideCStubsOpts.targetPath, "target", "", "path to target YAML configuration file (alias for --config)")
	cf.StringVar(&ideCStubsOpts.coreName, "core", "", "select a single core by name from a multi-core target.yaml")
	cf.StringVar(&ideCStubsOpts.pkgDir, "dir", "", "Go package directory containing \"C/...\" imports")
	sigoCmd.AddCommand(ideCmd)
}
