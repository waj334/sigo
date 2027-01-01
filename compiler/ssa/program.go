package ssa

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"go/build/constraint"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"golang.org/x/tools/go/packages"
	"pkg.si-go.dev/sigo/compiler/ssa/internal/asset"

	"pkg.si-go.dev/sigo/compiler/check"
	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/compiler/diag"
)

var pragmaRegex = regexp.MustCompile(`^//[\t\f\v ]*(?:go|sigo):[\t\f\v ]*([a-zA-Z0-9 ./_]+)$`)
var embedRegex = regexp.MustCompile(`^//[\t\f\v ]*go:embed[\t\f\v ]+(.+)$`)

// defineRegex matches //sigo:define NAME [VALUE]. VALUE is free text, such as
// a linker-script fragment, which pragmaRegex's character set would reject.
var defineRegex = regexp.MustCompile(`^//[\t\f\v ]*sigo:define[\t\f\v ]+([A-Za-z_][A-Za-z0-9_]*)(?:[\t\f\v ]+(.*?))?[\t\f\v ]*$`)
var clibRegex = regexp.MustCompile(`^//[\t\f\v ]*sigo:clib[\t\f\v ]+(.+?)[\t\f\v ]*$`)
var cflagRegex = regexp.MustCompile(`^//[\t\f\v ]*sigo:cflag[\t\f\v ]+(.+?)[\t\f\v ]*$`)
var cgoExportRegex = regexp.MustCompile(`^//export[\t\f\v ]+([A-Za-z_][A-Za-z0-9_]*)[\t\f\v ]*$`)
var assetRegex = regexp.MustCompile(`//[ \t\f\v]*sigo:asset[ \t\f\v]+([^ \t\f\v]+)(?:[ \t\f\v]+(.*))?$`)

// lifetimeRegex matches //sigo:lifetime <Mapping> [disjoint], where <Mapping>
// uses commas and pipes (e.g. "a|b, b" or "m, m disjoint") that pragmaRegex's
// character set intentionally excludes.
var lifetimeRegex = regexp.MustCompile(`^//[\t\f\v ]*sigo:lifetime[\t\f\v ]+(.+?)[\t\f\v ]*$`)

type ProgramConfig struct {
	Tags []string
	// KnownTags lists every tag some target could set (see
	// builder.knownTargetTags). A non-Go source file whose name ends in
	// _<tag> for a known tag that is not active is left out of the build;
	// any other suffix is an ordinary part of the name.
	KnownTags          []string
	AdditionalPackages []string
	Environment        []string
	PackagePath        string
	ModuleRoot         string
	GoRoot             string
	Sizes              types.Sizes
	DependencyDirs     map[string]string       // pkgPath -> absolute directory (from first packages.Load)
	TargetTriplet      string                  // target triple for C preprocessing
	ClangPath          string                  // resolved clang binary for CGo AST dumping (defaults to "clang")
	TargetFlags        []string                // target clang flags (--target=, -mthumb, -mcpu=, etc.)
	CModules           []cimport.CModuleConfig // optional SDK C modules from target.yaml
	CImportCacheDir    string                  // disk cache directory for Clang C header imports
	CpuName            string
	NoBootloader       bool
	IncludePaths       []string // system include paths for C preprocessing
}

// CGoExportDecl records a Go function annotated with `//export FuncName`
// for automatic `_cgo_export.h` header generation.
type CGoExportDecl struct {
	ExportName string
	GoFuncName string
	PkgDir     string
	Signature  *types.Signature
}

// CGoPreamble holds a C preamble extracted from an import "C" doc comment
// together with the Go source location where it was defined.
type CGoPreamble struct {
	Text    string   // C source text with #cgo lines stripped
	GoFile  string   // Go source file that contained the preamble
	GoLine  int      // Line number in the Go file where the preamble text starts
	CFlags  []string // flags from #cgo CFLAGS / CPPFLAGS / CXXFLAGS / FFLAGS
	LDFlags []string // flags from #cgo LDFLAGS
}

// parseCGoPragmas strips #cgo pragma lines from raw C preamble text,
// honoring optional build-tag constraints against activeTags and expanding
// ${SRCDIR} to srcDir.
func parseCGoPragmas(text, srcDir string, activeTags []string) (cleaned string, cflags []string, ldflags []string) {
	// Keep line numbers aligned by replacing stripped #cgo lines with empty lines.
	var sb strings.Builder
	for _, line := range strings.Split(text, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "#cgo ") || strings.HasPrefix(trimmed, "#cgo\t") {
			_, dirs := cimport.ParseCGoPragmas(line, srcDir, activeTags)
			cflags = append(cflags, dirs.CFlags...)
			ldflags = append(ldflags, dirs.LDFlags...)
			sb.WriteByte('\n')
		} else {
			sb.WriteString(line)
			sb.WriteByte('\n')
		}
	}
	cleaned = strings.TrimSuffix(sb.String(), "\n")
	return
}

type Program struct {
	Packages        map[string]*Package
	OrderedPackages []*Package
	Types           map[*Package]map[string]types.Type
	Defines         map[string]string
	Files           map[string][]string
	LinkerScript    string
	TargetConfig    string
	FileSet         *token.FileSet
	Info            *types.Info
	Symbols         *SymbolInfoStore
	Config          *ProgramConfig
	MainFunc        string
	RootPackage     *Package // the package being built
	PackageInits    []*ast.Ident
	EmbedContents   map[string][]byte      // keyed by qualified symbol name
	CGoPreambles    []CGoPreamble          // C preambles extracted from import "C" doc comments
	CGOFuncNames    map[string]bool        // C function names referenced via C.xxx (populated by scanCGoFiles)
	CGOLDFlags      []string               // linker flags from #cgo LDFLAGS / //sigo:clib / cModules directives
	CGOCFlags       []string               // arbitrary compiler flags from #cgo CFLAGS / //sigo:cflag (beyond -I/-D)
	CGOIncludePaths []string               // extra include paths from #cgo CFLAGS: -I...
	CGODefines      []string               // extra defines from #cgo CFLAGS: -D... (NAME or NAME=VALUE)
	CGOStaticFuncs  map[string]ASTFuncDecl // static C functions needing __sigo_wrap_ wrappers
	CImporter       *cimport.Importer      // Clang header importer for native `import "c/..."` packages
	CImportedPkgs   map[string]*cimport.ImportedPackage
	cInlineMu       sync.Mutex
	CInlineFuncs    map[string]map[string]bool // cPkgPath -> set of referenced static inline C func names
	CGoExports      map[string][]CGoExportDecl // pkgDir -> //export declarations for _cgo_export.h

	// NodeStackSize records per-AST-node stack-size overrides from
	// //sigo:stacksize N pragmas attached to *ast.GoStmt or *ast.FuncLit
	// candidates inside function bodies. Function-declaration overrides go
	// in SymbolInfo.StackSize; node-level overrides for goroutine launches
	// and function literals live here.
	NodeStackSize map[ast.Node]uint64

	// Ownership directive tracking for closures, files, and packages.
	MoveClosures    map[ast.Node]bool
	TrustedFiles    map[string]bool
	TrustedPackages map[string]bool
	SafeFiles       map[string]bool
	SafePackages    map[string]bool

	mainTextOffset *uint64
	depTextOffsets map[string]uint64
	cgoOverlay     map[string][]byte
	failedPackages map[string]bool
}

// CGoOverlay returns the map of in-memory CGo overlay files created during
// Parse (including synthetic _cgo_sigo_generated.go files).
func (p *Program) CGoOverlay() map[string][]byte {
	return p.cgoOverlay
}

// PackageInitPrioritySpan returns the exact number of initialization priority
// slots consumed by pkg's InitOrder variables plus its top-level func init()
// declarations (matching Builder.GeneratePackages).
func PackageInitPrioritySpan(pkg *Package) int {
	if pkg == nil {
		return 0
	}
	span := 0
	if pkg.TypesInfo != nil {
		span += len(pkg.TypesInfo.InitOrder)
	}
	for _, file := range pkg.Syntax {
		for _, decl := range file.Decls {
			if fn, ok := decl.(*ast.FuncDecl); ok && fn.Recv == nil && fn.Name.Name == "init" {
				span++
			}
		}
	}
	return span
}

func (p *Program) Import(path string) (*types.Package, error) {
	if path == "unsafe" {
		return types.Unsafe, nil
	}
	if pkg, ok := p.Packages[path]; ok && pkg.Types != nil {
		return pkg.Types, nil
	}
	return nil, fmt.Errorf("could not import %s", path)
}

func (p *Program) ImportFrom(path, dir string, mode types.ImportMode) (*types.Package, error) {
	return p.Import(path)
}

func NewProgram(config *ProgramConfig) *Program {
	return &Program{
		Packages:        map[string]*Package{},
		OrderedPackages: []*Package{},
		Types:           map[*Package]map[string]types.Type{},
		Defines:         map[string]string{},
		Files:           map[string][]string{},
		EmbedContents:   map[string][]byte{},
		CGOFuncNames:    map[string]bool{},
		FileSet:         token.NewFileSet(),
		Symbols:         NewSymbolInfoStore(),
		Config:          config,
		NodeStackSize:   map[ast.Node]uint64{},
		MoveClosures:    map[ast.Node]bool{},
		TrustedFiles:    map[string]bool{},
		TrustedPackages: map[string]bool{},
		SafeFiles:       map[string]bool{},
		SafePackages:    map[string]bool{},
		depTextOffsets:  map[string]uint64{},
		failedPackages:  map[string]bool{},
	}
}

func (p *Program) hasBuildTag(want string) bool {
	if p.Config == nil {
		return false
	}
	for _, t := range p.Config.Tags {
		if strings.EqualFold(t, want) {
			return true
		}
	}
	return false
}

func (p *Program) noBootloader() bool {
	return (p.Config != nil && p.Config.NoBootloader) || p.hasBuildTag("no_bootloader")
}

// TextOffset returns the effective //sigo:textoffset byte offset declared by
// the main package or an imported board/dependency package. When --no-bootloader
// (or bootloader: false / the "no_bootloader" build tag) is active, package
// //sigo:textoffset pragmas are ignored so the image links at the bare flash origin.
func (p *Program) TextOffset() (uint64, bool) {
	if p.noBootloader() {
		return 0, false
	}
	if p.mainTextOffset != nil {
		return *p.mainTextOffset, true
	}
	if len(p.depTextOffsets) == 0 {
		return 0, false
	}
	var chosen uint64
	var found bool
	for _, pkg := range p.OrderedPackages {
		if pkg == nil || pkg.Name == "main" {
			continue
		}
		if off, ok := p.depTextOffsets[pkg.PkgPath]; ok {
			chosen = off
			found = true
		}
	}
	if found {
		return chosen, true
	}
	keys := make([]string, 0, len(p.depTextOffsets))
	for k := range p.depTextOffsets {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return p.depTextOffsets[keys[len(keys)-1]], true
}

func (p *Program) Parse(ctx context.Context) error {
	// Pre-scan for import "C" files: extract preambles and build overlays
	// that strip the CGo import so the Go type-checker never invokes cgo.
	overlay, err := p.scanCGoFiles()
	if err != nil {
		return err
	}
	p.cgoOverlay = overlay

	// Create the package-graph discovery configuration (syntax parsing and
	// type-checking are performed by SiGo's internal/go frontend below).
	listEnv, listTags := GoListConfig(p.Config.Environment, p.Config.Tags)
	parserConfig := packages.Config{
		Mode:    packages.NeedName | packages.NeedFiles | packages.NeedCompiledGoFiles | packages.NeedImports | packages.NeedDeps | packages.NeedModule | packages.NeedEmbedFiles | packages.NeedEmbedPatterns,
		Context: ctx,
		Logf:    nil,
		Dir:     p.Config.ModuleRoot,
		Env:     listEnv,
		BuildFlags: []string{
			GoListTagsFlag(listTags),
		},
		Tests:   false,
		Overlay: overlay,
	}

	// Collect the packages to be parsed.
	packagePaths := []string{"runtime", p.Config.PackagePath}
	packagePaths = append(packagePaths, p.Config.AdditionalPackages...)

	// Initialize Clang header importer for native `import "c/..."` packages.
	var ptrSize int64 = 4
	if p.Config.Sizes != nil {
		ptrSize = p.Config.Sizes.Sizeof(types.Typ[types.Uintptr])
	}
	targetFlags := p.Config.TargetFlags
	if len(targetFlags) == 0 && p.Config.TargetTriplet != "" {
		targetFlags = []string{"-target", p.Config.TargetTriplet}
	}
	p.CImporter = cimport.NewImporter(cimport.Config{
		ClangPath:    p.Config.ClangPath,
		TargetFlags:  targetFlags,
		IncludePaths: append(append([]string(nil), p.Config.IncludePaths...), p.CGOIncludePaths...),
		CFlags:       p.CGOCFlags,
		CModules:     p.Config.CModules,
		CacheDir:     p.Config.CImportCacheDir,
		Tags:         p.Config.Tags,
		PointerSize:  ptrSize,
	})

	// Load package metadata and parse + type-check with internal/go.
	rawPkgs, err := packages.Load(&parserConfig, packagePaths...)
	if err != nil {
		return err
	}
	pkgs, allByPath := LoadAndTypeCheckPackagesWithCImport(rawPkgs, p.FileSet, p.Config.Sizes, overlay, p.CImporter)

	// Aggregate //sigo:clib, cModules linker flags, and imported C packages.
	if p.CImportedPkgs == nil {
		p.CImportedPkgs = make(map[string]*cimport.ImportedPackage)
	}
	for _, pkg := range allByPath {
		p.CGOLDFlags = append(p.CGOLDFlags, pkg.CLDFlags...)
		for cpath, cip := range pkg.CImports {
			if cip != nil {
				p.CImportedPkgs[cpath] = cip
			}
		}
	}
	p.CGOLDFlags = append(p.CGOLDFlags, p.CImporter.LDFlags()...)

	// Add all parse packages (including their imported packages).
	for _, pkg := range pkgs {
		// Add the package to the program.
		if pkgErr := p.AddPackage(pkg); pkgErr != nil {
			err = errors.Join(err, pkgErr)
		}
	}

	// Return early with error.
	if err != nil {
		return err
	}

	// Perform additional type checking required by SiGo.
	var checkErr error
	for _, pkg := range pkgs {
		for _, file := range pkg.Syntax {
			err := check.CheckAST(pkg.Fset, pkg.Types, file, pkg.TypesInfo, p.Config.Sizes)
			if err != nil {
				checkErr = errors.Join(checkErr, err)
			}
		}
	}

	if checkErr != nil {
		return checkErr
	}

	// Compute dependency graph.
	sortErr := p.computePackageOrder()
	if sortErr != nil {
		return errors.Join(err, sortErr)
	}

	for _, pkg := range pkgs {
		if pkg != nil && pkg.PkgPath != "runtime" {
			p.RootPackage = pkg
			break
		}
	}

	p.resolveTargetArtifactsAndMain(pkgs)

	return err
}

func evalSymlinkDir(dir string) string {
	if dir == "" {
		return ""
	}
	if resolved, err := filepath.EvalSymlinks(dir); err == nil {
		return filepath.Clean(resolved)
	}
	return filepath.Clean(dir)
}

// resolveTargetArtifactsAndMain selects the linker script, target configuration,
// and main entry-point symbol. Under go.work, every workspace `use` module has
// pkg.Module.Main == true, so selection is anchored on the root `main` package
// (and p.Config.ModuleRoot) rather than an arbitrary pkg.Module.Main entry.
func (p *Program) resolveTargetArtifactsAndMain(rootPkgs []*Package) {
	var mainPkg *Package
	for _, pkg := range rootPkgs {
		if pkg != nil && pkg.PkgPath != "runtime" && pkg.Name == "main" {
			mainPkg = pkg
			break
		}
	}
	if mainPkg == nil {
		pkgPaths := make([]string, 0, len(p.Packages))
		for pkgPath := range p.Packages {
			pkgPaths = append(pkgPaths, pkgPath)
		}
		slices.Sort(pkgPaths)
		for _, pkgPath := range pkgPaths {
			pkg := p.Packages[pkgPath]
			if pkg != nil && pkg.PkgPath != "runtime" && pkg.Name == "main" {
				mainPkg = pkg
				break
			}
		}
	}

	mainPkgDir := ""
	mainModDir := evalSymlinkDir(p.Config.ModuleRoot)
	if mainPkg != nil {
		mainPkgDir = evalSymlinkDir(mainPkg.Dir)
		if mainModDir == "" && mainPkg.Module != nil {
			mainModDir = evalSymlinkDir(mainPkg.Module.Dir)
		}
	}

	isMainOverrideDir := func(dir string) bool {
		d := evalSymlinkDir(dir)
		return d != "" && (d == mainPkgDir || d == mainModDir)
	}

	// Locate linker script.
	// Two-phase: prefer exact "target.ld" or "target.linker" in the main package/module.
	linkerScripts := append(slices.Clone(p.Files[".ld"]), p.Files[".linker"]...)
	slices.Sort(linkerScripts)

	var pkgLinkerOverride, modLinkerOverride, generatedLinker string
	for _, fname := range linkerScripts {
		base := filepath.Base(fname)
		name := strings.TrimSuffix(base, filepath.Ext(base))
		fdir := evalSymlinkDir(filepath.Dir(fname))

		if name == "target" && isMainOverrideDir(fdir) {
			if fdir == mainPkgDir {
				pkgLinkerOverride = fname
			} else if modLinkerOverride == "" {
				modLinkerOverride = fname
			}
			continue
		}

		cpuSanitized := strings.ReplaceAll(p.Config.CpuName, "-", "_")
		if name == fmt.Sprintf("target_%s", p.Config.CpuName) ||
			name == fmt.Sprintf("linker_%s", p.Config.CpuName) ||
			name == fmt.Sprintf("target_%s", cpuSanitized) ||
			name == fmt.Sprintf("linker_%s", cpuSanitized) {
			generatedLinker = fname
		}
	}

	switch {
	case pkgLinkerOverride != "":
		p.LinkerScript = pkgLinkerOverride
	case modLinkerOverride != "":
		p.LinkerScript = modLinkerOverride
	default:
		p.LinkerScript = generatedLinker
	}

	// Locate target configuration (exact "target.yaml"/"target.yml" in main
	// package/module overrides build-tagged "target_<cpu>.yaml" from dependencies).
	targetConfigs := append(slices.Clone(p.Files[".yaml"]), p.Files[".yml"]...)
	slices.Sort(targetConfigs)

	var pkgTargetCfg, modTargetCfg, generatedTargetCfg string
	for _, fname := range targetConfigs {
		base := filepath.Base(fname)
		name := strings.TrimSuffix(base, filepath.Ext(base))
		fdir := evalSymlinkDir(filepath.Dir(fname))

		if name == "target" && isMainOverrideDir(fdir) {
			if fdir == mainPkgDir {
				pkgTargetCfg = fname
			} else if modTargetCfg == "" {
				modTargetCfg = fname
			}
			continue
		}
		if name == fmt.Sprintf("target_%s", p.Config.CpuName) || strings.HasPrefix(name, "target_") {
			generatedTargetCfg = fname
		}
	}

	switch {
	case pkgTargetCfg != "":
		p.TargetConfig = pkgTargetCfg
	case modTargetCfg != "":
		p.TargetConfig = modTargetCfg
	default:
		p.TargetConfig = generatedTargetCfg
	}

	// Locate the main function symbol from the target main package.
	if mainPkg != nil && mainPkg.Types != nil {
		for _, file := range mainPkg.Syntax {
			for _, decl := range file.Decls {
				fn, ok := decl.(*ast.FuncDecl)
				if !ok || fn.Recv != nil || fn.Name.Name != "main" || fn.Body == nil {
					continue
				}
				p.MainFunc = qualifiedName("main", mainPkg.Types)
				return
			}
		}
	}
}

func (p *Program) computePackageOrder() error {
	// Build the package dependency graph:
	//  1. Explicit Go import edges (imported before importer), with "runtime"
	//     always initialized first.
	//  2. Implicit cross-package linkname edges (//sigo:extern, //go:linkname,
	//     //go:export, //sigo:export, and strong overrides of weak runtime/HAL
	//     hooks such as runtime.rand), added whenever they do not create a cycle
	//     against existing dependencies.
	allPaths := make([]string, 0, len(p.Packages))
	for pkgPath := range p.Packages {
		if pkgPath == "C" {
			continue
		}
		allPaths = append(allPaths, pkgPath)
	}
	slices.Sort(allPaths)

	// depSet[a][b] == true means package a depends on package b (b initializes before a).
	depSet := make(map[string]map[string]bool, len(allPaths))
	for _, pkgPath := range allPaths {
		depSet[pkgPath] = make(map[string]bool)
	}

	hasRuntime := p.Packages["runtime"] != nil
	for _, pkgPath := range allPaths {
		if pkgPath == "runtime" {
			continue
		}
		if hasRuntime {
			depSet[pkgPath]["runtime"] = true
		}
		pkg := p.Packages[pkgPath]
		for _, imported := range pkg.Imports {
			if imported.PkgPath == "C" || imported.PkgPath == pkgPath {
				continue
			}
			if p.Packages[imported.PkgPath] != nil {
				depSet[pkgPath][imported.PkgPath] = true
			}
		}
	}

	// Verify that explicit imports are acyclic before adding soft linkname edges.
	const (
		unvisited = 0
		visiting  = 1
		visited   = 2
	)
	checkState := make(map[string]int, len(allPaths))
	var checkExplicit func(pkgPath string) error
	checkExplicit = func(pkgPath string) error {
		switch checkState[pkgPath] {
		case visited:
			return nil
		case visiting:
			return fmt.Errorf("import cycle involving package %q", pkgPath)
		}
		checkState[pkgPath] = visiting
		deps := make([]string, 0, len(depSet[pkgPath]))
		for dep := range depSet[pkgPath] {
			deps = append(deps, dep)
		}
		slices.Sort(deps)
		for _, dep := range deps {
			if err := checkExplicit(dep); err != nil {
				return err
			}
		}
		checkState[pkgPath] = visited
		return nil
	}
	for _, pkgPath := range allPaths {
		if err := checkExplicit(pkgPath); err != nil {
			return err
		}
	}

	// Collect symbol linkname providers and consumers across all packages.
	strongProviders := make(map[string][]string)
	weakProviders := make(map[string][]string)
	externConsumers := make(map[string][]string)

	addUnique := func(m map[string][]string, key, pkgPath string) {
		list := m[key]
		if !slices.Contains(list, pkgPath) {
			m[key] = append(list, pkgPath)
		}
	}

	p.Symbols.mu.Lock()
	for _, pkgPath := range allPaths {
		pkg := p.Packages[pkgPath]
		if pkg == nil || pkg.Types == nil || pkg.TypesInfo == nil {
			continue
		}
		for _, file := range pkg.Syntax {
			for _, decl := range file.Decls {
				switch decl := decl.(type) {
				case *ast.FuncDecl:
					if decl.Recv == nil && decl.Name.Name == "init" {
						continue
					}
					var sym string
					if obj, ok := pkg.TypesInfo.Defs[decl.Name].(*types.Func); ok && obj != nil {
						sym = qualifiedFuncName(obj)
					} else if decl.Recv == nil {
						sym = qualifiedName(decl.Name.Name, pkg.Types)
					}
					if sym == "" {
						continue
					}
					info := p.Symbols.info[sym]
					if decl.Body == nil || (info != nil && info.ExternalLinkage) {
						if info != nil && info.LinkName != "" {
							addUnique(externConsumers, info.LinkName, pkgPath)
						}
						continue
					}
					linkName := sym
					if info != nil && info.LinkName != "" {
						linkName = info.LinkName
					}
					if info != nil && info.Linkage == "weak" {
						addUnique(weakProviders, linkName, pkgPath)
					} else {
						addUnique(strongProviders, linkName, pkgPath)
					}

				case *ast.GenDecl:
					if decl.Tok != token.VAR {
						continue
					}
					for _, spec := range decl.Specs {
						vspec, ok := spec.(*ast.ValueSpec)
						if !ok {
							continue
						}
						for _, ident := range vspec.Names {
							if ident.Name == "_" {
								continue
							}
							sym := qualifiedName(ident.Name, pkg.Types)
							info := p.Symbols.info[sym]
							if info != nil && info.ExternalLinkage {
								if info.LinkName != "" {
									addUnique(externConsumers, info.LinkName, pkgPath)
								}
								continue
							}
							linkName := sym
							if info != nil && info.LinkName != "" {
								linkName = info.LinkName
							}
							if info != nil && info.Linkage == "weak" {
								addUnique(weakProviders, linkName, pkgPath)
							} else {
								addUnique(strongProviders, linkName, pkgPath)
							}
						}
					}
				}
			}
		}
	}
	p.Symbols.mu.Unlock()

	// dependsOn reports whether pkgA transitively depends on pkgB in depSet.
	dependsOn := func(pkgA, pkgB string) bool {
		if pkgA == pkgB {
			return true
		}
		seen := make(map[string]bool, len(allPaths))
		stack := []string{pkgA}
		seen[pkgA] = true
		for len(stack) > 0 {
			cur := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			for dep := range depSet[cur] {
				if dep == pkgB {
					return true
				}
				if !seen[dep] {
					seen[dep] = true
					stack = append(stack, dep)
				}
			}
		}
		return false
	}

	// addSoftDep records that consumer depends on provider (provider initializes
	// before consumer) unless doing so would introduce a cycle.
	addSoftDep := func(consumer, provider string) {
		if consumer == provider || consumer == "runtime" {
			return
		}
		if p.Packages[consumer] == nil || p.Packages[provider] == nil {
			return
		}
		if depSet[consumer][provider] {
			return
		}
		if !dependsOn(provider, consumer) {
			depSet[consumer][provider] = true
		}
	}

	// 1. Direct extern consumer -> symbol provider dependencies.
	externLinkNames := make([]string, 0, len(externConsumers))
	for linkName := range externConsumers {
		externLinkNames = append(externLinkNames, linkName)
	}
	slices.Sort(externLinkNames)
	for _, linkName := range externLinkNames {
		providers := strongProviders[linkName]
		if len(providers) == 0 {
			providers = weakProviders[linkName]
		}
		if len(providers) == 0 {
			continue
		}
		for _, consumer := range externConsumers[linkName] {
			if consumer == "runtime" {
				continue
			}
			for _, provider := range providers {
				addSoftDep(consumer, provider)
			}
		}
	}

	// 2. Packages that strongly implement or override a runtime extern/weak symbol
	//    (such as HAL RNG providing runtime.rand) must initialize before packages
	//    that can invoke those hooks through runtime.
	isRuntimeProvider := make(map[string]bool)
	var runtimeProviders []string
	recordRuntimeProviders := func(linkNames []string) {
		for _, linkName := range linkNames {
			for _, provider := range strongProviders[linkName] {
				if provider == "runtime" || isRuntimeProvider[provider] {
					continue
				}
				isRuntimeProvider[provider] = true
				runtimeProviders = append(runtimeProviders, provider)
			}
		}
	}

	var runtimeHookSymbols []string
	for _, linkName := range externLinkNames {
		if slices.Contains(externConsumers[linkName], "runtime") {
			runtimeHookSymbols = append(runtimeHookSymbols, linkName)
		}
	}
	for linkName, pkgs := range weakProviders {
		if slices.Contains(pkgs, "runtime") {
			runtimeHookSymbols = append(runtimeHookSymbols, linkName)
		}
	}
	slices.Sort(runtimeHookSymbols)
	recordRuntimeProviders(runtimeHookSymbols)
	slices.Sort(runtimeProviders)

	for _, provider := range runtimeProviders {
		for _, pkgPath := range allPaths {
			if pkgPath == "runtime" || isRuntimeProvider[pkgPath] {
				continue
			}
			addSoftDep(pkgPath, provider)
		}
	}

	// 3. Strong overrides of non-runtime weak symbols: initialize the strong
	//    provider before packages that depend on the weak-default package.
	weakLinkNames := make([]string, 0, len(weakProviders))
	for linkName := range weakProviders {
		weakLinkNames = append(weakLinkNames, linkName)
	}
	slices.Sort(weakLinkNames)
	for _, linkName := range weakLinkNames {
		providers := strongProviders[linkName]
		if len(providers) == 0 {
			continue
		}
		for _, weakPkg := range weakProviders[linkName] {
			if weakPkg == "runtime" {
				continue
			}
			for _, provider := range providers {
				if provider == weakPkg {
					continue
				}
				addSoftDep(weakPkg, provider)
				for _, pkgPath := range allPaths {
					if dependsOn(pkgPath, weakPkg) {
						addSoftDep(pkgPath, provider)
					}
				}
			}
		}
	}

	// Emit packages in deterministic post-order over depSet.
	state := make(map[string]int, len(allPaths))
	order := make([]*Package, 0, len(allPaths))

	var visit func(pkg *Package) error
	visit = func(pkg *Package) error {
		if pkg == nil {
			return nil
		}
		switch state[pkg.PkgPath] {
		case visited:
			return nil
		case visiting:
			return fmt.Errorf("dependency cycle involving package %q", pkg.PkgPath)
		}
		state[pkg.PkgPath] = visiting

		if pkg.PkgPath != "runtime" {
			deps := make([]string, 0, len(depSet[pkg.PkgPath]))
			for dep := range depSet[pkg.PkgPath] {
				deps = append(deps, dep)
			}
			slices.Sort(deps)
			for _, depPath := range deps {
				if depPkg := p.Packages[depPath]; depPkg != nil {
					if err := visit(depPkg); err != nil {
						return err
					}
				}
			}
		}

		state[pkg.PkgPath] = visited
		order = append(order, pkg)
		return nil
	}

	if rtPkg := p.Packages["runtime"]; rtPkg != nil {
		if err := visit(rtPkg); err != nil {
			return err
		}
	}

	// Visit main packages first, then any remaining packages, each sorted
	// lexicographically by package path.
	mainPaths := make([]string, 0, 1)
	otherPaths := make([]string, 0, len(allPaths))
	for _, pkgPath := range allPaths {
		if pkgPath == "runtime" {
			continue
		}
		pkg := p.Packages[pkgPath]
		if pkg.Name == "main" {
			mainPaths = append(mainPaths, pkgPath)
		} else {
			otherPaths = append(otherPaths, pkgPath)
		}
	}

	for _, pkgPath := range mainPaths {
		if err := visit(p.Packages[pkgPath]); err != nil {
			return err
		}
	}
	for _, pkgPath := range otherPaths {
		if err := visit(p.Packages[pkgPath]); err != nil {
			return err
		}
	}

	p.OrderedPackages = order
	return nil
}

func (p *Program) AddPackage(pkg *Package) error {
	if p.failedPackages == nil {
		p.failedPackages = map[string]bool{}
	}
	err, _ := p.addPackage(pkg)
	return err
}

func (p *Program) addPackage(pkg *Package) (err error, failed bool) {
	if pkg == nil {
		return nil, false
	}
	if _, ok := p.Packages[pkg.PkgPath]; ok {
		// Do not re-emit errors for an already-visited package, but propagate
		// its failure state so diamond importers suppress cascading errors too.
		return nil, p.failedPackages[pkg.PkgPath]
	}

	// Skip the CGo pseudo-package — sigo handles C interop via its own CIR pipeline.
	if pkg.PkgPath == "C" {
		return nil, false
	}

	// Record the package before recursing into imports so cyclic graphs terminate.
	p.Packages[pkg.PkgPath] = pkg

	// Process imported packages first (post-order error reporting) so root
	// module/dependency load errors are reported instead of cascading type
	// errors in downstream importers.
	importPaths := make([]string, 0, len(pkg.Imports))
	for importPath := range pkg.Imports {
		importPaths = append(importPaths, importPath)
	}
	slices.Sort(importPaths)

	var depErr error
	depFailed := false
	for _, importPath := range importPaths {
		pkgErr, impFailed := p.addPackage(pkg.Imports[importPath])
		if pkgErr != nil {
			depErr = errors.Join(depErr, pkgErr)
		}
		if impFailed {
			depFailed = true
		}
	}
	if depFailed {
		p.failedPackages[pkg.PkgPath] = true
		return depErr, true
	}

	// Fail early by returning errors (if any).
	if len(pkg.Errors) > 0 {
		for _, pkgErr := range pkg.Errors {
			// Skip CGo errors — sigo resolves import "C" via its own CIR pipeline,
			// so the Go type-checker not finding the "C" package is expected.
			if strings.Contains(pkgErr.Msg, "could not import C") ||
				strings.Contains(pkgErr.Msg, "no metadata for C") {
				continue
			}
			pos := strings.Split(pkgErr.Pos, ":")
			if strings.Index(pkgErr.Pos, ":") == 1 {
				// This is a Windoze path. Merge the first 2 elements.
				newPos := []string{pos[0] + ":" + pos[1]}
				if len(pos) > 2 {
					pos = append(newPos, pos[2:]...)
				} else {
					pos = newPos
				}
			}

			for i := 0; i < len(pos); i++ {
				evalPkgDir, symlinkErr := filepath.EvalSymlinks(pos[i])
				if symlinkErr == nil {
					pos[i] = evalPkgDir
				}
			}

			pkgErr.Pos = strings.Join(pos, ":")
			// Report the error in cmd/compile's wording.
			pkgErr.Msg = diag.TranslateAt(pkgErr.Msg, pkgErr.Pos)
			err = errors.Join(err, pkgErr)
		}
		// Only return early if there are non-CGo errors.
		if err != nil {
			p.failedPackages[pkg.PkgPath] = true
			return err, true
		}
	}

	// Locate this package on the filesystem.
	pkgDir := pkg.Dir

	// Evaluate symbolic links.
	evalPkgDir, symlinkErr := filepath.EvalSymlinks(pkgDir)
	if symlinkErr == nil {
		pkgDir = evalPkgDir
	}

	// Tags for filename suffixes and //go:build lines in non-Go sources.
	activeTags := p.buildTagSet()
	knownTags := p.knownFileTagSet(activeTags)
	cpuTag := strings.ReplaceAll(strings.ToLower(p.Config.CpuName), "-", "_")
	variantFiles := bestVariantFiles(pkgDir, cpuTag)

	// Walk this package directory for files.
	filepath.WalkDir(pkgDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}

		if d.IsDir() && path != pkgDir {
			return fs.SkipDir
		}

		if !d.IsDir() {
			base := filepath.Base(path)
			fname := strings.TrimSuffix(base, filepath.Ext(base))
			ext := strings.ToLower(filepath.Ext(path))
			if strings.HasPrefix(fname, "isr_") || strings.HasPrefix(fname, "linker_") || strings.HasPrefix(fname, "target_") {
				// These files are named after a whole CPU variant tag, which may
				// itself contain '_' (e.g. linker_stm32h747xi_cm4.ld or linker_rp2350_riscv.ld).
				reqTag := fname[strings.IndexByte(fname, '_')+1:]
				if cpuTag != "" {
					if variantFiles[variantFileKey(fname, ext)] != reqTag {
						return nil
					}
				} else if !slices.Contains(p.Config.Tags, reqTag) {
					return nil
				}
			} else if !goodTargetFile(base, knownTags, activeTags) {
				// Named for a target that is not being built.
				return nil
			}

			if !sourceFileConstraintsOK(path, ext, activeTags) {
				return nil
			}

			// Insert into respective fileset.
			files := p.Files[ext]
			p.Files[ext] = append(files, path)
		}

		return nil
	})

	// Create type mappings.
	p.Types[pkg] = map[string]types.Type{}

	// Collect various information from this package.
	for _, file := range pkg.Syntax {
		// Parse all comments for pragma
		if pErr := p.parsePragmas(file, pkg.Types); pErr != nil {
			err = errors.Join(err, pErr)
		}

		// Collect all declared types in this package.
		for _, decl := range file.Decls {
			if decl, ok := decl.(*ast.GenDecl); ok && decl.Tok == token.TYPE {
				for _, spec := range decl.Specs {
					id := spec.(*ast.TypeSpec).Name
					p.Types[pkg][id.Name] = pkg.TypesInfo.Defs[id].Type()
				}
			}
		}
	}

	// Resolve any //go:embed directives in this package.
	if embedErr := p.resolveEmbedData(pkg); embedErr != nil {
		err = errors.Join(err, embedErr)
	}
	if err != nil {
		p.failedPackages[pkg.PkgPath] = true
	}

	return err, err != nil
}

func (p *Program) LookupType(pkgname, typename string) types.Type {
	if pkg, ok := p.Packages[pkgname]; ok {
		if _types, ok := p.Types[pkg]; ok {
			if T, ok := _types[typename]; ok {
				return T
			}
		}
	}
	return nil
}

func (p *Program) resolveEmbedData(pkg *Package) error {
	p.Symbols.mu.Lock()

	type job struct {
		symbol string
		info   *SymbolInfo
	}

	var jobs []job
	prefix := pkg.PkgPath + "."

	for symbol, info := range p.Symbols.info {
		if !strings.HasPrefix(symbol, prefix) {
			continue
		}
		if len(info.EmbedPatterns) == 0 && info.AssetPath == "" {
			continue
		}

		jobs = append(jobs, job{
			symbol: symbol,
			info:   info,
		})
	}

	p.Symbols.mu.Unlock()

	for _, j := range jobs {
		if j.info.AssetPath != "" {
			content, err := p.resolveAssetData(pkg, j.symbol, j.info)
			if err != nil {
				return err
			}
			p.EmbedContents[j.symbol] = content
			continue
		}

		content, err := p.resolveGoEmbedData(pkg, j.symbol, j.info)
		if err != nil {
			return err
		}
		p.EmbedContents[j.symbol] = content
	}

	return nil
}

func (p *Program) resolveGoEmbedData(pkg *Package, symbol string, info *SymbolInfo) ([]byte, error) {
	if len(pkg.EmbedFiles) == 0 {
		return nil, fmt.Errorf("//go:embed: pattern %v matches no files for %s", info.EmbedPatterns, symbol)
	}

	var matched []string

	for _, pattern := range info.EmbedPatterns {
		for _, f := range pkg.EmbedFiles {
			rel, err := filepath.Rel(pkg.Dir, f)
			if err != nil {
				continue
			}

			rel = filepath.ToSlash(rel)

			if ok, _ := path.Match(pattern, rel); ok {
				matched = append(matched, f)
			}
		}
	}

	if len(matched) == 0 {
		return nil, fmt.Errorf("//go:embed: pattern %v matches no files for %s", info.EmbedPatterns, symbol)
	}

	if len(matched) > 1 {
		return nil, fmt.Errorf("//go:embed: patterns match multiple files for %s; string and []byte require exactly one file", symbol)
	}

	content, err := os.ReadFile(matched[0])
	if err != nil {
		return nil, fmt.Errorf("//go:embed: cannot read %s: %w", matched[0], err)
	}

	return content, nil
}

func (p *Program) resolveAssetData(pkg *Package, symbol string, info *SymbolInfo) ([]byte, error) {
	formatInfo := asset.FormatInfo{}
	haveFormat := false

	flipY := false
	strideAlign := 4

	for _, arg := range info.AssetArgs {
		key, value, hasValue := strings.Cut(arg, ":")

		switch key {
		case "format":
			if !hasValue || value == "" {
				return nil, fmt.Errorf("//go:asset: missing format value for %s", symbol)
			}

			fi, valid := asset.Info(value)
			if !valid {
				return nil, fmt.Errorf("//go:asset: unsupported pixel format %q for %s", value, symbol)
			}

			formatInfo = fi
			haveFormat = true

		case "flipY":
			if hasValue {
				return nil, fmt.Errorf("//go:asset: flipY does not take a value for %s", symbol)
			}
			flipY = true

		case "strideAlign":
			if !hasValue || value == "" {
				return nil, fmt.Errorf("//go:asset: missing strideAlign value for %s", symbol)
			}

			n, err := strconv.Atoi(value)
			if err != nil || n < 1 {
				return nil, fmt.Errorf("//go:asset: invalid strideAlign value %q for %s", value, symbol)
			}

			strideAlign = n

		default:
			return nil, fmt.Errorf("//go:asset: unknown asset argument %q for %s", arg, symbol)
		}
	}

	if !haveFormat {
		return nil, fmt.Errorf("//go:asset: missing required format argument for %s", symbol)
	}

	assetPath := filepath.Clean(filepath.FromSlash(info.AssetPath))
	if filepath.IsAbs(assetPath) {
		return nil, fmt.Errorf("//go:asset: absolute paths are not allowed: %s", info.AssetPath)
	}

	fullPath := filepath.Join(pkg.Dir, assetPath)

	// Prevent "../../outside/package.png" from escaping the package dir.
	rel, err := filepath.Rel(pkg.Dir, fullPath)
	if err != nil {
		return nil, fmt.Errorf("//go:asset: invalid asset path %s: %w", info.AssetPath, err)
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return nil, fmt.Errorf("//go:asset: asset path escapes package directory: %s", info.AssetPath)
	}

	content, err := asset.Encode(fullPath, formatInfo, strideAlign, flipY)
	if err != nil {
		return nil, fmt.Errorf("//go:asset: cannot encode %s for %s: %w", fullPath, symbol, err)
	}

	return content, nil
}

func (p *Program) parsePragmas(file *ast.File, pkg *types.Package) error {
	// Build a map of declaration positions to their declarations for quick lookup
	declsByPos := make(map[token.Pos]ast.Decl)
	for _, decl := range file.Decls {
		declsByPos[decl.Pos()] = decl
	}

	// Also collect *ast.GoStmt and *ast.FuncLit candidates inside function
	// bodies. These can carry //sigo:stacksize N or //sigo:move pragmas.
	// Other pragmas (extern, export, linkname, etc.) attach only to top-level
	// decls and are not affected by this map.
	bodyNodesByPos := make(map[token.Pos]ast.Node)
	for _, decl := range file.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Body == nil {
			continue
		}
		ast.Inspect(fd.Body, func(n ast.Node) bool {
			switch n.(type) {
			case *ast.GoStmt, *ast.FuncLit:
				bodyNodesByPos[n.Pos()] = n
			}
			return true
		})
	}

	// Parse ownership directives attached to interface method doc comments
	// (//sigo:ro, //sigo:mut, //sigo:move, //sigo:lifetime) and remember those
	// comment groups so the top-level pass does not mis-attach them to the
	// next declaration in the file.
	consumedComments := map[*ast.CommentGroup]bool{}
	for _, decl := range file.Decls {
		genDecl, ok := decl.(*ast.GenDecl)
		if !ok || genDecl.Tok != token.TYPE {
			continue
		}
		for _, spec := range genDecl.Specs {
			ts, ok := spec.(*ast.TypeSpec)
			if !ok {
				continue
			}
			iface, ok := ts.Type.(*ast.InterfaceType)
			if !ok || iface.Methods == nil {
				continue
			}
			for _, field := range iface.Methods.List {
				if field.Doc == nil || len(field.Names) == 0 {
					continue
				}
				consumedComments[field.Doc] = true
				methodSym := qualifiedName(ts.Name.Name+"."+field.Names[0].Name, pkg)
				for _, comment := range field.Doc.List {
					if matches := lifetimeRegex.FindStringSubmatch(comment.Text); len(matches) > 0 {
						p.Symbols.GetSymbolInfo(methodSym).LifetimeSpec = strings.TrimSpace(matches[1])
						continue
					}
					if matches := pragmaRegex.FindStringSubmatch(comment.Text); len(matches) > 0 {
						parts := strings.Fields(matches[1])
						if len(parts) == 1 {
							switch parts[0] {
							case "ro", "mut", "move":
								p.Symbols.GetSymbolInfo(methodSym).ReceiverMode = parts[0]
							}
						}
					}
				}
			}
		}
	}

	var fileName string
	if p.FileSet != nil && file.Pos().IsValid() {
		fileName = p.FileSet.Position(file.Pos()).Filename
	}

	// Process each comment group
	for _, commentGroup := range file.Comments {
		if consumedComments[commentGroup] {
			continue
		}
		isFileLevel := commentGroup.End() < file.Package
		// Find the declaration immediately following this comment group
		var targetDecl ast.Decl
		var targetDeclPos token.Pos = token.NoPos

		// Find the nearest declaration after this comment
		for pos, decl := range declsByPos {
			if pos > commentGroup.End() {
				if targetDeclPos == token.NoPos || pos < targetDeclPos {
					targetDeclPos = pos
					targetDecl = decl
				}
			}
		}

		// Find the nearest body-level node (GoStmt / FuncLit) after this
		// comment, if any.
		var targetBodyNode ast.Node
		var targetBodyNodePos token.Pos = token.NoPos
		for pos, n := range bodyNodesByPos {
			if pos > commentGroup.End() {
				if targetBodyNodePos == token.NoPos || pos < targetBodyNodePos {
					targetBodyNodePos = pos
					targetBodyNode = n
				}
			}
		}

		// Body nodes win if strictly closer to the comment than any decl.
		// Decls win for ties or when no body node lies between the comment
		// and the next decl.
		bodyNodeWins := targetBodyNode != nil &&
			(targetDecl == nil || targetBodyNodePos < targetDeclPos)

		// Extract symbol name from the target declaration if found
		var symbolName string
		var recvTypeSym string
		if targetDecl != nil && !isFileLevel {
			switch decl := targetDecl.(type) {
			case *ast.FuncDecl:
				// Function declaration
				if decl.Recv != nil && len(decl.Recv.List) > 0 {
					// Method: extract receiver type (unwrap *T and generic T[A, B]).
					recvType := decl.Recv.List[0].Type
					if star, ok := recvType.(*ast.StarExpr); ok {
						recvType = star.X
					}
					switch rt := recvType.(type) {
					case *ast.IndexExpr:
						recvType = rt.X
					case *ast.IndexListExpr:
						recvType = rt.X
					}
					if ident, ok := recvType.(*ast.Ident); ok {
						recvTypeSym = qualifiedName(ident.Name, pkg)
						symbolName = qualifiedName(ident.Name+"."+decl.Name.Name, pkg)
					}
				} else {
					// Regular function
					symbolName = qualifiedName(decl.Name.Name, pkg)
				}
			case *ast.GenDecl:
				// Variable, constant, or type declaration
				if len(decl.Specs) > 0 {
					switch spec := decl.Specs[0].(type) {
					case *ast.ValueSpec:
						// Variable or constant
						if len(spec.Names) > 0 {
							symbolName = qualifiedName(spec.Names[0].Name, pkg)
						}
					case *ast.TypeSpec:
						// Type declaration
						symbolName = qualifiedName(spec.Name.Name, pkg)
					}
				}
			}
		}

		// Process each comment in the group
		for _, comment := range commentGroup.List {
			if matches := defineRegex.FindStringSubmatch(comment.Text); len(matches) > 0 {
				p.Defines[matches[1]] = matches[2]
				continue
			}

			// Standard Go CGo `//export FuncName` directive on a top-level Go function.
			if matches := cgoExportRegex.FindStringSubmatch(comment.Text); len(matches) > 0 {
				if fd, ok := targetDecl.(*ast.FuncDecl); ok && fd.Recv == nil && symbolName != "" {
					exportName := matches[1]
					info := p.Symbols.GetSymbolInfo(symbolName)
					info.Exported = true
					info.IsRequired = true
					info.LinkName = exportName
					var sig *types.Signature
					if pkg != nil {
						if fnObj, ok := pkg.Scope().Lookup(fd.Name.Name).(*types.Func); ok {
							sig, _ = fnObj.Type().(*types.Signature)
						}
					}
					pkgDir := ""
					if fileName != "" {
						pkgDir = filepath.Dir(fileName)
					}
					if p.CGoExports == nil {
						p.CGoExports = make(map[string][]CGoExportDecl)
					}
					p.CGoExports[pkgDir] = append(p.CGoExports[pkgDir], CGoExportDecl{
						ExportName: exportName,
						GoFuncName: fd.Name.Name,
						PkgDir:     pkgDir,
						Signature:  sig,
					})
				}
				continue
			}

			// Check for //sigo:lifetime directive (separate regex for comma/pipe syntax)
			if matches := lifetimeRegex.FindStringSubmatch(comment.Text); len(matches) > 0 {
				if symbolName != "" {
					info := p.Symbols.GetSymbolInfo(symbolName)
					info.LifetimeSpec = strings.TrimSpace(matches[1])
				}
				continue
			}

			// Check for //go:embed directive first (separate regex due to glob chars)
			if matches := embedRegex.FindStringSubmatch(comment.Text); len(matches) > 0 {
				if symbolName != "" {
					info := p.Symbols.GetSymbolInfo(symbolName)
					// Split on whitespace to support multiple patterns on one line
					patterns := strings.Fields(matches[1])
					info.EmbedPatterns = append(info.EmbedPatterns, patterns...)
				}
				continue
			}

			// Check for //sigo:asset directive
			if matches := assetRegex.FindStringSubmatch(comment.Text); len(matches) > 0 {
				if symbolName != "" {
					info := p.Symbols.GetSymbolInfo(symbolName)

					assetPath := matches[1]
					var args []string
					if len(matches) > 2 && matches[2] != "" {
						args = strings.Fields(matches[2])
					}

					info.AssetPath = assetPath
					info.AssetArgs = args
				}
				continue
			}

			matches := pragmaRegex.FindStringSubmatch(comment.Text)
			if len(matches) == 0 {
				continue
			}

			// Split the arguments on the space character
			parts := strings.Fields(matches[1])
			if len(parts) == 0 {
				continue
			}

			// Determine which symbol this pragma applies to
			var targetSymbol string
			count := len(parts)

			switch parts[0] {
			case "align", "extern", "interrupt", "linkname", "export", "linkage", "required":
				// These have old-style with symbol-name in parts[1]; new-style
				// with no symbol name.
				// Old-style detection: count is at the old-style maximum for the verb.
				// For these, old-style is `//sigo:verb symname extra...`, new-style is
				// `//sigo:verb extra...`.
				// Heuristic: if count >= 3, parts[1] is symbol name; else it's the arg.
				if count >= 3 {
					targetSymbol = qualifiedName(parts[1], pkg)
				}
			case "section":
				// //sigo:section .name (new)         → 2 parts, no symbol slot
				// //sigo:section symname .name (old) → 3 parts, parts[1] is symbol
				if count >= 3 {
					targetSymbol = qualifiedName(parts[1], pkg)
				}
			}

			// If new style, fall back to the symbol from the following declaration.
			if targetSymbol == "" && symbolName != "" {
				targetSymbol = symbolName
			}

			// Process the pragma
			switch parts[0] {
			case "align":
				if count == 3 {
					info := p.Symbols.GetSymbolInfo(targetSymbol)

					var err error
					info.Alignment, err = strconv.ParseInt(parts[2], 10, 64)
					if err != nil {
						return fmt.Errorf("invalid alignment value: %s", parts[2])
					}
				} else if count == 2 && targetSymbol != "" {
					// New style: //go:linkname externalname
					info := p.Symbols.GetSymbolInfo(targetSymbol)

					var err error
					info.Alignment, err = strconv.ParseInt(parts[1], 10, 64)
					if err != nil {
						return fmt.Errorf("invalid alignment value: %s", parts[1])
					}
				}
			case "extern":
				if count == 3 {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.LinkName = parts[2]
					info.ExternalLinkage = true
					if p.CGOFuncNames[parts[2]] {
						info.IsCGoFunc = true
					}
				} else if count == 2 && targetSymbol != "" {
					// New style: //go:extern linkname
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.LinkName = parts[1]
					info.ExternalLinkage = true
					if p.CGOFuncNames[parts[1]] {
						info.IsCGoFunc = true
					}
				}
			case "interrupt":
				if count == 3 {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.LinkName = parts[2]
					info.IsInterrupt = true
					info.Exported = true
					info.Attributes["nowritebarrier"] = struct{}{}
					if info.Section == "" {
						info.Section = ".text.interrupt"
					}
				} else if count == 2 && targetSymbol != "" {
					// New style: //go:interrupt linkname
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.LinkName = parts[1]
					info.IsInterrupt = true
					info.Exported = true
					info.Attributes["nowritebarrier"] = struct{}{}
					if info.Section == "" {
						info.Section = ".text.interrupt"
					}
				}
			case "textoffset":
				if count != 2 {
					return fmt.Errorf("//sigo:textoffset requires a single byte-offset argument, got %q", strings.Join(parts[1:], " "))
				}
				off, err := strconv.ParseUint(parts[1], 0, 64)
				if err != nil {
					return fmt.Errorf("invalid //sigo:textoffset value %q: %w", parts[1], err)
				}
				if !p.noBootloader() && pkg != nil {
					if pkg.Name() == "main" {
						p.mainTextOffset = &off
					} else {
						p.depTextOffsets[pkg.Path()] = off
					}
				}
			case "linkname":
				if count == 3 {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.LinkName = parts[2]
				} else if count == 2 && targetSymbol != "" {
					// New style: //go:linkname externalname
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.LinkName = parts[1]
				}
			case "export":
				if count >= 2 {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.Exported = true
					if count == 3 {
						// Old style: //sigo:export symbolName linkName
						info.LinkName = parts[2]
					} else if count == 2 {
						// New style: //sigo:export linkName (before declaration)
						// or old style: //sigo:export symbolName linkName where
						// targetSymbol was resolved from parts[1].
						// In both cases parts[1] is the desired export name.
						info.LinkName = parts[1]
					}
				} else if count == 1 && targetSymbol != "" {
					// New style: //sigo:export (uses symbol name as linkname)
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.Exported = true
				}
			case "linkage":
				if count == 3 {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.Linkage = strings.ToLower(parts[2])
				} else if count == 2 && targetSymbol != "" {
					// New style: //go:linkage weak
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.Linkage = strings.ToLower(parts[1])
				}
			case "required":
				if targetSymbol != "" {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.IsRequired = true
				} else if count >= 2 {
					// Old style with explicit symbol name
					funcName := qualifiedName(parts[1], pkg)
					info := p.Symbols.GetSymbolInfo(funcName)
					info.IsRequired = true
				}
			case "nosplit", "nowritebarrier", "inline", "noinline":
				if targetSymbol != "" {
					// New style: //go:nosplit or //go:nowritebarrier
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.Attributes[parts[0]] = struct{}{}
				} else if count > 2 {
					// Old style with explicit symbol name and attributes
					funcName := qualifiedName(parts[1], pkg)
					info := p.Symbols.GetSymbolInfo(funcName)
					info.Attributes[parts[2]] = struct{}{}
				}
			case "section":
				info := p.Symbols.GetSymbolInfo(targetSymbol)
				if count == 2 {
					info.Section = parts[1]
				} else if count >= 3 {
					info.Section = parts[2]
				}
			case "stacksize":
				if count == 2 {
					n, err := strconv.ParseUint(parts[1], 10, 64)
					if err != nil || n == 0 {
						label := targetSymbol
						if label == "" && bodyNodeWins {
							label = "<body node>"
						}
						fmt.Fprintf(os.Stderr,
							"warning: //sigo:stacksize on %s requires a positive integer, got %q\n",
							label, parts[1])
						break
					}
					if n%8 != 0 {
						n = (n + 7) &^ 7
					}
					if bodyNodeWins {
						p.NodeStackSize[targetBodyNode] = n
					} else if targetSymbol != "" {
						info := p.Symbols.GetSymbolInfo(targetSymbol)
						info.StackSize = n
					}
				}
			case "affine":
				if targetSymbol != "" {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.IsAffine = true
				}
			case "drop":
				if targetSymbol != "" {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.IsDrop = true
					info.DropType = recvTypeSym
					if recvTypeSym != "" {
						p.Symbols.GetSymbolInfo(recvTypeSym).DropMethod = targetSymbol
					}
				}
			case "ro", "mut":
				if targetSymbol != "" {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.ReceiverMode = parts[0]
				}
			case "move":
				if bodyNodeWins {
					if p.MoveClosures == nil {
						p.MoveClosures = map[ast.Node]bool{}
					}
					p.MoveClosures[targetBodyNode] = true
				} else if targetSymbol != "" {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.ReceiverMode = "move"
				}
			case "trusted":
				if !isFileLevel && targetSymbol != "" {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.IsTrusted = true
				} else {
					if fileName != "" {
						if p.TrustedFiles == nil {
							p.TrustedFiles = map[string]bool{}
						}
						p.TrustedFiles[fileName] = true
					}
					if pkg != nil {
						if p.TrustedPackages == nil {
							p.TrustedPackages = map[string]bool{}
						}
						p.TrustedPackages[pkg.Path()] = true
					}
				}
			case "safe":
				if !isFileLevel && targetSymbol != "" {
					info := p.Symbols.GetSymbolInfo(targetSymbol)
					info.IsSafe = true
				} else {
					if fileName != "" {
						if p.SafeFiles == nil {
							p.SafeFiles = map[string]bool{}
						}
						p.SafeFiles[fileName] = true
					}
					if pkg != nil {
						if p.SafePackages == nil {
							p.SafePackages = map[string]bool{}
						}
						p.SafePackages[pkg.Path()] = true
					}
				}
			}
		}
	}

	return nil
}

// scanCGoFiles walks the package directory looking for Go files that contain
// import "C". For each such file it:
//   - extracts the C preamble from the doc comment and appends it to CGoPreambles
//   - blanks out the import "C" declaration (and its preceding doc comment)
//   - rewrites every C.Name selector expression to _cgo_Name
//
// After processing all files, it injects a synthetic _cgo_sigo_generated.go
// overlay file containing type aliases and function stubs for the referenced C
// symbols, so the Go type-checker can resolve them without invoking cgo.
func (p *Program) scanCGoFiles() (map[string][]byte, error) {
	overlay := map[string][]byte{}

	// Collect directories to scan: the main package and all dependencies.
	// Deduplicate so the main package isn't scanned twice (it also appears
	// in DependencyDirs under its real package path).
	dirsToScan := make(map[string]string) // label -> directory
	dirsToScan["main"] = p.Config.PackagePath
	mainAbs, _ := filepath.Abs(p.Config.PackagePath)
	for pkgPath, dir := range p.Config.DependencyDirs {
		abs, _ := filepath.Abs(dir)
		if abs == mainAbs {
			continue
		}
		dirsToScan[pkgPath] = dir
	}

	// Phase 1: scan all directories, collect preambles and CGo names.
	// In a fixed order: the preambles are concatenated into one C file.
	var scanResults []*cgoScanResult
	for _, label := range slices.Sorted(maps.Keys(dirsToScan)) {
		dir := dirsToScan[label]
		result, err := p.scanCGoDir(dir, overlay)
		if err != nil {
			return nil, err
		}
		if result == nil {
			continue
		}

		scanResults = append(scanResults, result)

		// Aggregate preambles and function names globally.
		p.CGoPreambles = append(p.CGoPreambles, result.preambles...)
		for name := range result.nameSet {
			p.CGOFuncNames[name] = true
		}
	}

	if len(scanResults) == 0 {
		return overlay, nil
	}

	// Aggregate #cgo compiler and linker flags from all preambles.
	for _, result := range scanResults {
		for _, pre := range result.preambles {
			srcDir := ""
			if pre.GoFile != "" {
				srcDir = filepath.Dir(pre.GoFile)
			}
			expand := func(flag string) string {
				if srcDir != "" {
					flag = strings.ReplaceAll(flag, "${SRCDIR}", srcDir)
				}
				return flag
			}
			for _, flag := range pre.CFlags {
				flag = expand(flag)
				if strings.HasPrefix(flag, "-I") {
					p.CGOIncludePaths = append(p.CGOIncludePaths, flag[2:])
				} else if strings.HasPrefix(flag, "-D") {
					p.CGODefines = append(p.CGODefines, flag[2:])
				} else if flag != "" {
					p.CGOCFlags = append(p.CGOCFlags, flag)
				}
			}
			for _, flag := range pre.LDFlags {
				p.CGOLDFlags = append(p.CGOLDFlags, expand(flag))
			}
		}
	}
	extraIncludePaths := p.CGOIncludePaths
	extraDefines := p.CGODefines

	// Phase 2: combine all preambles and extract typed function signatures
	// via Clang JSON AST.
	var combinedPreamble strings.Builder
	// Prepend -D defines as #define directives.
	for _, def := range extraDefines {
		eqIdx := strings.IndexByte(def, '=')
		if eqIdx >= 0 {
			fmt.Fprintf(&combinedPreamble, "#define %s %s\n", def[:eqIdx], def[eqIdx+1:])
		} else {
			fmt.Fprintf(&combinedPreamble, "#define %s\n", def)
		}
	}
	for _, pre := range p.CGoPreambles {
		if pre.GoFile != "" {
			combinedPreamble.WriteString(FormatCLineDirective(pre.GoLine, pre.GoFile))
		}
		combinedPreamble.WriteString(pre.Text)
		combinedPreamble.WriteByte('\n')
	}

	// Build a known-types map from preamble-local typedef structs for type
	// conversion of parameters/returns that reference them.
	knownTypes := make(map[string]string)
	for _, result := range scanResults {
		for _, pre := range result.preambles {
			for _, s := range parseCStructs(pre.Text) {
				knownTypes[s.name] = "_cgo_" + s.name
			}
		}
		// Add referenced type names as opaque types so that pointer parameters
		// like "struct pbuf *" resolve to "*_cgo_pbuf" instead of unsafe.Pointer.
		for name := range result.typeNames {
			if _, exists := knownTypes[name]; !exists {
				knownTypes[name] = "_cgo_" + name
			}
		}
	}

	var astFuncs []ASTFuncDecl
	if p.Config.TargetTriplet != "" {
		includePaths := append(p.Config.IncludePaths, extraIncludePaths...)
		jsonData, err := clangJSONAST(p.Config.ClangPath, combinedPreamble.String(), p.Config.TargetTriplet, includePaths, nil)
		if err != nil {
			return nil, fmt.Errorf("clang AST dump failed: %w", err)
		}
		astFuncs, err = parseClangAST(jsonData, knownTypes)
		if err != nil {
			return nil, fmt.Errorf("parsing clang AST: %w", err)
		}
	}

	// Track static functions that need __sigo_wrap_ wrappers.
	p.CGOStaticFuncs = make(map[string]ASTFuncDecl)
	staticNames := make(map[string]bool)
	for _, fn := range astFuncs {
		if fn.IsStatic && p.CGOFuncNames[fn.Name] {
			p.CGOStaticFuncs[fn.Name] = fn
			staticNames[fn.Name] = true
		}
	}

	// Phase 3: generate per-package stub files from AST function signatures
	// and regex-parsed struct definitions from raw preamble text.
	for _, result := range scanResults {
		if len(result.cgoNames) > 0 && result.pkgName != "" {
			// Parse structs from raw preamble text (no preprocessing needed).
			var structs []cStructDecl
			for _, pre := range result.preambles {
				structs = append(structs, parseCStructs(pre.Text)...)
			}
			generated := generateCGoFileFromAST(result.pkgName, astFuncs, structs, result.cgoNames, result.typeNames, staticNames, knownTypes)
			genPath := filepath.Join(result.absDir, "cgo_sigo_generated.go")
			overlay[genPath] = []byte(generated)
		}
	}

	return overlay, nil
}

// cgoScanResult holds the results of scanning a single directory for CGo files.
type cgoScanResult struct {
	absDir    string
	pkgName   string
	cgoNames  []string
	nameSet   map[string]bool
	typeNames map[string]bool // C names used in type positions (type aliases, field types)
	preambles []CGoPreamble
}

// variantFileKey groups the isr_, linker_ and target_ files of a directory
// by kind and extension.
func variantFileKey(fname, ext string) string {
	return fname[:strings.IndexByte(fname, '_')] + ext
}

// bestVariantFiles picks, for each kind of isr_, linker_ or target_ file in
// dir, the CPU tag of the file to build for cpuTag: a file named for cpuTag
// itself, or else the one named for the longest '_'-separated prefix of it.
// So an AMP core variant such as mps2an521_cpu0 uses linker_mps2an521_cpu0.ld
// but shares isr_mps2an521.S with the other cores, while rp2350_riscv never
// takes rp2350's files when it has its own.
func bestVariantFiles(dir, cpuTag string) map[string]string {
	best := map[string]string{}
	if cpuTag == "" {
		return best
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return best
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		base := e.Name()
		fname := strings.TrimSuffix(base, filepath.Ext(base))
		if !strings.HasPrefix(fname, "isr_") && !strings.HasPrefix(fname, "linker_") && !strings.HasPrefix(fname, "target_") {
			continue
		}
		reqTag := fname[strings.IndexByte(fname, '_')+1:]
		if reqTag != cpuTag && !strings.HasPrefix(cpuTag, reqTag+"_") {
			continue
		}
		key := variantFileKey(fname, strings.ToLower(filepath.Ext(base)))
		if len(reqTag) > len(best[key]) {
			best[key] = reqTag
		}
	}
	return best
}

// buildTagSet returns the active build tags from ProgramConfig (explicit Tags
// plus GOOS and GOARCH from Environment).
func (p *Program) buildTagSet() map[string]bool {
	tags := make(map[string]bool)
	if p.Config == nil {
		return tags
	}
	for _, t := range p.Config.Tags {
		if t != "" {
			tags[t] = true
		}
	}
	for _, env := range p.Config.Environment {
		if v, ok := strings.CutPrefix(env, "GOOS="); ok && v != "" {
			tags[v] = true
		} else if v, ok := strings.CutPrefix(env, "GOARCH="); ok && v != "" {
			tags[v] = true
		}
	}
	return tags
}

// matchBuildConstraints reports whether the Go source file src satisfies its
// //go:build (or legacy // +build) constraints under activeTags.
func matchBuildConstraints(src []byte, activeTags map[string]bool) bool {
	var goBuild constraint.Expr
	var plusBuild []constraint.Expr

	inBlockComment := false
	for _, rawLine := range bytes.Split(src, []byte("\n")) {
		line := strings.TrimSpace(string(rawLine))
		if inBlockComment {
			if _, after, ok := strings.Cut(line, "*/"); ok {
				inBlockComment = false
				line = strings.TrimSpace(after)
				if line == "" {
					continue
				}
			} else {
				continue
			}
		}
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "/*") {
			rest := line[2:]
			if _, after, ok := strings.Cut(rest, "*/"); ok {
				line = strings.TrimSpace(after)
				if line == "" {
					continue
				}
			} else {
				inBlockComment = true
				continue
			}
		}
		if strings.HasPrefix(line, "//") {
			if constraint.IsGoBuild(line) {
				if expr, err := constraint.Parse(line); err == nil {
					goBuild = expr
				}
			} else if constraint.IsPlusBuild(line) {
				if expr, err := constraint.Parse(line); err == nil {
					plusBuild = append(plusBuild, expr)
				}
			}
			continue
		}
		// Reached non-comment code (e.g. package clause); constraints cannot appear after.
		break
	}

	eval := func(tag string) bool {
		return activeTags[tag]
	}

	if goBuild != nil {
		return goBuild.Eval(eval)
	}
	for _, expr := range plusBuild {
		if !expr.Eval(eval) {
			return false
		}
	}
	return true
}

// scanCGoDir scans a single directory for Go files that import "C". For each
// such file it strips the import, rewrites C.xxx to _cgo_xxx, and adds the
// modified source to overlay. Returns nil if no CGo files were found.
func (p *Program) scanCGoDir(dir string, overlay map[string][]byte) (*cgoScanResult, error) {
	absDir, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}

	// Quick check: does this directory exist?
	if _, err := os.Stat(absDir); err != nil {
		return nil, nil
	}

	activeTags := p.buildTagSet()

	result := &cgoScanResult{
		absDir:    absDir,
		nameSet:   map[string]bool{},
		typeNames: map[string]bool{},
	}
	found := false

	err = filepath.WalkDir(absDir, func(fpath string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		// Do not recurse into subdirectories — each package directory is
		// scanned independently via DependencyDirs.
		if d.IsDir() {
			if fpath != absDir {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(fpath, ".go") || strings.HasSuffix(fpath, "_test.go") {
			return nil
		}
		src, readErr := os.ReadFile(fpath)
		if readErr != nil {
			return readErr
		}
		if !bytes.Contains(src, []byte(`"C"`)) {
			return nil
		}
		if !matchBuildConstraints(src, activeTags) {
			return nil
		}

		fset := token.NewFileSet()
		f, parseErr := parser.ParseFile(fset, fpath, src, parser.ParseComments)
		if parseErr != nil {
			return nil // let packages.Load surface the real parse error
		}

		buf := make([]byte, len(src))
		copy(buf, src)
		modified := false

		// Record the package name for the generated file.
		if result.pkgName == "" && f.Name != nil {
			result.pkgName = f.Name.Name
		}

		// Step 1: blank out import "C" (and its C preamble doc comment).
		for _, decl := range f.Decls {
			gd, ok := decl.(*ast.GenDecl)
			if !ok || gd.Tok != token.IMPORT {
				continue
			}
			for _, spec := range gd.Specs {
				is, ok := spec.(*ast.ImportSpec)
				if !ok || is.Path.Value != `"C"` {
					continue
				}
				modified = true

				// Extract the preamble from the preceding doc comment.
				if gd.Doc != nil {
					docPos := fset.Position(gd.Doc.Pos())
					goLine := docPos.Line
					if strings.HasPrefix(gd.Doc.List[0].Text, "/*") {
						goLine++
					}
					goFile := docPos.Filename
					if abs, err := filepath.Abs(goFile); err == nil {
						goFile = abs
					}
					srcDir := filepath.Dir(goFile)
					cleaned, cflags, ldflags := parseCGoPragmas(gd.Doc.Text(), srcDir, p.Config.Tags)
					result.preambles = append(result.preambles, CGoPreamble{
						Text:    cleaned,
						GoFile:  goFile,
						GoLine:  goLine,
						CFlags:  cflags,
						LDFlags: ldflags,
					})
				}

				// Determine the byte range to blank out.
				var start, end int
				if len(gd.Specs) == 1 {
					if gd.Doc != nil {
						start = fset.Position(gd.Doc.Pos()).Offset
					} else {
						start = fset.Position(gd.Pos()).Offset
					}
					end = fset.Position(gd.End()).Offset
				} else {
					start = fset.Position(is.Pos()).Offset
					end = fset.Position(is.End()).Offset
				}

				for i := start; i < end && i < len(buf); i++ {
					if buf[i] != '\n' {
						buf[i] = ' '
					}
				}
			}
		}

		if !modified {
			return nil
		}

		found = true

		// Step 2: collect all C.Name selector expressions and rewrite them to
		// _cgo_Name.
		type rewrite struct {
			start, end int
			name       string
		}
		var rewrites []rewrite
		ast.Inspect(f, func(n ast.Node) bool {
			sel, ok := n.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			id, ok := sel.X.(*ast.Ident)
			if !ok || id.Name != "C" {
				return true
			}
			rewrites = append(rewrites, rewrite{
				start: fset.Position(sel.Pos()).Offset,
				end:   fset.Position(sel.End()).Offset,
				name:  sel.Sel.Name,
			})
			return true
		})

		// Detect C names used in type positions so they can be excluded from
		// the __sigo_cgo_refs function-address array (taking &type is invalid C).
		isCSelector := func(expr ast.Expr) (string, bool) {
			if star, ok := expr.(*ast.StarExpr); ok {
				expr = star.X // unwrap pointer: *C.foo → C.foo
			}
			sel, ok := expr.(*ast.SelectorExpr)
			if !ok {
				return "", false
			}
			id, ok := sel.X.(*ast.Ident)
			if !ok || id.Name != "C" {
				return "", false
			}
			return sel.Sel.Name, true
		}
		ast.Inspect(f, func(n ast.Node) bool {
			switch node := n.(type) {
			case *ast.TypeSpec:
				if name, ok := isCSelector(node.Type); ok {
					result.typeNames[name] = true
				}
			case *ast.Field:
				if name, ok := isCSelector(node.Type); ok {
					result.typeNames[name] = true
				}
			}
			return true
		})

		sort.Slice(rewrites, func(i, j int) bool {
			return rewrites[i].start > rewrites[j].start
		})

		for _, rw := range rewrites {
			replacement := []byte("_cgo_" + rw.name)
			buf = append(buf[:rw.start], append(replacement, buf[rw.end:]...)...)
			if !result.nameSet[rw.name] {
				result.nameSet[rw.name] = true
				result.cgoNames = append(result.cgoNames, rw.name)
			}
		}

		overlay[fpath] = buf
		return nil
	})
	if err != nil {
		return nil, err
	}

	if !found {
		return nil, nil
	}
	return result, nil
}
