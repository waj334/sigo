package ssa

import (
	"context"
	"fmt"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"

	"golang.org/x/tools/go/packages"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/check"
	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/goir/binding/goir"
	"pkg.si-go.dev/sigo/internal/goroot"
)

const (
	testTargetTriple   = "armv7em-none-eabihf"
	testTargetCPU      = "cortex-m7"
	testTargetFeatures = "+fpregs,+armv7e-m,+thumb2,+vfp4d16sp"
)

var defaultTestTags = []string{
	"baremetal",
	"arm",
	"cortexm",
	"cortexm7",
	"armv7m",
	"armv7em",
	"thumb",
	"fpu",
	"hardfp",
}

// stdlibEnv holds a staged SiGo GOROOT and a read-only cache of the real
// type-checked SiGo standard library packages loaded once per test process.
// Using stdlibEnv lets compiler/ssa tests compile against the real SiGo
// runtime and standard library without stubbing any library packages.
type stdlibEnv struct {
	sigoRoot     string
	hostGoRoot   string
	stageDir     string
	fset         *token.FileSet
	sizes        *types.StdSizes
	tags         []string
	envList      []string
	pkgs         map[string]*Package
	cgoFuncNames map[string]bool
	targetTriple string
	targetLayout mlir.LLVMTargetDataRef
	machine      mlir.LLVMTargetMachineRef
}

var (
	sharedEnvOnce sync.Once
	sharedEnv     *stdlibEnv
	sharedEnvErr  error
)

func getStdlibEnv() (*stdlibEnv, error) {
	sharedEnvOnce.Do(func() {
		sharedEnv, sharedEnvErr = newStdlibEnv()
	})
	return sharedEnv, sharedEnvErr
}

func cleanupStdlibEnv() {
	if sharedEnv != nil {
		sharedEnv.targetLayout.Dispose()
		sharedEnv.machine.Dispose()
		if sharedEnv.stageDir != "" {
			_ = os.RemoveAll(sharedEnv.stageDir)
		}
	}
}

func init() {
	mlir.LLVMInitializeAllTargets()
	mlir.LLVMInitializeAllTargetInfos()
	mlir.LLVMInitializeAllTargetMCs()
	mlir.LLVMInitializeAllAsmParsers()
	mlir.LLVMInitializeAllAsmPrinters()
}

func newStdlibEnv() (*stdlibEnv, error) {
	sigoRoot, err := goroot.FindSigoRoot()
	if err != nil {
		return nil, err
	}
	hostGoRoot, err := goroot.FindGoRoot()
	if err != nil {
		return nil, err
	}

	stageDir, err := os.MkdirTemp("", "sigo-ssa-goroot-*")
	if err != nil {
		return nil, fmt.Errorf("create staged goroot: %w", err)
	}
	if err := goroot.Stage(stageDir, sigoRoot, hostGoRoot); err != nil {
		_ = os.RemoveAll(stageDir)
		return nil, fmt.Errorf("stage goroot: %w", err)
	}

	stagedPkgs, err := goroot.ListStagedPackages(stageDir)
	if err != nil {
		_ = os.RemoveAll(stageDir)
		return nil, fmt.Errorf("list staged packages: %w", err)
	}

	// Build DependencyDirs for CGo scanning across the staged stdlib (e.g. fmt, net).
	depDirs := make(map[string]string, len(stagedPkgs))
	loadPatterns := make([]string, 0, len(stagedPkgs))
	for _, p := range stagedPkgs {
		// IDE-only internal packages from index.yaml or architecture-specific
		// register packages that don't apply to ARM are skipped if they fail,
		// so we load all staged packages and cache every valid one.
		depDirs[p] = filepath.Join(stageDir, "src", filepath.FromSlash(p))
		loadPatterns = append(loadPatterns, p)
	}

	var cIncludePaths []string
	sysrootInclude := filepath.Join(sigoRoot, "sysroots", "armv7em-fp", "include")
	if _, err := os.Stat(sysrootInclude); err == nil {
		cIncludePaths = append(cIncludePaths, sysrootInclude)
	}
	if out, err := exec.Command("clang", "-print-resource-dir").Output(); err == nil {
		builtinInc := filepath.Join(strings.TrimSpace(string(out)), "include")
		if _, err := os.Stat(builtinInc); err == nil {
			cIncludePaths = append(cIncludePaths, builtinInc)
		}
	}

	sizes := &types.StdSizes{
		WordSize: 4,
		MaxAlign: 4,
	}

	// Run SiGo's own CGo pre-scanner over the staged stdlib so packages like
	// fmt (which uses import "C" for snprintf) load cleanly via Overlay without
	// invoking the host cgo tool.
	scanProg := NewProgram(&ProgramConfig{
		Tags:           defaultTestTags,
		PackagePath:    filepath.Join(stageDir, "src", "runtime"),
		ModuleRoot:     filepath.Join(stageDir, "src"),
		GoRoot:         stageDir,
		Sizes:          sizes,
		DependencyDirs: depDirs,
		TargetTriplet:  testTargetTriple,
		IncludePaths:   cIncludePaths,
	})
	overlay, err := scanProg.scanCGoFiles()
	if err != nil {
		_ = os.RemoveAll(stageDir)
		return nil, fmt.Errorf("scan staged stdlib cgo: %w", err)
	}

	envList := buildStagedGoEnv(stageDir)
	fset := token.NewFileSet()
	cfg := &packages.Config{
		Mode: packages.NeedName |
			packages.NeedFiles |
			packages.NeedCompiledGoFiles |
			packages.NeedImports |
			packages.NeedDeps |
			packages.NeedModule |
			packages.NeedEmbedFiles |
			packages.NeedEmbedPatterns,
		Context: context.Background(),
		Dir:     filepath.Join(stageDir, "src"),
		Env:     envList,
		BuildFlags: []string{
			"-tags=" + strings.Join(defaultTestTags, ","),
		},
		Tests:   false,
		Overlay: overlay,
	}

	rawLoaded, err := packages.Load(cfg, loadPatterns...)
	if err != nil {
		_ = os.RemoveAll(stageDir)
		return nil, fmt.Errorf("load staged stdlib: %w", err)
	}

	clangBin := filepath.Join(sigoRoot, "bin", "clang")
	if _, err := os.Stat(clangBin); err != nil {
		clangBin = "clang"
	}
	cImp := cimport.NewImporter(cimport.Config{
		ClangPath: clangBin,
		TargetFlags: []string{
			"--target=" + testTargetTriple,
			"-mthumb",
			"-mcpu=" + testTargetCPU,
		},
		IncludePaths: cIncludePaths,
		PointerSize:  sizes.WordSize,
	})
	loaded, _ := LoadAndTypeCheckPackagesWithCImport(rawLoaded, fset, sizes, overlay, cImp)

	pkgMap := make(map[string]*Package, len(loaded)*2)
	var collect func(p *Package)
	collect = func(p *Package) {
		if p == nil || p.PkgPath == "" || p.PkgPath == "C" {
			return
		}
		if _, seen := pkgMap[p.PkgPath]; seen {
			return
		}
		if hasNonCGoErrors(p) {
			return
		}
		if p.Types == nil || p.TypesInfo == nil {
			return
		}
		pkgMap[p.PkgPath] = p
		for _, imp := range p.Imports {
			collect(imp)
		}
	}
	for _, p := range loaded {
		collect(p)
	}

	if _, ok := pkgMap["runtime"]; !ok {
		// Find why runtime failed to load for an actionable error.
		var rtErrs []string
		for _, p := range loaded {
			if p.PkgPath == "runtime" {
				for _, e := range p.Errors {
					rtErrs = append(rtErrs, e.Error())
				}
			}
		}
		_ = os.RemoveAll(stageDir)
		return nil, fmt.Errorf("staged SiGo runtime package failed to load: %s", strings.Join(rtErrs, "; "))
	}

	target, err := mlir.NewTargetFromTriple(testTargetTriple)
	if err != nil {
		_ = os.RemoveAll(stageDir)
		return nil, fmt.Errorf("create LLVM target %q: %w", testTargetTriple, err)
	}
	machine := mlir.NewTargetMachine(
		target,
		testTargetTriple,
		testTargetCPU,
		testTargetFeatures,
		mlir.LLVMCodeGenLevelNone,
		mlir.LLVMRelocStatic,
		mlir.LLVMCodeModelDefault,
	)
	layout := mlir.NewTargetDataLayout(machine)

	return &stdlibEnv{
		sigoRoot:     sigoRoot,
		hostGoRoot:   hostGoRoot,
		stageDir:     stageDir,
		fset:         fset,
		sizes:        sizes,
		tags:         defaultTestTags,
		envList:      envList,
		pkgs:         pkgMap,
		cgoFuncNames: scanProg.CGOFuncNames,
		targetTriple: testTargetTriple,
		targetLayout: layout,
		machine:      machine,
	}, nil
}

func buildStagedGoEnv(stageDir string) []string {
	overrides := map[string]string{
		"GOROOT":      stageDir,
		"GOOS":        "linux",
		"GOARCH":      "arm",
		"CGO_ENABLED": "0",
		"GO111MODULE": "off",
	}
	base := os.Environ()
	out := make([]string, 0, len(base)+len(overrides))
	for _, kv := range base {
		k, _, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		if _, skip := overrides[k]; skip {
			continue
		}
		out = append(out, kv)
	}
	for k, v := range overrides {
		out = append(out, k+"="+v)
	}
	return out
}

func hasNonCGoErrors(p *Package) bool {
	for _, e := range p.Errors {
		if strings.Contains(e.Msg, "could not import C") ||
			strings.Contains(e.Msg, "no metadata for C") {
			continue
		}
		return true
	}
	return false
}

// HasPackage reports whether pkgPath is available in the real staged SiGo
// standard library (including the compiler built-in "unsafe").
func (e *stdlibEnv) HasPackage(pkgPath string) bool {
	if pkgPath == "unsafe" {
		return true
	}
	_, ok := e.pkgs[pkgPath]
	return ok
}

// NewMLIRModule creates a fresh MLIR module configured with the target data
// layout and triple required by GoIR lowering passes.
func (e *stdlibEnv) NewMLIRModule(mlirCtx mlir.Context) mlir.Module {
	mod := mlir.NewModule(mlir.NewUnknownLoc(mlirCtx))
	goir.SetTargetDataLayout(mod, e.targetLayout)
	goir.SetTargetTriple(mod, e.targetTriple)
	pipeline.SetVerifyIR(mod)
	return mod
}

// stdlibImporter resolves imports exclusively from local test packages and
// the real staged SiGo standard library cache — never falling back to host Go's
// precompiled export data or stubs.
type stdlibImporter struct {
	env   *stdlibEnv
	local map[string]*Package
	used  map[string]*Package
}

func (i *stdlibImporter) Import(path string) (*types.Package, error) {
	return i.ImportFrom(path, "", 0)
}

func (i *stdlibImporter) ImportFrom(path, _ string, _ types.ImportMode) (*types.Package, error) {
	if path == "unsafe" {
		return types.Unsafe, nil
	}
	if pkg, ok := i.local[path]; ok {
		i.used[path] = pkg
		return pkg.Types, nil
	}
	if pkg, ok := i.env.pkgs[path]; ok {
		i.used[path] = pkg
		return pkg.Types, nil
	}
	return nil, fmt.Errorf("package %s is not in SiGo stdlib", path)
}

// checkPackageFiles parses (if needed) and type-checks a set of AST files as
// pkgPath against the real SiGo stdlib and optional local dependency packages.
func (e *stdlibEnv) checkPackageFiles(
	pkgPath string,
	files []*ast.File,
	localPkgs map[string]*Package,
	onError func(err error),
) (*Package, error) {
	imp := &stdlibImporter{
		env:   e,
		local: localPkgs,
		used:  map[string]*Package{},
	}

	info := &types.Info{
		Types:      map[ast.Expr]types.TypeAndValue{},
		Instances:  map[*ast.Ident]types.Instance{},
		Defs:       map[*ast.Ident]types.Object{},
		Uses:       map[*ast.Ident]types.Object{},
		Implicits:  map[ast.Node]types.Object{},
		Selections: map[*ast.SelectorExpr]*types.Selection{},
		Scopes:     map[ast.Node]*types.Scope{},
		InitOrder:  []*types.Initializer{},
	}

	cfg := types.Config{
		Importer: imp,
		Sizes:    e.sizes,
		Error:    onError,
	}

	tpkg, err := cfg.Check(pkgPath, e.fset, files, info)
	if err != nil {
		return nil, err
	}

	return &Package{
		ID:         pkgPath,
		Name:       tpkg.Name(),
		PkgPath:    pkgPath,
		Imports:    imp.used,
		Types:      tpkg,
		Fset:       e.fset,
		Syntax:     files,
		TypesInfo:  info,
		TypesSizes: e.sizes,
	}, nil
}

// loadLocalDir parses and type-checks a local Go package directory (such as a
// test fixture package) against the real staged SiGo stdlib.
func (e *stdlibEnv) loadLocalDir(pkgPath, dir string, localPkgs map[string]*Package) (*Package, error) {
	goFiles, err := filepath.Glob(filepath.Join(dir, "*.go"))
	if err != nil {
		return nil, err
	}
	if len(goFiles) == 0 {
		return nil, fmt.Errorf("no .go files in %s", dir)
	}
	files := make([]*ast.File, 0, len(goFiles))
	for _, f := range goFiles {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		parsed, err := parser.ParseFile(e.fset, f, nil, parser.ParseComments)
		if err != nil {
			return nil, err
		}
		files = append(files, parsed)
	}
	pkg, err := e.checkPackageFiles(pkgPath, files, localPkgs, nil)
	if err != nil {
		return nil, err
	}
	pkg.Dir = dir
	return pkg, nil
}

// buildProgram assembles a fresh *Program containing the real SiGo runtime,
// all transitive real stdlib imports, and the given test packages, running
// SiGo's extra AST checks and topological package sort.
func (e *stdlibEnv) buildProgram(testPkgs ...*Package) (*Program, error) {
	// Run SiGo's extra AST checks on the test packages.
	for _, pkg := range testPkgs {
		for _, file := range pkg.Syntax {
			if err := check.CheckAST(e.fset, pkg.Types, file, pkg.TypesInfo, e.sizes); err != nil {
				return nil, err
			}
		}
	}

	prog := NewProgram(&ProgramConfig{
		Tags:          e.tags,
		Environment:   e.envList,
		GoRoot:        e.stageDir,
		Sizes:         e.sizes,
		TargetTriplet: e.targetTriple,
	})
	prog.FileSet = e.fset

	// Copy CGo symbol names discovered in the real stdlib (e.g. fmt C helpers).
	for k, v := range e.cgoFuncNames {
		prog.CGOFuncNames[k] = v
	}

	// Always include the real SiGo runtime package.
	if err := prog.AddPackage(e.pkgs["runtime"]); err != nil {
		return nil, fmt.Errorf("add runtime package: %w", err)
	}

	for _, pkg := range testPkgs {
		if err := prog.AddPackage(pkg); err != nil {
			return nil, fmt.Errorf("add package %s: %w", pkg.PkgPath, err)
		}
		if pkg.Name == "main" {
			for _, file := range pkg.Syntax {
				for _, decl := range file.Decls {
					if fn, ok := decl.(*ast.FuncDecl); ok && fn.Name.Name == "main" && fn.Body != nil {
						prog.MainFunc = qualifiedName("main", pkg.Types)
					}
				}
			}
		}
	}

	if err := prog.computePackageOrder(); err != nil {
		return nil, fmt.Errorf("compute package order: %w", err)
	}

	return prog, nil
}
