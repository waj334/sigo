package builder

import (
	"context"
	"fmt"
	"os"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"slices"
	"sort"
	"strings"

	"golang.org/x/tools/go/packages"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/compiler/ssa"
	"pkg.si-go.dev/sigo/goir/binding/goir"
	"pkg.si-go.dev/sigo/internal/goroot"
)

// OwnershipAnalysisOptions controls builder.AnalyzeOwnership.
type OwnershipAnalysisOptions struct {
	ModuleDir    string
	PackageDir   string
	Environment  Env
	Cpu          string
	Float        string
	BuildTags    []string
	NoBootloader bool
	SafetyMode   string
	AllPackages  bool
}

// ReturnLifetimeReport maps a single return value index to the input parameter
// name(s) whose borrow it derives from.
type ReturnLifetimeReport struct {
	Index  int      `json:"index"`
	Params []string `json:"params"`
}

// LifetimeReport describes a function's explicit or inferred return lifetimes.
type LifetimeReport struct {
	Explicit bool                   `json:"explicit"`
	Disjoint bool                   `json:"disjoint"`
	Returns  []ReturnLifetimeReport `json:"returns"`
}

// ReceiverReport describes a pointer-receiver method's explicit or inferred
// mutability mode ("ro", "mut", or "move").
type ReceiverReport struct {
	Mode     string `json:"mode"`
	Explicit bool   `json:"explicit"`
}

// FuncOwnershipReport is the IDE-facing ownership contract for one function or
// method.
type FuncOwnershipReport struct {
	Symbol   string          `json:"symbol"`
	Name     string          `json:"name"`
	Package  string          `json:"package,omitempty"`
	File     string          `json:"file,omitempty"`
	Line     int             `json:"line,omitempty"`
	Column   int             `json:"column,omitempty"`
	Safe     bool            `json:"safe,omitempty"`
	Trusted  bool            `json:"trusted,omitempty"`
	DropType string          `json:"dropType,omitempty"`
	Receiver *ReceiverReport `json:"receiver,omitempty"`
	Lifetime *LifetimeReport `json:"lifetime,omitempty"`
}

// TypeOwnershipReport is the IDE-facing ownership classification for one named
// Go type.
type TypeOwnershipReport struct {
	Symbol         string `json:"symbol"`
	Name           string `json:"name"`
	Package        string `json:"package,omitempty"`
	File           string `json:"file,omitempty"`
	Line           int    `json:"line,omitempty"`
	Kind           string `json:"kind"` // "affine" or "copy"
	ExplicitAffine bool   `json:"explicitAffine,omitempty"`
	AffineReason   string `json:"affineReason,omitempty"`
	DropMethod     string `json:"dropMethod,omitempty"`
}

// OwnershipReport is the JSON document returned by `sigoc ide ownership`.
type OwnershipReport struct {
	Safety      string                `json:"safety"`
	Package     string                `json:"package,omitempty"`
	Functions   []FuncOwnershipReport `json:"functions"`
	Types       []TypeOwnershipReport `json:"types"`
	Diagnostics []goir.Diagnostic     `json:"diagnostics,omitempty"`
}

// AnalyzeOwnership parses the target package, lowers it to GoIR, runs
// BorrowCheckPass (including bottom-up lifetime and receiver-mode inference),
// and returns per-function and per-type ownership metadata without running
// LLVM lowering or linking.
func AnalyzeOwnership(ctx context.Context, opts OwnershipAnalysisOptions) (*OwnershipReport, error) {
	env := make(Env, len(opts.Environment)+2)
	for k, v := range opts.Environment {
		env[k] = v
	}

	sigoRoot := env.Value("SIGOROOT")
	origGoRoot := env.Value("GOROOT")
	goRootStaging, err := os.MkdirTemp("", "sigo-ide-goroot-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(goRootStaging)

	if err := goroot.Stage(goRootStaging, sigoRoot, origGoRoot); err != nil {
		return nil, err
	}
	env["GOROOT"] = goRootStaging

	pathMappings := map[string]string{
		goRootStaging: sigoRoot,
	}

	tags := []string{"baremetal"}
	if opts.Cpu != "" {
		tags = append(tags, strings.ReplaceAll(strings.ToLower(opts.Cpu), "-", "_"))
	}
	tags = append(tags, opts.BuildTags...)
	if opts.NoBootloader {
		tags = append(tags, "no_bootloader")
	}

	triplet := "armv7em-none-eabi"
	cpuType := "cortex-m4"
	wordSize := int64(4)
	maxAlign := int64(4)
	env["GOOS"] = "linux"
	env["GOARCH"] = "arm"
	if opts.Cpu != "" {
		if active, aErr := ResolveActiveTarget(opts.ModuleDir, opts.Environment, opts.Cpu, opts.Float, opts.BuildTags, opts.NoBootloader); aErr == nil && active != nil {
			tags = active.Tags
			if ga := GoArch(active.Arch); ga != "" {
				env["GOARCH"] = ga
			}
			if active.Metadata != nil {
				if active.Metadata.Triple != "" {
					triplet = active.Metadata.Triple
				}
				if active.Metadata.CPU != "" {
					cpuType = active.Metadata.CPU
				}
			}
		}
	} else {
		tags = append(tags, "arm", "cortexm", "thumb2")
	}

	// Deduplicate tags.
	var dedupTags []string
	for _, t := range tags {
		if t != "" && !slices.Contains(dedupTags, t) {
			dedupTags = append(dedupTags, t)
		}
	}
	tags = dedupTags

	sizes := types.StdSizes{
		WordSize: wordSize,
		MaxAlign: maxAlign,
	}

	safetyMode := strings.ToLower(strings.TrimSpace(opts.SafetyMode))
	if safetyMode == "" || safetyMode == "off" {
		// Default ownership analysis to "check" so concrete lifetimes and
		// pointer-receiver mutability are inferred for IDE hints/docs.
		safetyMode = "check"
	}

	program := ssa.NewProgram(&ssa.ProgramConfig{
		Tags:          tags,
		Environment:   env.List(),
		PackagePath:   opts.PackageDir,
		ModuleRoot:    opts.ModuleDir,
		GoRoot:        goRootStaging,
		Sizes:         &sizes,
		TargetTriplet: triplet,
		CpuName:       cpuType,
		NoBootloader:  opts.NoBootloader,
	})

	if err := program.Parse(ctx); err != nil {
		return nil, rewriteStagedGoRootError(err, goRootStaging, sigoRoot, origGoRoot)
	}

	rootPkgPath := ""
	forceEmit := map[string]bool{}
	if program.RootPackage != nil {
		rootPkgPath = program.RootPackage.PkgPath
		forceEmit[rootPkgPath] = true
	}
	if opts.AllPackages {
		for _, pkg := range program.OrderedPackages {
			forceEmit[pkg.PkgPath] = true
		}
	}

	mlirCtx := mlir.NewContext()
	defer mlirCtx.Destroy()
	goir.InitModuleTranslation(mlirCtx)
	goir.DialectHandle().RegisterDialect(mlirCtx)
	mlirCtx.LoadAllAvailableDialects()
	mlirCtx.EnableMultithreading(false)

	mlirModule := mlir.NewModule(mlir.NewUnknownLoc(mlirCtx))
	defer mlirModule.Destroy()

	ssaBuilder := ssa.NewBuilder(ssa.Config{
		NumWorkers:        1,
		Fset:              program.FileSet,
		Ctx:               mlirCtx,
		Sizes:             &sizes,
		Module:            mlirModule,
		Program:           program,
		PathMappings:      pathMappings,
		ForceEmitPackages: forceEmit,
		SafetyMode:        safetyMode,
	})

	if err := ssaBuilder.GeneratePackages(ctx, program.OrderedPackages); err != nil {
		return nil, fmt.Errorf("SSA generation failed: %w", err)
	}

	pipeline.SetSafetyMode(mlirModule, safetyMode)

	capHandle := goir.BeginDiagnosticCapture(mlirCtx)
	_ = pipeline.RunOwnershipAnalysis(mlirModule)
	diags := capHandle.End()
	rewriteDiagnosticPaths(diags, goRootStaging, sigoRoot, origGoRoot)

	rawFuncs, err := goir.ExtractOwnershipMetadata(mlirModule)
	if err != nil {
		return nil, fmt.Errorf("extracting ownership metadata: %w", err)
	}

	// Index Go AST/types signatures so we can map parameter indices back to
	// source parameter names and resolve package/function names cleanly.
	type sigMeta struct {
		name       string
		pkgPath    string
		paramNames []string
		file       string
		line       int
		col        int
	}
	sigIndex := map[string]sigMeta{}
	for _, pkg := range program.OrderedPackages {
		if pkg == nil || pkg.TypesInfo == nil {
			continue
		}
		for _, file := range pkg.Syntax {
			for _, decl := range file.Decls {
				fnDecl, ok := decl.(*ast.FuncDecl)
				if !ok || fnDecl.Name == nil {
					continue
				}
				obj, ok := pkg.TypesInfo.Defs[fnDecl.Name].(*types.Func)
				if !ok || obj == nil {
					continue
				}
				sym := ownershipFuncSymbol(pkg.PkgPath, obj)
				var paramNames []string
				sig, _ := obj.Type().(*types.Signature)
				if sig != nil {
					if recv := sig.Recv(); recv != nil {
						rn := recv.Name()
						if rn == "" {
							rn = "self"
						}
						paramNames = append(paramNames, rn)
					}
					params := sig.Params()
					for i := 0; i < params.Len(); i++ {
						pn := params.At(i).Name()
						if pn == "" {
							pn = fmt.Sprintf("param%d", i)
						}
						paramNames = append(paramNames, pn)
					}
				}
				pos := program.FileSet.Position(fnDecl.Name.Pos())
				sigIndex[sym] = sigMeta{
					name:       fnDecl.Name.Name,
					pkgPath:    pkg.PkgPath,
					paramNames: paramNames,
					file:       rewriteSinglePath(pos.Filename, goRootStaging, sigoRoot, origGoRoot),
					line:       pos.Line,
					col:        pos.Column,
				}
			}
		}
	}

	funcs := make([]FuncOwnershipReport, 0, len(rawFuncs))
	for _, rf := range rawFuncs {
		// Skip monomorphized instances unless no base exists, and skip
		// compiler-generated wrappers/init symbols.
		baseSym := rf.Symbol
		if idx := strings.Index(baseSym, "$instance_"); idx >= 0 {
			baseSym = baseSym[:idx]
		}
		if strings.HasPrefix(rf.Symbol, "_call_wrapper_") || strings.HasPrefix(rf.Symbol, "runtime.") {
			continue
		}

		sm, hasSig := sigIndex[rf.Symbol]
		if !hasSig {
			sm, hasSig = sigIndex[baseSym]
		}

		pkgPath := sm.pkgPath
		if pkgPath == "" {
			if dot := strings.IndexByte(rf.Symbol, '.'); dot > 0 {
				pkgPath = rf.Symbol[:dot]
			}
		}
		if !opts.AllPackages && rootPkgPath != "" && pkgPath != rootPkgPath {
			continue
		}

		file := rewriteSinglePath(rf.File, goRootStaging, sigoRoot, origGoRoot)
		line := rf.Line
		col := rf.Column
		if hasSig && sm.file != "" {
			file = sm.file
			line = sm.line
			col = sm.col
		}

		name := sm.name
		if name == "" {
			name = rf.Symbol
			if dot := strings.LastIndexByte(name, '.'); dot >= 0 {
				name = name[dot+1:]
			}
		}

		entry := FuncOwnershipReport{
			Symbol:   rf.Symbol,
			Name:     name,
			Package:  pkgPath,
			File:     file,
			Line:     line,
			Column:   col,
			Safe:     rf.Safe,
			Trusted:  rf.Trusted,
			DropType: rf.DropType,
		}
		if rf.Receiver != nil {
			entry.Receiver = &ReceiverReport{
				Mode:     rf.Receiver.Mode,
				Explicit: rf.Receiver.Explicit,
			}
		}
		if rf.Lifetime != nil && len(rf.Lifetime.Pairs) > 0 {
			byResult := map[int][]string{}
			var resultOrder []int
			for _, pair := range rf.Lifetime.Pairs {
				pName := fmt.Sprintf("param%d", pair.Param)
				if hasSig && pair.Param >= 0 && pair.Param < len(sm.paramNames) {
					pName = sm.paramNames[pair.Param]
				}
				if _, seen := byResult[pair.Result]; !seen {
					resultOrder = append(resultOrder, pair.Result)
				}
				if !slices.Contains(byResult[pair.Result], pName) {
					byResult[pair.Result] = append(byResult[pair.Result], pName)
				}
			}
			sort.Ints(resultOrder)
			returns := make([]ReturnLifetimeReport, 0, len(resultOrder))
			for _, rIdx := range resultOrder {
				returns = append(returns, ReturnLifetimeReport{
					Index:  rIdx,
					Params: byResult[rIdx],
				})
			}
			entry.Lifetime = &LifetimeReport{
				Explicit: rf.Lifetime.Explicit,
				Disjoint: rf.Lifetime.Disjoint,
				Returns:  returns,
			}
		}
		funcs = append(funcs, entry)
	}

	sort.Slice(funcs, func(i, j int) bool {
		if funcs[i].File != funcs[j].File {
			return funcs[i].File < funcs[j].File
		}
		if funcs[i].Line != funcs[j].Line {
			return funcs[i].Line < funcs[j].Line
		}
		return funcs[i].Symbol < funcs[j].Symbol
	})

	// Collect named type ownership metadata (affine vs copy, drop methods, and
	// transitive affine field reasons) for the analyzed package(s).
	typesOut := collectTypeOwnership(program, rootPkgPath, opts.AllPackages, goRootStaging, sigoRoot, origGoRoot)

	return &OwnershipReport{
		Safety:      safetyMode,
		Package:     rootPkgPath,
		Functions:   funcs,
		Types:       typesOut,
		Diagnostics: diags,
	}, nil
}

func ownershipFuncSymbol(pkgPath string, fn *types.Func) string {
	sig, _ := fn.Type().(*types.Signature)
	if sig != nil && sig.Recv() != nil {
		rt := sig.Recv().Type()
		if ptr, ok := rt.(*types.Pointer); ok {
			rt = ptr.Elem()
		}
		if named, ok := types.Unalias(rt).(*types.Named); ok && named.Obj() != nil {
			return pkgPath + "." + named.Obj().Name() + "." + fn.Name()
		}
	}
	return pkgPath + "." + fn.Name()
}

func collectTypeOwnership(
	program *ssa.Program,
	rootPkgPath string,
	allPackages bool,
	stagingRoot, sigoRoot, hostGoRoot string,
) []TypeOwnershipReport {
	var out []TypeOwnershipReport
	if program == nil {
		return out
	}
	for _, pkg := range program.OrderedPackages {
		if pkg == nil || pkg.TypesInfo == nil {
			continue
		}
		if !allPackages && rootPkgPath != "" && pkg.PkgPath != rootPkgPath {
			continue
		}
		for _, file := range pkg.Syntax {
			for _, decl := range file.Decls {
				gen, ok := decl.(*ast.GenDecl)
				if !ok || gen.Tok != token.TYPE {
					continue
				}
				for _, spec := range gen.Specs {
					ts, ok := spec.(*ast.TypeSpec)
					if !ok || ts.Assign.IsValid() || ts.Name == nil {
						continue
					}
					obj, ok := pkg.TypesInfo.Defs[ts.Name].(*types.TypeName)
					if !ok || obj == nil {
						continue
					}
					sym := pkg.PkgPath + "." + obj.Name()
					symInfo := program.Symbols.LookupSymbolInfo(sym)
					isAffine, reason := classifyTypeAffine(program, obj.Type(), map[types.Type]bool{})
					kind := "copy"
					if isAffine {
						kind = "affine"
					}
					pos := program.FileSet.Position(ts.Name.Pos())
					out = append(out, TypeOwnershipReport{
						Symbol:         sym,
						Name:           obj.Name(),
						Package:        pkg.PkgPath,
						File:           rewriteSinglePath(pos.Filename, stagingRoot, sigoRoot, hostGoRoot),
						Line:           pos.Line,
						Kind:           kind,
						ExplicitAffine: symInfo.IsAffine,
						AffineReason:   reason,
						DropMethod:     symInfo.DropMethod,
					})
				}
			}
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].File != out[j].File {
			return out[i].File < out[j].File
		}
		if out[i].Line != out[j].Line {
			return out[i].Line < out[j].Line
		}
		return out[i].Symbol < out[j].Symbol
	})
	return out
}

func classifyTypeAffine(program *ssa.Program, t types.Type, visited map[types.Type]bool) (bool, string) {
	if t == nil {
		return false, ""
	}
	t = types.Unalias(t)
	if visited[t] {
		return false, ""
	}
	visited[t] = true

	if named, ok := t.(*types.Named); ok {
		if obj := named.Obj(); obj != nil {
			if pkg := obj.Pkg(); pkg != nil && pkg.Path() == "mem" {
				switch obj.Name() {
				case "Box", "Slice", "Map", "Chan", "Mut", "MutSlice":
					return true, "mem." + obj.Name()
				case "Ref", "RefSlice":
					return false, ""
				}
			}
			if pkg := obj.Pkg(); pkg != nil && program != nil && program.Symbols != nil {
				sym := pkg.Path() + "." + obj.Name()
				info := program.Symbols.LookupSymbolInfo(sym)
				if info.IsAffine {
					return true, "//sigo:affine"
				}
				if info.DropMethod != "" {
					return true, "//sigo:drop (" + info.DropMethod + ")"
				}
			}
		}
		return classifyTypeAffine(program, named.Underlying(), visited)
	}

	switch u := t.(type) {
	case *types.Struct:
		for i := 0; i < u.NumFields(); i++ {
			f := u.Field(i)
			if aff, why := classifyTypeAffine(program, f.Type(), visited); aff {
				if why != "" {
					return true, fmt.Sprintf("field %s (%s)", f.Name(), why)
				}
				return true, fmt.Sprintf("field %s", f.Name())
			}
		}
	case *types.Array:
		return classifyTypeAffine(program, u.Elem(), visited)
	}
	return false, ""
}

func rewriteSinglePath(p, stagingRoot, sigoRoot, hostGoRoot string) string {
	if p == "" || stagingRoot == "" {
		return p
	}
	return rewriteStagedGoRootError(fmt.Errorf("%s", p), stagingRoot, sigoRoot, hostGoRoot).Error()
}

// unused import guard for packages
var _ = packages.NeedName
