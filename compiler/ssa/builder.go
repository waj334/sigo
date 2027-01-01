package ssa

import (
	"context"
	"fmt"
	"path/filepath"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"strings"
	"sync"
	"sync/atomic"

	"golang.org/x/exp/maps"
	"golang.org/x/exp/slices"
	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

type Config struct {
	Fset                *token.FileSet
	Ctx                 mlir.Context
	Module              mlir.Module
	Sizes               *types.StdSizes
	Program             *Program
	NumWorkers          int
	DisableUseAnalysis  bool
	ForceEmitPackages   map[string]bool
	SkipRuntimeAutoEmit bool
	SafetyMode          string // "off", "check", or "strict"
	NoDebugInfo         bool   // skip DICompileUnitAttr and go.constant_decl debug metadata when -g is false
	EmitOnlyPackage     string // if non-empty, emit only this package's ops into Module (for per-package .goir.bc caching)

	// PathMappings maps the build's temporary directories (the staged GOROOT,
	// writable module copies) to the directories they stand for, so source
	// paths in the output don't change from build to build.
	PathMappings map[string]string
}

type thunkType struct {
	t goir.FunctionType
	s *types.Signature
}

type Builder struct {
	ctx mlir.Context

	// Thread-safe structures (No async writes):
	config            Config
	program           *Program
	genericFuncs      map[string]*funcData
	compileUnitsMutex sync.Mutex
	diFiles           map[*token.File]mlir.LLVMDIFileAttr
	compileUnits      map[*token.File]mlir.LLVMDICompileUnitAttr
	symbols           mlir.SymbolTable
	declInfo          map[ast.Decl]*types.Info
	layoutConsts      map[*types.Const]bool
	namedTypeOrigin   map[*types.TypeName]types.Type

	// Thread-unsafe structures:
	funcDeclDataMutex sync.RWMutex
	funcDeclData      map[string]*funcData
	ungeneratedFuncs  map[string]*ast.FuncDecl

	typeCache           map[types.Type]mlir.TypeLike
	ptrTypeCache        map[types.Type]goir.PointerType
	namedStructCache    map[string]goir.StructType
	namedInterfaceCache map[string]goir.InterfaceType
	typeCacheMutex      sync.RWMutex
	activeDeferredPtrs  map[string]bool
	basicTypes          [32]mlir.TypeLike

	resolvedPathsMutex sync.RWMutex
	resolvedPaths      map[string]string
	locCache           [locCacheShards]locCacheShard

	valueCache      map[types.Object]Value
	valueCacheMutex sync.RWMutex

	addToModuleMutex sync.Mutex
	addToModule      map[string]mlir.Operation
	// addToModuleWeak records which addToModule entries have weak linkage, so a
	// strong definition of the same link name always replaces a weak default.
	addToModuleWeak map[string]bool

	forwardDeclarationsMutex sync.Mutex
	forwardDeclarations      map[string]mlir.Operation

	thunkMutex sync.Mutex
	thunks     map[string]struct{}
	thunkTypes map[string]thunkType

	trampolines     map[string]struct{}
	trampolineMutex sync.Mutex

	// Pending hooks keyed by *ast.FuncLit. Set by synthetic-closure callers
	// (e.g. range-over-func) so emitFuncLiteral can install body hooks even
	// when the FuncLit is consumed indirectly via emitCallArgs/emitExpr,
	// which doesn't propagate the variadic `setup` parameter.
	funcLitHooksMutex sync.Mutex
	funcLitHooks      map[*ast.FuncLit]func(*funcData)

	builtinWrapperMutex sync.Mutex
	builtinWrappers     map[string]string

	// Counter making deferred/go'd builtin call closures unique (a call site
	// in a generic function is emitted once per instance).
	builtinClosureCount atomic.Uint64

	// Misc:
	generateQueue      chan *funcData
	work               atomic.Int32
	generateQueueMutex sync.Mutex

	i1    goir.BooleanType
	si    goir.IntegerType
	si8   goir.IntegerType
	si32  goir.IntegerType
	si64  goir.IntegerType
	ui    goir.IntegerType
	ui8   goir.IntegerType
	ui32  goir.IntegerType
	ui64  goir.IntegerType
	f32   mlir.FloatType
	f64   mlir.FloatType
	c64   mlir.ComplexType
	c128  mlir.ComplexType
	ptr   goir.UnsafePointerType
	uiptr goir.IntegerType
	str   goir.StringType

	_chan      mlir.TypeLike
	_map       mlir.TypeLike
	_slice     mlir.TypeLike
	_string    mlir.TypeLike
	_interface mlir.TypeLike
	_any       mlir.TypeLike
	_func      mlir.TypeLike
	_funcPtr   mlir.TypeLike

	_asset          mlir.TypeLike
	_assetHeaderPtr mlir.TypeLike

	_noLoc     mlir.LocationLike
	_noFileLoc mlir.FileLineColLoc

	initPackageCounter map[*Package]*atomic.Uint32
}

type TypeParamMap map[any]types.Type

func (m TypeParamMap) Lookup(tp *types.TypeParam) types.Type {
	if m == nil || tp == nil {
		return nil
	}
	if t, ok := m[tp]; ok {
		return t
	}
	return m[tp.Index()]
}

func (m TypeParamMap) IndexArgs() []types.Type {
	maxIdx := -1
	for k := range m {
		if idx, ok := k.(int); ok && idx > maxIdx {
			maxIdx = idx
		}
	}
	if maxIdx < 0 {
		return nil
	}
	args := make([]types.Type, maxIdx+1)
	for k, v := range m {
		if idx, ok := k.(int); ok {
			args[idx] = v
		}
	}
	return args
}

func NewBuilder(config Config) *Builder {
	builder := &Builder{
		config:              config,
		typeCache:           map[types.Type]mlir.TypeLike{},
		ptrTypeCache:        map[types.Type]goir.PointerType{},
		namedStructCache:    map[string]goir.StructType{},
		namedInterfaceCache: map[string]goir.InterfaceType{},
		activeDeferredPtrs:  map[string]bool{},
		resolvedPaths:       map[string]string{},
		valueCache:          map[types.Object]Value{},
		layoutConsts:        map[*types.Const]bool{},
		ctx:                 config.Ctx,
		program:             config.Program,
		symbols:             mlir.NewSymbolTable(config.Module.Operation()),
		generateQueue:       make(chan *funcData),
		thunks:              map[string]struct{}{},
		thunkTypes:          map[string]thunkType{},
		genericFuncs:        map[string]*funcData{},
		builtinWrappers:     map[string]string{},
		trampolines:         map[string]struct{}{},

		ungeneratedFuncs:    map[string]*ast.FuncDecl{},
		funcDeclData:        map[string]*funcData{},
		addToModule:         map[string]mlir.Operation{},
		addToModuleWeak:     map[string]bool{},
		forwardDeclarations: map[string]mlir.Operation{},

		diFiles:            map[*token.File]mlir.LLVMDIFileAttr{},
		compileUnits:       map[*token.File]mlir.LLVMDICompileUnitAttr{},
		initPackageCounter: map[*Package]*atomic.Uint32{},
		declInfo:           map[ast.Decl]*types.Info{},
		namedTypeOrigin:    map[*types.TypeName]types.Type{},
	}
	for i := range builder.locCache {
		builder.locCache[i].m = make(map[token.Pos]mlir.FileLineColLoc, 256)
	}
	builder._noFileLoc = mlir.NewFileLineCol(config.Ctx, "<unknown>", 0, 0)
	builder._noLoc = builder._noFileLoc
	for kind := types.Bool; int(kind) < len(types.Typ) && int(kind) < len(builder.basicTypes); kind++ {
		if basic := types.Typ[kind]; basic != nil {
			t := builder.createBasicType(basic)
			builder.basicTypes[kind] = t
			if !typeHasFlags(basic, types.IsUntyped) {
				builder.typeCache[basic] = t
			}
		}
	}

	// Create all basic types up front for ease of use later.
	builder.i1 = builder.GetType(context.Background(), types.Typ[types.Bool]).(goir.BooleanType)
	builder.si = builder.GetType(context.Background(), types.Typ[types.Int]).(goir.IntegerType)
	builder.si8 = builder.GetType(context.Background(), types.Typ[types.Int8]).(goir.IntegerType)
	builder.si32 = builder.GetType(context.Background(), types.Typ[types.Int32]).(goir.IntegerType)
	builder.si64 = builder.GetType(context.Background(), types.Typ[types.Int64]).(goir.IntegerType)
	builder.ui = builder.GetType(context.Background(), types.Typ[types.Uint]).(goir.IntegerType)
	builder.ui8 = builder.GetType(context.Background(), types.Typ[types.Uint8]).(goir.IntegerType)
	builder.ui32 = builder.GetType(context.Background(), types.Typ[types.Uint32]).(goir.IntegerType)
	builder.ui64 = builder.GetType(context.Background(), types.Typ[types.Uint64]).(goir.IntegerType)
	builder.f32 = builder.GetType(context.Background(), types.Typ[types.Float32]).(mlir.FloatType)
	builder.f64 = builder.GetType(context.Background(), types.Typ[types.Float64]).(mlir.FloatType)
	builder.c64 = builder.GetType(context.Background(), types.Typ[types.Complex64]).(mlir.ComplexType)
	builder.c128 = builder.GetType(context.Background(), types.Typ[types.Complex128]).(mlir.ComplexType)
	builder.ptr = builder.GetType(context.Background(), types.Typ[types.UnsafePointer]).(goir.UnsafePointerType)
	builder.uiptr = builder.GetType(context.Background(), types.Typ[types.Uintptr]).(goir.IntegerType)
	builder.str = builder.GetType(context.Background(), types.Typ[types.String]).(goir.StringType)

	builder._func = builder.GetType(context.Background(), config.Program.LookupType("runtime", "_func"))
	builder._funcPtr = builder.GetType(context.Background(), types.NewPointer(config.Program.LookupType("runtime", "_func")))
	builder._chan = builder.GetType(context.Background(), config.Program.LookupType("runtime", "_channel"))
	builder._interface = builder.GetType(context.Background(), config.Program.LookupType("runtime", "_interface"))
	builder._map = builder.GetType(context.Background(), config.Program.LookupType("runtime", "_map"))
	builder._slice = builder.GetType(context.Background(), config.Program.LookupType("runtime", "_slice"))
	builder._string = builder.GetType(context.Background(), config.Program.LookupType("runtime", "_string"))
	builder._any = builder.GetType(context.Background(), types.NewInterfaceType(nil, nil).Complete())
	if assetGoType := config.Program.LookupType("asset", "Asset"); assetGoType != nil {
		builder._asset = builder.GetType(context.Background(), assetGoType)
		builder._assetHeaderPtr = builder.GetType(context.Background(), types.NewPointer(config.Program.LookupType("asset", "header")))
	}

	// Bind the runtime type representations to the dialect's primitive type representation.
	// NOTE: The specific type does not matter since DLTI relies on a type's type ID which is the same each variation of
	//       a specific type in MLIR.
	goir.BindRuntimeTypeToType(config.Module, goir.NewChanType(builder.i1, goir.ChanDirectionRecvOnly), builder._chan)
	goir.BindRuntimeTypeToType(config.Module, builder._any, builder._interface)
	goir.BindRuntimeTypeToType(config.Module, goir.NewMapType(builder.i1, builder.i1), builder._map)
	goir.BindRuntimeTypeToType(config.Module, goir.NewSliceType(builder.i1), builder._slice)
	goir.BindRuntimeTypeToType(config.Module, builder.str, builder._string)

	builder._noLoc = builder.unscopedLocation(0)

	// Bind dialect types to runtime types.
	typeMap := map[string]string{
		"chan":                "runtime._channel",
		"interface":           "runtime._interface",
		"map":                 "runtime._map",
		"slice":               "runtime._slice",
		"list":                "runtime._list",
		"string":              "runtime._string",
		"type":                "runtime._type",
		"func":                "runtime._func",
		"namedTypeData":       "runtime._namedTypeData",
		"methodDispatch":      "runtime._methodDispatch",
		"methodMeta":          "runtime._methodMeta",
		"interfaceData":       "runtime._interfaceData",
		"interfaceMethodData": "runtime._interfaceMethodData",
		"signatureTypeData":   "runtime._signatureTypeData",
		"arrayTypeData":       "runtime._arrayTypeData",
		"structTypeData":      "runtime._structTypeData",
		"structFieldData":     "runtime._structFieldData",
		"channelTypeData":     "runtime._channelTypeData",
		"mapTypeData":         "runtime._mapTypeData",
	}

	for k, v := range typeMap {
		Tstr := strings.Split(v, ".")
		T := config.Program.LookupType(Tstr[0], Tstr[1])
		goir.BindRuntimeType(config.Module, k, builder.GetType(context.Background(), T))
	}

	return builder
}

func (b *Builder) GeneratePackages(ctx context.Context, pkgs []*Package) error {
	// All operations should go to the module body by default.
	ctx = newContextWithCurrentBlock(ctx)
	moduleRegion := b.config.Module.Operation().Region(0)
	ctx = newContextWithRegion(ctx, moduleRegion)
	moduleBlock := b.config.Module.Body()
	setCurrentBlock(ctx, moduleBlock)

	// Create a new job queue for when functions need other functions to be generated.
	queue := newJobQueue(1024)
	ctx = context.WithValue(ctx, jobQueueKey{}, queue)

	// Map declarations to their respective type checked info.
	for _, pkg := range pkgs {
		for _, file := range pkg.Syntax {
			for _, decl := range file.Decls {
				b.declInfo[decl] = pkg.TypesInfo
			}
		}
	}

	// Pre-index constants whose values depend (directly or transitively) on
	// unsafe.Sizeof, unsafe.Alignof, or unsafe.Offsetof so neither SSA codegen
	// nor debug info uses go/types' StdSizes-folded values.
	b.indexLayoutConsts(pkgs)

	// Record named type definition origins (`type FrameRef mem.Ref[T]`) for
	// ownership and borrow-type classification.
	b.indexNamedTypeOrigins(pkgs)

	// Populate un-generated functions list first so global initializers can add work to the initial job queue.
	emitOnly := b.config.EmitOnlyPackage
	for _, pkg := range pkgs {
		isExternal := emitOnly != "" && pkg.PkgPath != emitOnly
		ctx = newContextWithInfo(ctx, pkg.TypesInfo)
		for _, file := range pkg.Syntax {
			for _, decl := range file.Decls {
				if decl, ok := decl.(*ast.FuncDecl); ok {
					obj := b.objectOf(ctx, decl.Name).(*types.Func)
					if isExternal {
						// In single-package mode, only keep generic function/method
						// templates from imported packages so call sites in EmitOnlyPackage
						// can instantiate them on demand without re-emitting imported
						// non-generic functions.
						sig, ok := baseType(obj.Type()).(*types.Signature)
						if !ok || (sig.RecvTypeParams() == nil && sig.TypeParams() == nil) {
							continue
						}
					}
					symbol := qualifiedFuncName(obj)
					if symbol == b.config.Program.MainFunc {
						symbol = "main.main"
					}

					// Is this function an intrinsic?
					if isIntrinsic(symbol) {
						// Skip intrinsic functions.
						continue
					}

					// Mark this function as un-generated.
					b.ungeneratedFuncs[symbol] = decl
				}
			}
		}
	}

	targetPkgs := pkgs
	if emitOnly != "" {
		targetPkgs = make([]*Package, 0, 1)
		for _, pkg := range pkgs {
			if pkg.PkgPath == emitOnly {
				targetPkgs = append(targetPkgs, pkg)
				break
			}
		}
	}

	// Emit constants and global variables serially.
	gvars := map[types.Object]*GlobalValue{}
	for _, pkg := range targetPkgs {
		ctx = newContextWithInfo(ctx, pkg.TypesInfo)
		for _, file := range pkg.Syntax {
			for _, decl := range file.Decls {
				switch decl := decl.(type) {
				case *ast.GenDecl:
					switch decl.Tok {
					case token.VAR:
						for _, spec := range decl.Specs {
							spec := spec.(*ast.ValueSpec)
							for _, ident := range spec.Names {
								if ident.Name == "_" {
									// Don't actually emit a global that does not have name. These are commonly used
									// to enforce a type check during parsing.
									continue
								}
								gvar := b.emitGlobalVar(ctx, ident)
								gvars[b.objectOf(ctx, ident)] = gvar
							}
						}
					default:
						b.emitDecl(ctx, decl)
					}
				}
			}
		}
	}

	// Handle global initializers.
	// NOTE: Range over the package list in dependency order so each package's
	//       InitOrder variables run first, immediately followed by that package's
	//       func init() declarations in source order, before moving to the next
	//       dependent package.
	initializedGlobals := map[*GlobalValue]struct{}{}
	initPriority := 1
	pkgInitPriority := make(map[*Package]int, len(targetPkgs))
	for _, pkg := range targetPkgs {
		pkgCtx := newContextWithInfo(ctx, pkg.TypesInfo)
		for initIdx, initializer := range pkg.TypesInfo.InitOrder {
			if len(initializer.Lhs) == 1 && initializer.Lhs[0].Name() != "_" {
				lhs := initializer.Lhs[0]
				gv := gvars[lhs]
				location := b.location(pkgCtx, lhs.Pos())

				// Initialize this global.
				err := gv.Initialize(pkgCtx, b, initPriority, func(ctx context.Context, builder *Builder) (mlir.Value, error) {
					ctx = newContextWithInfo(ctx, pkg.TypesInfo)
					rhsType := b.typeOf(ctx, initializer.Rhs)

					result := b.emitExpr(ctx, initializer.Rhs)[0]

					if rhsType != nil {
						result = b.emitAssignableValue(ctx, lhs.Type(), rhsType, result, location)
					}

					return result.AsValue(), nil
				}, location)

				if err != nil {
					return err
				}

				initializedGlobals[gv] = struct{}{}
				initPriority++
			} else {
				// Blank identifier (`var _ = expr`) or multi-LHS (`var a, b = f()`).
				// Emit a synthetic package initializer function at initPriority so
				// side effects and multi-return assignments run in exact InitOrder.
				b.emitSyntheticVarInit(pkgCtx, pkg, initializer, gvars, initIdx, initPriority)
				initPriority++
			}
		}

		// Reserve priorities for this package's func init() declarations immediately
		// after its InitOrder variables.
		pkgInitPriority[pkg] = initPriority
		for _, file := range pkg.Syntax {
			for _, decl := range file.Decls {
				if fn, ok := decl.(*ast.FuncDecl); ok && fn.Recv == nil && fn.Name.Name == "init" {
					initPriority++
				}
			}
		}
	}

	// Handle embed-initialized globals (constant data; ready before any runtime init).
	for obj, gv := range gvars {
		if _, ok := initializedGlobals[gv]; ok {
			continue
		}
		symbol := qualifiedName(obj.Name(), obj.Pkg())
		embedData, ok := b.config.Program.EmbedContents[symbol]
		if !ok {
			continue
		}
		location := b.location(ctx, obj.Pos())
		varType := obj.Type()
		info := b.config.Program.Symbols.LookupSymbolInfo(symbol)

		err := gv.Initialize(ctx, b, 0, func(ctx context.Context, b *Builder) (mlir.Value, error) {
			if len(info.AssetPath) > 0 {
				assetType := b.config.Program.LookupType("asset", "Asset")
				if assetType == nil {
					return mlir.Value{}, fmt.Errorf("asset.Asset type not found in program")
				}
				if !types.Identical(varType, assetType) {
					return mlir.Value{}, fmt.Errorf("unsupported asset variable type: %s", varType)
				}
				return b.emitAsset(ctx, embedData, b._asset, info.Section, info.Alignment, location), nil
			}

			T := b.GetStoredType(ctx, varType)
			switch t := baseType(varType).(type) {
			case *types.Basic:
				if t.Kind() == types.String {
					return b.emitConstStringInSection(ctx, string(embedData), T, info.Section, info.Alignment, location), nil
				}
			case *types.Slice:
				return b.emitEmbedSlice(ctx, embedData, T, info.Section, info.Alignment, location), nil
			}
			return mlir.Value{}, fmt.Errorf("unsupported embed variable type: %s", varType)
		}, location)

		if err != nil {
			return err
		}

		initializedGlobals[gv] = struct{}{}
	}

	// Zero initialize all other globals that are NOT externally linked.
	for obj, gv := range gvars {
		if _, ok := initializedGlobals[gv]; !ok {
			location := b.location(ctx, obj.Pos())

			// Get the symbol information.
			symbol := qualifiedName(obj.Name(), obj.Pkg())
			info := b.config.Program.Symbols.LookupSymbolInfo(symbol)

			// Is this global NOT externally linked?
			// Use ExternalLinkage (set by //sigo:extern) rather than LinkName
			// to distinguish externally provided symbols from exported symbols
			// that have a renamed link name (//sigo:export) but are still
			// defined here and need zero-initialization.
			if !info.ExternalLinkage {
				// Zero initialize the value.
				err := gv.Initialize(ctx, b, 0, func(ctx context.Context, b *Builder) (mlir.Value, error) {
					T := b.GetStoredType(ctx, obj.Type())
					zeroOp := goir.NewZeroOperation(b.ctx, T, location)
					appendOperation(ctx, zeroOp)
					return resultOf(zeroOp).AsValue(), nil
				}, location)

				if err != nil {
					return nil
				}
			}
		}
	}

	// Perform a first pass on functions to create an initial state for top-level and any of their anonymous functions.
	for _, pkg := range targetPkgs {
		ctx = newContextWithInfo(ctx, pkg.TypesInfo)
		b.emitCGoExportABIShims(ctx, pkg)
		if emitOnly != "" {
			// Emit promoted-method trampolines for all non-generic named types
			// declared in this package so the cached .goir.bc is self-contained.
			if pkgTypes := b.config.Program.Types[pkg]; pkgTypes != nil {
				typeNames := maps.Keys(pkgTypes)
				slices.Sort(typeNames)
				for _, tn := range typeNames {
					if named, ok := pkgTypes[tn].(*types.Named); ok && named.TypeParams() == nil {
						b.queueNamedTypeJobs(ctx, named)
					}
				}
			}
		}
		for _, file := range pkg.Syntax {
			for _, decl := range file.Decls {
				if decl, ok := decl.(*ast.FuncDecl); ok {
					obj := b.objectOf(ctx, decl.Name).(*types.Func)
					symbol := qualifiedFuncName(obj)
					isMain := false
					if symbol == b.config.Program.MainFunc {
						symbol = "main.main"
						isMain = true
					}

					// Is this function intrinsic?
					if isIntrinsic(symbol) {
						// Skip intrinsic functions.
						continue
					}

					symbolInfo := b.config.Program.Symbols.LookupSymbolInfo(symbol)

					isPackageInit := false
					if strings.HasSuffix(symbol, ".init") && obj.Signature().Recv() == nil {
						isPackageInit = true
					}

					// Perform use analysis.
					forceEmit := b.config.ForceEmitPackages[pkg.PkgPath] || emitOnly != ""
					if b.config.SkipRuntimeAutoEmit && !forceEmit && !isMain {
						// In test mode, defer all stdlib/runtime functions to lazy
						// on-demand emission so only functions actually referenced
						// by the test are generated.
						continue
					}
					if !b.config.DisableUseAnalysis &&
						!forceEmit &&
						!isPackageInit &&
						!symbolInfo.IsInterrupt &&
						!symbolInfo.ExternalLinkage &&
						!symbolInfo.Exported &&
						len(symbolInfo.LinkName) == 0 &&
						pkg.PkgPath != "runtime" &&
						!isMain {
						if _, ok := pkg.TypesInfo.Uses[decl.Name]; !ok {
							// Do not build this function.
							continue
						}
					}

					// Create the data for this function if it has NOT been encountered before or the incoming function
					// has a body and the previous did not (overrides the pre-declaration).
					// Package init() functions may appear multiple times in the same package.
					createData := true
					if !isPackageInit {
						existing, ok := b.funcDeclData[symbol]
						createData = !ok
						if !createData {
							if isPredeclaration(existing.decl) {
								createData = !isPredeclaration(decl)
								b.ungeneratedFuncs[symbol] = decl
							}
						}
					}

					if createData {
						data := b.addFunctionDecl(ctx, decl)
						if data == nil {
							panic("data is nil")
						}
						if isPackageInit {
							// This is a package initializer.
							counter, ok := b.initPackageCounter[pkg]
							if !ok {
								counter = &atomic.Uint32{}
								b.initPackageCounter[pkg] = counter
							}
							idx := counter.Add(1)
							data.symbol = fmt.Sprintf("%s.%d", symbol, idx)
							data.linkname = data.symbol
							data.isPackageInit = true
							data.priority = pkgInitPriority[pkg] + int(idx) - 1
						}

						// Queue this function to be generated.
						queue.push(data)
					}
				}
			}
		}
	}

	// Bound the number of worker goroutines.
	g := max(1, b.config.NumWorkers)

	// Begin consuming the queue if there are functions to generate.
	if queue.head < len(queue.jobs) {
		var activeWorkers sync.WaitGroup
		activeWorkers.Add(g)

		for c := 0; c < g; c++ {
			go func() {
				defer activeWorkers.Done()
				for {
					job := queue.pop()
					if job == nil {
						break
					}
					func() {
						defer queue.complete()
						b.emitFunc(ctx, job)
					}()
				}
			}()
		}

		// Seal initial seeding and wait for all workers (including transitive jobs) to exit.
		queue.close()
		activeWorkers.Wait()
	}

	// Sort module-level operations by symbol name.
	symbolKeys := maps.Keys(b.addToModule)
	slices.Sort(symbolKeys)

	// Add any forward declarations whose functions should be resolved at link time.
	forwardKeys := maps.Keys(b.forwardDeclarations)
	slices.Sort(forwardKeys)
	for _, linkname := range forwardKeys {
		if _, found := b.addToModule[linkname]; !found {
			b.appendToModule(b.forwardDeclarations[linkname])
		}
	}

	// Add all module-level operations to the module's body block now.
	for _, symbol := range symbolKeys {
		b.appendToModule(b.addToModule[symbol])
	}

	return nil
}

func (b *Builder) compileUnitForFile(file *token.File) (mlir.LLVMDICompileUnitAttr, bool) {
	if b.config.NoDebugInfo || file == nil {
		return mlir.LLVMDICompileUnitAttr{}, false
	}
	b.compileUnitsMutex.Lock()
	defer b.compileUnitsMutex.Unlock()
	if cu, ok := b.compileUnits[file]; ok {
		return cu, true
	}

	fname := b.resolveFilename(file.Name())
	nameAttr := mlir.NewStringAttr(b.ctx, filepath.Base(fname))
	fnameAttr := mlir.NewStringAttr(b.ctx, filepath.Dir(fname))
	diFileAttr := mlir.NewLLVMDIFileAttr(b.ctx, nameAttr, fnameAttr)
	b.diFiles[file] = diFileAttr

	idAttr := goir.NewDistinctAttr(fnameAttr)
	producerAttr := mlir.NewStringAttr(b.ctx, "SiGo")
	compileUnitAttr := mlir.NewLLVMDICompileUnitAttr(
		b.ctx,
		idAttr,
		mlir.LLVMDWARFSourceLanguageC,
		diFileAttr,
		producerAttr,
		false,
		mlir.LLVMDIEmissionKindFull,
		false,
		mlir.LLVMDINameTableKindDefault,
		b.strAttr(""),
		nil,
	)
	b.compileUnits[file] = compileUnitAttr
	return compileUnitAttr, true
}

func (b *Builder) lookUpUngeneratedJob(symbol string) *ast.FuncDecl {
	b.funcDeclDataMutex.RLock()
	defer b.funcDeclDataMutex.RUnlock()
	return b.ungeneratedFuncs[symbol]
}

func (b *Builder) queueNamedTypeJobs(ctx context.Context, T *types.Named) {
	if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(T) {
		if resolved, ok := resolveTypeInTypeMap(T, tm).(*types.Named); ok {
			T = resolved
		}
	}

	if T.TypeArgs().Len() > 0 {
		// Generic type instance — need to instantiate each method so it gets compiled.
		// Only attempt instantiation when all type args are concrete (not type parameters).
		// Inside a generic function body, the type args may still be TypeParams.
		allConcrete := true
		for i := 0; i < T.TypeArgs().Len(); i++ {
			if containsTypeParam(T.TypeArgs().At(i)) {
				allConcrete = false
				break
			}
		}

		if !allConcrete {
			return
		}

		// Build the type parameter map from the instantiation's type arguments.
		typeMap := make(TypeParamMap)
		origin := T.Origin()
		for i := 0; i < origin.TypeParams().Len(); i++ {
			typeMap[origin.TypeParams().At(i).Index()] = T.TypeArgs().At(i)
		}

		// Collect the type arguments.
		targs := make([]types.Type, T.TypeArgs().Len())
		for i := range T.TypeArgs().Len() {
			targs[i] = T.TypeArgs().At(i)
		}

		// Instantiate the generic type from its origin.
		ictx := types.NewContext()
		newType, err := types.Instantiate(ictx, origin, targs, false)
		if err != nil {
			panic(err)
		}
		instantiatedType := newType.(*types.Named)

		for i := 0; i < instantiatedType.NumMethods(); i++ {
			method := instantiatedType.Method(i)
			if method.Signature().TypeParams().Len() > 0 {
				// Generic methods have their own type parameters and are
				// instantiated at each call site.
				continue
			}
			symbol := qualifiedFuncName(method)

			if data := b.ensureGenericFunc(ctx, symbol); data != nil {
				// Create (or find existing) function instance for this type instantiation.
				b.createFuncInstance(ctx, method.Type().(*types.Signature), data, typeMap)
			}
		}
		T = instantiatedType
	} else {
		for i := 0; i < T.NumMethods(); i++ {
			// Need to generate methods for this named type in order for interfaces to function correctly.
			symbol := qualifiedFuncName(T.Method(i))
			b.queueJob(ctx, symbol)
		}
	}

	if _, ok := types.Unalias(T.Underlying()).(*types.Struct); ok {
		// Compute the spec-defined method set on *T (superset of T's).
		mset := types.NewMethodSet(types.NewPointer(T))
		for i := 0; i < mset.Len(); i++ {
			sel := mset.At(i)
			if len(sel.Index()) == 1 {
				// Directly declared on T (or *T) — already queued by the loop above.
				continue
			}
			b.createPromotedMethodTrampoline(ctx, T, sel)
		}
	}
}

func (b *Builder) ensureGenericFunc(ctx context.Context, symbol string) *funcData {
	b.funcDeclDataMutex.RLock()
	data, ok := b.genericFuncs[symbol]
	var decl *ast.FuncDecl
	if !ok {
		decl = b.ungeneratedFuncs[symbol]
	}
	b.funcDeclDataMutex.RUnlock()
	if ok {
		return data
	}
	if decl != nil {
		if added := b.addFunctionDecl(ctx, decl); added != nil {
			return added
		}
		b.funcDeclDataMutex.RLock()
		data = b.genericFuncs[symbol]
		b.funcDeclDataMutex.RUnlock()
	}
	return data
}

func (b *Builder) queueJob(ctx context.Context, symbol string) {
	if decl := b.lookUpUngeneratedJob(symbol); decl != nil {
		if job := b.addFunctionDecl(ctx, decl); job != nil {
			b.addToJobQueue(ctx, job)
		}
	}
}

func (b *Builder) addToJobQueue(ctx context.Context, data *funcData) {
	if val := ctx.Value(jobQueueKey{}); val != nil {
		queue := val.(*jobQueue)
		queue.push(data)
	}
}

func (b *Builder) addFunctionDecl(ctx context.Context, decl *ast.FuncDecl) *funcData {
	info := b.declInfo[decl]
	if info == nil {
		info = currentInfo(ctx)
	} else {
		ctx = newContextWithInfo(ctx, info)
	}

	obj := b.objectOf(ctx, decl.Name).(*types.Func)
	symbol := qualifiedFuncName(obj)
	if symbol == b.config.Program.MainFunc {
		symbol = "main.main"
	}

	signature := baseType(obj.Type()).(*types.Signature)
	symbolInfo := b.config.Program.Symbols.LookupSymbolInfo(symbol)
	actualSymbol := b.resolveSymbol(symbol)

	var methodId string
	if signature.Recv() != nil {
		methodId = obj.Id()
	}
	isGeneric := signature.RecvTypeParams() != nil || signature.TypeParams() != nil
	isInit := obj.Name() == "init" && signature.Recv() == nil

	b.funcDeclDataMutex.Lock()
	if _, ok := b.ungeneratedFuncs[symbol]; !ok && obj.Name() != "init" {
		b.funcDeclDataMutex.Unlock()
		return nil
	}

	isTrusted := symbolInfo.IsTrusted
	isSafe := symbolInfo.IsSafe
	if b.config.Program != nil {
		var declFile string
		if b.config.Fset != nil && decl.Pos().IsValid() {
			declFile = b.config.Fset.Position(decl.Pos()).Filename
		}
		var pkgPath string
		if obj.Pkg() != nil {
			pkgPath = obj.Pkg().Path()
		}
		if !isTrusted {
			if (declFile != "" && b.config.Program.TrustedFiles[declFile]) || (pkgPath != "" && b.config.Program.TrustedPackages[pkgPath]) {
				isTrusted = true
			}
		}
		if !isSafe && !isTrusted {
			if (declFile != "" && b.config.Program.SafeFiles[declFile]) || (pkgPath != "" && b.config.Program.SafePackages[pkgPath]) {
				isSafe = true
			}
		}
	}

	data := &funcData{
		symbol:         symbol,
		linkname:       actualSymbol,
		methodId:       methodId,
		funcType:       decl.Type,
		recv:           decl.Recv,
		body:           decl.Body,
		pos:            decl.Pos(),
		signature:      signature,
		isExported:     decl.Name.IsExported() || symbolInfo.Exported || symbol == "main.main",
		abiExported:    symbolInfo.Exported || len(symbolInfo.Linkage) > 0 || symbol == "main.main",
		isGeneric:      isGeneric,
		locals:         map[types.Object]Value{},
		anonymousFuncs: map[*ast.FuncLit]*funcData{},
		instances:      []*funcData{},
		typeMap:        TypeParamMap{},
		decl:           decl,
		info:           info,
		scope:          obj.Scope(),
		linkage:        symbolInfo.Linkage,
		section:        symbolInfo.Section,
		attributes:     maps.Keys(symbolInfo.Attributes),
		lifetimeSpec:   symbolInfo.LifetimeSpec,
		receiverMode:   symbolInfo.ReceiverMode,
		dropType:       symbolInfo.DropType,
		isTrusted:      isTrusted,
		isSafe:         isSafe,
		isCVarArg:      hasTrailingCgoVarArgs(signature),
	}

	if data.isGeneric {
		b.genericFuncs[data.symbol] = data
	}
	if !isInit {
		b.funcDeclData[symbol] = data
	}
	delete(b.ungeneratedFuncs, symbol)
	b.funcDeclDataMutex.Unlock()

	if !data.isGeneric {
		if data.isCVarArg {
			data.mlirType = b.createCVarArgFuncMLIRType(ctx, signature)
		} else {
			data.mlirType = b.GetType(ctx, obj.Type()).(goir.FunctionType)
		}
	}

	return data
}

func (b *Builder) emitSyntheticVarInit(
	ctx context.Context,
	pkg *Package,
	initializer *types.Initializer,
	gvars map[types.Object]*GlobalValue,
	initIdx int,
	priority int,
) {
	loc := b.location(ctx, initializer.Rhs.Pos())
	sym := fmt.Sprintf("%s.$varinit.%d", pkg.PkgPath, initIdx)
	fnType := goir.NewFunctionType(b.ctx, nil, nil, nil)

	state := mlir.NewOperationState("go.func", loc)
	region := mlir.NewRegion()
	block := mlir.NewBlock(nil, nil)
	region.AppendOwnedBlock(block)
	state.AddOwnedRegions(region)
	state.AddAttributes(
		b.namedOf("function_type", mlir.NewTypeAttr(fnType)),
		b.namedOf("sym_name", mlir.NewStringAttr(b.ctx, sym)),
		b.namedOf("sym_visibility", mlir.NewStringAttr(b.ctx, "private")),
		b.namedOf("llvm.linkage", mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageInternal)),
		b.namedOf("package_initializer", mlir.NewUnitAttr(b.ctx)),
		b.namedOf("priority", b.int32Attr(int32(priority))),
	)

	fnData := &funcData{
		symbol:         sym,
		linkname:       sym,
		mlirType:       fnType,
		signature:      types.NewSignatureType(nil, nil, nil, nil, nil, false),
		locals:         map[types.Object]Value{},
		anonymousFuncs: map[*ast.FuncLit]*funcData{},
		instances:      []*funcData{},
		typeMap:        TypeParamMap{},
		info:           pkg.TypesInfo,
		isPackageInit:  true,
		priority:       priority,
	}

	fnCtx := newContextWithInfo(ctx, pkg.TypesInfo)
	fnCtx = newContextWithFuncData(fnCtx, fnData)
	fnCtx = newContextWithRegion(fnCtx, region)
	fnCtx = newContextWithCurrentBlock(fnCtx)
	setCurrentBlock(fnCtx, block)

	vals := b.emitExpr(fnCtx, initializer.Rhs)
	rhsType := b.typeOf(fnCtx, initializer.Rhs)

	var rhsTypes []types.Type
	if tuple, ok := rhsType.(*types.Tuple); ok {
		rhsTypes = make([]types.Type, tuple.Len())
		for i := 0; i < tuple.Len(); i++ {
			rhsTypes[i] = tuple.At(i).Type()
		}
	} else if len(initializer.Lhs) == 2 && len(vals) == 2 {
		rhsTypes = []types.Type{rhsType, types.Typ[types.Bool]}
	} else {
		rhsTypes = []types.Type{rhsType}
	}

	for i, lhs := range initializer.Lhs {
		if lhs.Name() == "_" || i >= len(vals) {
			continue
		}
		gv, ok := gvars[lhs]
		if !ok {
			continue
		}
		val := vals[i]
		if i < len(rhsTypes) && rhsTypes[i] != nil {
			val = b.emitAssignableValue(fnCtx, lhs.Type(), rhsTypes[i], val, loc)
		}
		gv.Store(fnCtx, val, loc)
	}

	retOp := goir.NewReturnOperation(b.ctx, nil, loc)
	appendOperation(fnCtx, retOp)

	funcOp := state.Create()
	b.addToModuleMutex.Lock()
	b.addToModule[sym] = funcOp
	b.addToModuleMutex.Unlock()
}

func (b *Builder) objectOf(ctx context.Context, node ast.Node) types.Object {
	info := currentInfo(ctx)
	if info == nil {
		panic("info is nil")
	}

	switch node := node.(type) {
	case *ast.Ident:
		return info.ObjectOf(node)
	case *ast.IndexExpr:
		return b.objectOf(ctx, node.X)
	case *ast.IndexListExpr:
		return b.objectOf(ctx, node.X)
	case *ast.ParenExpr:
		return b.objectOf(ctx, node.X)
	case *ast.SelectorExpr:
		if selection := info.Selections[node]; selection != nil {
			return selection.Obj()
		} else {
			return b.objectOf(ctx, node.Sel)
		}
	default:
		// Look in implicits.
		return info.Implicits[node]
	}
}

func (b *Builder) typeOf(ctx context.Context, expr ast.Expr) types.Type {
	info := currentInfo(ctx)
	if info == nil {
		panic("info is nil")
	}
	return info.TypeOf(expr)
}

func (b *Builder) hasUse(ctx context.Context, ident *ast.Ident) bool {
	info := currentInfo(ctx)
	if info == nil {
		panic("info is nil")
	}

	_, ok := info.Uses[ident]
	return ok
}

func (b *Builder) setAddr(ctx context.Context, ident *ast.Ident, addr Value) {
	if ident.Obj == nil {
		panic("no object associated with the AST node could be determined")
	}

	info := currentInfo(ctx)
	if info == nil {
		panic("info is nil")
	}

	obj := info.ObjectOf(ident)
	data := currentFuncData(ctx)
	if data != nil {
		// Function-local values (e.g. per-iteration range variables) hold MLIR
		// SSA values bound to data's region and must stay in data.locals so they
		// never leak into the global valueCache. Local constants (ConstantValue)
		// re-materialize their constant on demand and can be referenced from
		// nested closures via valueCache.
		if _, isConst := addr.(ConstantValue); !isConst {
			data.mutex.Lock()
			defer data.mutex.Unlock()
			data.locals[obj] = addr
			return
		}
	}

	b.valueCacheMutex.Lock()
	defer b.valueCacheMutex.Unlock()
	b.valueCache[obj] = addr
}

func (b *Builder) addWork(job *funcData) {
	b.work.Add(1)
	go func() {
		b.generateQueue <- job
	}()
}

func (b *Builder) addSymbol(op mlir.Operation) {
	b.symbols.Insert(op)
}

func (b *Builder) lookupSymbol(symbol string) mlir.Operation {
	return b.symbols.Lookup(symbol)
}
