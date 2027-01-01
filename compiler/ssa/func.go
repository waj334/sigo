package ssa

import (
	"context"
	"fmt"
	"hash/fnv"
	"io"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"slices"
	"strconv"
	"strings"
	"sync"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

type funcData struct {
	symbol      string
	linkname    string
	methodId    string
	scope       *types.Scope
	funcType    *ast.FuncType
	mlirType    goir.FunctionType
	signature   *types.Signature
	freeVars    []*FreeVar
	contextType mlir.TypeLike
	recv        *ast.FieldList
	body        *ast.BlockStmt
	pos         token.Pos
	isGeneric   bool
	isExported  bool
	abiExported bool
	isInstance  bool
	isAnonymous bool
	linkage     string
	section     string

	isPackageInit bool
	priority      int

	mutex    sync.RWMutex
	instance int

	locals         map[types.Object]Value
	anonymousFuncs map[*ast.FuncLit]*funcData
	instances      []*funcData
	typeMap        TypeParamMap

	decl *ast.FuncDecl
	info *types.Info

	attributes []string

	// Ownership metadata carried from //sigo:* directives onto go.func attrs.
	lifetimeSpec string
	receiverMode string
	dropType     string
	isTrusted    bool
	isSafe       bool
	isCVarArg    bool
	vaSlot       mlir.Value

	// bodyContextHook, if set, runs after emitFunc has prepared the entry
	// block (params bound, captures resolved, labeled blocks created) and
	// before the body is emitted. It returns the context that is used for
	// body emission. Used by synthetic closures (e.g. range-over-func) to
	// install per-construct control-flow frames.
	bodyContextHook func(ctx context.Context) context.Context

	// bodyTailHook, if set, runs after the body has been emitted. It is
	// responsible for terminating currentBlock(ctx) if it has no terminator
	// yet — typically by branching to a closure-specific exit block. If the
	// hook leaves the current block unterminated, emitFunc falls back to
	// inserting a tail return-zero.
	bodyTailHook func(ctx context.Context)
}

type inputParam struct {
	t mlir.TypeLike
	l mlir.LocationLike
}

type inputParams []inputParam

func (i inputParams) types() []mlir.TypeLike {
	result := make([]mlir.TypeLike, 0, len(i))
	for _, i := range i {
		result = append(result, i.t)
	}
	return result
}

func (i inputParams) locations() []mlir.LocationLike {
	result := make([]mlir.LocationLike, 0, len(i))
	for _, i := range i {
		result = append(result, i.l)
	}
	return result
}

func (f *funcData) createContextStructValue(ctx context.Context, b *Builder, location mlir.LocationLike) (mlir.ValueLike, mlir.TypeLike, mlir.TypeLike) {
	// Collect the addresses of each value captured by this function.
	var values []mlir.ValueLike
	var typs []types.Type
	for _, fv := range f.freeVars {
		ptr := b.lookupValue(ctx, fv.obj).Pointer(ctx, location)
		values = append(values, ptr)
		typs = append(typs, types.NewPointer(fv.GoT))
	}
	return b.createArgumentPack(ctx, values, typs, location)
}

func (b *Builder) emitFunc(ctx context.Context, data *funcData) {
	if data.isGeneric {
		// Do not attempt to generate uninstantiated generic functions.
		return
	}

	isForwardDeclaration := data.body == nil

	var queue *jobQueue
	if val := ctx.Value(jobQueueKey{}); val != nil {
		queue = val.(*jobQueue)
	}

	// Set the current data in a fresh context.
	ctx = newContextWithFuncData(context.Background(), data)
	ctx = newContextWithInfo(ctx, data.info)
	ctx = newContextWithTypeMap(ctx, data.typeMap)

	if queue != nil {
		ctx = context.WithValue(ctx, jobQueueKey{}, queue)
	}

	// Get the location of the input function.
	loc := b.location(ctx, data.pos)

	// Fuse the location with the compile unit if applicable.
	if data.pos.IsValid() {
		if file := b.config.Fset.File(data.pos); file != nil {
			if compileUnitAttr, ok := b.compileUnitForFile(file); ok {
				loc = mlir.NewFusedLoc(b.ctx, []mlir.LocationLike{loc}, compileUnitAttr)
			}
		}
	}

	// The prologue (spilling parameters, the receiver and captured variables
	// to their stack slots) has line 0, as in clang: LLVM places
	// prologue_end on the first instruction with a line, so a breakpoint on
	// the function stops after the parameters are stored, not before.
	prologueLoc := mlir.LocationLike(b._noFileLoc)
	if data.pos.IsValid() {
		prologueLoc = mlir.NewFileLineCol(b.config.Ctx, b.resolveFilename(b.config.Fset.Position(data.pos).Filename), 0, 0)
	}

	// Create the function operation.
	state := mlir.NewOperationState("go.func", loc)

	argOffset := 0

	// Determine this number of inputs required to call this function.
	numInputs := data.mlirType.NumInputs()
	if data.signature.Recv() != nil {
		numInputs++
	}
	inputs := make(inputParams, numInputs)

	// Collect input information.
	if data.signature.Recv() != nil {
		// The receiver is the first parameter to this function. So, offset by 1.
		argOffset = 1
		inputs[0].t = data.mlirType.Receiver()
		inputs[0].l = b.location(ctx, data.signature.Recv().Pos())
	}

	fixedParamCount := data.signature.Params().Len()
	if data.isCVarArg && fixedParamCount > 0 {
		fixedParamCount--
	}
	for i := 0; i < fixedParamCount; i++ {
		param := data.signature.Params().At(i)
		inputs[argOffset+i].t = data.mlirType.Input(i)
		inputs[argOffset+i].l = b.location(ctx, param.Pos())
	}

	if data.isAnonymous {
		// Don't emit a local variable for the context pointer.
		argOffset = 1
	}

	// Create the region in which all blocks will be placed in.
	region := mlir.NewRegion()
	ctx = newContextWithRegion(ctx, region)
	state.AddOwnedRegions(region)

	// NOTE: Forward declarations will not have any block.
	if !isForwardDeclaration {
		// Create the entry block for the current function.
		entryBlock := mlir.NewBlock(inputs.types(), inputs.locations())
		region.AppendOwnedBlock(entryBlock)

		ctx = newContextWithCurrentBlock(ctx)
		setCurrentBlock(ctx, entryBlock)

		// NOTE: The captures are part of the types.Signature object for this function.
		data.mutex.RLock()
		if len(data.freeVars) > 0 {
			// Update free variable pointers.
			ctxValue := entryBlock.Argument(0)
			for i, fv := range data.freeVars {
				// Append the freevar's alloca operation to the current block.
				resultVal, _ := fv.ptr.AsResult()
				allocaOp := resultVal.OwningOperation()
				goir.AllocaOperationSetName(allocaOp, fv.obj.Name())
				// Stored below, before the body reads it: no zeroing.
				allocaOp.SetAttributeByName("prologueInit", mlir.NewUnitAttr(b.ctx))
				appendOperation(ctx, allocaOp)

				ptrType := b.GetStoredType(ctx, types.NewPointer(fv.GoT))
				refType := b.GetStoredType(ctx, types.NewPointer(types.NewPointer(fv.GoT)))

				// GEP into the context to derive the address of the free variable.
				gepOp := goir.NewGepOperation(b.ctx,
					ctxValue, data.contextType, []int{0, i}, nil, []bool{false, false}, refType, prologueLoc)
				appendOperation(ctx, gepOp)

				// Load the address of the external local variable. The context
				// is the closure's own, never nil, so there is no nil check: its
				// branch would also keep LLVM from finding the prologue's end.
				loadOp := goir.NewLoadOperation(b.ctx, resultOf(gepOp), ptrType, prologueLoc)
				appendOperation(ctx, loadOp)
				addr := resultOf(loadOp).AsValue()

				// Store the address of the free variable at the address of the stack allocation.
				b.emitStore(ctx, addr, fv.ptr, prologueLoc)
			}

			// Function arguments start after the capture list.
			argOffset = 1
		}
		data.mutex.RUnlock()

		if data.recv != nil {
			for _, field := range data.recv.List {
				for _, name := range field.Names {
					recvVar := b.objectOf(ctx, name)
					recvVal := entryBlock.Argument(0)
					if b.bindReadOnlyParam(ctx, data, recvVar, recvVal.AsValue()) {
						continue
					}

					// Emit a local variable allocation to hold the argument value.
					addr := b.emitLocalVar(ctx, recvVar, recvVal.Type(), true)

					// Store the parameter value at the address.
					addr.Store(ctx, recvVal, prologueLoc)
				}
			}
		}

		// Initialize C-ABI va_list stack slot for functions ending in `cgo.VarArgs`.
		var vaListMLIRT mlir.TypeLike
		if data.isCVarArg {
			vaListMLIRT = b.cgoVAListMLIRType()
			allocaOp := goir.NewAllocaOperation(b.ctx, goir.NewPointerType(vaListMLIRT), vaListMLIRT, 1, false, prologueLoc)
			allocaOp.SetAttributeByName("prologueInit", mlir.NewUnitAttr(b.ctx))
			appendOperation(ctx, allocaOp)
			vaSlot := resultOf(allocaOp).AsValue()
			appendOperation(ctx, goir.NewCVaStartOperation(b.ctx, vaSlot, prologueLoc))
			data.vaSlot = vaSlot
		}

		// Handle function parameter values.
		if data.signature.Params().Len() > 0 {
			arg := argOffset
			paramIdx := 0
			for _, field := range data.funcType.Params.List {
				if len(field.Names) == 0 {
					if !data.isCVarArg || paramIdx < fixedParamCount {
						arg++
					}
					paramIdx++
					continue
				}
				for _, name := range field.Names {
					argVar := b.objectOf(ctx, name)
					if data.isCVarArg && paramIdx == fixedParamCount {
						if argVar != nil && name.Name != "_" {
							data.locals[argVar] = &LocalValue{
								ptr: data.vaSlot,
								T:   vaListMLIRT,
								b:   b,
								obj: argVar,
							}
						}
						paramIdx++
						continue
					}
					argVal := entryBlock.Argument(arg)
					arg++
					paramIdx++
					if b.bindReadOnlyParam(ctx, data, argVar, argVal.AsValue()) {
						continue
					}

					// Emit a local variable allocation to hold the argument value.
					addr := b.emitLocalVar(ctx, argVar, b.GetStoredType(ctx, argVar.Type()), true)

					// Store the parameter value at the address.
					addr.Store(ctx, argVal, prologueLoc)
				}
			}
		}

		// Handle named results.
		if data.funcType.Results != nil {
			resultIdx := 0
			for _, field := range data.funcType.Results.List {
				if len(field.Names) == 0 {
					resultIdx++
					continue
				}
				for _, name := range field.Names {
					resultVar := b.objectOf(ctx, name)
					lv := b.emitLocalVar(ctx, resultVar, b.GetStoredType(ctx, resultVar.Type()), false)
					if name.Name != "_" {
						if res, ok := lv.ptr.AsValue().AsResult(); ok {
							res.OwningOperation().SetAttributeByName("go.named_return_index", b.int32Attr(int32(resultIdx)))
						}
					}
					resultIdx++
				}
			}
		}

		// Create all labeled blocks before emitting the body since some statements might need to be able to look them
		// up later. The ast.LabeledStmt will actually append them to the current region at the appropriate time.
		labeledBlocks := map[string]mlir.Block{}
		ast.Inspect(data.body, func(node ast.Node) bool {
			if _, isFuncLit := node.(*ast.FuncLit); isFuncLit {
				return false
			}
			if stmt, ok := node.(*ast.LabeledStmt); ok {
				if stmt.Label.Name == "_" {
					return true
				}
				labeledBlock := mlir.NewBlock(nil, nil)
				labeledBlocks[stmt.Label.Name] = labeledBlock

				// Append the block now.
				appendBlock(ctx, labeledBlock)
			}
			return true
		})
		ctx = newContextWithLabeledBlocks(ctx, labeledBlocks)

		if data.bodyContextHook != nil {
			ctx = data.bodyContextHook(ctx)
		}

		// Fill the function body.
		b.emitBlock(ctx, data.body)

		if data.bodyTailHook != nil {
			data.bodyTailHook(ctx)
		}

		// Assume that the current block is the "last" logical block in the function.
		lastBlock := currentBlock(ctx)

		if !blockHasTerminator(lastBlock) {
			// Control flow fell off the end of the function block. Insert tail operations.
			// TODO: Run defers.

			endLocation := b.location(ctx, data.body.End())
			zeroValues := make([]mlir.ValueLike, 0, data.signature.Results().Len())
			for i := 0; i < data.signature.Results().Len(); i++ {
				result := data.signature.Results().At(i)
				value := b.emitZeroValue(ctx, result.Type(), endLocation)
				zeroValues = append(zeroValues, value)
			}

			if !data.vaSlot.IsNull() {
				appendOperation(ctx, goir.NewCVaEndOperation(b.ctx, data.vaSlot, endLocation))
			}

			returnOp := goir.NewReturnOperation(b.ctx, zeroValues, endLocation)
			appendOperation(ctx, returnOp)
		}
	}

	visibility := "public"
	if !data.isExported || isForwardDeclaration {
		// NOTE: Forward declarations MUST be private.
		visibility = "private"
	}

	// Set the linkage type.
	linkage := "external"
	if len(data.linkage) > 0 {
		linkage = data.linkage
	}

	var linkageAttr mlir.LLVMLinkageAttr
	switch linkage {
	case "appending":
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageAppending)
	case "available_externally":
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageAvailableExternally)
	case "common":
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageCommon)
	case "external":
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageExternal)
	case "extern_weak":
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageExternWeak)
	case "internal":
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageInternal)
	case "linkonce":
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageLinkonce)
	case "linkonce_odr":
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageLinkonceODR)
	case "weak":
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageWeak)
	case "weak_odr":
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageWeakODR)
	default:
		linkageAttr = mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageExternal)
	}

	state.AddAttributes(
		b.namedOf("function_type", mlir.NewTypeAttr(data.mlirType)),
		b.namedOf("sym_name", mlir.NewStringAttr(b.config.Ctx, data.linkname)),
		b.namedOf("sym_visibility", mlir.NewStringAttr(b.config.Ctx, visibility)),
		b.namedOf("llvm.linkage", linkageAttr),
	)
	if data.abiExported {
		state.AddAttributes(b.namedOf("go.exported", mlir.NewUnitAttr(b.ctx)))
	}
	if data.isCVarArg {
		state.AddAttributes(b.namedOf("go.cvararg", mlir.NewUnitAttr(b.ctx)))
	}

	if data.signature != nil && data.signature.Recv() != nil {
		recvGoType := resolveType(ctx, data.signature.Recv().Type())
		if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(recvGoType) {
			recvGoType = resolveTypeInTypeMap(recvGoType, tm)
		}
		var origRecv mlir.TypeLike
		if ptrGo, isPtr := types.Unalias(recvGoType).(*types.Pointer); isPtr {
			origRecv = goir.NewPointerType(b.GetType(ctx, ptrGo.Elem()))
		} else {
			origRecv = b.GetType(ctx, recvGoType)
		}
		var origInputs, origResults []mlir.TypeLike
		for i := 0; i < data.signature.Params().Len(); i++ {
			origInputs = append(origInputs, b.GetStoredType(ctx, data.signature.Params().At(i).Type()))
		}
		for i := 0; i < data.signature.Results().Len(); i++ {
			origResults = append(origResults, b.GetStoredType(ctx, data.signature.Results().At(i).Type()))
		}
		origFnT := goir.NewFunctionType(b.ctx, origRecv, origInputs, origResults)
		state.AddAttributes(b.namedOf("originalType", mlir.NewTypeAttr(origFnT)))
	}

	if len(data.methodId) > 0 {
		state.AddAttributes(b.namedOf("methodId", mlir.NewStringAttr(b.ctx, data.methodId)))
	}

	for _, attr := range data.attributes {
		state.AddAttributes(b.namedOf(attr, mlir.NewUnitAttr(b.ctx)))
	}

	if !isForwardDeclaration && len(data.section) > 0 {
		state.AddAttributes(b.namedOf("go.section", mlir.NewStringAttr(b.ctx, data.section)))
	}

	b.attachOwnershipFuncAttrs(ctx, state, data)

	if data.isPackageInit {
		state.AddAttributes(
			b.namedOf("package_initializer", mlir.NewUnitAttr(b.ctx)),
			b.namedOf("priority", b.int32Attr(int32(data.priority))),
		)
	}

	// Create the operation, but don't add it to the module yet.
	funcOp := state.Create()

	// This operation will be added later safely.
	if isForwardDeclaration {
		b.forwardDeclarationsMutex.Lock()
		b.forwardDeclarations[data.linkname] = funcOp
		b.forwardDeclarationsMutex.Unlock()
	} else {
		// Functions are generated concurrently, so a weak default and a strong
		// override of the same link name (e.g. //sigo:linkage weak in package
		// cortexm and a platform's //sigo:export) can arrive in either order.
		// The strong definition must win regardless of order.
		weak := linkage == "weak" || linkage == "weak_odr" ||
			linkage == "linkonce" || linkage == "linkonce_odr"
		b.addToModuleMutex.Lock()
		if _, exists := b.addToModule[data.linkname]; !exists || !weak || b.addToModuleWeak[data.linkname] {
			b.addToModule[data.linkname] = funcOp
			b.addToModuleWeak[data.linkname] = weak
		}
		b.addToModuleMutex.Unlock()
	}
}

// findFuncInstance searches for an existing function instance matching the given
// typeMap. Returns nil if no match is found. Uses a read lock only.
func (b *Builder) findFuncInstance(data *funcData, typeMap TypeParamMap) *funcData {
	data.mutex.RLock()
	defer data.mutex.RUnlock()
	for _, instanceData := range data.instances {
		if len(typeMap) != len(instanceData.typeMap) {
			continue
		}
		match := true
		for key, T := range typeMap {
			otherT, ok := instanceData.typeMap[key]
			if !ok || !types.Identical(T, otherT) {
				match = false
				break
			}
		}
		if match {
			return instanceData
		}
	}
	return nil
}

// instanceSuffix names an instance of generic function data by its type
// arguments. Instances are created in whatever order the parallel workers
// reach them, so a counter would name them differently from build to build.
// The caller holds data.mutex.
func (b *Builder) instanceSuffix(ctx context.Context, data *funcData, typeMap TypeParamMap) string {
	keys := make([]string, 0, len(typeMap))
	for k, T := range typeMap {
		var name string
		switch k := k.(type) {
		case int:
			name = strconv.Itoa(k)
		case *types.TypeParam:
			name = fmt.Sprintf("%s#%d", k.Obj().Name(), k.Index())
		default:
			name = fmt.Sprint(k)
		}
		keys = append(keys, name+"="+b.canonicalTypeKey(ctx, T))
	}
	slices.Sort(keys)
	hasher := fnv.New64a()
	io.WriteString(hasher, strings.Join(keys, ";"))
	suffix := fmt.Sprintf("$instance_%x", hasher.Sum64())

	// Distinct instances whose keys collide still need distinct names.
	for n := 1; ; n++ {
		taken := false
		for _, other := range data.instances {
			if other.symbol == data.symbol+suffix {
				taken = true
				break
			}
		}
		if !taken {
			return suffix
		}
		suffix = fmt.Sprintf("$instance_%x_%d", hasher.Sum64(), n)
	}
}

func (b *Builder) createFuncInstance(ctx context.Context, signature *types.Signature, data *funcData, typeMap TypeParamMap) *funcData {
	data.mutex.Lock()
	defer data.mutex.Unlock()

	// Look up an existing instantiation.
	for _, instanceData := range data.instances {
		if len(typeMap) != len(instanceData.typeMap) {
			continue
		}
		match := true
		for key, T := range typeMap {
			otherT, ok := instanceData.typeMap[key]
			if !ok || !types.Identical(T, otherT) {
				match = false
				break
			}
		}
		if match {
			return instanceData
		}
	}

	// Create the function data for this instance.
	instanceNo := len(data.instances)
	suffix := b.instanceSuffix(ctx, data, typeMap)
	instLinkage := data.linkage
	if instLinkage == "" {
		instLinkage = "linkonce_odr"
	}
	instanceData := &funcData{
		symbol:         data.symbol + suffix,
		linkname:       data.linkname + suffix,
		methodId:       data.methodId,
		locals:         map[types.Object]Value{},
		scope:          data.scope,
		funcType:       data.funcType,
		signature:      signature,
		anonymousFuncs: map[*ast.FuncLit]*funcData{},
		freeVars:       data.freeVars,
		recv:           data.recv,
		body:           data.body,
		pos:            data.pos,
		typeMap:        typeMap,
		isExported:     data.isExported,
		isInstance:     true,
		instance:       instanceNo,
		info:           data.info,
		linkage:        instLinkage,
		section:        data.section,
		attributes:     data.attributes,
		lifetimeSpec:   data.lifetimeSpec,
		receiverMode:   data.receiverMode,
		dropType:       data.dropType,
		isTrusted:      data.isTrusted,
		isSafe:         data.isSafe,
	}

	// Create the instantiated function type.
	instanceData.mlirType = b.GetType(newContextWithTypeMap(ctx, typeMap), signature).(goir.FunctionType)

	// Emit the instance.
	b.addToJobQueue(ctx, instanceData)

	// Cache this instantiation and return the data.
	data.instances = append(data.instances, instanceData)
	return instanceData
}

func (b *Builder) createFunctionValue(ctx context.Context, fn mlir.ValueLike, args mlir.ValueLike, stackSize int64, location mlir.LocationLike) mlir.Value {
	// Examine the input function value.
	fnT := fn.Type()
	if ptrT, ok := goir.AsPointerType(fnT); ok {
		elementT := ptrT.ElementType()
		if !elementT.IsNull() && goir.TypeIsAFunctionType(elementT) {
			// Cast to an opaque pointer.
			fn = b.bitcastTo(ctx, fn, b.ptr, location)
		}
	} else {
		panic("function value is not a pointer")
	}

	// Create the function value.
	zeroOp := goir.NewZeroOperation(b.ctx, b._func, location)
	appendOperation(ctx, zeroOp)

	// Insert the function pointer.
	insertOp := goir.NewInsertOperation(b.ctx, 0, fn, resultOf(zeroOp), b._func, location)
	appendOperation(ctx, insertOp)

	if args != nil && !args.IsNull() {
		if ptrT, ok := goir.AsPointerType(args.Type()); ok && !ptrT.ElementType().IsNull() {
			args = b.bitcastTo(ctx, args, b.ptr, location)
		}

		// Insert the argument pack pointer value.
		insertOp = goir.NewInsertOperation(b.ctx, 1, args, resultOf(insertOp), b._func, location)
		appendOperation(ctx, insertOp)
	}

	if stackSize > 0 {
		// Emit a constant value representing the stack size value.
		stackSizeValue := b.emitConstInt(ctx, stackSize, b.uiptr, location)

		// Insert the stack size value at field index 2
		// (runtime._func is { f, args, stackSize }).
		insertOp = goir.NewInsertOperation(b.ctx, 2, stackSizeValue, resultOf(insertOp), b._func, location)
		appendOperation(ctx, insertOp)
	}

	// Return the struct value.
	return resultOf(insertOp).AsValue()
}

// getOrCreateClosureShim emits and caches a closure shim for a regular Go function
// referenced as a value. The shim's signature prepends an unsafe.Pointer context
// parameter; the body discards the context and forwards the remaining arguments to
// the original function. It exists because every callee reached through a runtime._func
// value receives the closure context as input 0 (see CallPass.processCallOp), and
// non-closure functions wouldn't otherwise have a slot for it — the prepended context
// would shift their real parameters by one register.
//
// Returns the shim's symbol and a *types.Signature describing the shim itself.
func (b *Builder) getOrCreateClosureShim(ctx context.Context, calleeSymbol string, signature *types.Signature) (string, *types.Signature) {
	shimSymbol := calleeSymbol + "$shim"

	b.thunkMutex.Lock()
	defer b.thunkMutex.Unlock()

	if t, ok := b.thunkTypes[shimSymbol]; ok {
		return shimSymbol, t.s
	}

	// Build the synthetic Go signature: (ctx unsafe.Pointer, ...origParams) -> origResults.
	paramVars := make([]*types.Var, signature.Params().Len()+1)
	paramVars[0] = types.NewVar(token.NoPos, nil, "ctx", types.Typ[types.UnsafePointer])
	for i := 0; i < signature.Params().Len(); i++ {
		p := signature.Params().At(i)
		paramVars[i+1] = types.NewVar(token.NoPos, nil, fmt.Sprintf("arg$%d", i), p.Type())
	}

	resultVars := make([]*types.Var, signature.Results().Len())
	for i := 0; i < signature.Results().Len(); i++ {
		r := signature.Results().At(i)
		resultVars[i] = types.NewVar(token.NoPos, nil, fmt.Sprintf("result$%d", i), r.Type())
	}

	shimSig := types.NewSignatureType(nil, nil, nil,
		types.NewTuple(paramVars...), types.NewTuple(resultVars...), signature.Variadic())

	// Build MLIR types for the shim's parameters/results.
	paramTypes := make([]mlir.TypeLike, len(paramVars))
	paramLocs := make([]mlir.LocationLike, len(paramVars))
	for i, p := range paramVars {
		paramTypes[i] = b.GetStoredType(ctx, p.Type())
		paramLocs[i] = b._noLoc
	}

	resultTypes := make([]mlir.TypeLike, len(resultVars))
	for i, r := range resultVars {
		resultTypes[i] = b.GetStoredType(ctx, r.Type())
	}

	// Build the shim function body.
	region := mlir.NewRegion()
	shimCtx := newContextWithRegion(ctx, region)
	shimCtx = newContextWithCurrentBlock(shimCtx)

	entryBlock := mlir.NewBlock(paramTypes, paramLocs)
	region.AppendOwnedBlock(entryBlock)
	buildBlock(shimCtx, entryBlock, func() {
		// Forward arguments 1..N to the original function (discard arg 0, the context).
		forwardArgs := make([]mlir.ValueLike, 0, entryBlock.NumArguments()-1)
		for i := 1; i < entryBlock.NumArguments(); i++ {
			forwardArgs = append(forwardArgs, entryBlock.Argument(i))
		}

		callOp := goir.NewCallOperation(b.ctx, calleeSymbol, resultTypes, forwardArgs, b._noLoc)
		appendOperation(shimCtx, callOp)

		returnOp := goir.NewReturnOperation(b.ctx, resultsOf(callOp), b._noLoc)
		appendOperation(shimCtx, returnOp)
	})

	// Create the go.func op for the shim.
	shimFuncType := goir.NewFunctionType(b.ctx, nil, paramTypes, resultTypes)
	funcOp := mlir.NewOperationState("go.func", b._noLoc).
		AddOwnedRegions(region).
		AddAttributes(
			mlir.NewNamedAttribute("function_type", mlir.NewTypeAttr(shimFuncType)),
			mlir.NewNamedAttribute("sym_name", mlir.NewStringAttr(b.config.Ctx, shimSymbol)),
			mlir.NewNamedAttribute("sym_visibility", mlir.NewStringAttr(b.config.Ctx, "private")),
			mlir.NewNamedAttribute("llvm.linkage", mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageLinkonceODR))).
		Create()

	b.addToModuleMutex.Lock()
	b.addToModule[shimSymbol] = funcOp
	b.addToModuleMutex.Unlock()

	b.thunks[shimSymbol] = struct{}{}
	b.thunkTypes[shimSymbol] = thunkType{
		t: shimFuncType,
		s: shimSig,
	}

	return shimSymbol, shimSig
}

// emitFuncReferenceValue emits a runtime._func struct value for a reference to a
// regular Go function used as a first-class value. It generates (and caches) a
// closure shim for the callee — see getOrCreateClosureShim — and returns a _func
// whose ptr field points at the shim and whose args field is nil.
func (b *Builder) emitFuncReferenceValue(ctx context.Context, calleeSymbol string, signature *types.Signature, location mlir.LocationLike) mlir.Value {
	b.queueJob(ctx, calleeSymbol)
	shimSymbol, shimSig := b.getOrCreateClosureShim(ctx, calleeSymbol, signature)
	shimPtrType := b.funcPointerOf(ctx, shimSig)
	shimAddr := b.addressOfSymbol(ctx, shimSymbol, shimPtrType, location)
	// Propagate //sigo:stacksize on the called function (if any) into the
	// _func value's stackSize field so runtime.newcoro / runtime.addGoroutine
	// can allocate the right stack when the value is used to launch a
	// goroutine or coroutine.
	stackSize := int64(b.config.Program.Symbols.LookupSymbolInfo(calleeSymbol).StackSize)
	return b.createFunctionValue(ctx, shimAddr, nil, stackSize, location)
}

func (b *Builder) createThunk2(ctx context.Context, symbol string, callee string, signature *types.Signature, argTypes []types.Type, hasReceiver bool) thunkType {
	b.queueJob(ctx, callee)

	b.thunkMutex.Lock()
	defer b.thunkMutex.Unlock()

	// Look up the thunk in the symbol table first.
	if thunk, ok := b.thunkTypes[symbol]; ok {
		return thunk
	}

	// Create the argument struct type.
	vars := make([]*types.Var, len(argTypes))
	for i := range argTypes {
		vars[i] = types.NewVar(token.NoPos, nil, fmt.Sprintf("arg$%d", i), argTypes[i])
	}

	argsT := types.NewStruct(vars, nil)
	argsPtrT := types.NewPointer(argsT)
	argsPtrType := b.GetStoredType(ctx, argsPtrT)

	nArgs := len(argTypes)
	if hasReceiver {
		// Exclude the receiver from the count
		nArgs--
	}

	// Any argument excluded from the argument pack MUST be passed to the resulting thunk directly.
	paramTypes := []mlir.TypeLike{argsPtrType}
	paramVars := []*types.Var{types.NewVar(token.NoPos, nil, "param$0", argsPtrT)}
	for i := nArgs; i < signature.Params().Len(); i++ {
		paramT := signature.Params().At(i).Type()
		paramTypes = append(paramTypes, b.GetStoredType(ctx, paramT))
		paramVars = append(paramVars, types.NewVar(token.NoPos, nil, fmt.Sprintf("param$%d", i+1), paramT))
	}
	paramLocs := make([]mlir.LocationLike, len(paramTypes))
	fill(paramLocs, b._noLoc)

	// Collect the result types.
	resultTypes := make([]mlir.TypeLike, 0, signature.Results().Len())
	resultVars := make([]*types.Var, 0, signature.Results().Len())
	for i := 0; i < signature.Results().Len(); i++ {
		resultT := signature.Results().At(i).Type()
		resultTypes = append(resultTypes, b.GetStoredType(ctx, resultT))
		resultVars = append(resultVars, types.NewVar(token.NoPos, nil, fmt.Sprintf("result$%d", i), resultT))
	}

	syntheticSig := types.NewSignatureType(nil, nil, nil,
		types.NewTuple(paramVars...), types.NewTuple(resultVars...), false)

	// Create thunk to wrap the method call.
	region := mlir.NewRegion()
	ctx = newContextWithRegion(ctx, region)

	entryBlock := mlir.NewBlock(paramTypes, paramLocs)
	region.AppendOwnedBlock(entryBlock)
	buildBlock(ctx, entryBlock, func() {
		argPackPtrValue := entryBlock.Argument(0)
		args := b.unpackArgPack(ctx, argTypes, argPackPtrValue, b._noLoc)

		// Gather the remaining arguments
		for i := 1; i < entryBlock.NumArguments(); i++ {
			args = append(args, entryBlock.Argument(i))
		}

		// Call the method.
		callOp := goir.NewCallOperation(b.ctx, callee, resultTypes, args, b._noLoc)
		appendOperation(ctx, callOp)

		// Return the results.
		returnOp := goir.NewReturnOperation(b.ctx, resultsOf(callOp), b._noLoc)
		appendOperation(ctx, returnOp)
	})

	// Create the function operation for this thunk.
	thunkFuncType := b.GetType(ctx, syntheticSig).(goir.FunctionType)
	funcOp := mlir.NewOperationState("go.func", b._noLoc).
		AddOwnedRegions(region).
		AddAttributes(
			b.namedOf("function_type", mlir.NewTypeAttr(thunkFuncType)),
			b.namedOf("sym_name", mlir.NewStringAttr(b.ctx, symbol)),
			b.namedOf("sym_visibility", mlir.NewStringAttr(b.ctx, "private")),
			b.namedOf("llvm.linkage", mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageLinkonceODR)),
		).Create()

	// This operation will be added later safely.
	b.addToModuleMutex.Lock()
	b.addToModule[symbol] = funcOp
	b.addToModuleMutex.Unlock()
	b.thunks[symbol] = struct{}{}

	result := thunkType{
		t: thunkFuncType,
		s: syntheticSig,
	}
	b.thunkTypes[symbol] = result
	return result
}

func (b *Builder) createArgumentPack(ctx context.Context, values []mlir.ValueLike, valueTypes []types.Type, location mlir.LocationLike) (mlir.ValueLike, mlir.TypeLike, mlir.TypeLike) {
	if len(values) == 0 {
		return nil, nil, nil
	}

	if len(values) != len(valueTypes) {
		panic("number of value expressions and types must match")
	}

	vars := make([]*types.Var, len(values))
	for i := range len(values) {
		vars[i] = types.NewVar(token.NoPos, nil, fmt.Sprintf("arg$%d", i), valueTypes[i])
	}

	valuesT := types.NewStruct(vars, nil)
	valuesPtrT := b.GetStoredType(ctx, types.NewPointer(valuesT))
	valuesType := b.GetStoredType(ctx, valuesT)

	// Create the values struct.
	zeroOp := goir.NewZeroOperation(b.ctx, valuesType, location)
	appendOperation(ctx, zeroOp)
	argsValue := resultOf(zeroOp)
	for i, value := range values {
		insertOp := goir.NewInsertOperation(b.ctx, uint64(i), value, argsValue, valuesType, location)
		appendOperation(ctx, insertOp)
		argsValue = resultOf(insertOp)
	}

	return argsValue, valuesType, valuesPtrT
}

func (b *Builder) unpackArgPack(ctx context.Context, argTypes []types.Type, pack mlir.ValueLike, location mlir.LocationLike) []mlir.ValueLike {
	result := make([]mlir.ValueLike, len(argTypes))
	ptrT, _ := goir.AsPointerType(pack.Type())
	argPackT := ptrT.ElementType()
	for i, T := range argTypes {
		argT := b.GetStoredType(ctx, T)
		argPtrT := b.GetStoredType(ctx, types.NewPointer(T))
		gepOp := goir.NewGepOperation(b.ctx, pack, argPackT, []int{0, i}, nil, []bool{false, false}, argPtrT, location)
		appendOperation(ctx, gepOp)
		result[i] = b.emitLoad(ctx, resultOf(gepOp), argT, location)
	}
	return result
}

func (b *Builder) emitBuiltinCallWrapper(ctx context.Context, ident *ast.Ident) string {
	b.builtinWrapperMutex.Lock()
	defer b.builtinWrapperMutex.Unlock()

	if symbol, ok := b.builtinWrappers[ident.Name]; ok {
		return symbol
	}

	// Emit a wrapper function for this builtin.
	signature := b.typeOf(ctx, ident).(*types.Signature)

	// Collect the argument types.
	paramTypes := make([]mlir.TypeLike, signature.Params().Len())
	for i := 0; i < signature.Params().Len(); i++ {
		paramTypes[i] = b.GetStoredType(ctx, signature.Params().At(i).Type())
	}

	paramLocs := make([]mlir.LocationLike, len(paramTypes))
	fill(paramLocs, b._noLoc)

	// Collect the result types.
	resultTypes := make([]mlir.TypeLike, signature.Results().Len())
	for i := 0; i < signature.Results().Len(); i++ {
		resultTypes[i] = b.GetStoredType(ctx, signature.Results().At(i).Type())
	}

	// Create the wrapper function body.
	region := mlir.NewRegion()
	ctx = newContextWithRegion(ctx, region)

	entryBlock := mlir.NewBlock(paramTypes, paramLocs)
	region.AppendOwnedBlock(entryBlock)
	buildBlock(ctx, entryBlock, func() {
		args := make([]mlir.ValueLike, signature.Params().Len())
		for i := 0; i < signature.Params().Len(); i++ {
			args[i] = entryBlock.Argument(i)
		}

		// Emit the builtin call into the wrapper function.
		op := goir.NewBuiltInCallOperation(b.ctx, ident.Name, resultTypes, args, b._noLoc)
		appendOperation(ctx, op)

		// Return the results.
		returnOp := goir.NewReturnOperation(b.ctx, resultsOf(op), b._noLoc)
		appendOperation(ctx, returnOp)
	})

	// Create the function operation.
	symbol := fmt.Sprintf("_builtin_wrapper_%s", ident.Name)
	wrapperFuncT := b.GetType(ctx, signature)
	funcOp := mlir.NewOperationState("go.func", b._noLoc).
		AddOwnedRegions(region).AddAttributes(
		b.namedOf("function_type", mlir.NewTypeAttr(wrapperFuncT)),
		b.namedOf("sym_name", mlir.NewStringAttr(b.ctx, symbol)),
		b.namedOf("sym_visibility", mlir.NewStringAttr(b.ctx, "private")),
		b.namedOf("llvm.linkage", mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageLinkonceODR)),
	).Create()

	// This operation will be added later safely.
	b.addToModuleMutex.Lock()
	b.addToModule[symbol] = funcOp
	b.addToModuleMutex.Unlock()
	b.builtinWrappers[ident.Name] = symbol
	return symbol
}

func (b *Builder) createPromotedMethodTrampoline(
	ctx context.Context,
	outerNamed *types.Named,
	sel *types.Selection,
) string {
	method := sel.Obj().(*types.Func)
	targetSymbol := qualifiedFuncName(method)
	symbol := b.promotedTrampolineSymbol(ctx, outerNamed, method.Name())

	// If the promoted method belongs to an instantiated generic embedded type
	// (e.g. AnyCache[any] embedding *anyCache[any]), resolve targetSymbol to
	// the concrete method instance instead of the uninstantiated generic symbol.
	if innerSig := method.Type().(*types.Signature); innerSig.Recv() != nil {
		if nr, ok := namedRecvType(innerSig.Recv().Type()); ok && nr.TypeArgs().Len() > 0 {
			origin := nr.Origin()
			typeMap := make(TypeParamMap)
			allConcrete := true
			outerTypeMap := currentTypeMap(ctx)
			for i := 0; i < origin.TypeParams().Len(); i++ {
				targ := nr.TypeArgs().At(i)
				if containsTypeParam(targ) {
					if outerTypeMap != nil {
						targ = resolveTypeInTypeMap(targ, outerTypeMap)
						if containsTypeParam(targ) {
							allConcrete = false
							break
						}
					} else {
						allConcrete = false
						break
					}
				}
				typeMap[origin.TypeParams().At(i).Index()] = targ
			}
			if allConcrete {
				var originMethod *types.Func
				for i := 0; i < origin.NumMethods(); i++ {
					if origin.Method(i).Name() == method.Name() {
						originMethod = origin.Method(i)
						break
					}
				}
				if originMethod != nil {
					genericSymbol := qualifiedFuncName(originMethod)
					if genericData := b.ensureGenericFunc(ctx, genericSymbol); genericData != nil {
						instanceData := b.findFuncInstance(genericData, typeMap)
						if instanceData == nil {
							instanceData = b.createFuncInstance(ctx, innerSig, genericData, typeMap)
						}
						targetSymbol = instanceData.linkname
					}
				}
			}
		}
	}

	// Build under the trampoline mutex, but release before calling queueJob
	// to avoid taking trampolineMutex -> (whatever queueJob locks) lock order.
	// The closure scopes the defer so the unlock fires before queueJob below.
	func() {
		b.trampolineMutex.Lock()
		defer b.trampolineMutex.Unlock()
		if _, ok := b.trampolines[symbol]; ok {
			return
		}

		// Trampoline signature: func (*Outer) M(params...) results.
		// Modeled as a proper method (receiver = *Outer) so anything reading
		// originalType classifies it as a pointer-receiver method by construction.
		outerPtr := types.NewPointer(outerNamed)
		innerSig := method.Type().(*types.Signature)

		// MLIR block param types include the receiver as arg 0 even though
		// the Go signature classifies it as a receiver rather than a param.
		paramTypes := []mlir.TypeLike{b.GetStoredType(ctx, outerPtr)}
		for i := 0; i < innerSig.Params().Len(); i++ {
			paramT := innerSig.Params().At(i).Type()
			paramTypes = append(paramTypes, b.GetStoredType(ctx, paramT))
		}
		paramLocs := make([]mlir.LocationLike, len(paramTypes))
		fill(paramLocs, b._noLoc)

		// types.Signature params list excludes the receiver.
		paramVars := make([]*types.Var, innerSig.Params().Len())
		for i := range paramVars {
			paramVars[i] = types.NewVar(token.NoPos, nil,
				fmt.Sprintf("param$%d", i), innerSig.Params().At(i).Type())
		}

		// Collect the result types.
		resultTypes := make([]mlir.TypeLike, 0, innerSig.Results().Len())
		resultVars := make([]*types.Var, 0, innerSig.Results().Len())
		for i := 0; i < innerSig.Results().Len(); i++ {
			resultT := innerSig.Results().At(i).Type()
			resultTypes = append(resultTypes, b.GetStoredType(ctx, resultT))
			resultVars = append(resultVars, types.NewVar(token.NoPos, nil,
				fmt.Sprintf("result$%d", i), resultT))
		}

		recvVar := types.NewVar(token.NoPos, nil, "recv", outerPtr)
		syntheticSig := types.NewSignatureType(recvVar, nil, nil,
			types.NewTuple(paramVars...), types.NewTuple(resultVars...),
			innerSig.Variadic())

		region := mlir.NewRegion()
		bodyCtx := newContextWithRegion(ctx, region)
		entryBlock := mlir.NewBlock(paramTypes, paramLocs)
		region.AppendOwnedBlock(entryBlock)
		buildBlock(bodyCtx, entryBlock, func() {
			cur := entryBlock.Argument(0).AsValue() // *Outer
			curStructT := outerNamed.Underlying().(*types.Struct)

			// sel.Index()'s last entry is the method index in the declaring type's
			// method list, not a field index. Iterate over the field-chain prefix.
			fieldChain := sel.Index()[:len(sel.Index())-1]
			for depth, fieldIdx := range fieldChain {
				field := curStructT.Field(fieldIdx)

				// Embedded interface: terminal segment of the chain, switch to
				// interface dispatch. Interfaces have no fields, so this must be
				// the last entry in fieldChain.
				if _, isIface := field.Type().Underlying().(*types.Interface); isIface {
					if depth != len(fieldChain)-1 {
						panic(fmt.Sprintf(
							"internal: interface field mid-chain in promotion %s.%s",
							outerNamed.Obj().Name(), method.Name()))
					}

					// GEP to the interface field's address.
					appendOperation(bodyCtx, goir.NewNilPointerCheckOperation(b.ctx, cur, b._noLoc))
					fieldPtrT := b.GetStoredType(bodyCtx, types.NewPointer(field.Type()))
					gepOp := goir.NewGepOperation(b.ctx, cur,
						b.GetStoredType(bodyCtx, curStructT),
						[]int{0, fieldIdx}, nil, []bool{false, false},
						fieldPtrT, b._noLoc)
					appendOperation(bodyCtx, gepOp)
					ifaceAddr := resultOf(gepOp).AsValue()

					// Load the interface value (fat pointer: type + data).
					ifaceVal := b.emitLoad(bodyCtx, ifaceAddr,
						b.GetStoredType(bodyCtx, field.Type()), b._noLoc)
					appendOperation(bodyCtx, goir.NewNilPointerCheckOperation(b.ctx, ifaceVal, b._noLoc))

					// Forward trampoline args (block arg 0 is the *Outer receiver).
					callArgs := make([]mlir.ValueLike, 0, entryBlock.NumArguments()-1)
					for i := 1; i < entryBlock.NumArguments(); i++ {
						callArgs = append(callArgs, entryBlock.Argument(i))
					}

					callOp := goir.NewInterfaceCall(b.ctx, method.Id(),
						resultTypes, ifaceVal, callArgs, b._noLoc)
					appendOperation(bodyCtx, callOp)
					appendOperation(bodyCtx, goir.NewReturnOperation(
						b.ctx, resultsOf(callOp), b._noLoc))
					return // skip the direct-call tail emitted after this loop
				}

				// ===== Existing struct/pointer-embed handling unchanged below =====

				appendOperation(bodyCtx, goir.NewNilPointerCheckOperation(b.ctx, cur, b._noLoc))
				fieldPtrT := b.GetStoredType(bodyCtx, types.NewPointer(field.Type()))
				gepOp := goir.NewGepOperation(b.ctx, cur,
					b.GetStoredType(bodyCtx, curStructT),
					[]int{0, fieldIdx}, nil, []bool{false, false},
					fieldPtrT, b._noLoc)
				appendOperation(bodyCtx, gepOp)
				cur = resultOf(gepOp).AsValue()

				if ptr, isPtr := field.Type().(*types.Pointer); isPtr {
					cur = b.emitLoad(bodyCtx, cur,
						b.GetStoredType(bodyCtx, ptr), b._noLoc)
					if depth < len(fieldChain)-1 {
						curStructT = ptr.Elem().Underlying().(*types.Struct)
					}
				} else if depth < len(fieldChain)-1 {
					curStructT = field.Type().Underlying().(*types.Struct)
				}
			}
			// `cur` is now *Inner regardless of value/pointer embedding.

			// Final receiver: load if value receiver, pass-through if pointer.
			var recvArg mlir.ValueLike = cur
			if _, isPtr := innerSig.Recv().Type().(*types.Pointer); !isPtr {
				recvArg = b.emitLoad(bodyCtx, cur,
					b.GetStoredType(bodyCtx, innerSig.Recv().Type()), b._noLoc)
			}

			args := []mlir.ValueLike{recvArg}
			for i := 1; i < entryBlock.NumArguments(); i++ {
				args = append(args, entryBlock.Argument(i))
			}
			callOp := goir.NewCallOperation(b.ctx, targetSymbol, resultTypes, args, b._noLoc)
			appendOperation(bodyCtx, callOp)
			appendOperation(bodyCtx, goir.NewReturnOperation(b.ctx, resultsOf(callOp), b._noLoc))
		})

		trampolineT := b.GetType(ctx, syntheticSig)
		trampState := mlir.NewOperationState("go.func", b._noLoc).
			AddOwnedRegions(region).
			AddAttributes(
				b.namedOf("function_type", mlir.NewTypeAttr(trampolineT)),
				b.namedOf("sym_name", mlir.NewStringAttr(b.ctx, symbol)),
				b.namedOf("sym_visibility", mlir.NewStringAttr(b.ctx, "private")),
				b.namedOf("llvm.linkage", mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageLinkonceODR)),
				b.namedOf("promotedFrom", mlir.NewStringAttr(b.ctx, method.Id())),
			)
		if types.NewMethodSet(outerNamed).Lookup(method.Pkg(), method.Name()) != nil {
			valRecvSig := types.NewSignatureType(
				types.NewVar(token.NoPos, nil, "recv", outerNamed),
				nil, nil,
				types.NewTuple(paramVars...),
				types.NewTuple(resultVars...),
				innerSig.Variadic(),
			)
			trampState.AddAttributes(b.namedOf("originalType", mlir.NewTypeAttr(b.GetType(ctx, valRecvSig))))
		}
		funcOp := trampState.Create()

		b.addToModuleMutex.Lock()
		b.addToModule[symbol] = funcOp
		b.addToModuleMutex.Unlock()
		b.trampolines[symbol] = struct{}{}
	}()

	// Queue the target outside the trampoline mutex so queueJob's locks
	// can't deadlock against ours. Idempotent if already queued.
	b.queueJob(ctx, targetSymbol)
	return symbol
}

// bindReadOnlyParam binds a parameter or receiver of an inline function
// that the body only reads to its argument value, with no stack slot. Once
// such a helper is inlined, at -O0 too, the stores and loads of a slot would
// stay behind at every call. It reports whether it bound obj.
func (b *Builder) bindReadOnlyParam(ctx context.Context, data *funcData, obj types.Object, arg mlir.Value) bool {
	if !slices.Contains(data.attributes, "inline") || data.body == nil {
		return false
	}
	if !paramIsReadOnly(currentInfo(ctx), data.body, obj) {
		return false
	}
	data.mutex.Lock()
	data.locals[obj] = ConstantValue{
		Emitter: func(context.Context, mlir.LocationLike) (mlir.Value, types.Type) { return arg, obj.Type() },
		T:       arg.Type(),
		b:       b,
	}
	data.mutex.Unlock()
	return true
}

// paramIsReadOnly reports whether body only reads obj: it never assigns it,
// takes or implies its address (&, a method call, slicing), or captures it in
// a closure.
func paramIsReadOnly(info *types.Info, body *ast.BlockStmt, obj types.Object) bool {
	mentions := func(n ast.Node) bool {
		found := false
		ast.Inspect(n, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok && info.Uses[id] == obj {
				found = true
			}
			return !found
		})
		return found
	}
	isObj := func(e ast.Expr) bool {
		id, ok := ast.Unparen(e).(*ast.Ident)
		return ok && info.Uses[id] == obj
	}
	readOnly := true
	ast.Inspect(body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.AssignStmt:
			for _, lhs := range n.Lhs {
				if mentions(lhs) {
					readOnly = false
				}
			}
		case *ast.IncDecStmt:
			readOnly = readOnly && !mentions(n.X)
		case *ast.RangeStmt:
			if (n.Key != nil && mentions(n.Key)) || (n.Value != nil && mentions(n.Value)) {
				readOnly = false
			}
		case *ast.UnaryExpr:
			if n.Op == token.AND && mentions(n.X) {
				readOnly = false
			}
		case *ast.FuncLit:
			readOnly = readOnly && !mentions(n.Body)
		case *ast.SliceExpr:
			readOnly = readOnly && !isObj(n.X)
		case *ast.SelectorExpr:
			if sel, ok := info.Selections[n]; ok && sel.Kind() != types.FieldVal && isObj(n.X) {
				readOnly = false
			}
		}
		return readOnly
	})
	return readOnly
}
