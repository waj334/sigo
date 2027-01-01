package ssa

import (
	"context"
	"fmt"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/constant"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) emitBasicLiteral(ctx context.Context, expr *ast.BasicLit) mlir.Value {
	info := currentInfo(ctx)
	TV := info.Types[expr]
	location := b.location(ctx, expr.Pos())
	T := resolveType(ctx, TV.Type)
	return b.emitConstantValue(ctx, TV.Value, T, location)
}

func (b *Builder) emitCompositeLiteral(ctx context.Context, expr *ast.CompositeLit) mlir.Value {
	location := b.location(ctx, expr.Pos())

	// In a generic function instance the literal's type may be (or contain)
	// a type parameter (U{...} with U's core type a struct).
	litType := b.typeOf(ctx, expr)
	if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(litType) {
		litType = resolveTypeInTypeMap(litType, typeMap)
	}
	litType = resolveType(ctx, litType)

	// An element literal with an elided &T (e.g. the {1} in []*T{{1}}) has
	// the pointer type *T: build the T value and take its address.
	if ptrType, ok := baseType(litType).(*types.Pointer); ok {
		elemType := ptrType.Elem()
		value := b.emitCompositeLiteralOfType(ctx, expr, elemType)
		ptr := b.makeCopyOf(ctx, value, elemType, location)
		if _, named := types.Unalias(litType).(*types.Named); named {
			// A named pointer type (type PS *S).
			ptr = b.bitcastTo(ctx, ptr, b.GetStoredType(ctx, litType), location)
		}
		return ptr
	}
	return b.emitCompositeLiteralOfType(ctx, expr, litType)
}

func (b *Builder) emitCompositeLiteralOfType(ctx context.Context, expr *ast.CompositeLit, litType types.Type) mlir.Value {
	switch baseType(litType).(type) {
	case *types.Array:
		return b.emitArrayLiteral(ctx, expr, litType)
	case *types.Map:
		return b.emitMapLiteral(ctx, expr, litType)
	case *types.Slice:
		return b.emitSliceLiteral(ctx, expr, litType)
	case *types.Struct:
		if types.IsCType(litType) {
			return b.emitCStructLiteral(ctx, expr, litType)
		}
		return b.emitStructLiteral(ctx, expr, litType)
	default:
		panic("unhandled")
	}
}

// literalIndices returns the index of each element of an array or slice
// literal and the literal's length: elements are numbered consecutively,
// starting from the index of the preceding keyed element (e.g. {5: a, b}
// places b at index 6).
func (b *Builder) literalIndices(ctx context.Context, elts []ast.Expr) (indices []int64, length int64) {
	info := currentInfo(ctx)
	indices = make([]int64, len(elts))
	next := int64(0)
	for i, e := range elts {
		if kv, ok := e.(*ast.KeyValueExpr); ok {
			next, _ = constant.Int64Val(constant.ToInt(info.Types[kv.Key].Value))
		}
		indices[i] = next
		next++
		if next > length {
			length = next
		}
	}
	return indices, length
}

// literalElementValue returns the value expression of a composite literal
// element (the value of a key: value pair).
func literalElementValue(e ast.Expr) ast.Expr {
	if kv, ok := e.(*ast.KeyValueExpr); ok {
		return kv.Value
	}
	return e
}

// emitAssignableValue converts value, of Go type srcT, so that it can be
// stored where a value of type dstT is expected: it boxes values into
// interfaces, converts between interface types, wraps function references
// into function values, and adapts channel directions.
func (b *Builder) emitAssignableValue(ctx context.Context, dstT, srcT types.Type, value mlir.ValueLike, location mlir.LocationLike) mlir.ValueLike {
	if tm := currentTypeMap(ctx); tm != nil {
		if containsTypeParam(dstT) {
			dstT = resolveTypeInTypeMap(dstT, tm)
		}
		if containsTypeParam(srcT) {
			srcT = resolveTypeInTypeMap(srcT, tm)
		}
	}
	dstT = resolveType(ctx, dstT)
	srcT = resolveType(ctx, srcT)

	if isNil(srcT) {
		return b.emitZeroValue(ctx, dstT, location)
	}

	switch baseType(dstT).(type) {
	case *types.Interface:
		if !types.Identical(dstT, srcT) {
			if types.IsInterface(baseType(srcT)) {
				// Convert from interface A to interface B.
				return b.emitChangeType(ctx, dstT, value, location)
			}
			// Create an interface value from the value expression.
			return b.emitInterfaceValue(ctx, dstT, srcT, value, location)
		}
	case *types.Signature:
		// Wrap raw function pointers into the _func struct. Values that are
		// already the _func struct type (e.g., closures, variables of
		// function type) must not be wrapped again.
		if ptrT, ok := goir.AsPointerType(value.Type()); ok {
			elementT := ptrT.ElementType()
			if !elementT.IsNull() && goir.TypeIsAFunctionType(elementT) {
				value = b.createFunctionValue(ctx, value, nil, 0, location)
			} else if !isCFuncPtrType(dstT) {
				if sig, ok := baseType(dstT).(*types.Signature); ok && !sig.Variadic() {
					value = b.emitNullableCgoFuncValue(ctx, value, sig, location)
				}
			}
		} else if goir.TypeIsAFunctionType(value.Type()) {
			value = b.createFunctionValue(ctx, value, nil, 0, location)
		}
	case *types.Chan:
		// Channel directions differ (e.g. chan T assigned to <-chan T). All
		// directions have the same runtime representation, so bitcast.
		if !types.Identical(dstT, srcT) {
			return b.bitcastTo(ctx, value, b.GetStoredType(ctx, dstT), location)
		}
	}

	dstMLIR := b.GetStoredType(ctx, dstT)
	if !value.Type().Equal(dstMLIR) {
		if isUntyped(srcT) {
			return b.emitTypeConversion(ctx, value, srcT, dstT, location)
		}
		if types.Identical(baseType(dstT), baseType(srcT)) {
			return b.bitcastTo(ctx, value, dstMLIR, location)
		}
	}
	return value
}

// emitLiteralElement evaluates a composite literal element (or key) for
// storing as a value of type T.
func (b *Builder) emitLiteralElement(ctx context.Context, e ast.Expr, T types.Type) mlir.ValueLike {
	location := b.location(ctx, e.Pos())
	value := b.emitExpr(ctx, e)[0]
	return b.emitAssignableValue(ctx, T, b.typeOf(ctx, e), value, location)
}

func (b *Builder) emitArrayLiteral(ctx context.Context, expr *ast.CompositeLit, litType types.Type) mlir.Value {
	location := b.location(ctx, expr.Pos())
	arrayType := baseType(litType).(*types.Array)
	T := b.GetStoredType(ctx, litType)

	// Create the zero value of the array type.
	zeroOp := goir.NewZeroOperation(b.ctx, T, location)
	appendOperation(ctx, zeroOp)
	value := resultOf(zeroOp).AsValue()

	// Insert each array element.
	indices, _ := b.literalIndices(ctx, expr.Elts)
	for i, e := range expr.Elts {
		elementValue := b.emitLiteralElement(ctx, literalElementValue(e), arrayType.Elem())
		insertOp := goir.NewInsertOperation(b.ctx, uint64(indices[i]), elementValue, value, T, location)
		appendOperation(ctx, insertOp)
		value = resultOf(insertOp).AsValue()
	}

	return value
}

func (b *Builder) emitMapLiteral(ctx context.Context, expr *ast.CompositeLit, litType types.Type) mlir.Value {
	location := b.location(ctx, expr.Pos())
	mapType := baseType(litType).(*types.Map)
	mapT := b.GetStoredType(ctx, litType)
	keyT := mapType.Key()
	elementT := mapType.Elem()
	elementPtrT := b.pointerOf(ctx, elementT)

	// Emit the capacity value.
	capacityVal := b.emitConstInt(ctx, int64(len(expr.Elts)), b.si, location)

	// Create the map value.
	makeOp := goir.NewMakeMapOperation(b.ctx, mapT, capacityVal, location)
	appendOperation(ctx, makeOp)
	mapValue := resultOf(makeOp).AsValue()

	// Insert each value into the map.
	for _, e := range expr.Elts {
		kv := e.(*ast.KeyValueExpr)

		// Evaluate the key and element values. The key is passed to
		// map.addr by pointer.
		keyValue := b.emitLiteralElement(ctx, kv.Key, keyT)
		keyPtr := b.makeCopyOf(ctx, keyValue.AsValue(), keyT, location)
		elementValue := b.emitLiteralElement(ctx, kv.Value, elementT)

		// Update the map.
		updateOp := goir.NewMapAddrOperation(b.ctx, elementPtrT, mapValue, keyPtr, location)
		appendOperation(ctx, updateOp)
		b.emitStore(ctx, elementValue, resultOf(updateOp), location)
	}

	// Finally, return the map value.
	return mapValue
}

func (b *Builder) emitSliceLiteral(ctx context.Context, expr *ast.CompositeLit, litType types.Type) mlir.Value {
	location := b.location(ctx, expr.Pos())
	sliceType := baseType(litType).(*types.Slice)
	elementT := sliceType.Elem()
	sliceT := b.GetStoredType(ctx, litType)

	// Create the slice value. Its length is one past the highest index.
	indices, length := b.literalIndices(ctx, expr.Elts)
	lengthVal := b.emitConstInt(ctx, length, b.si, location)
	makeOp := goir.NewMakeSliceOperation(b.ctx, sliceT, lengthVal, lengthVal, location)
	appendOperation(ctx, makeOp)
	sliceVal := resultOf(makeOp).AsValue()

	// Fill the slice.
	pointerT := b.pointerOf(ctx, elementT)
	for i, e := range expr.Elts {
		elementValue := b.emitLiteralElement(ctx, literalElementValue(e), elementT)

		// Calculate the address to store the value to.
		indexVal := b.emitConstInt(ctx, indices[i], b.si, location)
		addrOp := goir.NewSliceAddrOperation(b.ctx, pointerT, sliceVal, indexVal, location)
		appendOperation(ctx, addrOp)

		// Store the value at the address.
		b.emitStore(ctx, elementValue, resultOf(addrOp), location)
	}

	return sliceVal
}

func (b *Builder) emitStructLiteral(ctx context.Context, expr *ast.CompositeLit, litType types.Type) mlir.Value {
	location := b.location(ctx, expr.Pos())
	structType := baseType(litType).(*types.Struct)
	structT := b.GetStoredType(ctx, litType)

	// Create the zero value of the struct type.
	zeroOp := goir.NewZeroOperation(b.ctx, structT, location)
	appendOperation(ctx, zeroOp)
	value := resultOf(zeroOp).AsValue()

	// Set the struct elements.
	for i, e := range expr.Elts {
		elementLoc := b.location(ctx, e.Pos())

		switch e := e.(type) {
		case *ast.KeyValueExpr:
			// Get identifier that will be used to look up the specific struct field.
			identifier := e.Key.(*ast.Ident)

			// Look up the struct field (direct or promoted through embedded structs).
			index, field := findStructField(identifier.Name, structType)
			if field != nil {
				elementValue := b.emitLiteralElement(ctx, e.Value, field.Type())
				insertOp := goir.NewInsertOperation(b.ctx, uint64(index), elementValue, value, structT, elementLoc)
				appendOperation(ctx, insertOp)
				value = resultOf(insertOp).AsValue()
			} else {
				indices, promotedField := findPromotedStructField(identifier.Name, structType)
				if promotedField == nil {
					panic(fmt.Sprintf("struct field %q not found in %s", identifier.Name, litType))
				}
				elementValue := b.emitLiteralElement(ctx, e.Value, promotedField.Type())
				value = b.insertNestedStructField(ctx, value, litType, indices, elementValue, elementLoc)
			}
		default:
			// Get the struct field information by index.
			field := structType.Field(i)
			elementValue := b.emitLiteralElement(ctx, e, field.Type())
			if field.Name() != "_" {
				insertOp := goir.NewInsertOperation(b.ctx, uint64(i), elementValue, value, structT, elementLoc)
				appendOperation(ctx, insertOp)
				value = resultOf(insertOp).AsValue()
			}
		}
	}

	return value
}

// findPromotedStructField performs a breadth-first search for a promoted field
// name through embedded struct fields, returning the field index path and field.
func findPromotedStructField(name string, st *types.Struct) ([]int, *types.Var) {
	type queueItem struct {
		st   *types.Struct
		path []int
	}
	queue := []queueItem{{st: st}}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for i := 0; i < cur.st.NumFields(); i++ {
			f := cur.st.Field(i)
			if f.Name() == name {
				return append(append([]int(nil), cur.path...), i), f
			}
		}
		for i := 0; i < cur.st.NumFields(); i++ {
			f := cur.st.Field(i)
			if f.Embedded() {
				if sub, ok := baseType(f.Type()).(*types.Struct); ok {
					nextPath := append(append([]int(nil), cur.path...), i)
					queue = append(queue, queueItem{st: sub, path: nextPath})
				}
			}
		}
	}
	return nil, nil
}

// insertNestedStructField inserts elemVal at the multi-level index path inside
// aggregate value aggVal of Go type aggType, returning the updated aggregate.
func (b *Builder) insertNestedStructField(
	ctx context.Context,
	aggVal mlir.Value,
	aggType types.Type,
	indices []int,
	elemVal mlir.ValueLike,
	location mlir.LocationLike,
) mlir.Value {
	aggMLIR := b.GetStoredType(ctx, aggType)
	idx := indices[0]
	if len(indices) == 1 {
		insertOp := goir.NewInsertOperation(b.ctx, uint64(idx), elemVal, aggVal, aggMLIR, location)
		appendOperation(ctx, insertOp)
		return resultOf(insertOp).AsValue()
	}
	st := baseType(aggType).(*types.Struct)
	subType := st.Field(idx).Type()
	subMLIR := b.GetStoredType(ctx, subType)
	extractOp := goir.NewExtractOperation(b.ctx, uint64(idx), subMLIR, aggVal, location)
	appendOperation(ctx, extractOp)
	updatedSub := b.insertNestedStructField(ctx, resultOf(extractOp).AsValue(), subType, indices[1:], elemVal, location)
	insertOp := goir.NewInsertOperation(b.ctx, uint64(idx), updatedSub, aggVal, aggMLIR, location)
	appendOperation(ctx, insertOp)
	return resultOf(insertOp).AsValue()
}

func (b *Builder) emitFuncLiteral(ctx context.Context, expr *ast.FuncLit, setup ...func(*funcData)) mlir.Value {
	location := b.location(ctx, expr.Pos())
	enclosingData := currentFuncData(ctx)
	info := currentInfo(ctx)
	scope := info.Scopes[expr.Type]
	originalSignature := b.typeOf(ctx, expr).(*types.Signature)

	// Create a synthetic signature with the context pointer as the first parameter.
	var recvTypeParams, typeParams []*types.TypeParam
	var params, results []*types.Var
	if originalSignature.RecvTypeParams() != nil {
		recvTypeParams = make([]*types.TypeParam, originalSignature.RecvTypeParams().Len())
		for i := 0; i < originalSignature.RecvTypeParams().Len(); i++ {
			recvTypeParams[i] = originalSignature.RecvTypeParams().At(i)
		}
	}

	if originalSignature.TypeParams() != nil {
		typeParams = make([]*types.TypeParam, originalSignature.TypeParams().Len())
		for i := 0; i < originalSignature.TypeParams().Len(); i++ {
			typeParams[i] = originalSignature.TypeParams().At(i)
		}
	}

	params = make([]*types.Var, originalSignature.Params().Len()+1)
	params[0] = types.NewVar(token.NoPos, nil, "captures", types.Typ[types.UnsafePointer])
	for i := 0; i < originalSignature.Params().Len(); i++ {
		params[i+1] = originalSignature.Params().At(i)
	}

	results = make([]*types.Var, originalSignature.Results().Len())
	for i := 0; i < originalSignature.Results().Len(); i++ {
		results[i] = originalSignature.Results().At(i)
	}

	signature := types.NewSignatureType(nil, recvTypeParams, typeParams, types.NewTuple(params...), types.NewTuple(results...), originalSignature.Variadic())
	T := b.GetType(ctx, signature).(goir.FunctionType)

	anonSym := fmt.Sprintf("anon_func_%s", b.locationHashString(expr.Pos()))
	anonLinkage := ""
	if enclosingData != nil && len(enclosingData.typeMap) > 0 {
		anonSym = fmt.Sprintf("%s$%s", enclosingData.linkname, anonSym)
		anonLinkage = "linkonce_odr"
	}

	// Create the function data for the anonymous function.
	anonData := &funcData{
		symbol:    anonSym,
		linkname:  anonSym,
		linkage:   anonLinkage,
		funcType:  expr.Type,
		mlirType:  T,
		signature: signature,
		body:      expr.Body,
		pos:       expr.Pos(),

		locals:         map[types.Object]Value{},
		anonymousFuncs: map[*ast.FuncLit]*funcData{},
		instances:      []*funcData{},
		typeMap:        TypeParamMap{},
		scope:          scope,
		info:           info,

		isAnonymous: true,
	}

	// NOTE: A literal function defined at the global scope will NOT have any enclosing function.
	if enclosingData != nil {
		// Inherit the enclosing function's type mappings.
		anonData.typeMap = enclosingData.typeMap

		// Have the enclosing function track this anonymous function.
		enclosingData.anonymousFuncs[expr] = anonData

		// Find all free variables.
		captures := map[types.Object]*FreeVar{}

		// First track all variables declared locally in the anonymous function.
		localObj := map[types.Object]struct{}{}
		ast.Inspect(expr.Body, func(n ast.Node) bool {
			switch node := n.(type) {
			case *ast.GenDecl:
				for _, spec := range node.Specs {
					if vs, ok := spec.(*ast.ValueSpec); ok {
						for _, name := range vs.Names {
							if obj := b.objectOf(ctx, name); obj != nil {
								localObj[obj] = struct{}{}
							}
						}
					}
				}

			case *ast.FuncLit:
				// Treat any nested FuncLit's parameters as locally defined
				// within expr.Body's tree. They live in the nested
				// FuncLit's own scope; the outer free-var walk must not
				// misclassify them as captures of expr. (ast.Inspect
				// starts at expr.Body, so expr itself is never visited
				// here — outer params are excluded via the second walk's
				// originalSignature.Params() check.)
				for _, field := range node.Type.Params.List {
					for _, name := range field.Names {
						if obj := b.objectOf(ctx, name); obj != nil {
							localObj[obj] = struct{}{}
						}
					}
				}

			case *ast.AssignStmt:
				if node.Tok == token.DEFINE {
					for _, lhs := range node.Lhs {
						if ident, ok := lhs.(*ast.Ident); ok {
							if obj := b.objectOf(ctx, ident); obj != nil {
								localObj[obj] = struct{}{}
							}
						}
					}
				}

			case *ast.RangeStmt:
				// `for k, v := range X { ... }` defines k and v locally.
				// Without this, a nested range-over-func inside this body
				// causes the outer free-var walk to misclassify k/v as
				// captures (they have no LocalValue in the enclosing scope).
				if node.Tok == token.DEFINE {
					for _, expr := range []ast.Expr{node.Key, node.Value} {
						ident, ok := expr.(*ast.Ident)
						if !ok || ident == nil || ident.Name == "_" {
							continue
						}
						if obj := b.objectOf(ctx, ident); obj != nil {
							localObj[obj] = struct{}{}
						}
					}
				}

			case *ast.TypeSwitchStmt:
				// Type switch guard `switch x := y.(type)` defines x in
				// each case clause's scope. Conservative add to localObj.
				if assign, ok := node.Assign.(*ast.AssignStmt); ok && assign.Tok == token.DEFINE {
					for _, lhs := range assign.Lhs {
						if ident, ok := lhs.(*ast.Ident); ok {
							if obj := b.objectOf(ctx, ident); obj != nil {
								localObj[obj] = struct{}{}
							}
						}
					}
				}

			case *ast.CaseClause:
				// Each type switch case clause defines an implicit variable
				// for `switch x := y.(type)` in info.Implicits[node].
				if obj := info.Implicits[node]; obj != nil {
					localObj[obj] = struct{}{}
				}
			}
			return true
		})

		// Collect all used identifiers inside the closure ignoring ones that are declared locally.
		used := map[types.Object]bool{}
		var usedOrder []types.Object
		ast.Inspect(expr.Body, func(n ast.Node) bool {
			ident, ok := n.(*ast.Ident)
			if !ok || ident.Obj == nil {
				return true
			}

			obj := info.Uses[ident]
			if obj == nil {
				return true
			}

			// Skip if declared in the current function.
			if _, ok := localObj[obj]; ok {
				return true
			}

			// Skip parameters and named results.
			for v := range originalSignature.Params().Variables() {
				if v == obj {
					return true
				}
			}
			for v := range originalSignature.Results().Variables() {
				if v == obj {
					return true
				}
			}

			// Only non-field, non-package-level *types.Var objects are legitimate
			// capture candidates. Struct field selectors (v.IsField()), package
			// variables (globals), package names, types, consts, labels, etc.
			// must not be captured.
			v, ok := obj.(*types.Var)
			if !ok || v.IsField() {
				return true
			}
			if v.Pkg() != nil && v.Parent() == v.Pkg().Scope() {
				return true
			}

			// Don't double-count
			if used[obj] {
				return true
			}

			// This is a valid capture candidate. Keep the order of first use:
			// it is the closure context's field order, so it must not vary.
			used[obj] = true
			usedOrder = append(usedOrder, obj)
			return true
		})

		for _, obj := range usedOrder {
			fv := b.addAnonCapture(ctx, anonData, obj)
			captures[obj] = fv
		}
	}

	// Allow callers to install additional state on the funcData (e.g. body
	// context/tail hooks for synthetic closures and extra captures that
	// don't appear in the body AST) BEFORE the heap-escape pass and context
	// struct are built so newly-added captures get heap-marked and included.
	//
	// Two paths feed setup: the explicit variadic on this call (used when
	// emitFuncLiteral is invoked directly), and a side-table keyed by the
	// FuncLit pointer (used when the FuncLit is consumed indirectly via
	// emitCallArgs/emitExpr, which does not propagate the variadic).
	b.funcLitHooksMutex.Lock()
	pending := b.funcLitHooks[expr]
	if pending != nil {
		delete(b.funcLitHooks, expr)
	}
	b.funcLitHooksMutex.Unlock()
	if pending != nil {
		pending(anonData)
	}
	for _, fn := range setup {
		if fn != nil {
			fn(anonData)
		}
	}

	// Mark captured variables' allocas as heap-allocated so they survive after the
	// enclosing function returns. The closure holds pointers to these allocas via the
	// context struct, so they must not be freed when the enclosing stack frame is popped.
	for _, fv := range anonData.freeVars {
		if enclosingValue := b.lookupValue(ctx, fv.obj); enclosingValue != nil {
			if lv, ok := enclosingValue.(*LocalValue); ok {
				if result, ok := lv.Pointer(ctx, location).AsResult(); ok {
					goir.AllocaOperationSetIsHeap(result.OwningOperation(), true)
				}
			}
		}
	}

	// Get and return the address of the function.
	funcPtr := b.addressOfSymbol(ctx, anonData.linkname, b.ptr, location)

	// Create a pointer to a context value.
	var contextPtr mlir.Value
	if contextValue, contextType, _ := anonData.createContextStructValue(ctx, b, location); contextValue != nil {
		anonData.contextType = contextType
		allocaOp := goir.NewAllocaOperation(b.ctx, b.ptr, contextType, 1, true, location)
		appendOperation(ctx, allocaOp)
		contextPtr = resultOf(allocaOp).AsValue()

		b.emitStore(ctx, contextValue, contextPtr, location)
	}

	// Emit the anonymous function.
	b.addToJobQueue(ctx, anonData)

	// Propagate //sigo:stacksize on this FuncLit (if any) into the _func
	// value's stackSize field. runtime.newcoro / runtime.addGoroutine read
	// it when the value is launched as a coroutine or goroutine.
	stackSize := int64(b.config.Program.NodeStackSize[expr])

	// Return a func value.
	return b.createFunctionValue(ctx, funcPtr, contextPtr, stackSize, location)
}

// addAnonCapture appends a free-variable capture to anonData for an object
// that does not appear as an ident in the body AST. Used by synthetic
// closures (range-over-func) to capture hidden state and result-temp slots
// allocated in the enclosing function. Skips if the object is already
// captured. Must be called BEFORE createContextStructValue so the context
// struct includes the capture.
func (b *Builder) addAnonCapture(ctx context.Context, anonData *funcData, obj types.Object) *FreeVar {
	for _, fv := range anonData.freeVars {
		if fv.obj == obj {
			return fv
		}
	}

	varType := b.GetStoredType(ctx, obj.Type())
	ptrType := b.GetStoredType(ctx, types.NewPointer(obj.Type()))
	allocType := b.GetStoredType(ctx, types.NewPointer(types.NewPointer(obj.Type())))
	allocaOp := goir.NewAllocaOperation(b.ctx, allocType, ptrType, 1, false, b.location(ctx, obj.Pos()))
	fv := &FreeVar{
		obj: obj,
		ptr: resultOf(allocaOp).AsValue(),
		T:   varType,
		GoT: obj.Type(),
		b:   b,
	}
	anonData.freeVars = append(anonData.freeVars, fv)
	anonData.locals[obj] = fv
	return fv
}
