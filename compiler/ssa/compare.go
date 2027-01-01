package ssa

import (
	"context"

	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) cmpIPredicate(tok token.Token, unsigned bool) mlir.AttributeLike {
	switch tok {
	case token.EQL:
		return goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateEq)
	case token.GEQ:
		if unsigned {
			return goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateUge)
		}
		return goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateSge)
	case token.GTR:
		if unsigned {
			return goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateUgt)
		}
		return goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateSgt)
	case token.LEQ:
		if unsigned {
			return goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateUle)
		}
		return goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateSle)
	case token.LSS:
		if unsigned {
			return goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateUlt)
		}
		return goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateSlt)
	case token.NEQ:
		return goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateNe)
	default:
		panic("invalid integer comparison predicate")
	}
}

func (b *Builder) cmpFPredicate(tok token.Token) mlir.Attribute {
	switch tok {
	case token.EQL:
		return goir.NewCmpFPredicateAttr(b.ctx, goir.CmpFPredicateEq)
	case token.GEQ:
		return goir.NewCmpFPredicateAttr(b.ctx, goir.CmpFPredicateGe)
	case token.GTR:
		return goir.NewCmpFPredicateAttr(b.ctx, goir.CmpFPredicateGt)
	case token.LEQ:
		return goir.NewCmpFPredicateAttr(b.ctx, goir.CmpFPredicateLe)
	case token.LSS:
		return goir.NewCmpFPredicateAttr(b.ctx, goir.CmpFPredicateLt)
	case token.NEQ:
		return goir.NewCmpFPredicateAttr(b.ctx, goir.CmpFPredicateNe)
	default:
		panic("invalid float comparison predicate")
	}
}

func (b *Builder) emitIntegerCompare(ctx context.Context, op token.Token, X mlir.ValueLike, Y mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	baseT := goir.GetBaseType(X.Type())
	unsigned := true
	if intT, ok := goir.AsIntegerType(baseT); ok {
		unsigned = isUnsigned(intT)
	}
	predicate := b.cmpIPredicate(op, unsigned)
	cmpOp := goir.NewCmpIOperation(b.ctx, b.i1, predicate, X, Y, location)
	appendOperation(ctx, cmpOp)
	return resultOf(cmpOp).AsValue()
}

func (b *Builder) emitFloatCompare(ctx context.Context, op token.Token, X mlir.ValueLike, Y mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	predicate := b.cmpFPredicate(op)
	cmpOp := goir.NewCmpFOperation(b.ctx, b.i1, predicate, X, Y, location)
	appendOperation(ctx, cmpOp)
	return resultOf(cmpOp).AsValue()
}

func (b *Builder) emitComplexCompare(ctx context.Context, op token.Token, X mlir.ValueLike, Y mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	// Get the operand values to be used in the binary expression.
	predicate := b.cmpFPredicate(op)
	cmpOp := goir.NewCmpCOperation(b.ctx, b.i1, predicate, X, Y, location)
	appendOperation(ctx, cmpOp)
	return resultOf(cmpOp).AsValue()
}

func (b *Builder) emitInterfaceCompare(ctx context.Context, predicate token.Token, X mlir.ValueLike, Y mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	op := goir.NewCmpInterfaceOperation(b.ctx, b.i1, X, Y, location)
	appendOperation(ctx, op)
	result := resultOf(op).AsValue()

	if predicate == token.NEQ {
		// Negate the result.
		result = b.emitNegation(ctx, result, location)
	}

	return result
}

func (b *Builder) emitStringCompare(ctx context.Context, predicate token.Token, X mlir.ValueLike, Y mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	var cmpPredicate goir.CmpPredicate
	switch predicate {
	case token.EQL:
		cmpPredicate = goir.CmpPredicateEq
	case token.NEQ:
		cmpPredicate = goir.CmpPredicateNe
	case token.LSS:
		cmpPredicate = goir.CmpPredicateLt
	case token.LEQ:
		cmpPredicate = goir.CmpPredicateLe
	case token.GTR:
		cmpPredicate = goir.CmpPredicateGt
	case token.GEQ:
		cmpPredicate = goir.CmpPredicateGe
	default:
		panic("unhandled comparison predicate type")
	}
	op := goir.NewCmpStringOperation(b.ctx, b.i1, goir.NewCmpPredicateAttr(b.ctx, cmpPredicate), X, Y, location)
	appendOperation(ctx, op)
	return resultOf(op).AsValue()
}

func (b *Builder) emitPointerCompare(ctx context.Context, op token.Token, X mlir.ValueLike, Y mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	// Reinterpret pointers to integers.
	X = b.emitCastPointerToInt(ctx, X, location)
	Y = b.emitCastPointerToInt(ctx, Y, location)

	// Compare the integer values.
	cmpOp := goir.NewCmpIOperation(b.ctx, b.i1, goir.NewCmpIPredicateAttr(b.ctx, goir.CmpIPredicateEq), X, Y, location)
	appendOperation(ctx, cmpOp)
	result := resultOf(cmpOp).AsValue()
	if op == token.NEQ {
		// Negate the result.
		result = b.emitNegation(ctx, result, location)
	}
	return result
}

func (b *Builder) emitFuncCompare(ctx context.Context, op token.Token, X mlir.ValueLike, Y mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	// Convert the functions to pointers.
	funcToPtrOp := goir.NewFunctionToPointerOperation(b.ctx, X, b.ptr, location)
	appendOperation(ctx, funcToPtrOp)
	X = resultOf(funcToPtrOp)

	funcToPtrOp = goir.NewFunctionToPointerOperation(b.ctx, Y, b.ptr, location)
	appendOperation(ctx, funcToPtrOp)
	Y = resultOf(funcToPtrOp)

	// Compare as pointers.
	return b.emitPointerCompare(ctx, op, X, Y, location)
}

func (b *Builder) emitStructCompare(ctx context.Context, op token.Token, X mlir.ValueLike, Y mlir.ValueLike, T *types.Struct, location mlir.LocationLike) mlir.Value {
	// Start with true (assuming structs are equal).
	result := b.emitConstBool(ctx, true, b.i1, location)

	// Compare each field, AND-ing results together in a single block.
	for i := 0; i < T.NumFields(); i++ {
		field := T.Field(i)
		if field.Name() == "_" {
			continue
		}
		elementType := b.GetStoredType(ctx, field.Type())

		// Extract the struct fields at the current index.
		extractOp := goir.NewExtractOperation(b.ctx, uint64(i), elementType, X, location)
		appendOperation(ctx, extractOp)
		Xi := resultOf(extractOp).AsValue()

		extractOp = goir.NewExtractOperation(b.ctx, uint64(i), elementType, Y, location)
		appendOperation(ctx, extractOp)
		Yi := resultOf(extractOp).AsValue()

		// Compare the values for equality.
		cond := b.emitEqual(ctx, field.Type(), Xi, Yi, location)

		// AND the field comparison result with the running result.
		andOp := goir.NewAndOperation(b.ctx, b.i1, result, cond, location)
		appendOperation(ctx, andOp)
		result = resultOf(andOp).AsValue()
	}

	if op == token.NEQ {
		result = b.emitNegation(ctx, result, location)
	}

	return result
}

const arrayCompareUnrollLimit = 8

// isBitwiseComparable reports whether two values of type T are equal in Go if
// and only if their in-memory byte representations are identical.
// Excludes bool (lowered to i1), floats/complex (NaN and ±0), strings,
// interfaces, channels, funcs, and structs (which may have blank fields or
// target-dependent padding).
func (b *Builder) isBitwiseComparable(T types.Type) bool {
	T = baseType(T)
	switch t := T.(type) {
	case *types.Basic:
		switch t.Kind() {
		case types.Int, types.Int8, types.Int16, types.Int32, types.Int64,
			types.Uint, types.Uint8, types.Uint16, types.Uint32, types.Uint64,
			types.Uintptr, types.UnsafePointer:
			return true
		default:
			return false
		}
	case *types.Pointer:
		return true
	case *types.Array:
		return b.isBitwiseComparable(t.Elem())
	default:
		return false
	}
}

func (b *Builder) emitArrayCompare(ctx context.Context, op token.Token, X mlir.ValueLike, Y mlir.ValueLike, T *types.Array, location mlir.LocationLike) mlir.Value {
	n := T.Len()
	if n == 0 {
		return b.emitConstBool(ctx, op == token.EQL, b.i1, location)
	}

	elemType := T.Elem()
	if n > arrayCompareUnrollLimit {
		if b.isBitwiseComparable(elemType) {
			cmpOp := goir.NewCmpArrayOperation(b.ctx, b.i1, X, Y, location)
			appendOperation(ctx, cmpOp)
			result := resultOf(cmpOp).AsValue()
			if op == token.NEQ {
				result = b.emitNegation(ctx, result, location)
			}
			return result
		}
		return b.emitArrayCompareLoop(ctx, op, X, Y, T, location)
	}

	elementT := b.GetStoredType(ctx, elemType)

	// Start with true (assuming arrays are equal).
	result := b.emitConstBool(ctx, true, b.i1, location)

	// Compare each element, AND-ing results together in a single block.
	for i := int64(0); i < n; i++ {
		// Extract the array elements at the current index.
		extractOp := goir.NewExtractOperation(b.ctx, uint64(i), elementT, X, location)
		appendOperation(ctx, extractOp)
		Xi := resultOf(extractOp).AsValue()

		extractOp = goir.NewExtractOperation(b.ctx, uint64(i), elementT, Y, location)
		appendOperation(ctx, extractOp)
		Yi := resultOf(extractOp).AsValue()

		// Compare the values for equality.
		cond := b.emitEqual(ctx, elemType, Xi, Yi, location)

		// AND the element comparison result with the running result.
		andOp := goir.NewAndOperation(b.ctx, b.i1, result, cond, location)
		appendOperation(ctx, andOp)
		result = resultOf(andOp).AsValue()
	}

	if op == token.NEQ {
		result = b.emitNegation(ctx, result, location)
	}

	return result
}

func (b *Builder) emitArrayCompareLoop(ctx context.Context, op token.Token, X mlir.ValueLike, Y mlir.ValueLike, T *types.Array, location mlir.LocationLike) mlir.Value {
	elemType := T.Elem()
	elementT := b.GetStoredType(ctx, elemType)
	elemPtrT := b.pointerOf(ctx, elemType)
	arrTX := X.Type()
	arrPtrTX := goir.NewPointerType(arrTX)
	arrTY := Y.Type()
	arrPtrTY := goir.NewPointerType(arrTY)

	// Spill X and Y into stack slots using each operand's own type (one may be
	// a named array type and the other its unnamed underlying array type).
	isHeap := isGlobalContext(ctx)
	allocaX := goir.NewAllocaOperation(b.ctx, arrPtrTX, arrTX, 1, isHeap, location)
	appendOperation(ctx, allocaX)
	ptrX := resultOf(allocaX)
	b.emitStore(ctx, X, ptrX, location)

	allocaY := goir.NewAllocaOperation(b.ctx, arrPtrTY, arrTY, 1, isHeap, location)
	appendOperation(ctx, allocaY)
	ptrY := resultOf(allocaY)
	b.emitStore(ctx, Y, ptrY, location)

	lenVal := b.emitConstInt(ctx, T.Len(), b.si, location)
	zeroVal := b.emitConstInt(ctx, 0, b.si, location)
	oneVal := b.emitConstInt(ctx, 1, b.si, location)
	trueVal := b.emitConstBool(ctx, true, b.i1, location)
	falseVal := b.emitConstBool(ctx, false, b.i1, location)

	condBlock := mlir.NewBlock(b.types(b.si), b.locations(location))
	bodyBlock := mlir.NewBlock(b.types(b.si), b.locations(location))
	stepBlock := mlir.NewBlock(b.types(b.si), b.locations(location))
	exitBlock := mlir.NewBlock(b.types(b.i1), b.locations(location))

	appendOperation(ctx, goir.NewBranchOperation(b.ctx, condBlock, b.values(zeroVal), location))
	appendBlock(ctx, condBlock)
	appendBlock(ctx, bodyBlock)
	appendBlock(ctx, stepBlock)
	appendBlock(ctx, exitBlock)

	buildBlock(ctx, condBlock, func() {
		idx := condBlock.Argument(0)
		cmpOp := goir.NewCmpIOperation(b.ctx, b.i1, b.cmpIPredicate(token.LSS, false), idx, lenVal, location)
		appendOperation(ctx, cmpOp)
		appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, resultOf(cmpOp), bodyBlock, b.values(idx), exitBlock, b.values(trueVal), location))
	})

	buildBlock(ctx, bodyBlock, func() {
		idx := bodyBlock.Argument(0)
		gepX := goir.NewGepOperation(b.ctx, ptrX, elementT, nil, []mlir.ValueLike{idx}, []bool{true}, elemPtrT, location)
		appendOperation(ctx, gepX)
		Xi := b.emitLoad(ctx, resultOf(gepX), elementT, location)

		gepY := goir.NewGepOperation(b.ctx, ptrY, elementT, nil, []mlir.ValueLike{idx}, []bool{true}, elemPtrT, location)
		appendOperation(ctx, gepY)
		Yi := b.emitLoad(ctx, resultOf(gepY), elementT, location)

		cond := b.emitEqual(ctx, elemType, Xi, Yi, location)
		appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, cond, stepBlock, b.values(idx), exitBlock, b.values(falseVal), location))
	})

	buildBlock(ctx, stepBlock, func() {
		idx := stepBlock.Argument(0)
		addOp := goir.NewAddIOperation(b.ctx, b.si, idx, oneVal, location)
		appendOperation(ctx, addOp)
		appendOperation(ctx, goir.NewBranchOperation(b.ctx, condBlock, b.values(resultOf(addOp)), location))
	})

	setCurrentBlock(ctx, exitBlock)
	result := exitBlock.Argument(0).AsValue()
	if op == token.NEQ {
		result = b.emitNegation(ctx, result, location)
	}
	return result
}

// emitIsNil emits X == nil for a value X of type T, which must be a type with
// a nil value.
func (b *Builder) emitIsNil(ctx context.Context, T types.Type, X mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	T = baseType(resolveType(ctx, T))
	switch T.(type) {
	case *types.Chan, *types.Slice, *types.Map, *types.Interface:
		op := goir.NewCmpNilOperation(b.ctx, b.i1, X, location)
		appendOperation(ctx, op)
		return resultOf(op).AsValue()
	case *types.Signature:
		// Compare the function pointer of the function value with nil.
		zeroOp := goir.NewZeroOperation(b.ctx, b.ptr, location)
		appendOperation(ctx, zeroOp)
		if goir.TypeIsAFunctionType(X.Type()) {
			funcToPtrOp := goir.NewFunctionToPointerOperation(b.ctx, X, b.ptr, location)
			appendOperation(ctx, funcToPtrOp)
			return b.emitPointerCompare(ctx, token.EQL, resultOf(funcToPtrOp), resultOf(zeroOp), location)
		}
		if _, isPtr := goir.AsPointerType(X.Type()); isPtr {
			return b.emitPointerCompare(ctx, token.EQL, b.bitcastTo(ctx, X, b.ptr, location), resultOf(zeroOp), location)
		}
		extractOp := goir.NewExtractOperation(b.ctx, 0, b.ptr, X, location)
		appendOperation(ctx, extractOp)
		return b.emitPointerCompare(ctx, token.EQL, resultOf(extractOp), resultOf(zeroOp), location)
	default:
		// Pointers and interfaces: compare with the zero value.
		return b.emitEqual(ctx, T, X, b.emitZeroValue(ctx, T, location), location)
	}
}

// emitEqual emits X == Y for two values of the comparable type T.
func (b *Builder) emitEqual(ctx context.Context, T types.Type, X, Y mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(T) {
		T = resolveTypeInTypeMap(T, typeMap)
	}
	T = resolveType(ctx, T)
	switch {
	case typeHasFlags(T, types.IsBoolean), typeHasFlags(T, types.IsInteger):
		return b.emitIntegerCompare(ctx, token.EQL, X, Y, location)
	case typeHasFlags(T, types.IsFloat):
		return b.emitFloatCompare(ctx, token.EQL, X, Y, location)
	case typeHasFlags(T, types.IsComplex):
		return b.emitComplexCompare(ctx, token.EQL, X, Y, location)
	case typeHasFlags(T, types.IsString):
		return b.emitStringCompare(ctx, token.EQL, X, Y, location)
	case isPointer(T), isUnsafePointer(T):
		return b.emitPointerCompare(ctx, token.EQL, X, Y, location)
	case typeIs[*types.Chan](T):
		// Channels are equal if they are the same channel, i.e. share the
		// runtime channel state.
		return b.emitPointerCompare(ctx, token.EQL, b.chanState(ctx, X, location), b.chanState(ctx, Y, location), location)
	case typeIs[*types.Interface](T):
		return b.emitInterfaceCompare(ctx, token.EQL, X, Y, location)
	case typeIs[*types.Signature](T):
		return b.emitFuncCompare(ctx, token.EQL, X, Y, location)
	case typeIs[*types.Struct](T):
		return b.emitStructCompare(ctx, token.EQL, X, Y, baseType(T).(*types.Struct), location)
	case typeIs[*types.Array](T):
		return b.emitArrayCompare(ctx, token.EQL, X, Y, baseType(T).(*types.Array), location)
	default:
		panic("unhandled comparison operand type " + T.String())
	}
}

func (b *Builder) emitComparison(ctx context.Context, expr *ast.BinaryExpr) mlir.Value {
	location := b.location(ctx, expr.OpPos)

	rawXT := b.typeOf(ctx, expr.X)
	rawYT := b.typeOf(ctx, expr.Y)
	if tm := currentTypeMap(ctx); tm != nil {
		if containsTypeParam(rawXT) {
			rawXT = resolveTypeInTypeMap(rawXT, tm)
		}
		if containsTypeParam(rawYT) {
			rawYT = resolveTypeInTypeMap(rawYT, tm)
		}
	}
	rawXT = resolveType(ctx, rawXT)
	rawYT = resolveType(ctx, rawYT)
	XT := baseType(rawXT)
	YT := baseType(rawYT)

	if isNil(XT) {
		Y := b.emitExpr(ctx, expr.Y)[0]
		val := b.emitIsNil(ctx, YT, Y, location)
		if expr.Op == token.NEQ {
			val = b.emitNegation(ctx, val, location)
		}
		return val
	}

	X := b.emitExpr(ctx, expr.X)[0]

	if isNil(YT) {
		val := b.emitIsNil(ctx, XT, X, location)
		if expr.Op == token.NEQ {
			val = b.emitNegation(ctx, val, location)
		}
		return val
	}

	if typeIs[*types.Interface](XT) || typeIs[*types.Interface](YT) {
		Y := b.emitExpr(ctx, expr.Y)[0]
		if !typeIs[*types.Interface](XT) {
			X = b.emitInterfaceValue(ctx, rawYT, rawXT, X, location)
		} else if !typeIs[*types.Interface](YT) {
			Y = b.emitInterfaceValue(ctx, rawXT, rawYT, Y, location)
		}
		return b.emitInterfaceCompare(ctx, expr.Op, X, Y, location)
	}

	switch {
	case typeHasFlags(XT, types.IsBoolean), typeHasFlags(XT, types.IsInteger):
		Y := b.emitExpr(ctx, expr.Y)[0]
		return b.emitIntegerCompare(ctx, expr.Op, X, Y, location)
	case typeHasFlags(XT, types.IsFloat):
		Y := b.emitExpr(ctx, expr.Y)[0]
		return b.emitFloatCompare(ctx, expr.Op, X, Y, location)
	case typeHasFlags(XT, types.IsComplex):
		Y := b.emitExpr(ctx, expr.Y)[0]
		return b.emitComplexCompare(ctx, expr.Op, X, Y, location)
	case typeHasFlags(XT, types.IsString):
		Y := b.emitExpr(ctx, expr.Y)[0]
		return b.emitStringCompare(ctx, expr.Op, X, Y, location)
	case isPointer(XT), isUnsafePointer(XT):
		Y := b.emitExpr(ctx, expr.Y)[0]
		return b.emitPointerCompare(ctx, expr.Op, X, Y, location)
	case typeIs[*types.Chan](XT):
		Y := b.emitExpr(ctx, expr.Y)[0]
		return b.emitPointerCompare(ctx, expr.Op, b.chanState(ctx, X, location), b.chanState(ctx, Y, location), location)
	case typeIs[*types.Struct](XT):
		Y := b.emitExpr(ctx, expr.Y)[0]
		return b.emitStructCompare(ctx, expr.Op, X, Y, XT.Underlying().(*types.Struct), location)
	case typeIs[*types.Array](XT):
		Y := b.emitExpr(ctx, expr.Y)[0]
		return b.emitArrayCompare(ctx, expr.Op, X, Y, XT.Underlying().(*types.Array), location)
	default:
		panic("unhandled comparison operation")
	}
}

func (b *Builder) emitNegation(ctx context.Context, X mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	// Negate the input boolean value.
	constTrueOp := goir.NewConstantOperation(b.ctx, b.boolAttr(true), nil, b.i1, location)
	appendOperation(ctx, constTrueOp)

	xorOp := goir.NewXorOperation(b.ctx, b.i1, X, resultOf(constTrueOp).AsValue(), location)
	appendOperation(ctx, xorOp)
	return resultOf(xorOp).AsValue()
}

func (b *Builder) emitLogicalComparison(ctx context.Context, expr *ast.BinaryExpr) mlir.Value {
	location := b.location(ctx, expr.Pos())

	// Determine the result type: untyped boolean expressions yield !go.bool,
	// whereas logical operations on named bool types (e.g. `type B bool; a && b`)
	// yield the named type B. Keep the merge block argument as !go.bool so
	// control-flow lowering stays on native bools, and bitcast at the merge.
	exprT := resolveType(ctx, b.typeOf(ctx, expr))
	var resultT mlir.TypeLike = b.i1
	if exprT != nil && !isUntyped(exprT) {
		resultT = b.GetStoredType(ctx, exprT)
	}

	// Create the exit block where execution should continue following the expression.
	exitBlock := mlir.NewBlock([]mlir.TypeLike{b.i1}, []mlir.LocationLike{location})

	// Evaluate X in the current block.
	X := b.emitExpr(ctx, expr.X)[0]
	if !X.Type().Equal(b.i1) {
		X = b.bitcastTo(ctx, X, b.i1, location)
	}

	// Create the block in which to evaluate Y.
	yBlock := mlir.NewBlock(nil, nil)
	buildBlock(ctx, yBlock, func() {
		// Evaluate Y in the other block.
		Y := b.emitExpr(ctx, expr.Y)[0]
		if !Y.Type().Equal(b.i1) {
			Y = b.bitcastTo(ctx, Y, b.i1, location)
		}

		// The result of the above expression is the result of the entire logical comparison.
		brOp := goir.NewBranchOperation(b.ctx, exitBlock, []mlir.ValueLike{Y}, location)
		appendOperation(ctx, brOp)
	})
	appendBlock(ctx, yBlock)

	switch expr.Op {
	case token.LAND:
		// Branch to exit block passing either Y (X = true) or X (X = false) as the block parameter.
		condBrOp := goir.NewCondBranchOperation(b.ctx, X, yBlock, []mlir.ValueLike{}, exitBlock, []mlir.ValueLike{X},
			location)
		appendOperation(ctx, condBrOp)
	case token.LOR:
		// Branch to exit block passing either X (X = true) or Y (X = false) as the block parameter.
		condBrOp := goir.NewCondBranchOperation(b.ctx, X, exitBlock, []mlir.ValueLike{X}, yBlock, []mlir.ValueLike{},
			location)
		appendOperation(ctx, condBrOp)
	default:
		panic("invalid logical comparison")
	}

	// Append the exit block.
	appendBlock(ctx, exitBlock)

	// Continue emission in the exit block and return the block parameter.
	setCurrentBlock(ctx, exitBlock)
	result := exitBlock.Argument(0).AsValue()
	if !result.Type().Equal(resultT) {
		result = b.bitcastTo(ctx, result, resultT, location)
	}
	return result
}

// chanState returns the pointer to the runtime state shared by all copies of
// channel value X (the state field of runtime._channel).
func (b *Builder) chanState(ctx context.Context, X mlir.ValueLike, location mlir.LocationLike) mlir.Value {
	chanT := b.config.Program.LookupType("runtime", "_channel")
	index, field := findStructField("state", baseType(chanT).(*types.Struct))
	X = b.bitcastTo(ctx, X, b.GetStoredType(ctx, chanT), location)
	extractOp := goir.NewExtractOperation(b.ctx, uint64(index), b.GetStoredType(ctx, field.Type()), X, location)
	appendOperation(ctx, extractOp)
	return resultOf(extractOp).AsValue()
}
