package ssa

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/constant"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
)

// isCFuncPtrType reports whether T is a C-originated function pointer type
// (represented at runtime as a single raw pointer rather than Go's 2-word
// closure struct).
func isCFuncPtrType(T types.Type) bool {
	if T == nil {
		return false
	}
	if alias, ok := T.(*types.Alias); ok && types.IsCObject(alias.Obj()) {
		if _, isSig := alias.Underlying().(*types.Signature); isSig {
			return true
		}
		if m := types.GetCObjectMeta(alias.Obj()); m != nil && m.IsFuncPtr {
			return true
		}
	}
	u := types.Unalias(T)
	if named, ok := u.(*types.Named); ok && types.IsCObject(named.Obj()) {
		if _, isSig := named.Underlying().(*types.Signature); isSig {
			return true
		}
		if m := types.GetCObjectMeta(named.Obj()); m != nil && m.IsFuncPtr {
			return true
		}
	}
	return false
}

// isCFuncPtrExpr reports whether expr denotes a C function-pointer value,
// including both typedef'd C function-pointer types (`cPkg.cb_t`) and
// untypedef'd C global variables or struct fields (`extern void (*v)(void)`).
func (b *Builder) isCFuncPtrExpr(ctx context.Context, expr ast.Expr) bool {
	if expr == nil {
		return false
	}
	if isCFuncPtrType(b.typeOf(ctx, expr)) {
		return true
	}
	var obj types.Object
	switch e := ast.Unparen(expr).(type) {
	case *ast.Ident:
		obj = b.objectOf(ctx, e)
	case *ast.SelectorExpr:
		obj = b.objectOf(ctx, e.Sel)
	}
	if v, ok := obj.(*types.Var); ok && types.IsCObject(v) {
		if isCFuncPtrType(v.Type()) {
			return true
		}
		if m := types.GetCObjectMeta(v); m != nil && m.IsFuncPtr {
			return true
		}
		if _, isSig := baseType(v.Type()).(*types.Signature); isSig {
			return true
		}
	}
	return false
}

// cStructBackingType returns an MLIR array type whose exact byte size and
// alignment match Clang's target record layout (`ByteSize`, `ByteAlign`).
// Returns nil if T is not a C struct/union with a known positive ByteSize.
func (b *Builder) cStructBackingType(T *types.Named) mlir.TypeLike {
	if T == nil || !types.IsCObject(T.Obj()) {
		return nil
	}
	if _, isStruct := T.Underlying().(*types.Struct); !isStruct {
		return nil
	}
	meta := types.GetCObjectMeta(T.Obj())
	if meta == nil || meta.ByteSize <= 0 {
		return nil
	}
	size := meta.ByteSize
	align := meta.ByteAlign
	if meta.Packed || align <= 1 {
		return goir.NewArrayType(b.ui8, int(size))
	}
	switch {
	case align >= 8 && size%8 == 0:
		return goir.NewArrayType(b.ui64, int(size/8))
	case align >= 4 && size%4 == 0:
		return goir.NewArrayType(b.ui32, int(size/4))
	case align >= 2 && size%2 == 0:
		return goir.NewArrayType(b.basicTypes[types.Uint16], int(size/2))
	default:
		return goir.NewArrayType(b.ui8, int(size))
	}
}

// cFieldStoredType returns the MLIR storage type for a C struct/union field,
// mapping C function-pointer fields to raw !go.ptr instead of Go's _func struct.
func (b *Builder) cFieldStoredType(ctx context.Context, fieldT types.Type) mlir.TypeLike {
	if isCFuncPtrType(fieldT) {
		return b.ptr
	}
	if _, isSig := types.Unalias(fieldT).Underlying().(*types.Signature); isSig {
		return b.ptr
	}
	return b.GetStoredType(ctx, fieldT)
}

// emitCGlobalAddr emits `go.c.global` to obtain the address of an external C
// global variable.
func (b *Builder) emitCGlobalAddr(ctx context.Context, obj *types.Var, location mlir.LocationLike) mlir.Value {
	meta := types.GetCObjectMeta(obj)
	sym := obj.Name()
	var isVolatile, isConst bool
	if meta != nil {
		if meta.LinkName != "" {
			sym = meta.LinkName
		}
		isVolatile = meta.Volatile
		isConst = meta.ConstPtr
	}
	elemT := b.cFieldStoredType(ctx, obj.Type())
	ptrT := goir.NewPointerType(elemT)
	op := goir.NewCGlobalOperation(b.ctx, ptrT, sym, elemT, isVolatile, isConst, location)
	appendOperation(ctx, op)
	return resultOf(op).AsValue()
}

// emitCGlobalLoad loads a C package-level global variable preserving volatility.
func (b *Builder) emitCGlobalLoad(ctx context.Context, obj *types.Var, location mlir.LocationLike) mlir.Value {
	meta := types.GetCObjectMeta(obj)
	isVolatile := meta != nil && meta.Volatile
	addr := b.emitCGlobalAddr(ctx, obj, location)
	elemT := b.cFieldStoredType(ctx, obj.Type())
	op := goir.NewAlignedLoadOperation(b.ctx, addr, elemT, isVolatile, 0, location)
	appendOperation(ctx, op)
	return resultOf(op).AsValue()
}

// emitCGlobalStore stores a C-coerced value into a C package-level global variable.
func (b *Builder) emitCGlobalStore(ctx context.Context, obj *types.Var, rhsExpr ast.Expr, rhsVal mlir.ValueLike, rhsT types.Type, location mlir.LocationLike) {
	meta := types.GetCObjectMeta(obj)
	var pmeta types.CParamMeta
	var isVolatile bool
	if meta != nil {
		isVolatile = meta.Volatile
		pmeta = types.CParamMeta{
			ConstPtr:   meta.ConstPtr,
			NoEscape:   meta.NoEscape,
			IsCCharPtr: meta.IsCCharPtr,
			IsVoidPtr:  meta.IsVoidPtr,
			IsSlicePtr: meta.IsSlicePtr,
			IsFuncPtr:  meta.IsFuncPtr,
		}
	}
	val := b.coerceCValue(ctx, rhsExpr, rhsVal, rhsT, obj.Type(), pmeta, location)
	addr := b.emitCGlobalAddr(ctx, obj, location)
	op := goir.NewAlignedStoreOperation(b.ctx, val, addr, isVolatile, 0, location)
	appendOperation(ctx, op)
}

// emitCRecvBasePtr computes the base pointer to the C struct/union containing
// the selected field (handling pointer receivers, embedded C structs inside Go
// structs, and rvalue spills).
func (b *Builder) emitCRecvBasePtr(ctx context.Context, expr *ast.SelectorExpr, sel *types.Selection, location mlir.LocationLike) mlir.Value {
	// Walk any outer Go embedding path up to the C struct itself (indices[:len-1]).
	indices := sel.Index()
	recvT := sel.Recv()
	var basePtr mlir.Value

	if isPointer(recvT) {
		basePtr = b.emitExpr(ctx, expr.X)[0].AsValue()
		appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, basePtr, location))
		recvT = baseType(recvT).(*types.Pointer).Elem()
	} else {
		// Try taking the address directly if expr.X is addressable; otherwise
		// spill rvalue to a stack slot.
		if v := b.valueOf(ctx, expr.X); v != nil {
			basePtr = v.Pointer(ctx, location)
		} else if star, ok := ast.Unparen(expr.X).(*ast.StarExpr); ok {
			basePtr = b.emitExpr(ctx, star.X)[0].AsValue()
			appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, basePtr, location))
		} else {
			rval := b.emitExpr(ctx, expr.X)[0]
			basePtr = b.makeCopyOf(ctx, rval, recvT, location)
		}
	}

	// Follow any outer non-C embedded field steps (e.g. Go wrapper struct embedding a C struct).
	currentT := recvT
	for i := 0; i < len(indices)-1; i++ {
		idx := indices[i]
		if isPointer(currentT) {
			ptrT := b.GetType(ctx, currentT)
			basePtr = b.emitLoad(ctx, basePtr, ptrT, location)
			appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, basePtr, location))
			currentT = baseType(currentT).(*types.Pointer).Elem()
		}
		st := baseStructTypeOf(currentT)
		fld := st.Field(idx)
		if types.IsCObject(fld) {
			if m := types.GetCObjectMeta(fld); m != nil && m.ByteOffset >= 0 {
				ft := b.cFieldStoredType(ctx, fld.Type())
				gep := goir.NewCByteGEPOperation(b.ctx, goir.NewPointerType(ft), basePtr, m.ByteOffset, location)
				appendOperation(ctx, gep)
				basePtr = resultOf(gep).AsValue()
				currentT = fld.Type()
				continue
			}
		}
		fieldPtrT := b.pointerOf(ctx, fld.Type())
		gep := goir.NewGepOperation(b.ctx, basePtr, b.GetType(ctx, st), []int{0, idx}, nil, []bool{false, false}, fieldPtrT, location)
		appendOperation(ctx, gep)
		basePtr = resultOf(gep).AsValue()
		currentT = fld.Type()
	}
	return basePtr
}

// emitCFieldAddr computes the address of a non-bitfield C struct/union field
// using Clang's exact target ByteOffset (`go.c.byte_gep`).
func (b *Builder) emitCFieldAddr(ctx context.Context, expr *ast.SelectorExpr, sel *types.Selection, fld *types.Var, location mlir.LocationLike) mlir.Value {
	basePtr := b.emitCRecvBasePtr(ctx, expr, sel, location)
	return b.emitCFieldAddrFromBase(ctx, basePtr, fld, location)
}

func (b *Builder) emitCFieldAddrFromBase(ctx context.Context, basePtr mlir.Value, fld *types.Var, location mlir.LocationLike) mlir.Value {
	meta := types.GetCObjectMeta(fld)
	var byteOffset int64
	if meta != nil && meta.ByteOffset >= 0 {
		byteOffset = meta.ByteOffset
	}
	elemT := b.cFieldStoredType(ctx, fld.Type())
	ptrT := goir.NewPointerType(elemT)
	gep := goir.NewCByteGEPOperation(b.ctx, ptrT, basePtr, byteOffset, location)
	appendOperation(ctx, gep)
	return resultOf(gep).AsValue()
}

// emitCFieldLoad emits either `go.c.bitfield.load` or `go.c.byte_gep` +
// `go.load` (with exact volatile & packed alignment attributes).
func (b *Builder) emitCFieldLoad(ctx context.Context, expr *ast.SelectorExpr, sel *types.Selection, fld *types.Var, location mlir.LocationLike) mlir.Value {
	basePtr := b.emitCRecvBasePtr(ctx, expr, sel, location)
	meta := types.GetCObjectMeta(fld)
	elemT := b.cFieldStoredType(ctx, fld.Type())

	if meta != nil && meta.BitWidth > 0 {
		byteOff := meta.ByteOffset
		if byteOff < 0 {
			byteOff = 0
		}
		isSigned := false
		if basic, ok := baseType(fld.Type()).(*types.Basic); ok {
			isSigned = basic.Info()&types.IsUnsigned == 0 && basic.Info()&types.IsInteger != 0
		}
		op := goir.NewCBitfieldLoadOperation(
			b.ctx, elemT, basePtr, byteOff, int32(meta.BitOffset), int32(meta.BitWidth), isSigned, meta.Volatile, location)
		appendOperation(ctx, op)
		return resultOf(op).AsValue()
	}

	fieldPtr := b.emitCFieldAddrFromBase(ctx, basePtr, fld, location)
	isVolatile := meta != nil && meta.Volatile
	var align int64
	if meta != nil && meta.Packed {
		align = 1
	}
	loadOp := goir.NewAlignedLoadOperation(b.ctx, fieldPtr, elemT, isVolatile, align, location)
	appendOperation(ctx, loadOp)
	return resultOf(loadOp).AsValue()
}

// emitCFieldStoreToBase stores a C-coerced RHS value into field fld at basePtr
// using `go.c.bitfield.store` or `go.c.byte_gep` + aligned/volatile `go.store`.
func (b *Builder) emitCFieldStoreToBase(ctx context.Context, basePtr mlir.Value, fld *types.Var, rhsExpr ast.Expr, rhsVal mlir.ValueLike, rhsT types.Type, location mlir.LocationLike) {
	meta := types.GetCObjectMeta(fld)
	var pmeta types.CParamMeta
	if meta != nil {
		pmeta = types.CParamMeta{
			ConstPtr:   meta.ConstPtr,
			NoEscape:   meta.NoEscape,
			IsCCharPtr: meta.IsCCharPtr,
			IsVoidPtr:  meta.IsVoidPtr,
			IsSlicePtr: meta.IsSlicePtr,
			IsFuncPtr:  meta.IsFuncPtr,
		}
	}
	val := b.coerceCValue(ctx, rhsExpr, rhsVal, rhsT, fld.Type(), pmeta, location)

	if meta != nil && meta.BitWidth > 0 {
		byteOff := meta.ByteOffset
		if byteOff < 0 {
			byteOff = 0
		}
		op := goir.NewCBitfieldStoreOperation(
			b.ctx, val, basePtr, byteOff, int32(meta.BitOffset), int32(meta.BitWidth), meta.Volatile, location)
		appendOperation(ctx, op)
		return
	}

	fieldPtr := b.emitCFieldAddrFromBase(ctx, basePtr, fld, location)
	isVolatile := meta != nil && meta.Volatile
	var align int64
	if meta != nil && meta.Packed {
		align = 1
	}
	storeOp := goir.NewAlignedStoreOperation(b.ctx, val, fieldPtr, isVolatile, align, location)
	appendOperation(ctx, storeOp)
}

// emitCStructLiteral emits a C struct or union composite literal using exact
// Clang byte offsets, bitfield stores, packed alignment, and C coercions.
func (b *Builder) emitCStructLiteral(ctx context.Context, expr *ast.CompositeLit, litType types.Type) mlir.Value {
	location := b.location(ctx, expr.Pos())
	info := currentInfo(ctx)
	storedT := b.GetStoredType(ctx, litType)
	ptrT := goir.NewPointerType(storedT)

	// Zero-initialize a stack temporary of the exact C struct/union layout.
	allocOp := goir.NewAllocaOperation(b.ctx, ptrT, storedT, 1, false, location)
	appendOperation(ctx, allocOp)
	basePtr := resultOf(allocOp).AsValue()
	zeroVal := b.emitZeroValue(ctx, litType, location)
	b.emitStore(ctx, zeroVal, basePtr, location)

	st := baseType(litType).(*types.Struct)
	for i, elt := range expr.Elts {
		var fld *types.Var
		var valExpr ast.Expr
		if kv, ok := elt.(*ast.KeyValueExpr); ok {
			keyIdent := kv.Key.(*ast.Ident)
			if obj, ok := info.Uses[keyIdent].(*types.Var); ok {
				fld = obj
			} else {
				for j := 0; j < st.NumFields(); j++ {
					if st.Field(j).Name() == keyIdent.Name {
						fld = st.Field(j)
						break
					}
				}
			}
			valExpr = kv.Value
		} else {
			fld = st.Field(i)
			valExpr = elt
		}
		if fld == nil {
			continue
		}
		b.emitCFieldStoreToBase(ctx, basePtr, fld, valExpr, nil, b.typeOf(ctx, valExpr), location)
	}

	return b.emitLoad(ctx, basePtr, storedT, location)
}

// emitCCallExpr lowers a direct call to a Clang-imported C function into
// `go.c.call`, recording any referenced `static inline` header or preamble
// `static` function for LLVM bitcode merging.
func (b *Builder) emitCCallExpr(ctx context.Context, expr *ast.CallExpr, funcObj *types.Func) []mlir.ValueLike {
	location := b.location(ctx, expr.Lparen)
	info := currentInfo(ctx)
	meta := types.GetCObjectMeta(funcObj)
	if meta != nil && meta.CGoHelper != "" {
		return b.emitCGoHelperCall(ctx, expr, funcObj, meta.CGoHelper, location)
	}
	sig := funcObj.Signature()

	callee := funcObj.Name()
	var isVariadic bool
	var noescapeMask, readonlyMask int64
	if meta != nil {
		if meta.LinkName != "" {
			callee = meta.LinkName
		}
		isVariadic = meta.IsVariadic
		if meta.IsInline {
			// Route static inline C header calls and preamble static calls to
			// a thin bitcode helper that llvm::Linker merges and inlines
			// directly into the Go caller.
			if meta.LinkName != "" && strings.HasPrefix(meta.LinkName, "__sigo_cinline_") {
				callee = meta.LinkName
			} else {
				callee = "__sigo_cinline_" + funcObj.Name()
			}
			b.recordCInlineCall(funcObj)
		}
		for i, pm := range meta.ParamMeta {
			if i >= 64 {
				break
			}
			if pm.NoEscape {
				noescapeMask |= int64(1) << uint(i)
			}
			if pm.ConstPtr {
				readonlyMask |= int64(1) << uint(i)
			}
		}
	}
	if sig.Variadic() {
		isVariadic = true
	}

	fixedParams := sig.Params().Len()
	if sig.Variadic() && fixedParams > 0 {
		fixedParams--
	}

	operands := make([]mlir.ValueLike, 0, len(expr.Args))
	for i, argExpr := range expr.Args {
		var pmeta types.CParamMeta
		if meta != nil && i < len(meta.ParamMeta) {
			pmeta = meta.ParamMeta[i]
		}
		if i < fixedParams {
			paramT := sig.Params().At(i).Type()
			argVal := b.coerceCValue(ctx, argExpr, nil, b.typeOf(ctx, argExpr), paramT, pmeta, location)
			operands = append(operands, argVal)
		} else {
			// Variadic trailing C argument: apply default C promotions
			// (string constants -> go.c.cstring, bool/int8/int16 -> int32, float32 -> float64).
			argVal := b.emitCVariadicArg(ctx, argExpr, location)
			operands = append(operands, argVal)
		}
	}

	// Determine result types and whether the call is in 2-value `v, err := c.fn(...)` form.
	errnoOut := false
	resultTypes := make([]mlir.TypeLike, 0, 2)
	if sig.Results().Len() == 1 {
		resultTypes = append(resultTypes, b.cFieldStoredType(ctx, sig.Results().At(0).Type()))
	}
	if tv, ok := info.Types[expr]; ok {
		if tup, ok := tv.Type.(*types.Tuple); ok && tup.Len() == 2 {
			errnoOut = true
			resultTypes = append(resultTypes, b.GetStoredType(ctx, tup.At(1).Type()))
		}
	}

	fixedCount := int32(-1)
	if isVariadic {
		fixedCount = int32(fixedParams)
	}

	op := goir.NewCCallOperation(
		b.ctx,
		callee,
		resultTypes,
		operands,
		isVariadic,
		fixedCount,
		noescapeMask,
		readonlyMask,
		errnoOut,
		location,
	)
	appendOperation(ctx, op)
	return resultsOf(op)
}

// emitCFuncPtrCall lowers a call through a C function-pointer variable or field
// (`pkt.func(&state, 42)`) via `go.call_indirect`.
func (b *Builder) emitCFuncPtrCall(ctx context.Context, expr *ast.CallExpr, sig *types.Signature) []mlir.ValueLike {
	location := b.location(ctx, expr.Lparen)
	fnPtrVal := b.emitExpr(ctx, expr.Fun)[0]

	fixedParams := sig.Params().Len()
	if sig.Variadic() && fixedParams > 0 {
		fixedParams--
	}

	operands := make([]mlir.ValueLike, 0, len(expr.Args))
	for i, argExpr := range expr.Args {
		if i < fixedParams {
			paramT := sig.Params().At(i).Type()
			operands = append(operands, b.coerceCValue(ctx, argExpr, nil, b.typeOf(ctx, argExpr), paramT, types.CParamMeta{}, location))
		} else {
			operands = append(operands, b.emitCVariadicArg(ctx, argExpr, location))
		}
	}

	resultTypes := make([]mlir.TypeLike, 0, sig.Results().Len())
	for i := 0; i < sig.Results().Len(); i++ {
		resultTypes = append(resultTypes, b.cFieldStoredType(ctx, sig.Results().At(i).Type()))
	}

	// If fnPtrVal is a Go closure struct (e.g. from `cb := cPkg.cb_t(ptr)`),
	// invoke it via `go.call_closure` which invokes our zero-alloc C-call thunk.
	if _, isPtr := goir.AsPointerType(fnPtrVal.Type()); !isPtr {
		signatureTypeAttr := mlir.NewTypeAttr(b.GetType(ctx, sig))
		op := goir.NewClosureCallOperation(b.ctx, signatureTypeAttr, fnPtrVal, resultTypes, operands, location)
		appendOperation(ctx, op)
		return resultsOf(op)
	}

	callOp := goir.NewCallIndirectOperation(b.ctx, fnPtrVal, resultTypes, operands, location)
	appendOperation(ctx, callOp)
	return resultsOf(callOp)
}

// coerceCValue evaluates (if val == nil) and coerces a Go expression into a
// C-compatible MLIR value for target type dstT (handling cstring literals,
// *T -> void*, *[N]E -> *E, opt-in []E -> *E, and non-capturing Go funcs ->
// go.c.trampoline).
func (b *Builder) coerceCValue(
	ctx context.Context,
	argExpr ast.Expr,
	val mlir.ValueLike,
	srcT, dstT types.Type,
	pmeta types.CParamMeta,
	location mlir.LocationLike,
) mlir.ValueLike {
	info := currentInfo(ctx)
	dstUnder := types.Unalias(dstT).Underlying()

	// 1. String constant / literal -> zero-alloc NUL-terminated .rodata `go.c.cstring`.
	if argExpr != nil {
		if tv, ok := info.Types[argExpr]; ok && tv.Value != nil && tv.Value.Kind() == constant.String {
			if pmeta.IsCCharPtr || isCCharPointerGoType(dstT) {
				strVal := constant.StringVal(tv.Value)
				ptrT := b.cFieldStoredType(ctx, dstT)
				op := goir.NewCCStringOperation(b.ctx, ptrT, strVal, location)
				appendOperation(ctx, op)
				return resultOf(op)
			}
		}
	}

	// 2. Non-capturing Go function or function literal -> C function pointer (`go.c.trampoline`),
	//    or unwrapping `cgo.Func[Fn](ptr)` / `cPkg.cb_t(ptr)` directly to `ptr`.
	if _, isSig := dstUnder.(*types.Signature); isSig || pmeta.IsFuncPtr || isCFuncPtrType(dstT) {
		if argExpr != nil {
			if isNil(srcT) {
				return b.emitZeroValue(ctx, types.Typ[types.UnsafePointer], location)
			}
			if rawPtrExpr, ok := b.matchRawCFuncCastExpr(ctx, argExpr); ok {
				rawVal := b.emitExpr(ctx, rawPtrExpr)[0]
				if !rawVal.Type().Equal(b.ptr) {
					return b.bitcastTo(ctx, rawVal, b.ptr, location)
				}
				return rawVal
			}
			if tramp, ok := b.tryEmitCTrampoline(ctx, argExpr, location); ok {
				return tramp
			}
		}
		if val == nil && argExpr != nil {
			val = b.emitExpr(ctx, argExpr)[0]
		}
		if val != nil && !val.Type().Equal(b.ptr) {
			if _, isPtr := goir.AsPointerType(val.Type()); !isPtr {
				// Closure struct produced by `cgo.Func` / `cPkg.cb_t`: raw C ptr is in field 1.
				ext := goir.NewExtractOperation(b.ctx, 1, b.ptr, val, location)
				appendOperation(ctx, ext)
				return resultOf(ext)
			}
			return b.bitcastTo(ctx, val, b.ptr, location)
		}
		return val
	}

	// Evaluate argExpr if not already evaluated.
	if val == nil && argExpr != nil {
		val = b.emitExpr(ctx, argExpr)[0]
	}

	// 2b. mem.Ref[U] / mem.Mut[U] -> C pointer (`*T` or `void *`): extract
	// field 0 (`ptr *U`) so BorrowCheckPass preserves read-only & loan tracking.
	if elemU, ok := memBorrowElemType(srcT); ok {
		fieldPtrT := b.GetStoredType(ctx, types.NewPointer(elemU))
		ext := goir.NewExtractOperation(b.ctx, 0, fieldPtrT, val, location)
		appendOperation(ctx, ext)
		res := resultOf(ext)
		dstStored := b.cFieldStoredType(ctx, dstT)
		if !res.Type().Equal(dstStored) {
			return b.bitcastTo(ctx, res, dstStored, location)
		}
		return res
	}

	// 3. Any *T -> void* (unsafe.Pointer).
	if basic, ok := dstUnder.(*types.Basic); ok && basic.Kind() == types.UnsafePointer {
		if _, isPtr := types.Unalias(srcT).Underlying().(*types.Pointer); isPtr {
			return b.bitcastTo(ctx, val, b.ptr, location)
		}
	}

	// 4. unsafe.Pointer -> *E, *[N]E -> *E, or opt-in []E -> *E.
	if dstPtr, ok := dstUnder.(*types.Pointer); ok {
		dstStored := b.cFieldStoredType(ctx, dstT)
		switch srcU := types.Unalias(srcT).Underlying().(type) {
		case *types.Basic:
			if srcU.Kind() == types.UnsafePointer {
				return b.bitcastTo(ctx, val, dstStored, location)
			}
		case *types.Pointer:
			if arr, ok := types.Unalias(srcU.Elem()).Underlying().(*types.Array); ok && types.Identical(arr.Elem(), dstPtr.Elem()) {
				gep := goir.NewCByteGEPOperation(b.ctx, dstStored, val, 0, location)
				appendOperation(ctx, gep)
				return resultOf(gep)
			}
		case *types.Slice:
			if pmeta.IsSlicePtr && types.Identical(srcU.Elem(), dstPtr.Elem()) {
				// Extract data pointer (field 0) from Go slice struct {ptr, len, cap}.
				ext := goir.NewExtractOperation(b.ctx, 0, dstStored, val, location)
				appendOperation(ctx, ext)
				return resultOf(ext)
			}
		}
	}

	// Fallback: standard Go assignable coercion.
	return b.emitAssignableValue(ctx, dstT, srcT, val, location)
}

func (b *Builder) emitCVariadicArg(ctx context.Context, argExpr ast.Expr, location mlir.LocationLike) mlir.ValueLike {
	info := currentInfo(ctx)
	if tv, ok := info.Types[argExpr]; ok && tv.Value != nil {
		switch tv.Value.Kind() {
		case constant.String:
			op := goir.NewCCStringOperation(b.ctx, goir.NewPointerType(b.si8), constant.StringVal(tv.Value), location)
			appendOperation(ctx, op)
			return resultOf(op)
		case constant.Int:
			return b.emitConstantValue(ctx, tv.Value, types.Typ[types.Int32], location)
		case constant.Float:
			return b.emitConstantValue(ctx, tv.Value, types.Typ[types.Float64], location)
		}
	}
	val := b.emitExpr(ctx, argExpr)[0]
	argT := b.typeOf(ctx, argExpr)
	// C default argument promotions for variadics: float32 -> float64,
	// bool/int8/int16/uint8/uint16 -> int32/uint32.
	if basic, ok := baseType(argT).(*types.Basic); ok {
		switch basic.Kind() {
		case types.Float32:
			return b.emitTypeConversion(ctx, val, argT, types.Typ[types.Float64], location)
		case types.Int8, types.Int16:
			return b.emitTypeConversion(ctx, val, argT, types.Typ[types.Int32], location)
		case types.Uint8, types.Uint16:
			return b.emitTypeConversion(ctx, val, argT, types.Typ[types.Uint32], location)
		}
	}
	return val
}

func (b *Builder) tryEmitCTrampoline(ctx context.Context, argExpr ast.Expr, location mlir.LocationLike) (mlir.ValueLike, bool) {
	expr := ast.Unparen(argExpr)
	switch e := expr.(type) {
	case *ast.Ident:
		if fnObj, ok := b.objectOf(ctx, e).(*types.Func); ok && fnObj.Signature().Recv() == nil {
			sym := b.resolveSymbol(qualifiedFuncName(fnObj))
			b.queueJob(ctx, sym)
			sigT := b.GetType(ctx, fnObj.Signature())
			op := goir.NewCTrampolineOperation(b.ctx, b.ptr, sym, sigT, location)
			appendOperation(ctx, op)
			return resultOf(op), true
		}
	case *ast.SelectorExpr:
		if fnObj, ok := b.objectOf(ctx, e.Sel).(*types.Func); ok && fnObj.Signature().Recv() == nil {
			if types.IsCObject(fnObj) {
				sym := fnObj.Name()
				if m := types.GetCObjectMeta(fnObj); m != nil {
					if m.LinkName != "" {
						sym = m.LinkName
					}
					if m.IsInline {
						if !strings.HasPrefix(sym, "__sigo_cinline_") {
							sym = "__sigo_cinline_" + fnObj.Name()
						}
						b.recordCInlineCall(fnObj)
					}
				}
				sigT := b.GetType(ctx, fnObj.Signature())
				op := goir.NewCTrampolineOperation(b.ctx, b.ptr, sym, sigT, location)
				appendOperation(ctx, op)
				return resultOf(op), true
			}
			sym := b.resolveSymbol(qualifiedFuncName(fnObj))
			b.queueJob(ctx, sym)
			sigT := b.GetType(ctx, fnObj.Signature())
			op := goir.NewCTrampolineOperation(b.ctx, b.ptr, sym, sigT, location)
			appendOperation(ctx, op)
			return resultOf(op), true
		}
	case *ast.FuncLit:
		// Emit the non-capturing function literal as a direct C-ABI top-level
		// function WITHOUT a hidden closure `captures` argument, and return
		// its address via `go.c.trampoline`.
		enclosingData := currentFuncData(ctx)
		info := currentInfo(ctx)
		origSig := b.typeOf(ctx, e).(*types.Signature)
		T := b.GetType(ctx, origSig).(goir.FunctionType)

		cAnonSym := fmt.Sprintf("c_anon_func_%s", b.locationHashString(e.Pos()))
		cAnonLinkage := ""
		if enclosingData != nil && len(enclosingData.typeMap) > 0 {
			cAnonSym = fmt.Sprintf("%s$%s", enclosingData.linkname, cAnonSym)
			cAnonLinkage = "linkonce_odr"
		}
		cAnonData := &funcData{
			symbol:         cAnonSym,
			linkname:       cAnonSym,
			linkage:        cAnonLinkage,
			funcType:       e.Type,
			mlirType:       T,
			signature:      origSig,
			body:           e.Body,
			pos:            e.Pos(),
			locals:         map[types.Object]Value{},
			anonymousFuncs: map[*ast.FuncLit]*funcData{},
			instances:      []*funcData{},
			typeMap:        TypeParamMap{},
			scope:          info.Scopes[e.Type],
			info:           info,
			isAnonymous:    false,
		}
		if enclosingData != nil {
			cAnonData.typeMap = enclosingData.typeMap
		}
		b.addToJobQueue(ctx, cAnonData)
		op := goir.NewCTrampolineOperation(b.ctx, b.ptr, cAnonSym, T, location)
		appendOperation(ctx, op)
		return resultOf(op), true
	}
	return nil, false
}

func memBorrowElemType(T types.Type) (types.Type, bool) {
	named, ok := types.Unalias(T).(*types.Named)
	if !ok || named == nil || named.Obj() == nil || named.Obj().Pkg() == nil {
		return nil, false
	}
	if named.Obj().Pkg().Path() != "mem" {
		return nil, false
	}
	n := named.Obj().Name()
	if n != "Ref" && n != "Mut" {
		return nil, false
	}
	targs := named.TypeArgs()
	if targs == nil || targs.Len() != 1 {
		return nil, false
	}
	return targs.At(0), true
}

func isCCharPointerGoType(T types.Type) bool {
	p, ok := types.Unalias(T).Underlying().(*types.Pointer)
	if !ok {
		return false
	}
	b, ok := types.Unalias(p.Elem()).Underlying().(*types.Basic)
	return ok && (b.Kind() == types.Int8 || b.Kind() == types.Uint8)
}

func (b *Builder) recordCInlineCall(funcObj *types.Func) {
	if b.config.Program == nil || funcObj == nil || funcObj.Pkg() == nil {
		return
	}
	p := b.config.Program
	p.cInlineMu.Lock()
	defer p.cInlineMu.Unlock()
	if p.CInlineFuncs == nil {
		p.CInlineFuncs = make(map[string]map[string]bool)
	}
	pkgPath := funcObj.Pkg().Path()
	if p.CInlineFuncs[pkgPath] == nil {
		p.CInlineFuncs[pkgPath] = make(map[string]bool)
	}
	p.CInlineFuncs[pkgPath][funcObj.Name()] = true
}

// isCGlobalSelector reports whether expr is a qualified reference to a C
// package-level global variable (`cpkg.global_var`).
func (b *Builder) isCGlobalSelector(ctx context.Context, expr *ast.SelectorExpr) (*types.Var, bool) {
	info := currentInfo(ctx)
	if info.Selections[expr] != nil {
		return nil, false
	}
	v, ok := b.objectOf(ctx, expr.Sel).(*types.Var)
	if !ok || !types.IsCObject(v) {
		return nil, false
	}
	return v, true
}

// isCFieldSelector reports whether expr selects a field of a C struct/union.
func (b *Builder) isCFieldSelector(ctx context.Context, expr *ast.SelectorExpr) (*types.Selection, *types.Var, bool) {
	info := currentInfo(ctx)
	sel := info.Selections[expr]
	if sel == nil || sel.Kind() != types.FieldVal {
		return nil, nil, false
	}
	fld, ok := sel.Obj().(*types.Var)
	if !ok || !types.IsCObject(fld) {
		return nil, nil, false
	}
	return sel, fld, true
}

// emitCFuncLiteralOrNamedCheck prevents unused fmt import while formatting
// clear error messages if needed.
var _ = fmt.Sprintf

func isCgoVarArgsType(T types.Type) bool {
	if T == nil {
		return false
	}
	named, ok := types.Unalias(T).(*types.Named)
	return ok && named != nil && named.Obj() != nil && named.Obj().Pkg() != nil &&
		named.Obj().Pkg().Path() == "runtime/cgo" && named.Obj().Name() == "VarArgs"
}

func hasTrailingCgoVarArgs(sig *types.Signature) bool {
	if sig == nil || sig.Recv() != nil || sig.Params().Len() < 2 {
		return false
	}
	return isCgoVarArgsType(sig.Params().At(sig.Params().Len() - 1).Type())
}

func (b *Builder) createCVarArgFuncMLIRType(ctx context.Context, sig *types.Signature) goir.FunctionType {
	n := sig.Params().Len() - 1
	inputs := make([]mlir.TypeLike, n)
	for i := 0; i < n; i++ {
		inputs[i] = b.GetStoredType(ctx, sig.Params().At(i).Type())
	}
	results := make([]mlir.TypeLike, sig.Results().Len())
	for i := 0; i < sig.Results().Len(); i++ {
		results[i] = b.GetStoredType(ctx, sig.Results().At(i).Type())
	}
	return goir.NewFunctionType(b.ctx, nil, inputs, results)
}

// matchRawCFuncCastExpr recognizes `cgo.Func[Fn](ptr)` or `cPkg.cb_t(ptr)` and
// returns the underlying raw pointer expression.
func (b *Builder) matchRawCFuncCastExpr(ctx context.Context, expr ast.Expr) (ast.Expr, bool) {
	inner, ok := ast.Unparen(expr).(*ast.CallExpr)
	if !ok || len(inner.Args) != 1 {
		return nil, false
	}
	info := currentInfo(ctx)
	if obj, ok := b.objectOf(ctx, inner.Fun).(*types.Func); ok && qualifiedFuncName(obj) == "runtime/cgo.Func" {
		return inner.Args[0], true
	}
	if tv, ok := info.Types[inner.Fun]; ok && tv.IsType() && isCFuncPtrType(tv.Type) {
		if isUnsafePointer(b.typeOf(ctx, inner.Args[0])) {
			return inner.Args[0], true
		}
	}
	return nil, false
}

// matchDirectCFuncCastCall matches `cgo.Func[Fn](ptr)(args...)` and
// `cPkg.cb_t(ptr)(args...)` so direct invocations lower straight to a single
// `go.call_indirect` without synthesizing or calling a closure thunk.
func (b *Builder) matchDirectCFuncCastCall(ctx context.Context, call *ast.CallExpr) (ast.Expr, *types.Signature, bool) {
	inner, ok := ast.Unparen(call.Fun).(*ast.CallExpr)
	if !ok || len(inner.Args) != 1 {
		return nil, nil, false
	}
	info := currentInfo(ctx)
	if obj, ok := b.objectOf(ctx, inner.Fun).(*types.Func); ok && qualifiedFuncName(obj) == "runtime/cgo.Func" {
		if tv, ok := info.Types[inner]; ok {
			if sig, ok := baseType(tv.Type).(*types.Signature); ok {
				return inner.Args[0], sig, true
			}
		}
	}
	if tv, ok := info.Types[inner.Fun]; ok && tv.IsType() && isCFuncPtrType(tv.Type) {
		if isUnsafePointer(b.typeOf(ctx, inner.Args[0])) {
			if sig, ok := baseType(tv.Type).(*types.Signature); ok {
				return inner.Args[0], sig, true
			}
		}
	}
	return nil, nil, false
}

// emitRawCFuncPtrCall lowers a direct `cgo.Func[Fn](ptr)(args...)` or
// `cPkg.cb_t(ptr)(args...)` call directly to `go.call_indirect` in the caller's
// section (e.g. `.iram1`) with zero wrapper overhead.
func (b *Builder) emitRawCFuncPtrCall(ctx context.Context, expr *ast.CallExpr, rawPtrExpr ast.Expr, sig *types.Signature) []mlir.ValueLike {
	location := b.location(ctx, expr.Lparen)
	fnPtrVal := b.emitExpr(ctx, rawPtrExpr)[0]
	if !fnPtrVal.Type().Equal(b.ptr) {
		fnPtrVal = b.bitcastTo(ctx, fnPtrVal, b.ptr, location)
	}

	fixedParams := sig.Params().Len()
	if sig.Variadic() && fixedParams > 0 {
		fixedParams--
	}

	operands := make([]mlir.ValueLike, 0, len(expr.Args))
	for i, argExpr := range expr.Args {
		if i < fixedParams {
			paramT := sig.Params().At(i).Type()
			operands = append(operands, b.coerceCValue(ctx, argExpr, nil, b.typeOf(ctx, argExpr), paramT, types.CParamMeta{}, location))
		} else {
			operands = append(operands, b.emitCVariadicArg(ctx, argExpr, location))
		}
	}

	resultTypes := make([]mlir.TypeLike, 0, sig.Results().Len())
	for i := 0; i < sig.Results().Len(); i++ {
		resultTypes = append(resultTypes, b.cFieldStoredType(ctx, sig.Results().At(i).Type()))
	}

	callOp := goir.NewCallIndirectOperation(b.ctx, fnPtrVal, resultTypes, operands, location)
	appendOperation(ctx, callOp)
	return resultsOf(callOp)
}

// emitCgoFuncValue wraps an opaque C function pointer into a zero-allocation
// Go function value `{thunk, rawPtr}` whose thunk forwards calls to
// `go.call_indirect rawPtr(args...)`.
func (b *Builder) emitCgoFuncValue(ctx context.Context, rawPtr mlir.ValueLike, sig *types.Signature, location mlir.LocationLike) mlir.Value {
	thunkSym, thunkFuncT := b.getOrCreateCFuncThunk(ctx, sig)
	addrOp := goir.NewAddressOfOperation(b.ctx, thunkSym, goir.NewPointerType(thunkFuncT), location)
	appendOperation(ctx, addrOp)
	return b.createFunctionValue(ctx, resultOf(addrOp), rawPtr, 0, location)
}

// emitNullableCgoFuncValue wraps a possibly-NULL raw C function pointer into a
// Go function value (`_func`), preserving `nil` when rawPtr is NULL so `fn == nil`
// evaluates to true.
func (b *Builder) emitNullableCgoFuncValue(ctx context.Context, rawPtr mlir.ValueLike, sig *types.Signature, location mlir.LocationLike) mlir.Value {
	if !rawPtr.Type().Equal(b.ptr) {
		rawPtr = b.bitcastTo(ctx, rawPtr, b.ptr, location)
	}
	isNil := b.emitIsNil(ctx, types.Typ[types.UnsafePointer], rawPtr, location)
	zeroFn := b.emitZeroValue(ctx, sig, location)

	wrapBlock := mlir.NewBlock(nil, nil)
	doneBlock := mlir.NewBlock([]mlir.TypeLike{b._func}, []mlir.LocationLike{location})
	appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, isNil, doneBlock, []mlir.ValueLike{zeroFn}, wrapBlock, nil, location))

	buildBlock(ctx, wrapBlock, func() {
		wrapped := b.emitCgoFuncValue(ctx, rawPtr, sig, location)
		appendOperation(ctx, goir.NewBranchOperation(b.ctx, doneBlock, []mlir.ValueLike{wrapped}, location))
	})
	appendBlock(ctx, wrapBlock)
	appendBlock(ctx, doneBlock)
	setCurrentBlock(ctx, doneBlock)
	return doneBlock.Argument(0).AsValue()
}

// emitCGoExportABIShims emits void-returning GoIR helper functions
// (`__sigo_cgo_export_<ExportName>`) for `//export` functions in pkg whose
// signatures require a Clang-compiled C-ABI wrapper (multi-return or aggregate
// parameters/results). Aggregate params are received via pointer and all
// results are stored through individual typed out-pointers.
func (b *Builder) emitCGoExportABIShims(ctx context.Context, pkg *Package) {
	if b.config.Program == nil || len(b.config.Program.CGoExports) == 0 || pkg == nil {
		return
	}
	var shims []CGoExportDecl
	seen := make(map[string]bool)
	for _, list := range b.config.Program.CGoExports {
		for _, exp := range list {
			if exp.ShimSymbol == "" || exp.Signature == nil || exp.PkgPath != pkg.PkgPath || seen[exp.ShimSymbol] {
				continue
			}
			seen[exp.ShimSymbol] = true
			shims = append(shims, exp)
		}
	}
	if len(shims) == 0 {
		return
	}
	sort.Slice(shims, func(i, j int) bool {
		return shims[i].ShimSymbol < shims[j].ShimSymbol
	})

	for _, exp := range shims {
		sig := exp.Signature
		params := sig.Params()
		results := sig.Results()
		numParams := 0
		if params != nil {
			numParams = params.Len()
		}
		numResults := 0
		if results != nil {
			numResults = results.Len()
		}

		shimParamTypes := make([]mlir.TypeLike, 0, numParams+numResults)
		paramLocs := make([]mlir.LocationLike, 0, numParams+numResults)
		for i := 0; i < numParams; i++ {
			pT := params.At(i).Type()
			storedT := b.GetStoredType(ctx, pT)
			if IsCExportAggregateType(pT) {
				shimParamTypes = append(shimParamTypes, goir.NewPointerType(storedT))
			} else {
				shimParamTypes = append(shimParamTypes, storedT)
			}
			paramLocs = append(paramLocs, b._noLoc)
		}
		goResTypes := make([]mlir.TypeLike, 0, numResults)
		for j := 0; j < numResults; j++ {
			rT := results.At(j).Type()
			storedT := b.GetStoredType(ctx, rT)
			goResTypes = append(goResTypes, storedT)
			shimParamTypes = append(shimParamTypes, goir.NewPointerType(storedT))
			paramLocs = append(paramLocs, b._noLoc)
		}

		region := mlir.NewRegion()
		bodyCtx := newContextWithRegion(ctx, region)
		bodyCtx = newContextWithCurrentBlock(bodyCtx)
		entryBlock := mlir.NewBlock(shimParamTypes, paramLocs)
		region.AppendOwnedBlock(entryBlock)

		buildBlock(bodyCtx, entryBlock, func() {
			callArgs := make([]mlir.ValueLike, numParams)
			for i := 0; i < numParams; i++ {
				pT := params.At(i).Type()
				argVal := entryBlock.Argument(i)
				if IsCExportAggregateType(pT) {
					callArgs[i] = b.emitLoad(bodyCtx, argVal, b.GetStoredType(bodyCtx, pT), b._noLoc)
				} else {
					callArgs[i] = argVal
				}
			}
			targetSym := b.resolveSymbol(exp.GoSymbol)
			b.queueJob(bodyCtx, targetSym)
			callOp := goir.NewCallOperation(b.ctx, targetSym, goResTypes, callArgs, b._noLoc)
			appendOperation(bodyCtx, callOp)
			resVals := resultsOf(callOp)
			for j := 0; j < numResults; j++ {
				b.emitStore(bodyCtx, resVals[j], entryBlock.Argument(numParams+j), b._noLoc)
			}
			appendOperation(bodyCtx, goir.NewReturnOperation(b.ctx, nil, b._noLoc))
		})

		shimFuncT := goir.NewFunctionType(b.ctx, nil, shimParamTypes, nil)
		funcOp := mlir.NewOperationState("go.func", b._noLoc).
			AddOwnedRegions(region).
			AddAttributes(
				b.namedOf("function_type", mlir.NewTypeAttr(shimFuncT)),
				b.namedOf("sym_name", mlir.NewStringAttr(b.config.Ctx, exp.ShimSymbol)),
				b.namedOf("sym_visibility", mlir.NewStringAttr(b.config.Ctx, "public")),
				b.namedOf("llvm.linkage", mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageExternal)),
				b.namedOf("go.exported", mlir.NewUnitAttr(b.ctx)),
				b.namedOf("go.trusted", mlir.NewUnitAttr(b.ctx)),
			).
			Create()

		b.addToModuleMutex.Lock()
		b.addToModule[exp.ShimSymbol] = funcOp
		b.addToModuleMutex.Unlock()
	}
}

func (b *Builder) getOrCreateCFuncThunk(ctx context.Context, sig *types.Signature) (string, goir.FunctionType) {
	key := b.canonicalTypeKey(ctx, sig)
	thunkSym := fmt.Sprintf("__sigo_cfunc_thunk_%x", hashString64(key))

	b.thunkMutex.Lock()
	defer b.thunkMutex.Unlock()

	if existing, ok := b.thunkTypes[thunkSym]; ok {
		return thunkSym, existing.t
	}

	numParams := sig.Params().Len()
	paramTypes := make([]mlir.TypeLike, numParams+1)
	paramLocs := make([]mlir.LocationLike, numParams+1)
	paramTypes[0] = b.ptr
	paramLocs[0] = b._noLoc
	for i := 0; i < numParams; i++ {
		paramTypes[i+1] = b.GetStoredType(ctx, sig.Params().At(i).Type())
		paramLocs[i+1] = b._noLoc
	}

	resultTypes := make([]mlir.TypeLike, sig.Results().Len())
	for i := 0; i < sig.Results().Len(); i++ {
		resultTypes[i] = b.GetStoredType(ctx, sig.Results().At(i).Type())
	}

	region := mlir.NewRegion()
	thunkCtx := newContextWithRegion(ctx, region)
	thunkCtx = newContextWithCurrentBlock(thunkCtx)

	entryBlock := mlir.NewBlock(paramTypes, paramLocs)
	region.AppendOwnedBlock(entryBlock)
	buildBlock(thunkCtx, entryBlock, func() {
		rawFn := entryBlock.Argument(0)
		forwardArgs := make([]mlir.ValueLike, 0, numParams)
		for i := 1; i < entryBlock.NumArguments(); i++ {
			forwardArgs = append(forwardArgs, entryBlock.Argument(i))
		}
		callOp := goir.NewCallIndirectOperation(b.ctx, rawFn, resultTypes, forwardArgs, b._noLoc)
		appendOperation(thunkCtx, callOp)
		returnOp := goir.NewReturnOperation(b.ctx, resultsOf(callOp), b._noLoc)
		appendOperation(thunkCtx, returnOp)
	})

	thunkFuncType := goir.NewFunctionType(b.ctx, nil, paramTypes, resultTypes)
	funcOp := mlir.NewOperationState("go.func", b._noLoc).
		AddOwnedRegions(region).
		AddAttributes(
			mlir.NewNamedAttribute("function_type", mlir.NewTypeAttr(thunkFuncType)),
			mlir.NewNamedAttribute("sym_name", mlir.NewStringAttr(b.config.Ctx, thunkSym)),
			mlir.NewNamedAttribute("sym_visibility", mlir.NewStringAttr(b.config.Ctx, "private")),
			mlir.NewNamedAttribute("llvm.linkage", mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageLinkonceODR))).
		Create()

	b.addToModuleMutex.Lock()
	b.addToModule[thunkSym] = funcOp
	b.addToModuleMutex.Unlock()

	b.thunks[thunkSym] = struct{}{}
	b.thunkTypes[thunkSym] = thunkType{t: thunkFuncType}
	return thunkSym, thunkFuncType
}

func hashString64(s string) uint64 {
	var h uint64 = 14695981039346656037
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return h
}

// emitCGoHelperCall lowers the five upstream CGo conversion helpers
// (C.CString, C.CBytes, C.GoString, C.GoStringN, C.GoBytes) using GoIR dialect
// built-in operations and libc `go.c.call` (malloc/strlen), with zero direct
// runtime.* calls.
func (b *Builder) emitCGoHelperCall(
	ctx context.Context,
	expr *ast.CallExpr,
	funcObj *types.Func,
	helper string,
	location mlir.LocationLike,
) []mlir.ValueLike {
	bytePtrT := goir.NewPointerType(b.ui8)
	byteSliceT := goir.NewSliceType(b.ui8)
	stringT := goir.NewStringType(b.ctx)
	uptrT := b.GetStoredType(ctx, types.Typ[types.Uintptr])

	switch helper {
	case "CString":
		sVal := b.emitExpr(ctx, expr.Args[0])[0]
		sVal = b.emitAssignableValue(ctx, types.Typ[types.String], b.typeOf(ctx, expr.Args[0]), sVal, location)
		lenOp := goir.NewBuiltInCallOperation(b.ctx, "len", []mlir.TypeLike{b.si}, []mlir.ValueLike{sVal}, location)
		appendOperation(ctx, lenOp)
		nVal := resultOf(lenOp)

		nUptr := b.emitTypeConversion(ctx, nVal, types.Typ[types.Int], types.Typ[types.Uintptr], location)
		oneUptr := b.emitConstInt(ctx, 1, uptrT, location)
		allocSzOp := goir.NewAddIOperation(b.ctx, uptrT, nUptr, oneUptr, location)
		appendOperation(ctx, allocSzOp)
		mallocOp := goir.NewCCallOperation(b.ctx, "malloc", []mlir.TypeLike{b.ptr}, []mlir.ValueLike{resultOf(allocSzOp)}, false, -1, 0, 0, false, location)
		appendOperation(ctx, mallocOp)
		rawP := resultOf(mallocOp)

		isNil := b.emitIsNil(ctx, types.Typ[types.UnsafePointer], rawP, location)

		copyBlock := mlir.NewBlock(nil, nil)
		doneBlock := mlir.NewBlock(nil, nil)

		appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, isNil, doneBlock, nil, copyBlock, nil, location))

		buildBlock(ctx, copyBlock, func() {
			zeroInt := b.emitConstInt(ctx, 0, b.si, location)
			hasBytesOp := goir.NewCmpIOperation(b.ctx, b.i1, b.cmpIPredicate(token.GTR, false), nVal, zeroInt, location)
			appendOperation(ctx, hasBytesOp)

			doCopyBlock := mlir.NewBlock(nil, nil)
			nulBlock := mlir.NewBlock(nil, nil)
			appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, resultOf(hasBytesOp), doCopyBlock, nil, nulBlock, nil, location))

			buildBlock(ctx, doCopyBlock, func() {
				bp := b.bitcastTo(ctx, rawP, bytePtrT, location)
				dstSliceOp := goir.NewBuiltInCallOperation(b.ctx, "unsafe.Slice", []mlir.TypeLike{byteSliceT}, []mlir.ValueLike{bp, nVal}, location)
				appendOperation(ctx, dstSliceOp)
				copyOp := goir.NewBuiltInCallOperation(b.ctx, "copy", []mlir.TypeLike{b.si}, []mlir.ValueLike{resultOf(dstSliceOp), sVal}, location)
				appendOperation(ctx, copyOp)
				appendOperation(ctx, goir.NewBranchOperation(b.ctx, nulBlock, nil, location))
			})
			appendBlock(ctx, doCopyBlock)

			buildBlock(ctx, nulBlock, func() {
				endPOp := goir.NewBuiltInCallOperation(b.ctx, "unsafe.Add", []mlir.TypeLike{b.ptr}, []mlir.ValueLike{rawP, nVal}, location)
				appendOperation(ctx, endPOp)
				endBP := b.bitcastTo(ctx, resultOf(endPOp), bytePtrT, location)
				zeroByte := b.emitConstInt(ctx, 0, b.ui8, location)
				appendOperation(ctx, goir.NewAlignedStoreOperation(b.ctx, zeroByte, endBP, false, 0, location))
				appendOperation(ctx, goir.NewBranchOperation(b.ctx, doneBlock, nil, location))
			})
			appendBlock(ctx, nulBlock)
		})
		appendBlock(ctx, copyBlock)
		appendBlock(ctx, doneBlock)
		setCurrentBlock(ctx, doneBlock)

		resT := b.cFieldStoredType(ctx, funcObj.Signature().Results().At(0).Type())
		res := b.bitcastTo(ctx, rawP, resT, location)
		return []mlir.ValueLike{res}

	case "CBytes":
		bVal := b.emitExpr(ctx, expr.Args[0])[0]
		bVal = b.emitAssignableValue(ctx, types.NewSlice(types.Typ[types.Byte]), b.typeOf(ctx, expr.Args[0]), bVal, location)
		lenOp := goir.NewBuiltInCallOperation(b.ctx, "len", []mlir.TypeLike{b.si}, []mlir.ValueLike{bVal}, location)
		appendOperation(ctx, lenOp)
		nVal := resultOf(lenOp)

		zeroInt := b.emitConstInt(ctx, 0, b.si, location)
		hasBytesOp := goir.NewCmpIOperation(b.ctx, b.i1, b.cmpIPredicate(token.GTR, false), nVal, zeroInt, location)
		appendOperation(ctx, hasBytesOp)

		nUptr := b.emitTypeConversion(ctx, nVal, types.Typ[types.Int], types.Typ[types.Uintptr], location)
		oneUptr := b.emitConstInt(ctx, 1, uptrT, location)

		allocBlock := mlir.NewBlock([]mlir.TypeLike{uptrT}, []mlir.LocationLike{location})
		appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, resultOf(hasBytesOp), allocBlock, []mlir.ValueLike{nUptr}, allocBlock, []mlir.ValueLike{oneUptr}, location))
		appendBlock(ctx, allocBlock)
		setCurrentBlock(ctx, allocBlock)

		allocSz := allocBlock.Argument(0).AsValue()
		mallocOp := goir.NewCCallOperation(b.ctx, "malloc", []mlir.TypeLike{b.ptr}, []mlir.ValueLike{allocSz}, false, -1, 0, 0, false, location)
		appendOperation(ctx, mallocOp)
		rawP := resultOf(mallocOp)

		isNil := b.emitIsNil(ctx, types.Typ[types.UnsafePointer], rawP, location)

		nonNilBlock := mlir.NewBlock(nil, nil)
		doneBlock := mlir.NewBlock(nil, nil)
		appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, isNil, doneBlock, nil, nonNilBlock, nil, location))

		buildBlock(ctx, nonNilBlock, func() {
			hasDataOp := goir.NewCmpIOperation(b.ctx, b.i1, b.cmpIPredicate(token.GTR, false), nVal, zeroInt, location)
			appendOperation(ctx, hasDataOp)
			doCopyBlock := mlir.NewBlock(nil, nil)
			appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, resultOf(hasDataOp), doCopyBlock, nil, doneBlock, nil, location))
			buildBlock(ctx, doCopyBlock, func() {
				bp := b.bitcastTo(ctx, rawP, bytePtrT, location)
				dstSliceOp := goir.NewBuiltInCallOperation(b.ctx, "unsafe.Slice", []mlir.TypeLike{byteSliceT}, []mlir.ValueLike{bp, nVal}, location)
				appendOperation(ctx, dstSliceOp)
				copyOp := goir.NewBuiltInCallOperation(b.ctx, "copy", []mlir.TypeLike{b.si}, []mlir.ValueLike{resultOf(dstSliceOp), bVal}, location)
				appendOperation(ctx, copyOp)
				appendOperation(ctx, goir.NewBranchOperation(b.ctx, doneBlock, nil, location))
			})
			appendBlock(ctx, doCopyBlock)
		})
		appendBlock(ctx, nonNilBlock)
		appendBlock(ctx, doneBlock)
		setCurrentBlock(ctx, doneBlock)
		return []mlir.ValueLike{rawP}

	case "GoString":
		pVal := b.coerceCValue(ctx, expr.Args[0], nil, b.typeOf(ctx, expr.Args[0]), funcObj.Signature().Params().At(0).Type(), types.CParamMeta{IsCCharPtr: true}, location)
		pPtr := b.bitcastTo(ctx, pVal, b.ptr, location)

		isNil := b.emitIsNil(ctx, types.Typ[types.UnsafePointer], pPtr, location)

		emptyStrOp := goir.NewZeroOperation(b.ctx, stringT, location)
		appendOperation(ctx, emptyStrOp)
		emptyStr := resultOf(emptyStrOp)
		nonNilBlock := mlir.NewBlock(nil, nil)
		doneBlock := mlir.NewBlock([]mlir.TypeLike{stringT}, []mlir.LocationLike{location})
		appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, isNil, doneBlock, []mlir.ValueLike{emptyStr}, nonNilBlock, nil, location))

		buildBlock(ctx, nonNilBlock, func() {
			strlenOp := goir.NewCCallOperation(b.ctx, "strlen", []mlir.TypeLike{uptrT}, []mlir.ValueLike{pPtr}, false, -1, 0, 0, false, location)
			appendOperation(ctx, strlenOp)
			nVal := b.emitTypeConversion(ctx, resultOf(strlenOp), types.Typ[types.Uintptr], types.Typ[types.Int], location)
			zeroInt := b.emitConstInt(ctx, 0, b.si, location)
			hasBytesOp := goir.NewCmpIOperation(b.ctx, b.i1, b.cmpIPredicate(token.GTR, false), nVal, zeroInt, location)
			appendOperation(ctx, hasBytesOp)

			copyBlock := mlir.NewBlock(nil, nil)
			appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, resultOf(hasBytesOp), copyBlock, nil, doneBlock, []mlir.ValueLike{emptyStr}, location))

			buildBlock(ctx, copyBlock, func() {
				makeOp := goir.NewBuiltInCallOperation(b.ctx, "make", []mlir.TypeLike{byteSliceT}, []mlir.ValueLike{nVal}, location)
				appendOperation(ctx, makeOp)
				dstBuf := resultOf(makeOp)
				bp := b.bitcastTo(ctx, pPtr, bytePtrT, location)
				srcSliceOp := goir.NewBuiltInCallOperation(b.ctx, "unsafe.Slice", []mlir.TypeLike{byteSliceT}, []mlir.ValueLike{bp, nVal}, location)
				appendOperation(ctx, srcSliceOp)
				copyOp := goir.NewBuiltInCallOperation(b.ctx, "copy", []mlir.TypeLike{b.si}, []mlir.ValueLike{dstBuf, resultOf(srcSliceOp)}, location)
				appendOperation(ctx, copyOp)
				strOp := goir.NewSliceToStringOperation(b.ctx, dstBuf, stringT, location)
				appendOperation(ctx, strOp)
				appendOperation(ctx, goir.NewBranchOperation(b.ctx, doneBlock, []mlir.ValueLike{resultOf(strOp)}, location))
			})
			appendBlock(ctx, copyBlock)
		})
		appendBlock(ctx, nonNilBlock)
		appendBlock(ctx, doneBlock)
		setCurrentBlock(ctx, doneBlock)
		return []mlir.ValueLike{doneBlock.Argument(0).AsValue()}

	case "GoStringN", "GoBytes":
		pVal := b.coerceCValue(ctx, expr.Args[0], nil, b.typeOf(ctx, expr.Args[0]), funcObj.Signature().Params().At(0).Type(), types.CParamMeta{IsVoidPtr: helper == "GoBytes", IsCCharPtr: helper == "GoStringN"}, location)
		pPtr := b.bitcastTo(ctx, pVal, b.ptr, location)
		nArg := b.coerceCValue(ctx, expr.Args[1], nil, b.typeOf(ctx, expr.Args[1]), funcObj.Signature().Params().At(1).Type(), types.CParamMeta{}, location)
		nVal := b.emitTypeConversion(ctx, nArg, funcObj.Signature().Params().At(1).Type(), types.Typ[types.Int], location)

		resT := mlir.TypeLike(stringT)
		if helper == "GoBytes" {
			resT = byteSliceT
		}
		zeroResOp := goir.NewZeroOperation(b.ctx, resT, location)
		appendOperation(ctx, zeroResOp)
		zeroRes := resultOf(zeroResOp)

		isNil := b.emitIsNil(ctx, types.Typ[types.UnsafePointer], pPtr, location)

		checkLenBlock := mlir.NewBlock(nil, nil)
		doneBlock := mlir.NewBlock([]mlir.TypeLike{resT}, []mlir.LocationLike{location})
		appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, isNil, doneBlock, []mlir.ValueLike{zeroRes}, checkLenBlock, nil, location))

		buildBlock(ctx, checkLenBlock, func() {
			zeroInt := b.emitConstInt(ctx, 0, b.si, location)
			hasBytesOp := goir.NewCmpIOperation(b.ctx, b.i1, b.cmpIPredicate(token.GTR, false), nVal, zeroInt, location)
			appendOperation(ctx, hasBytesOp)

			copyBlock := mlir.NewBlock(nil, nil)
			appendOperation(ctx, goir.NewCondBranchOperation(b.ctx, resultOf(hasBytesOp), copyBlock, nil, doneBlock, []mlir.ValueLike{zeroRes}, location))

			buildBlock(ctx, copyBlock, func() {
				makeOp := goir.NewBuiltInCallOperation(b.ctx, "make", []mlir.TypeLike{byteSliceT}, []mlir.ValueLike{nVal}, location)
				appendOperation(ctx, makeOp)
				dstBuf := resultOf(makeOp)
				bp := b.bitcastTo(ctx, pPtr, bytePtrT, location)
				srcSliceOp := goir.NewBuiltInCallOperation(b.ctx, "unsafe.Slice", []mlir.TypeLike{byteSliceT}, []mlir.ValueLike{bp, nVal}, location)
				appendOperation(ctx, srcSliceOp)
				copyOp := goir.NewBuiltInCallOperation(b.ctx, "copy", []mlir.TypeLike{b.si}, []mlir.ValueLike{dstBuf, resultOf(srcSliceOp)}, location)
				appendOperation(ctx, copyOp)
				outVal := dstBuf
				if helper == "GoStringN" {
					strOp := goir.NewSliceToStringOperation(b.ctx, dstBuf, stringT, location)
					appendOperation(ctx, strOp)
					outVal = resultOf(strOp)
				}
				appendOperation(ctx, goir.NewBranchOperation(b.ctx, doneBlock, []mlir.ValueLike{outVal}, location))
			})
			appendBlock(ctx, copyBlock)
		})
		appendBlock(ctx, checkLenBlock)
		appendBlock(ctx, doneBlock)
		setCurrentBlock(ctx, doneBlock)
		return []mlir.ValueLike{doneBlock.Argument(0).AsValue()}
	}

	panic(fmt.Sprintf("unsupported CGo helper %q", helper))
}
