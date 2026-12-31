package ssa

import (
	"context"
	"fmt"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) emitBuiltinCall(ctx context.Context, expr *ast.CallExpr) []mlir.ValueLike {
	location := b.location(ctx, expr.Pos())
	anyType := types.NewInterfaceType(nil, nil)

	// Determine the built-in function name up front.
	var builtinName string
	switch T := ast.Unparen(expr.Fun).(type) {
	case *ast.Ident:
		if obj := b.objectOf(ctx, T); obj != nil && obj.Pkg() == types.Unsafe {
			builtinName = "unsafe." + T.Name
		} else {
			builtinName = T.Name
		}
	case *ast.SelectorExpr:
		X := ast.Unparen(T.X).(*ast.Ident)
		if pkgName, ok := b.objectOf(ctx, X).(*types.PkgName); ok && pkgName.Imported() == types.Unsafe {
			builtinName = "unsafe." + T.Sel.Name
		} else {
			builtinName = X.Name + "." + T.Sel.Name
		}
	}

	var signature *types.Signature
	switch T := b.typeOf(ctx, expr.Fun).(type) {
	case *types.Signature:
		signature = T
	default:
		// Create a synthetic signature.
		resultType := b.typeOf(ctx, expr)
		resultTuple := types.NewTuple(types.NewVar(token.NoPos, nil, "result", resultType))

		var inputs []*types.Var
		for _, argType := range flattenArgTypes(b.argTypes(ctx, expr.Args)) {
			if isUntyped(argType) {
				argType = types.Default(argType)
			}
			inputs = append(inputs, types.NewVar(token.NoPos, nil, fmt.Sprintf("param$%d", len(inputs)), argType))
		}
		paramsTuple := types.NewTuple(inputs...)
		signature = types.NewSignatureType(nil, nil, nil, paramsTuple, resultTuple, false)
	}

	// Built-in function name was determined above for the synthetic-signature
	// case; reuse it here.
	if builtinName == "" {
		panic("unhandled")
	}
	name := builtinName

	var results []mlir.TypeLike

	offset := 0
	switch name {
	case "unsafe.Sizeof", "unsafe.Alignof", "unsafe.Offsetof":
		resT := b.GetStoredType(ctx, b.typeOf(ctx, expr))
		resolveArgType := func(t types.Type) types.Type {
			t = resolveType(ctx, t)
			if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(t) {
				t = resolveTypeInTypeMap(t, tm)
			}
			if isUntyped(t) {
				t = types.Default(t)
			}
			return t
		}
		switch name {
		case "unsafe.Sizeof", "unsafe.Alignof":
			argStoredT := b.GetStoredType(ctx, resolveArgType(b.typeOf(ctx, expr.Args[0])))
			zeroOp := goir.NewZeroOperation(b.ctx, argStoredT, location)
			appendOperation(ctx, zeroOp)
			callOp := goir.NewBuiltInCallOperation(
				b.ctx,
				name,
				[]mlir.TypeLike{resT},
				[]mlir.ValueLike{resultOf(zeroOp)},
				location,
			)
			appendOperation(ctx, callOp)
			return resultsOf(callOp)
		case "unsafe.Offsetof":
			selExpr := ast.Unparen(expr.Args[0]).(*ast.SelectorExpr)
			sel := currentInfo(ctx).Selections[selExpr]
			curr := resolveArgType(sel.Recv())
			var total mlir.Value
			for i, idx := range sel.Index() {
				if ptr, ok := baseType(curr).(*types.Pointer); ok {
					curr = resolveArgType(ptr.Elem())
				}
				structStoredT := b.GetStoredType(ctx, curr)
				zeroOp := goir.NewZeroOperation(b.ctx, structStoredT, location)
				appendOperation(ctx, zeroOp)
				idxVal := b.emitConstInt(ctx, int64(idx), b.si, location)
				callOp := goir.NewBuiltInCallOperation(
					b.ctx,
					"unsafe.Offsetof",
					[]mlir.TypeLike{resT},
					[]mlir.ValueLike{resultOf(zeroOp), idxVal},
					location,
				)
				appendOperation(ctx, callOp)
				stepVal := resultOf(callOp).AsValue()
				if i == 0 {
					total = stepVal
				} else {
					addOp := goir.NewAddIOperation(b.ctx, resT, total, stepVal, location)
					appendOperation(ctx, addOp)
					total = resultOf(addOp).AsValue()
				}
				st := baseType(curr).(*types.Struct)
				curr = resolveArgType(st.Field(idx).Type())
			}
			return b.values(total)
		}
	case "new":
		info := currentInfo(ctx)
		if tv, ok := info.Types[expr.Args[0]]; ok && !tv.IsType() {
			ptrType := baseType(resolveType(ctx, b.typeOf(ctx, expr))).(*types.Pointer)
			elemType := ptrType.Elem()
			val := b.emitExpr(ctx, expr.Args[0])[0]
			val = b.emitAssignableValue(ctx, elemType, b.typeOf(ctx, expr.Args[0]), val, location)
			addr := b.makeCopyOf(ctx, val, elemType, location)
			resT := b.GetStoredType(ctx, b.typeOf(ctx, expr))
			if !addr.Type().Equal(resT) {
				addr = b.bitcastTo(ctx, addr, resT, location)
			}
			return b.values(addr)
		}
		results = append(results, b.GetStoredType(ctx, baseType(resolveType(ctx, b.typeOf(ctx, expr)))))
		offset = 1
	case "make":
		// First argument is a type. Unwrap named types so the verifier sees
		// the underlying map/slice/chan type.
		results = append(results, b.GetStoredType(ctx, baseType(resolveType(ctx, b.typeOf(ctx, expr)))))
		offset = 1
	case "append":
		// Unwrap named slice types so the verifier sees the underlying slice type.
		results = append(results, b.GetStoredType(ctx, baseType(resolveType(ctx, b.typeOf(ctx, expr)))))
	case "panic":
		valueType := b.typeOf(ctx, expr.Args[0])
		value := b.emitExpr(ctx, expr.Args[0])[0]
		value = b.emitInterfaceValue(ctx, anyType, valueType, value, location)
		op := goir.NewPanicOperation(b.ctx, value, location)
		appendOperation(ctx, op)
		return nil
	case "recover":
		op := goir.NewRecoverOperation(b.ctx, b._any, location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "len", "cap":
		// The length of an array, or of the array a pointer points to, is
		// part of its type. (When the operand has no calls or receives the
		// type checker folds this to a constant before we get here.)
		argType := baseType(resolveType(ctx, b.typeOf(ctx, expr.Args[0])))
		if ptr, ok := argType.(*types.Pointer); ok {
			argType = baseType(ptr.Elem())
		}
		if arrayType, ok := argType.(*types.Array); ok {
			// Evaluate the operand for its side effects.
			b.emitExpr(ctx, expr.Args[0])
			return b.values(b.emitConstInt(ctx, arrayType.Len(), b.GetStoredType(ctx, b.typeOf(ctx, expr)), location))
		}
		fallthrough
	default:
		resultType := b.typeOf(ctx, expr)
		if resultType != nil {
			switch resultType := resultType.(type) {
			case *types.Tuple:
				// Do nothing.
			default:
				results = []mlir.TypeLike{b.GetStoredType(ctx, resultType)}
			}
		}
	}

	// Emit argument values.
	// TODO: The logic below could probably be simplified.
	var operands []mlir.ValueLike
	if name == "append" && !expr.Ellipsis.IsValid() && len(expr.Args) >= 1 &&
		!isTupleType(b.typeOf(ctx, expr.Args[0])) {
		// Emit direct element operands (baseSlice, elem0, elem1, ...) so GoIR
		// lowers in-capacity appends inline without packing a temporary slice.
		sliceGoType := b.typeOf(ctx, expr)
		if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(sliceGoType) {
			sliceGoType = resolveTypeInTypeMap(sliceGoType, tm)
		}
		sliceGoType = baseType(resolveType(ctx, sliceGoType))
		elemGoType := sliceGoType.(*types.Slice).Elem()

		baseVal := b.emitExpr(ctx, expr.Args[0])[0]
		if len(results) == 1 && !baseVal.Type().Equal(results[0]) &&
			goir.GetBaseType(baseVal.Type()).Equal(results[0]) {
			baseVal = b.bitcastTo(ctx, baseVal, results[0], location)
		}
		operands = append(operands, baseVal)

		wantElemT := b.GetStoredType(ctx, elemGoType)
		resolvedElem := elemGoType
		if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(resolvedElem) {
			resolvedElem = resolveTypeInTypeMap(resolvedElem, tm)
		}
		resolvedElem = types.Unalias(resolveType(ctx, resolvedElem))
		if named, ok := resolvedElem.(*types.Named); ok && isImmutableRecursiveNamed(named) {
			switch u := types.Unalias(named.Underlying()).(type) {
			case *types.Slice:
				wantElemT = goir.NewSliceType(b.ptr)
			case *types.Chan:
				wantElemT = goir.NewChanType(b.ptr, chanDirToGoir(u.Dir()))
			case *types.Map:
				wantElemT = goir.NewMapType(b.ptr, b.ptr)
			default:
				wantElemT = b.ptr
			}
		}

		for _, argExpr := range expr.Args[1:] {
			vals := b.emitExpr(ctx, argExpr)
			argTs := flattenArgTypes([]types.Type{b.typeOf(ctx, argExpr)})
			for i, v := range vals {
				v = b.emitAssignableValue(ctx, elemGoType, argTs[i], v, location)
				if !v.Type().Equal(wantElemT) {
					if goir.GetBaseType(v.Type()).Equal(goir.GetBaseType(wantElemT)) {
						v = b.bitcastTo(ctx, v, wantElemT, location)
					} else {
						baseV := goir.GetBaseType(v.Type())
						if !v.Type().Equal(baseV) {
							v = b.bitcastTo(ctx, v, baseV, location)
						}
						switch wantElemT.(type) {
						case goir.SliceType:
							v = b.bitcastTo(ctx, v, b._slice, location)
						case goir.ChanType:
							v = b.bitcastTo(ctx, v, b._chan, location)
						case goir.MapType:
							v = b.bitcastTo(ctx, v, b._map, location)
						}
						v = b.bitcastTo(ctx, v, wantElemT, location)
					}
				}
				operands = append(operands, v)
			}
		}
	} else if signature.Variadic() {
		operands = b.emitCallArgs(ctx, signature, expr)
		if name == "append" && len(results) == 1 {
			for i := range operands {
				if !operands[i].Type().Equal(results[0]) && goir.GetBaseType(operands[i].Type()).Equal(results[0]) {
					operands[i] = b.bitcastTo(ctx, operands[i], results[0], location)
				}
			}
		}
	} else {
		for _, argExpr := range expr.Args[offset:] {
			vals := b.emitExpr(ctx, argExpr)
			if _, isTuple := b.typeOf(ctx, argExpr).(*types.Tuple); isTuple {
				operands = append(operands, vals...)
			} else {
				operands = append(operands, vals[0])
			}
		}

		switch name {
		case "make":
			makeArgTypes := flattenArgTypes(b.argTypes(ctx, expr.Args[offset:]))
			for i := range operands {
				opT := resolveType(ctx, makeArgTypes[i])
				if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(opT) {
					opT = resolveTypeInTypeMap(opT, tm)
				}
				if isUntyped(opT) {
					operands[i] = b.emitTypeConversion(ctx, operands[i], opT, types.Typ[types.Int], location)
				} else if _, isNamed := types.Unalias(opT).(*types.Named); isNamed {
					operands[i] = b.bitcastTo(ctx, operands[i], b.GetStoredType(ctx, baseType(opT)), location)
				}
			}
		case "copy":
			// First convert arguments to match the builtin's signature (e.g. untyped string -> string).
			argTypes := flattenArgTypes(b.argTypes(ctx, expr.Args))
			for i := 0; i < len(operands) && i < len(argTypes); i++ {
				opT := argTypes[i]
				if i < signature.Params().Len() {
					paramType := signature.Params().At(i).Type()
					if !types.Identical(opT, paramType) {
						operands[i] = b.emitTypeConversion(ctx, operands[i], opT, paramType, location)
						opT = paramType
					}
				} else if isUntyped(opT) {
					defT := types.Default(opT)
					operands[i] = b.emitTypeConversion(ctx, operands[i], opT, defT, location)
					opT = defT
				}
				opT = resolveType(ctx, opT)
				if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(opT) {
					opT = resolveTypeInTypeMap(opT, tm)
				}
				if _, isNamed := types.Unalias(opT).(*types.Named); isNamed {
					operands[i] = b.bitcastTo(ctx, operands[i], b.GetStoredType(ctx, baseType(opT)), location)
				}
			}
		case "print", "println":
			// Lower typed arguments directly to GoIR; convert untyped constants
			// to their Go default types so GoIR can dispatch to typed runtime
			// leaf helpers without boxing into []any.
			argTypes := flattenArgTypes(b.argTypes(ctx, expr.Args))
			for i := 0; i < len(operands) && i < len(argTypes); i++ {
				opT := argTypes[i]
				if isUntyped(opT) {
					operands[i] = b.emitTypeConversion(ctx, operands[i], opT, types.Default(opT), location)
				}
			}
		default:
			// Handle argument type conversions. A single multi-valued call
			// can supply all the arguments (copy(f())).
			argTypes := flattenArgTypes(b.argTypes(ctx, expr.Args))
			argIndex := 0
			for i := offset; i < signature.Params().Len() && i < len(argTypes); i++ {
				paramType := signature.Params().At(i).Type()
				argType := argTypes[i]
				if !types.Identical(argType, paramType) {
					operands[argIndex] = b.emitTypeConversion(ctx, operands[argIndex], argType, paramType, location)
				}
				argIndex++
			}
		}
	}

	// Finally, emit the built-in call.
	op := goir.NewBuiltInCallOperation(b.ctx, name, results, operands, location)
	appendOperation(ctx, op)
	callResults := resultsOf(op)

	// For make/new/append: the builtin result uses the underlying type
	// (map/slice/chan), so if the Go type is a named type, bitcast back so
	// stores to the named-type variable match.
	if name == "make" || name == "new" || name == "append" {
		goType := b.typeOf(ctx, expr)
		if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(goType) {
			goType = resolveTypeInTypeMap(goType, tm)
		}
		goType = resolveType(ctx, goType)
		if _, isNamed := types.Unalias(goType).(*types.Named); isNamed {
			namedT := b.GetStoredType(ctx, goType)
			for i := range callResults {
				callResults[i] = b.bitcastTo(ctx, callResults[i], namedT, location)
			}
		}
	}

	return callResults
}

// argTypes returns the types of the argument expressions args.
func (b *Builder) argTypes(ctx context.Context, args []ast.Expr) []types.Type {
	T := make([]types.Type, len(args))
	for i, arg := range args {
		T[i] = b.typeOf(ctx, arg)
	}
	return T
}

func isTupleType(t types.Type) bool {
	_, ok := t.(*types.Tuple)
	return ok
}

// flattenArgTypes expands the result tuple of a multi-valued call into its
// element types: the types of the arguments that call supplies.
func flattenArgTypes(argTypes []types.Type) []types.Type {
	var out []types.Type
	for _, T := range argTypes {
		if tuple, ok := T.(*types.Tuple); ok {
			for i := 0; i < tuple.Len(); i++ {
				out = append(out, tuple.At(i).Type())
			}
			continue
		}
		out = append(out, T)
	}
	return out
}
