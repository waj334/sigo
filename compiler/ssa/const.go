package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/constant"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"math"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

type iotaOverrideKey struct{}

func withIotaOverride(ctx context.Context, specIdx int) context.Context {
	return context.WithValue(ctx, iotaOverrideKey{}, specIdx)
}

func currentIotaOverride(ctx context.Context) (int, bool) {
	v, ok := ctx.Value(iotaOverrideKey{}).(int)
	return v, ok
}

func isUnsafeLayoutCall(info *types.Info, call *ast.CallExpr) bool {
	if info == nil || call == nil {
		return false
	}
	var obj types.Object
	switch fn := ast.Unparen(call.Fun).(type) {
	case *ast.Ident:
		obj = info.Uses[fn]
	case *ast.SelectorExpr:
		obj = info.Uses[fn.Sel]
	}
	if obj == nil || obj.Pkg() != types.Unsafe {
		return false
	}
	switch obj.Name() {
	case "Sizeof", "Alignof", "Offsetof":
		return true
	default:
		return false
	}
}

func (b *Builder) indexLayoutConsts(pkgs []*Package) {
	type constEntry struct {
		expr ast.Expr
		info *types.Info
	}
	entries := make(map[*types.Const]constEntry)

	for _, pkg := range pkgs {
		info := pkg.TypesInfo
		if info == nil {
			continue
		}
		for _, file := range pkg.Syntax {
			ast.Inspect(file, func(n ast.Node) bool {
				genDecl, ok := n.(*ast.GenDecl)
				if !ok || genDecl.Tok != token.CONST {
					return true
				}
				var prevValues []ast.Expr
				for _, spec := range genDecl.Specs {
					vspec, ok := spec.(*ast.ValueSpec)
					if !ok {
						continue
					}
					if vspec.Values != nil {
						prevValues = vspec.Values
					}
					for i, ident := range vspec.Names {
						if ident.Name == "_" {
							continue
						}
						cobj, ok := info.Defs[ident].(*types.Const)
						if !ok || cobj == nil {
							continue
						}
						var initExpr ast.Expr
						if i < len(vspec.Values) {
							initExpr = vspec.Values[i]
						} else if i < len(prevValues) {
							initExpr = prevValues[i]
						}
						if initExpr != nil {
							entries[cobj] = constEntry{expr: initExpr, info: info}
						}
					}
				}
				return true
			})
		}
	}

	const (
		stateUnvisited uint8 = iota
		stateVisiting
		stateClean
		stateLayout
	)
	states := make(map[*types.Const]uint8, len(entries))

	var checkConst func(c *types.Const) bool
	var checkExpr func(info *types.Info, expr ast.Expr) bool

	checkExpr = func(info *types.Info, expr ast.Expr) bool {
		if info == nil || expr == nil {
			return false
		}
		found := false
		ast.Inspect(expr, func(n ast.Node) bool {
			if found || n == nil {
				return false
			}
			switch node := n.(type) {
			case *ast.CallExpr:
				if isUnsafeLayoutCall(info, node) {
					found = true
					return false
				}
			case *ast.Ident:
				if cobj, ok := info.Uses[node].(*types.Const); ok && cobj != nil {
					if checkConst(cobj) {
						found = true
						return false
					}
				}
			case *ast.SelectorExpr:
				if cobj, ok := info.Uses[node.Sel].(*types.Const); ok && cobj != nil {
					if checkConst(cobj) {
						found = true
						return false
					}
				}
			}
			return true
		})
		return found
	}

	checkConst = func(c *types.Const) bool {
		switch states[c] {
		case stateLayout:
			return true
		case stateClean, stateVisiting:
			return false
		}
		states[c] = stateVisiting
		entry, ok := entries[c]
		if ok && checkExpr(entry.info, entry.expr) {
			states[c] = stateLayout
			b.layoutConsts[c] = true
			return true
		}
		states[c] = stateClean
		return false
	}

	for c := range entries {
		checkConst(c)
	}
}

func (b *Builder) constUsesLayout(c *types.Const) bool {
	if b == nil || c == nil {
		return false
	}
	return b.layoutConsts[c]
}

func (b *Builder) exprUsesLayoutConst(info *types.Info, expr ast.Expr) bool {
	if b == nil || info == nil || expr == nil {
		return false
	}
	found := false
	ast.Inspect(expr, func(n ast.Node) bool {
		if found || n == nil {
			return false
		}
		switch node := n.(type) {
		case *ast.CallExpr:
			if isUnsafeLayoutCall(info, node) {
				found = true
				return false
			}
		case *ast.Ident:
			if cobj, ok := info.Uses[node].(*types.Const); ok && b.constUsesLayout(cobj) {
				found = true
				return false
			}
		case *ast.SelectorExpr:
			if cobj, ok := info.Uses[node.Sel].(*types.Const); ok && b.constUsesLayout(cobj) {
				found = true
				return false
			}
		}
		return true
	})
	return found
}

func (b *Builder) emitConstantDecl(ctx context.Context, decl *ast.GenDecl) {
	var prevValues []ast.Expr
	for specIdx, spec := range decl.Specs {
		valueSpec := spec.(*ast.ValueSpec)
		if valueSpec.Values != nil {
			prevValues = valueSpec.Values
		}
		for i, ident := range valueSpec.Names {
			if ident.Name == "_" {
				continue
			}
			location := b.location(ctx, ident.Pos())
			obj := b.objectOf(ctx, ident).(*types.Const)
			symbolName := qualifiedName(obj.Name(), obj.Pkg())
			constT := resolveType(ctx, b.typeOf(ctx, ident))
			T := b.GetStoredType(ctx, constT)

			fromObj := func(obj *types.Const) (mlir.AttributeLike, bool, bool) {
				litType := types.Unalias(constT).Underlying().(*types.Basic)
				val := obj.Val()
				if val == nil || val.Kind() == constant.Unknown {
					return nil, false, false
				}
				switch litType.Kind() {
				case types.Bool, types.UntypedBool:
					return b.boolAttr(constant.BoolVal(val)), true, false
				case types.Complex64:
					cval := constant.ToComplex(val)
					realValue, _ := constant.Float32Val(constant.Real(cval))
					imagValue, _ := constant.Float32Val(constant.Imag(cval))
					fits := !math.IsInf(float64(realValue), 0) && !math.IsInf(float64(imagValue), 0)
					return goir.NewComplexAttr(b.ctx, b.c64, float64(realValue), float64(imagValue)), fits, false
				case types.Complex128, types.UntypedComplex:
					cval := constant.ToComplex(val)
					realValue, _ := constant.Float64Val(constant.Real(cval))
					imagValue, _ := constant.Float64Val(constant.Imag(cval))
					fits := !math.IsInf(realValue, 0) && !math.IsInf(imagValue, 0)
					return goir.NewComplexAttr(b.ctx, b.c128, realValue, imagValue), fits, false
				case types.Float32:
					k, _ := constant.Float32Val(constant.ToFloat(val))
					return mlir.NewFloatAttr(b.ctx, b.f32, float64(k)), !math.IsInf(float64(k), 0), false
				case types.Float64, types.UntypedFloat:
					k, _ := constant.Float64Val(constant.ToFloat(val))
					return mlir.NewFloatAttr(b.ctx, b.f64, k), !math.IsInf(k, 0), false
				case types.Int, types.Int8, types.Int16, types.Int32, types.Int64:
					constVal, _ := constant.Int64Val(constant.ToInt(val))
					return b.intAttr(constVal), true, false
				case types.UntypedInt, types.UntypedRune:
					ival := constant.ToInt(val)
					if constVal, exact := constant.Int64Val(ival); exact {
						return b.intAttr(constVal), true, false
					}
					if uVal, exact := constant.Uint64Val(ival); exact {
						return b.intAttr(int64(uVal)), true, true
					}
					return b.intAttr(0), false, false
				case types.Uint, types.Uint8, types.Uint16, types.Uint32, types.Uint64, types.Uintptr, types.UnsafePointer:
					constVal, exact := constant.Uint64Val(constant.ToInt(val))
					return b.intAttr(int64(constVal)), exact || litType.Kind() != types.UnsafePointer, false
				case types.String, types.UntypedString:
					return b.strAttr(constant.StringVal(val)), true, false
				default:
					panic("unreachable: " + litType.String())
				}
			}

			isUnsafePtrConst := isBasicKind(types.Unalias(constT).Underlying(), types.UnsafePointer)
			usesLayout := b.constUsesLayout(obj)

			emitSpecExpr := func(ctx context.Context) mlir.Value {
				var result mlir.Value
				if valueSpec.Values != nil {
					result = b.emitExpr(ctx, valueSpec.Values[i])[0].AsValue()
				} else if prevValues != nil && i < len(prevValues) {
					iotaCtx := withIotaOverride(ctx, specIdx)
					result = b.emitExpr(iotaCtx, prevValues[i])[0].AsValue()
				} else {
					constOp := goir.NewConstantOperation(b.ctx, b.intAttr(0), nil, T, location)
					appendOperation(ctx, constOp)
					result = resultOf(constOp).AsValue()
				}
				if !result.Type().Equal(T) {
					var srcType types.Type
					if goir.TypeIsUntyped(result.Type()) {
						srcType = types.Typ[types.UntypedInt]
					} else {
						srcType = types.Unalias(constT).Underlying()
					}
					result = b.emitTypeConversion(ctx, result, srcType, constT, location)
				}
				return result
			}

			// Is this constant at the global scope?
			if obj.Parent() == obj.Pkg().Scope() {
				var attrVal mlir.AttributeLike
				fitsDebug := true
				isUnsignedUntyped := false
				if !usesLayout {
					attrVal, fitsDebug, isUnsignedUntyped = fromObj(obj)
				}

				// Generate the constant body.
				body := mlir.NewBlock(nil, nil)
				{ // Start constant body block.
					ctx := newContextWithCurrentBlock(ctx)
					setCurrentBlock(ctx, body)

					var result mlir.Value
					if !usesLayout && isUnsafePtrConst && obj.Val() != nil && obj.Val().Kind() != constant.Unknown {
						result = b.emitConstantValue(ctx, obj.Val(), constT, location)
					} else if !usesLayout && attrVal != nil {
						constOp := goir.NewConstantOperation(b.ctx, attrVal, nil, T, location)
						appendOperation(ctx, constOp)
						result = resultOf(constOp).AsValue()
						if !result.Type().Equal(T) {
							var srcType types.Type
							if goir.TypeIsUntyped(result.Type()) {
								srcType = types.Typ[types.UntypedInt]
							} else {
								srcType = types.Unalias(constT).Underlying()
							}
							result = b.emitTypeConversion(ctx, result, srcType, constT, location)
						}
					} else {
						result = emitSpecExpr(ctx)
					}

					// Create the yield operation.
					yieldOp := goir.NewYieldOperation(b.ctx, result, location)
					appendOperation(ctx, yieldOp)
				} // End of constant body block.

				declLoc := location
				if file := b.config.Fset.File(obj.Pos()); file != nil {
					if compileUnitAttr, ok := b.compileUnitForFile(file); ok {
						declLoc = mlir.NewFusedLoc(b.ctx, []mlir.LocationLike{location}, compileUnitAttr)
					}
				}

				// Emit a global constant that will be referred to later when used.
				// NOTE: attrVal is passed as value only when unsafe.Pointer body uses IntToPtrOp
				// and was not derived from unsafe.Sizeof/Alignof/Offsetof.
				var headerAttr mlir.AttributeLike
				if !usesLayout && isUnsafePtrConst && fitsDebug {
					headerAttr = attrVal
				}
				constOp := goir.NewGlobalConstantOperation(b.ctx, nil, b.strAttr(symbolName), declLoc)
				goir.GlobalConstantOperationAddBody(constOp, body)
				if headerAttr != nil {
					constOp.SetAttributeByName("go.debug_value", headerAttr)
				}
				if obj.Exported() {
					constOp.SetAttributeByName("go.exported", mlir.NewUnitAttr(b.ctx))
				}
				if isUnsignedUntyped {
					constOp.SetAttributeByName("go.unsigned", mlir.NewUnitAttr(b.ctx))
				}
				if !fitsDebug {
					constOp.SetAttributeByName("go.no_debug", mlir.NewUnitAttr(b.ctx))
				}

				appendOperation(ctx, constOp)

				b.setAddr(ctx, ident, ConstantValue{
					Emitter: func(ctx context.Context, location mlir.LocationLike) (mlir.Value, types.Type) {
						// Create a reference to the global constant.
						constRefOp := goir.NewConstantOperation(b.ctx, nil, b.strAttr(symbolName), T, location)
						appendOperation(ctx, constRefOp)
						return resultOf(constRefOp).AsValue(), constT
					},
					T: T,
					b: b,
				})
			} else if usesLayout {
				if !b.config.NoDebugInfo {
					declBody := mlir.NewBlock(nil, nil)
					{
						bodyCtx := newContextWithCurrentBlock(ctx)
						setCurrentBlock(bodyCtx, declBody)
						res := emitSpecExpr(bodyCtx)
						yieldOp := goir.NewYieldOperation(b.ctx, res, location)
						appendOperation(bodyCtx, yieldOp)
					}
					declOp := goir.NewConstantDeclOperation(b.ctx, b.strAttr(obj.Name()), T, nil, location)
					goir.ConstantDeclOperationAddBody(declOp, declBody)
					appendOperation(ctx, declOp)
				}

				var capturedExpr ast.Expr
				useIota := false
				capturedSpecIdx := specIdx
				if valueSpec.Values != nil {
					capturedExpr = valueSpec.Values[i]
				} else if prevValues != nil && i < len(prevValues) {
					capturedExpr = prevValues[i]
					useIota = true
				}
				capturedInfo := currentInfo(ctx)

				b.setAddr(ctx, ident, ConstantValue{
					Emitter: func(ctx context.Context, location mlir.LocationLike) (mlir.Value, types.Type) {
						evalCtx := ctx
						if capturedInfo != nil {
							evalCtx = newContextWithInfo(evalCtx, capturedInfo)
						}
						if useIota {
							evalCtx = withIotaOverride(evalCtx, capturedSpecIdx)
						}
						res := b.emitExpr(evalCtx, capturedExpr)[0].AsValue()
						if !res.Type().Equal(T) {
							var srcType types.Type
							if goir.TypeIsUntyped(res.Type()) {
								srcType = types.Typ[types.UntypedInt]
							} else {
								srcType = types.Unalias(constT).Underlying()
							}
							res = b.emitTypeConversion(evalCtx, res, srcType, constT, location)
						}
						return res, constT
					},
					T: T,
					b: b,
				})
			} else {
				value, fitsDebug, isUnsignedUntyped := fromObj(obj)
				if !b.config.NoDebugInfo && fitsDebug && value != nil {
					declOp := goir.NewConstantDeclOperation(b.ctx, b.strAttr(obj.Name()), T, value, location)
					if isUnsignedUntyped {
						declOp.SetAttributeByName("go.unsigned", mlir.NewUnitAttr(b.ctx))
					}
					appendOperation(ctx, declOp)
				}
				b.setAddr(ctx, ident, ConstantValue{
					Emitter: func(ctx context.Context, location mlir.LocationLike) (mlir.Value, types.Type) {
						if isUnsafePtrConst {
							return b.emitConstantValue(ctx, obj.Val(), constT, location), constT
						}
						// Create a local constant.
						constRefOp := goir.NewConstantOperation(b.ctx, value, nil, T, location)
						appendOperation(ctx, constRefOp)
						return resultOf(constRefOp).AsValue(), constT
					},
					T: T,
					b: b,
				})
			}
		}
	}
}

func (b *Builder) emitConstantValue(ctx context.Context, value constant.Value, T types.Type, location mlir.LocationLike) mlir.Value {
	// In a generic function instance a constant can have a type parameter's
	// type (e.g. Clip in x < Clip with x of type T): use the concrete type.
	if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(T) {
		T = resolveTypeInTypeMap(T, typeMap)
	}
	T = types.Unalias(resolveType(ctx, T))
	constT, ok := baseType(T).(*types.Basic)
	if !ok {
		panic("invalid constant type")
	}

	var resultT mlir.TypeLike
	if typeIs[*types.Named](T) {
		resultT = b.GetStoredType(ctx, T)
	} else {
		resultT = b.GetStoredType(ctx, constT)
	}

	if value == nil {
		constOp := goir.NewZeroOperation(b.config.Ctx, resultT, location)
		appendOperation(ctx, constOp)
		return resultOf(constOp).AsValue()
	}

	switch constT.Kind() {
	case types.Bool, types.UntypedBool:
		return b.emitConstBool(ctx, constant.BoolVal(value), resultT, location)
	// A constant's value kind need not match its type's kind (e.g. the
	// untyped constant 2.0 assigned to an int, or 1 to a complex128), so
	// convert the value to the type's kind first.
	case types.Complex64:
		value = constant.ToComplex(value)
		realValue, _ := constant.Float32Val(constant.Real(value))
		imagValue, _ := constant.Float32Val(constant.Imag(value))
		return b.emitConstComplex64(ctx, realValue, imagValue, resultT, location)
	case types.Complex128, types.UntypedComplex:
		value = constant.ToComplex(value)
		realValue, _ := constant.Float64Val(constant.Real(value))
		imagValue, _ := constant.Float64Val(constant.Imag(value))
		return b.emitConstComplex128(ctx, realValue, imagValue, resultT, location)
	case types.Float32:
		constVal, _ := constant.Float32Val(constant.ToFloat(value))
		return b.emitConstFloat32(ctx, constVal, resultT, location)
	case types.Float64, types.UntypedFloat:
		constVal, _ := constant.Float64Val(constant.ToFloat(value))
		return b.emitConstFloat64(ctx, constVal, resultT, location)
	case types.Uint, types.Uint8, types.Uint16, types.Uint32, types.Uint64, types.Uintptr:
		// Unsigned values above MaxInt64 do not fit Int64Val; emit their bits.
		constVal, _ := constant.Uint64Val(constant.ToInt(value))
		return b.emitConstInt(ctx, int64(constVal), resultT, location)
	case types.Int, types.Int8, types.Int16, types.Int32, types.Int64, types.UntypedInt, types.UntypedRune:
		constVal, _ := constant.Int64Val(constant.ToInt(value))
		return b.emitConstInt(ctx, constVal, resultT, location)
	case types.String, types.UntypedString:
		return b.emitConstString(ctx, constant.StringVal(value), resultT, location)
	case types.UnsafePointer:
		val, _ := constant.Uint64Val(value)
		ptrval := b.emitConstInt(ctx, int64(val), b.uiptr, location)
		op := goir.NewIntToPtrOperation(b.ctx, ptrval, resultT, location)
		appendOperation(ctx, op)
		return resultOf(op).AsValue()
	default:
		panic("unhandled constant basic type")
	}
}
