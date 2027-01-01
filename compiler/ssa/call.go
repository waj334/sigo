package ssa

import (
	"context"
	"fmt"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"strings"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

type calleeType int

const (
	calleeIsSymbol calleeType = iota
	calleeIsClosure
	calleeIsInterface
)

type callOpArgs struct {
	calleeType calleeType
	function   string
	callee     mlir.ValueLike
	args       []mlir.ValueLike
	results    []mlir.TypeLike
	expr       *ast.CallExpr
	load       bool
	typeMap    TypeParamMap
	signature  *types.Signature
}

func (b *Builder) extractCallOpArgs(ctx context.Context, expr *ast.CallExpr) callOpArgs {
	var signature *types.Signature
	var call callOpArgs
	instanceResolved := false

	location := b.location(ctx, expr.Pos())
	info := currentInfo(ctx)
	funcObj := b.objectOf(ctx, expr.Fun)
	calleeExpr := expr.Fun

	for {
		// Determine what the callee is.
		switch Fun := calleeExpr.(type) {
		case *ast.Ident:
			switch obj := funcObj.(type) {
			case *types.Func:
				call.calleeType = calleeIsSymbol
				call.function = qualifiedFuncName(obj)
				signature = baseType(resolveType(ctx, obj.Type())).(*types.Signature)
			case *types.Var:
				call.calleeType = calleeIsClosure
				call.callee = b.emitExpr(ctx, Fun)[0]
				varT := obj.Type()
				if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(varT) {
					varT = resolveTypeInTypeMap(varT, tm)
				}
				signature = baseType(resolveType(ctx, varT)).(*types.Signature)
			default:
				panic("unhandled")
			}
		case *ast.FuncLit:
			call.calleeType = calleeIsClosure
			call.callee = b.emitExpr(ctx, Fun)[0]
			signature = b.typeOf(ctx, Fun).(*types.Signature)
		case *ast.SelectorExpr:
			sel := info.Selections[Fun]
			objT := funcObj.Type()
			if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(objT) {
				objT = resolveTypeInTypeMap(objT, tm)
			}
			signature = baseType(resolveType(ctx, objT)).(*types.Signature)

			if sel != nil {
				switch sel.Kind() {
				case types.FieldVal:
					call.calleeType = calleeIsClosure
					call.callee = b.emitExpr(ctx, Fun)[0]
				case types.MethodExpr:
					// T.M(x, args...): call the method expression's function
					// value, whose first parameter is the receiver.
					call.calleeType = calleeIsClosure
					call.callee = b.emitExpr(ctx, Fun)[0]
					signature = baseType(b.typeOf(ctx, Fun)).(*types.Signature)
				case types.MethodVal:
					funcObj := funcObj.(*types.Func)
					recvT := sel.Recv()
					origRecvT := recvT
					indices := sel.Index()

					// Resolve any nested TypeParams in the receiver type through
					// the enclosing function's type map. This handles cases like
					// *uniqueMap[T] → *uniqueMap[addrDetail] where T is a TypeParam
					// nested inside a Pointer/Named composite type.
					if outerTypeMap := currentTypeMap(ctx); outerTypeMap != nil && containsTypeParam(recvT) {
						recvT = resolveTypeInTypeMap(recvT, outerTypeMap)
					}

					if typeParam, ok := recvT.(*types.TypeParam); ok {
						recvT = resolveType(ctx, typeParam)
					}

					// If the receiver was resolved from a TypeParam to a concrete
					// type, find the matching method on that type instead of
					// using the interface constraint's method.
					if recvT != origRecvT && !types.IsInterface(types.Unalias(recvT)) {
						pkg := funcObj.Pkg()
						lookupT := types.Unalias(recvT)
						if ptr, ok := lookupT.(*types.Pointer); ok {
							lookupT = types.Unalias(ptr.Elem())
						}
						if namedRecvT, ok := lookupT.(*types.Named); ok {
							pkg = namedRecvT.Obj().Pkg()
						}
						// Use types.LookupFieldOrMethod to find the method,
						// which handles pointer receivers and promoted methods.
						obj, index, _ := types.LookupFieldOrMethod(recvT, true, pkg, funcObj.Name())
						if method, ok := obj.(*types.Func); ok {
							funcObj = method
							indices = index
						}
					}

					// Update the signature.
					signature = funcObj.Signature()

					isIfaceRecv := types.IsInterface(types.Unalias(recvT))
					isIfaceMethod := isIfaceRecv || (signature.Recv() != nil && types.IsInterface(types.Unalias(signature.Recv().Type())))
					if isIfaceMethod {
						call.calleeType = calleeIsInterface
						if isIfaceRecv {
							call.callee = b.emitExpr(ctx, Fun.X)[0]
						} else {
							call.callee, _ = b.emitMethodReceiverWithIndices(ctx, Fun.X, indices, recvT, signature, location)
						}
						call.function = funcObj.Id()
					} else {
						call.calleeType = calleeIsSymbol
						call.function = qualifiedFuncName(funcObj)

						// Check if this is a method on an instantiated generic named type.
						// If so, resolve directly to the concrete function instance so that
						// the generic check at the end of the loop is skipped entirely.
						//
						// First try the expression's receiver type. If that doesn't have
						// TypeArgs, fall back to the method's signature receiver — this
						// handles promoted methods from embedded generic types (e.g.,
						// uniqueMap embeds *canonMap[T], so the expression receiver is
						// uniqueMap but the method's actual receiver is canonMap[T]).
						var namedRecv *types.Named
						if nr, ok := namedRecvType(recvT); ok && nr.TypeArgs().Len() > 0 {
							namedRecv = nr
						} else if sigRecv := funcObj.Type().(*types.Signature).Recv(); sigRecv != nil {
							if nr, ok := namedRecvType(sigRecv.Type()); ok && nr.TypeArgs().Len() > 0 {
								namedRecv = nr
							}
						}

						if namedRecv != nil {
							origin := namedRecv.Origin()
							typeMap := make(TypeParamMap)
							allConcrete := true
							outerTypeMap := currentTypeMap(ctx)
							for i := 0; i < origin.TypeParams().Len(); i++ {
								targ := namedRecv.TypeArgs().At(i)
								// Resolve any TypeParams through the enclosing function's type map.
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
								// The receiver is fully instantiated, so the signature's
								// params/results are already concrete. Mark as resolved to
								// prevent the generic instantiation block from triggering
								// on the misleading RecvTypeParams.
								instanceResolved = true

								// Find the matching method on the origin (uninstantiated) type
								// so we can look it up in genericFuncs under its generic symbol.
								//
								// Note: origin.NumMethods() only returns EXPLICIT (non-promoted)
								// methods. For promoted methods from embedded generic types (e.g.,
								// uniqueMap embeds *canonMap[T], so LoadOrStore is promoted from
								// canonMap), we need to trace through the method's actual receiver
								// type to find the declaring type.
								var originMethod *types.Func
								for i := 0; i < origin.NumMethods(); i++ {
									if origin.Method(i).Name() == funcObj.Name() {
										originMethod = origin.Method(i)
										break
									}
								}

								if originMethod == nil {
									// Promoted from an embedded generic type. Trace through the
									// method's actual receiver type to find the declaring generic type.
									sigRecvT := funcObj.Type().(*types.Signature).Recv().Type()
									if ptr, ok := sigRecvT.(*types.Pointer); ok {
										sigRecvT = ptr.Elem()
									}
									// Resolve TypeParams using the typeMap from the outer receiver
									// (e.g., uniqueMap[addrDetail]'s T0 → addrDetail).
									resolvedRecvT := resolveTypeInTypeMap(sigRecvT, typeMap)
									if embeddedNamed, ok := resolvedRecvT.(*types.Named); ok && embeddedNamed.TypeArgs().Len() > 0 {
										embeddedOrigin := embeddedNamed.Origin()
										for i := 0; i < embeddedOrigin.NumMethods(); i++ {
											if embeddedOrigin.Method(i).Name() == funcObj.Name() {
												originMethod = embeddedOrigin.Method(i)
												break
											}
										}
										if originMethod != nil {
											// Use the concrete signature from the instantiated embedded
											// type so that createFuncInstance stores correct types.
											for j := 0; j < embeddedNamed.NumMethods(); j++ {
												if embeddedNamed.Method(j).Name() == funcObj.Name() {
													signature = embeddedNamed.Method(j).Type().(*types.Signature)
													break
												}
											}
											// Rebuild typeMap from the embedded type's TypeParams/TypeArgs.
											typeMap = make(TypeParamMap)
											for j := 0; j < embeddedOrigin.TypeParams().Len(); j++ {
												typeMap[embeddedOrigin.TypeParams().At(j).Index()] = embeddedNamed.TypeArgs().At(j)
											}
										}
									}
								}

								if originMethod != nil {
									genericSymbol := qualifiedFuncName(originMethod)

									// If the method itself declares method-level type parameters
									// (e.g. func (l List[E]) apply[P any](...)), populate typeMap
									// by *types.TypeParam identity so receiver and method type
									// params (which both have Index() starting at 0) do not collide,
									// and instantiate the method signature with the method type args.
									origSig := originMethod.Signature()
									if origSig.TypeParams().Len() > 0 {
										if inst, ok := info.Instances[Fun.Sel]; ok && inst.TypeArgs.Len() == origSig.TypeParams().Len() {
											mTypeMap := make(TypeParamMap)
											for i := 0; i < origSig.RecvTypeParams().Len(); i++ {
												mTypeMap[origSig.RecvTypeParams().At(i)] = typeMap[i]
											}
											mTargs := make([]types.Type, inst.TypeArgs.Len())
											for i := 0; i < inst.TypeArgs.Len(); i++ {
												mt := inst.TypeArgs.At(i)
												if outerTypeMap != nil && containsTypeParam(mt) {
													mt = resolveTypeInTypeMap(mt, outerTypeMap)
												}
												mTargs[i] = mt
												mTypeMap[origSig.TypeParams().At(i)] = mt
											}
											typeMap = mTypeMap

											// Instantiate the method's parameter/result signature and preserve its receiver.
											instSigObj, err := types.Instantiate(types.NewContext(), sel.Type(), mTargs, false)
											if err != nil {
												panic(err.Error())
											}
											instSig := instSigObj.(*types.Signature)
											recvVar := signature.Recv()
											if recvVar != nil && outerTypeMap != nil && containsTypeParam(recvVar.Type()) {
												recvVar = types.NewVar(recvVar.Pos(), recvVar.Pkg(), recvVar.Name(), resolveTypeInTypeMap(recvVar.Type(), outerTypeMap))
											}
											signature = types.NewSignatureType(recvVar, nil, nil, instSig.Params(), instSig.Results(), instSig.Variadic())
										}
									}

									// Ensure the generic method is registered. It may not
									// have been processed yet if the declaring type's methods
									// are discovered through embedding during instance emission.
									if genericData := b.ensureGenericFunc(ctx, genericSymbol); genericData != nil {
										instanceData := b.findFuncInstance(genericData, typeMap)
										if instanceData == nil {
											instanceData = b.createFuncInstance(ctx, signature, genericData, typeMap)
										}
										call.function = instanceData.linkname
										signature = instanceData.signature
									}
								}
							}
						}

						recvArg, _ := b.emitMethodReceiverWithIndices(ctx, Fun.X, indices, recvT, signature, location)
						if signature.Recv() != nil && !isPointer(resolveType(ctx, signature.Recv().Type())) && !isNonMovingMemValueMethod(call.function) {
							recvArg = b.emitOwnTransfer(ctx, Fun.X, recvArg, signature.Recv().Type(), true, location)
						}

						// Append the receiver value to the argument list.
						call.args = append(call.args, recvArg)
					}

				default:
					panic("unhandled")
				}

			} else {
				// The selection is actually a qualified identifier (pkg.Func or pkg.FuncVar).
				switch obj := funcObj.(type) {
				case *types.Func:
					call.calleeType = calleeIsSymbol
					call.function = qualifiedFuncName(obj)
				case *types.Var:
					call.calleeType = calleeIsClosure
					call.callee = b.emitExpr(ctx, Fun)[0]
				default:
					panic("unhandled")
				}
			}
		case *ast.IndexExpr:
			// Distinguish generic instantiation (e.g. genericFunc[T]()) from
			// regular index expressions (e.g. callbacks[i]()).
			isGeneric := false
			switch X := Fun.X.(type) {
			case *ast.Ident:
				if obj, ok := info.Uses[X]; ok {
					_, isGeneric = obj.Type().(*types.Signature)
				}
			case *ast.SelectorExpr:
				if obj, ok := info.Uses[X.Sel]; ok {
					_, isGeneric = obj.Type().(*types.Signature)
				}
			}

			if isGeneric {
				// Generic type parameter instantiation — unwrap without
				// overwriting the caller's type map in ctx.
				call.typeMap = resolveTypeParams(ctx, expr, info)
				calleeExpr = Fun.X
				continue
			}
			// Regular index expression (array/slice/map) returning a callable.
			call.calleeType = calleeIsClosure
			call.callee = b.emitExpr(ctx, Fun)[0]
			elemType := b.typeOf(ctx, Fun)
			if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(elemType) {
				elemType = resolveTypeInTypeMap(elemType, tm)
			}
			signature = baseType(resolveType(ctx, elemType)).(*types.Signature)
		case *ast.IndexListExpr:
			// Resolve type parameters without overwriting the caller's type map in ctx.
			call.typeMap = resolveTypeParams(ctx, expr, info)
			calleeExpr = Fun.X
			continue
		case *ast.ParenExpr:
			calleeExpr = Fun.X
			continue
		default:
			// Any other expression of function type (the result of a call,
			// a dereference, a type assertion, a conversion, ...) yields a
			// function value to call.
			call.calleeType = calleeIsClosure
			call.callee = b.emitExpr(ctx, Fun)[0]
			funT := b.typeOf(ctx, Fun)
			if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(funT) {
				funT = resolveTypeInTypeMap(funT, tm)
			}
			signature = baseType(resolveType(ctx, funT)).(*types.Signature)
		}

		if signature == nil {
			panic("signature is nil")
		}

		// Is the callee a generic function?
		if !instanceResolved && (signature.TypeParams().Len() > 0 || signature.RecvTypeParams().Len() > 0) {
			// Need to instantiate this generic function.
			data := b.ensureGenericFunc(ctx, call.function)
			if data != nil {
				typeMap := call.typeMap
				if typeMap == nil {
					typeMap = resolveTypeParams(ctx, expr, info)
				}
				targs := typeMap.IndexArgs()

				ictx := types.NewContext()
				newType, err := types.Instantiate(ictx, signature, targs, false)
				if err != nil {
					panic(err.Error())
				}

				signature = newType.(*types.Signature)

				instanceData := b.createFuncInstance(ctx, signature, data, typeMap)
				call.function = instanceData.linkname
				signature = instanceData.signature
			}
		}

		// Evaluate all arguments to the call.
		callArgs := b.emitCallArgs(ctx, signature, expr)
		if len(callArgs) != signature.Params().Len() {
			panic("len(callArgs) != signature.Params().Len()")
		}

		call.args = append(call.args, callArgs...)

		// Collect result types.
		call.results = make([]mlir.TypeLike, 0, signature.Results().Len())
		for result := range signature.Results().Variables() {
			call.results = append(call.results, b.GetStoredType(ctx, result.Type()))
		}

		call.signature = signature

		return call
	}
}

func (b *Builder) emitCallExpr(ctx context.Context, expr *ast.CallExpr) []mlir.ValueLike {
	location := b.location(ctx, expr.Lparen)
	info := currentInfo(ctx)
	tv := info.Types[expr.Fun]

	if tv.IsBuiltin() {
		// Emit the respective runtime call.
		return b.emitBuiltinCall(ctx, expr)
	} else if b.isIntrinsic(ctx, expr) {
		return b.emitIntrinsic(ctx, expr)
	} else if tv.IsType() {
		srcType := b.typeOf(ctx, expr.Args[0])
		destType := tv.Type

		if isNil(srcType) {
			// Emit the zero value of the destination type.
			return []mlir.ValueLike{
				b.emitZeroValue(ctx, destType, location),
			}
		}

		// A constant operand converted to a type parameter (T(0) with T
		// ~float64) is not a constant expression: emit the constant directly
		// in the concrete destination type.
		if argTV := info.Types[expr.Args[0]]; argTV.Value != nil && !b.exprUsesLayoutConst(info, expr.Args[0]) {
			concreteDest := destType
			if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(concreteDest) {
				concreteDest = resolveTypeInTypeMap(concreteDest, typeMap)
			}
			concreteDest = resolveType(ctx, concreteDest)
			if _, isBasic := baseType(concreteDest).(*types.Basic); isBasic {
				return []mlir.ValueLike{b.emitConstantValue(ctx, argTV.Value, concreteDest, location)}
			}
		}

		// Evaluate the value to convert.
		X := b.emitExpr(ctx, expr.Args[0])[0]

		// Perform type conversion.
		value := b.emitTypeConversion(ctx, X, srcType, destType, location)
		return []mlir.ValueLike{value}
	} else {
		// Direct zero-overhead C-ABI indirect calls for `cgo.Func[Fn](ptr)(args...)`
		// and C function-pointer typedef casts `cPkg.cb_t(ptr)(args...)`.
		if rawPtrExpr, sig, ok := b.matchDirectCFuncCastCall(ctx, expr); ok {
			return b.emitRawCFuncPtrCall(ctx, expr, rawPtrExpr, sig)
		}

		// Native Clang-imported C function calls (`go.c.call`) and C function-pointer calls.
		if funcObj, ok := b.objectOf(ctx, expr.Fun).(*types.Func); ok && types.IsCObject(funcObj) {
			return b.emitCCallExpr(ctx, expr, funcObj)
		}
		if b.isCFuncPtrExpr(ctx, expr.Fun) {
			if sig, ok := baseType(tv.Type).(*types.Signature); ok {
				return b.emitCFuncPtrCall(ctx, expr, sig)
			}
		}

		opArgs := b.extractCallOpArgs(ctx, expr)
		switch opArgs.calleeType {
		case calleeIsClosure:
			signatureTypeAttr := mlir.NewTypeAttr(b.GetType(ctx, opArgs.signature))
			op := goir.NewClosureCallOperation(
				b.ctx, signatureTypeAttr, opArgs.callee, opArgs.results, opArgs.args, location)
			appendOperation(ctx, op)
			return resultsOf(op)
		case calleeIsInterface:
			op := goir.NewInterfaceCall(
				b.ctx, opArgs.function, opArgs.results, opArgs.callee, opArgs.args, location)
			appendOperation(ctx, op)
			return resultsOf(op)
		case calleeIsSymbol:
			// Emit the function that will be called.
			symbol := b.resolveSymbol(opArgs.function)

			b.queueJob(ctx, symbol)

			op := goir.NewCallOperation(b.ctx, symbol, opArgs.results, opArgs.args, location)
			appendOperation(ctx, op)
			return b.emitPostCallOwnershipOps(ctx, expr, opArgs, symbol, resultsOf(op), location)
		default:
			panic("unhandled")
		}
	}
}

func (b *Builder) createSyntheticClosureSignature(ctx context.Context, signature *types.Signature) goir.FunctionType {
	inputTypes := make([]mlir.TypeLike, signature.Params().Len()+1)
	inputTypes[0] = b.ptr
	for i := 0; i < signature.Params().Len(); i++ {
		inputTypes[i+1] = b.GetStoredType(ctx, signature.Params().At(i).Type())
	}

	resultTypes := make([]mlir.TypeLike, signature.Results().Len())
	for i := 0; i < signature.Results().Len(); i++ {
		resultTypes[i] = b.GetStoredType(ctx, signature.Results().At(i).Type())
	}

	T := goir.NewFunctionType(b.ctx, nil, inputTypes, resultTypes)
	return T
}

func (b *Builder) emitCallArgs(ctx context.Context, signature *types.Signature, expr *ast.CallExpr) []mlir.ValueLike {
	location := b.location(ctx, expr.Pos())

	// Evaluate the arguments. A single multi-valued call supplies all the
	// arguments: f(g()).
	var argValues []mlir.ValueLike
	var argTypes []types.Type
	if len(expr.Args) == 1 {
		if tuple, ok := b.typeOf(ctx, expr.Args[0]).(*types.Tuple); ok {
			argValues = b.emitExpr(ctx, expr.Args[0])
			for i := 0; i < tuple.Len(); i++ {
				argTypes = append(argTypes, tuple.At(i).Type())
			}
		}
	}
	if argValues == nil {
		for _, arg := range expr.Args {
			argValues = append(argValues, b.emitExpr(ctx, arg)[0])
			argTypes = append(argTypes, b.typeOf(ctx, arg))
		}
	}

	// Convert each argument to its parameter type (interfaces, function
	// values, channel directions). For non-ellipsis variadic calls, convert
	// variadic arguments to the slice element type so `nil` or a slice whose
	// type equals the variadic parameter (e.g. `type T []T; ln(nil, nil)` or
	// `ln([]T{})`) is converted to T rather than []T.
	hasEllipsis := expr.Ellipsis.IsValid()
	variadicBegin := signature.Params().Len() - 1
	var variadicElemT types.Type
	if signature.Variadic() && !hasEllipsis && variadicBegin >= 0 {
		if sliceT, ok := signature.Params().At(variadicBegin).Type().(*types.Slice); ok {
			variadicElemT = sliceT.Elem()
		}
	}
	for i := range argValues {
		var paramT types.Type
		if variadicElemT != nil && i >= variadicBegin {
			paramT = variadicElemT
		} else {
			paramT = signature.Params().At(min(i, signature.Params().Len()-1)).Type()
		}
		argValues[i] = b.emitAssignableValue(ctx, paramT, argTypes[i], argValues[i], location)
		var argExpr ast.Expr
		if len(expr.Args) == len(argValues) {
			argExpr = expr.Args[i]
		}
		argValues[i] = b.emitOwnTransfer(ctx, argExpr, argValues[i], paramT, true, location)
	}

	return b.emitVariadicArgs(ctx, signature, argTypes, argValues, hasEllipsis, location)
}

func (b *Builder) emitGoStatement(ctx context.Context, stmt *ast.GoStmt) {
	location := b.location(ctx, stmt.Pos())
	stmtSize := int64(b.config.Program.NodeStackSize[stmt])
	if currentInfo(ctx).Types[stmt.Call.Fun].IsBuiltin() {
		if ident, ok := ast.Unparen(stmt.Call.Fun).(*ast.Ident); ok && ident.Name == "recover" {
			return
		}
		// go println(x), go panic(v), ...
		fn, sigAttr := b.emitBuiltinClosure(ctx, stmt.Call, location)
		if stmtSize > 0 {
			stackSizeValue := b.emitConstInt(ctx, stmtSize, b.uiptr, location)
			insertOp := goir.NewInsertOperation(b.ctx, 2, stackSizeValue, fn, b._func, location)
			appendOperation(ctx, insertOp)
			fn = resultOf(insertOp).AsValue()
		}
		appendOperation(ctx, goir.NewGoOperation3(b.ctx, sigAttr, fn, nil, location))
		return
	}
	if b.isCCallExpr(ctx, stmt.Call) {
		fn, sigAttr := b.emitCCallClosure(ctx, stmt.Call, location)
		if stmtSize > 0 {
			stackSizeValue := b.emitConstInt(ctx, stmtSize, b.uiptr, location)
			insertOp := goir.NewInsertOperation(b.ctx, 2, stackSizeValue, fn, b._func, location)
			appendOperation(ctx, insertOp)
			fn = resultOf(insertOp).AsValue()
		}
		appendOperation(ctx, goir.NewGoOperation3(b.ctx, sigAttr, fn, nil, location))
		return
	}
	opArgs := b.extractCallOpArgs(ctx, stmt.Call)

	// a //sigo:stacksize N pragma on this `go` statement (or on
	// the FuncLit it launches when written `go func(){...}()`) overrides
	// the called function's own pragma. For the closure path we patch the
	// _func value's stackSize field by inserting at index 2 before passing
	// to GoOperation3.

	switch opArgs.calleeType {
	case calleeIsClosure:
		callee := opArgs.callee
		if stmtSize > 0 {
			stackSizeValue := b.emitConstInt(ctx, stmtSize, b.uiptr, location)
			insertOp := goir.NewInsertOperation(b.ctx, 2, stackSizeValue, callee, b._func, location)
			appendOperation(ctx, insertOp)
			callee = resultOf(insertOp).AsValue()
		}
		signatureTypeAttr := mlir.NewTypeAttr(b.GetType(ctx, opArgs.signature))
		op := goir.NewGoOperation3(b.ctx, signatureTypeAttr, callee, opArgs.args, location)
		appendOperation(ctx, op)
	case calleeIsInterface:
		// Interface-method goroutines: the size hint is on the receiver's
		// concrete func value, not addressable here. GoStmt-level pragma
		// for this case is a no-op for now.
		op := goir.NewGoOperation5(b.ctx, opArgs.callee, b.strAttr(opArgs.function), opArgs.args, location)
		appendOperation(ctx, op)
	case calleeIsSymbol:
		// If the callee or this `go` statement has a //sigo:stacksize
		// pragma, route through the closure path so the size is carried
		// in the _func.stackSize field. The direct GoOperation1 / symbol
		// path has no slot for a per-launch stack size — addGoroutine
		// reads it only from f.stackSize. The cost is one shim
		// indirection on the goroutine entry; the win is no C++ change.
		symInfo := b.config.Program.Symbols.LookupSymbolInfo(opArgs.function)
		if symInfo.StackSize != 0 || stmtSize > 0 {
			if stmtSize == 0 {
				stmtSize = int64(symInfo.StackSize)
			}

			callee := b.emitFuncReferenceValue(ctx, opArgs.function, opArgs.signature, location)
			// emitFuncReferenceValue already baked in SymbolInfo.StackSize.
			// If the GoStmt pragma overrides, patch field index 2.
			if stmtSize > 0 {
				stackSizeValue := b.emitConstInt(ctx, stmtSize, b.uiptr, location)
				insertOp := goir.NewInsertOperation(b.ctx, 2, stackSizeValue, callee, b._func, location)
				appendOperation(ctx, insertOp)
				callee = resultOf(insertOp).AsValue()
			}
			signatureTypeAttr := mlir.NewTypeAttr(b.GetType(ctx, opArgs.signature))
			op := goir.NewGoOperation3(b.ctx, signatureTypeAttr, callee, opArgs.args, location)
			appendOperation(ctx, op)
			break
		}

		// No size override: direct symbol launch (avoids shim indirection).
		symbol := b.resolveSymbol(opArgs.function)
		b.queueJob(ctx, symbol)

		op := goir.NewGoOperation1(b.ctx, symbol, opArgs.args, location)
		appendOperation(ctx, op)
	default:
		panic("unhandled")
	}
}

func (b *Builder) emitDeferStatement(ctx context.Context, stmt *ast.DeferStmt) {
	location := b.location(ctx, stmt.Pos())
	if currentInfo(ctx).Types[stmt.Call.Fun].IsBuiltin() {
		if ident, ok := ast.Unparen(stmt.Call.Fun).(*ast.Ident); ok && ident.Name == "recover" {
			return
		}
		// defer close(ch), defer println(x), ...
		fn, sigAttr := b.emitBuiltinClosure(ctx, stmt.Call, location)
		appendOperation(ctx, goir.NewDeferOperation3(b.ctx, sigAttr, fn, nil, location))
		return
	}
	if b.isCCallExpr(ctx, stmt.Call) {
		fn, sigAttr := b.emitCCallClosure(ctx, stmt.Call, location)
		appendOperation(ctx, goir.NewDeferOperation3(b.ctx, sigAttr, fn, nil, location))
		return
	}
	opArgs := b.extractCallOpArgs(ctx, stmt.Call)
	switch opArgs.calleeType {
	case calleeIsClosure:
		signatureTypeAttr := mlir.NewTypeAttr(b.GetType(ctx, opArgs.signature))
		op := goir.NewDeferOperation3(b.ctx, signatureTypeAttr, opArgs.callee, opArgs.args, location)
		appendOperation(ctx, op)
	case calleeIsInterface:
		op := goir.NewDeferOperation5(b.ctx, opArgs.callee, b.strAttr(opArgs.function), opArgs.args, location)
		appendOperation(ctx, op)
	case calleeIsSymbol:
		// Emit the function that will be called.
		symbol := b.resolveSymbol(opArgs.function)
		b.queueJob(ctx, symbol)

		op := goir.NewDeferOperation1(b.ctx, symbol, opArgs.args, location)
		appendOperation(ctx, op)
	default:
		panic("unhandled")
	}
}

func (b *Builder) emitVariadicArgs(ctx context.Context, signature *types.Signature, argTypes []types.Type, args []mlir.ValueLike, hasEllipsis bool, location mlir.LocationLike) []mlir.ValueLike {
	if signature.Variadic() {
		variadicBegin := signature.Params().Len() - 1
		numVariadicArgs := len(args) - variadicBegin
		variadicParamType := signature.Params().At(variadicBegin).Type()
		if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(variadicParamType) {
			variadicParamType = resolveTypeInTypeMap(variadicParamType, tm)
		}
		variadicParamType = resolveType(ctx, variadicParamType)

		// Handle append([]byte, string...) — the param type is string (or a
		// type parameter / named type with underlying string), not a slice.
		variadicArgType, isSlice := baseType(variadicParamType).(*types.Slice)
		if !isSlice {
			// Special case: string spread into []byte (append([]byte, string...)).
			// Convert the string to a byte slice so the types match at the MLIR level.
			if typeHasFlags(baseType(variadicParamType), types.IsString) && variadicBegin < len(args) {
				byteSliceType := types.NewSlice(types.Typ[types.Byte])
				args[variadicBegin] = b.emitTypeConversion(ctx, args[variadicBegin], variadicParamType, byteSliceType, location)
			}
			return args
		}

		elementType := variadicArgType.Elem()
		elementT := b.GetStoredType(ctx, elementType)
		elementPtrT := b.GetStoredType(ctx, types.NewPointer(elementType))

		if numVariadicArgs == 0 {
			// No variadic arguments provided — pass a nil slice.
			varArg := b.emitZeroValue(ctx, variadicArgType, location)
			args = append(args[:variadicBegin], varArg)
			return args
		}

		if hasEllipsis {
			// Ellipsis (...): the single variadic argument is already the slice.
			return args
		}

		// Create the backing array for the slice that will contain the variadic arguments.
		allocaOp := goir.NewAllocaOperation(b.ctx, b.ptr, elementT, numVariadicArgs, false, location)
		appendOperation(ctx, allocaOp)

		// Fill the backing array.
		for i, arg := range args[variadicBegin:] {
			argT := argTypes[variadicBegin+i]

			// Gep into the backing array to the position where the current argument should be stored.
			gepOp := goir.NewGepOperation(
				b.ctx, resultOf(allocaOp), elementT, []int{i}, nil, []bool{false}, elementPtrT, location)
			appendOperation(ctx, gepOp)

			// Handle interface type conversion if not already converted by emitCallArgs.
			if !arg.Type().Equal(elementT) {
				switch baseType(elementType).(type) {
				case *types.Interface:
					if !isNil(argT) && !types.Identical(elementType, argT) {
						resolvedArgT := resolveType(ctx, argT)
						if types.IsInterface(baseType(resolvedArgT)) {
							// Convert from interface A to interface B.
							arg = b.emitChangeType(ctx, elementType, arg, location)
						} else {
							// Create an interface value from the value expression.
							arg = b.emitInterfaceValue(ctx, elementType, resolvedArgT, arg, location)
						}
					}
				}
			}

			// Store the argument value.
			b.emitStore(ctx, arg, resultOf(gepOp), location)
		}

		// Create the variadic argument slice.
		varArg := b.emitConstSlice(ctx, resultOf(allocaOp), numVariadicArgs, location)

		// Reinterpret the runtime slice as the dialect's equivalent.
		varArg = b.bitcastTo(ctx, varArg, b.GetStoredType(ctx, variadicArgType), location)

		// Slice the input arguments to remove the individual variadic arguments and append the variadic argument slice
		// to it.
		args = append(args[:variadicBegin], varArg)
	}
	return args
}

func (b *Builder) createInterfaceCallWrapper2(ctx context.Context, symbol string, callee string, iface types.Type, signature *types.Signature, argTypes []types.Type) thunkType {
	b.thunkMutex.Lock()
	defer b.thunkMutex.Unlock()

	// Look up the thunk in the symbol table first.
	if _, ok := b.thunks[symbol]; !ok {
		resolveT := func(t types.Type) types.Type {
			if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(t) {
				t = resolveTypeInTypeMap(t, tm)
			}
			return resolveType(ctx, t)
		}
		iface = resolveT(iface)
		resolvedArgs := make([]types.Type, 0, len(argTypes)+1)
		resolvedArgs = append(resolvedArgs, iface)
		for _, at := range argTypes {
			resolvedArgs = append(resolvedArgs, resolveT(at))
		}
		argTypes = resolvedArgs
		vars := make([]*types.Var, len(argTypes))
		for i := range argTypes {
			vars[i] = types.NewVar(token.NoPos, nil, fmt.Sprintf("arg$%d", i), argTypes[i])
		}

		// Create the argument struct type.
		argPackT := types.NewStruct(vars, nil)
		argPackPtrT := types.NewPointer(argPackT)
		argPackPtrType := b.GetType(ctx, argPackPtrT)

		// Any argument excluded from the argument pack MUST be passed to the resulting thunk directly.
		// NOTE: The interface value is added to the parameter count.
		paramTypes := []mlir.TypeLike{argPackPtrType}
		paramVars := []*types.Var{types.NewVar(token.NoPos, nil, "param$0", argPackPtrT)}
		for i := len(argTypes); i < signature.Params().Len()+1; i++ {
			paramT := resolveT(signature.Params().At(i - 1).Type())
			paramTypes = append(paramTypes, b.GetStoredType(ctx, paramT))
			paramVars = append(paramVars, types.NewVar(token.NoPos, nil, fmt.Sprintf("param$%d", i), paramT))
		}
		paramLocs := make([]mlir.LocationLike, len(paramTypes))
		fill(paramLocs, b._noLoc)

		// Collect the result types.
		resultTypes := make([]mlir.TypeLike, 0, signature.Results().Len())
		resultVars := make([]*types.Var, 0, signature.Results().Len())
		for i := 0; i < signature.Results().Len(); i++ {
			resultT := resolveT(signature.Results().At(i).Type())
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
			callOp := goir.NewInterfaceCall(b.ctx, callee, resultTypes, args[0], args[1:], b._noLoc)
			appendOperation(ctx, callOp)

			// Return the results.
			returnOp := goir.NewReturnOperation(b.ctx, resultsOf(callOp), b._noLoc)
			appendOperation(ctx, returnOp)
		})

		// Create the function operation for this thunk.
		thunkFuncType := goir.NewFunctionType(b.ctx, nil, paramTypes, resultTypes)
		funcOp := mlir.NewOperationState("go.func", b._noLoc).
			AddOwnedRegions(region).
			AddAttributes(
				mlir.NewNamedAttribute("function_type", mlir.NewTypeAttr(thunkFuncType)),
				mlir.NewNamedAttribute("sym_name", mlir.NewStringAttr(b.config.Ctx, symbol)),
				mlir.NewNamedAttribute("sym_visibility", mlir.NewStringAttr(b.config.Ctx, "private")),
				mlir.NewNamedAttribute("llvm.linkage", mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageLinkonceODR))).
			Create()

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

	return b.thunkTypes[symbol]
}

func (b *Builder) emitCallArgs2(ctx context.Context, args []ast.Expr) []mlir.ValueLike {
	values := make([]mlir.ValueLike, len(args))
	for i, expr := range args {
		values[i] = b.emitExpr(ctx, expr)[0]
	}
	return values
}

// resolveTypeInContext recursively walks a type and replaces any TypeParams
// using the provided mapping. This is needed when a type arg from a receiver
// (e.g., *indirect[K, V]) contains TypeParams from an enclosing generic scope.
func resolveTypeInContext(T types.Type, mapping TypeParamMap) types.Type {
	if mapping == nil {
		return T
	}
	switch T := T.(type) {
	case *types.TypeParam:
		if resolved := mapping.Lookup(T); resolved != nil {
			return resolved
		}
		return T
	case *types.Pointer:
		elem := resolveTypeInContext(T.Elem(), mapping)
		if elem == T.Elem() {
			return T
		}
		return types.NewPointer(elem)
	case *types.Slice:
		elem := resolveTypeInContext(T.Elem(), mapping)
		if elem == T.Elem() {
			return T
		}
		return types.NewSlice(elem)
	case *types.Array:
		elem := resolveTypeInContext(T.Elem(), mapping)
		if elem == T.Elem() {
			return T
		}
		return types.NewArray(elem, T.Len())
	case *types.Map:
		key := resolveTypeInContext(T.Key(), mapping)
		val := resolveTypeInContext(T.Elem(), mapping)
		if key == T.Key() && val == T.Elem() {
			return T
		}
		return types.NewMap(key, val)
	case *types.Chan:
		elem := resolveTypeInContext(T.Elem(), mapping)
		if elem == T.Elem() {
			return T
		}
		return types.NewChan(T.Dir(), elem)
	case *types.Named:
		typeArgs := T.TypeArgs()
		if typeArgs == nil || typeArgs.Len() == 0 {
			return T
		}
		newArgs := make([]types.Type, typeArgs.Len())
		changed := false
		for i := 0; i < typeArgs.Len(); i++ {
			newArgs[i] = resolveTypeInContext(typeArgs.At(i), mapping)
			if newArgs[i] != typeArgs.At(i) {
				changed = true
			}
		}
		if !changed {
			return T
		}
		inst, err := types.Instantiate(nil, T.Origin(), newArgs, false)
		if err != nil {
			panic(fmt.Sprintf("failed to instantiate type in resolveTypeInContext: %v", err))
		}
		return inst
	default:
		return T
	}
}

// genericFuncIdent returns the identifier naming the (possibly instantiated)
// function in a call's Fun expression: f, pkg.f, f[T], (f), ...
func genericFuncIdent(fun ast.Expr) *ast.Ident {
	for {
		switch e := fun.(type) {
		case *ast.Ident:
			return e
		case *ast.SelectorExpr:
			return e.Sel
		case *ast.IndexExpr:
			fun = e.X
		case *ast.IndexListExpr:
			fun = e.X
		case *ast.ParenExpr:
			fun = e.X
		default:
			return nil
		}
	}
}

func resolveTypeParams(ctx context.Context, callExpr *ast.CallExpr, info *types.Info) TypeParamMap {
	if mapping := instanceTypeParams(ctx, callExpr.Fun, info); mapping != nil {
		return mapping
	}
	return resolveTypeParamsFromCall(ctx, callExpr, info)
}

// instanceTypeParams returns the type arguments of the generic function
// instance named by fun (f, f[int], pkg.f[int, string], ...) as recorded by
// the type checker, which includes inferred type arguments, resolved through
// the enclosing instance's type map. It returns nil if fun is not an instance.
func instanceTypeParams(ctx context.Context, fun ast.Expr, info *types.Info) TypeParamMap {
	currentMapping := currentTypeMap(ctx)
	if ident := genericFuncIdent(fun); ident != nil {
		if instance, ok := info.Instances[ident]; ok && instance.TypeArgs.Len() > 0 {
			if _, isFunc := instance.Type.(*types.Signature); isFunc {
				mapping := TypeParamMap{}
				for i := 0; i < instance.TypeArgs.Len(); i++ {
					targ := instance.TypeArgs.At(i)
					if currentMapping != nil && containsTypeParam(targ) {
						targ = resolveTypeInTypeMap(targ, currentMapping)
					}
					mapping[i] = targ
				}
				return mapping
			}
		}
	}
	return nil
}

func resolveTypeParamsFromCall(ctx context.Context, callExpr *ast.CallExpr, info *types.Info) TypeParamMap {
	currentMapping := currentTypeMap(ctx)
	mapping := TypeParamMap{}
	switch Fun := callExpr.Fun.(type) {
	case *ast.Ident:
		// Look up this instance from the type checker info directly.
		instance, ok := info.Instances[Fun]
		if !ok {
			return nil
		}

		signature, ok := instance.Type.(*types.Signature)
		if !ok {
			return nil
		}

		var createTypeMapping func(generic types.Type, concrete types.Type)
		createTypeMapping = func(generic types.Type, concrete types.Type) {
			switch generic := generic.(type) {
			case *types.Array:
				concrete := concrete.(*types.Array)
				createTypeMapping(generic.Elem(), concrete.Elem())
			case *types.Chan:
				concrete := concrete.(*types.Chan)
				createTypeMapping(generic.Elem(), concrete.Elem())
			case *types.Map:
				concrete := concrete.(*types.Map)
				createTypeMapping(generic.Key(), concrete.Key())
				createTypeMapping(generic.Elem(), concrete.Elem())
			case *types.Pointer:
				concrete := concrete.(*types.Pointer)
				createTypeMapping(generic.Elem(), concrete.Elem())
			case *types.Slice:
				concrete := concrete.(*types.Slice)
				createTypeMapping(generic.Elem(), concrete.Elem())
			case *types.Named:
				if concrete, ok := concrete.(*types.Named); ok {
					for i := 0; i < generic.TypeArgs().Len(); i++ {
						createTypeMapping(generic.TypeArgs().At(i), concrete.TypeArgs().At(i))
					}
				}
			case *types.TypeParam:
				// If concrete is still a TypeParam and we're inside an
				// instantiated generic, resolve through the outer mapping.
				if concreteTP, ok := concrete.(*types.TypeParam); ok && currentMapping != nil {
					if resolved := currentMapping[concreteTP.Index()]; resolved != nil {
						mapping[generic.Index()] = resolved
						break
					}
				}
				mapping[generic.Index()] = concrete
			}
		}

		if signature.Recv() != nil {
			createTypeMapping(signature.Recv().Origin().Type(), signature.Recv().Type())
		}

		for obj := range signature.Params().Variables() {
			createTypeMapping(obj.Origin().Type(), obj.Type())
		}

		for obj := range signature.Results().Variables() {
			createTypeMapping(obj.Origin().Type(), obj.Type())
		}

	case *ast.IndexExpr:
		var ident *ast.Ident
		switch X := Fun.X.(type) {
		case *ast.Ident:
			ident = X
		case *ast.SelectorExpr:
			ident = X.Sel
		default:
			panic("unhandled")
		}

		obj, ok := info.Uses[ident]
		if !ok {
			return nil
		}

		signature, ok := obj.Type().(*types.Signature)
		if !ok {
			return nil
		}

		typeParams := signature.TypeParams()
		argExpr := Fun.Index
		param := typeParams.At(0)
		argType := info.TypeOf(argExpr) // Resolve the type from the AST expression.
		if argType == nil {
			return nil
		}

		switch argType := argType.(type) {
		case *types.TypeParam:
			// Look up in the current map.
			if currentMapping == nil {
				panic("type parameter cannot be resolved")
			}
			mapping[param.Index()] = currentMapping[param.Index()]
		default:
			mapping[param.Index()] = argType
		}
	case *ast.IndexListExpr:
		var ident *ast.Ident
		switch X := Fun.X.(type) {
		case *ast.Ident:
			ident = X
		case *ast.SelectorExpr:
			ident = X.Sel
		default:
			panic("unhandled")
		}

		obj, ok := info.Uses[ident]
		if !ok {
			return nil
		}

		signature, ok := obj.Type().(*types.Signature)
		if !ok {
			return nil
		}

		typeParams := signature.TypeParams()
		typeArgExprs := Fun.Indices
		for i, argExpr := range typeArgExprs {
			param := typeParams.At(i)
			argType := info.TypeOf(argExpr) // Resolve the type from the AST expression.
			if argType == nil {
				return nil
			}

			switch argType := argType.(type) {
			case *types.TypeParam:
				// Look up in the current map.
				if currentMapping == nil {
					panic("type parameter cannot be resolved")
				}
				mapping[param.Index()] = currentMapping[param.Index()]
			default:
				mapping[param.Index()] = argType
			}
		}
	case *ast.SelectorExpr:
		// First, check if the selector itself is a generic function instance
		// (package-qualified call like unique.Make(addrDetail{})).
		if instance, ok := info.Instances[Fun.Sel]; ok {
			signature, ok := instance.Type.(*types.Signature)
			if !ok {
				return nil
			}

			var createTypeMapping func(generic types.Type, concrete types.Type)
			createTypeMapping = func(generic types.Type, concrete types.Type) {
				switch generic := generic.(type) {
				case *types.Array:
					concrete := concrete.(*types.Array)
					createTypeMapping(generic.Elem(), concrete.Elem())
				case *types.Chan:
					concrete := concrete.(*types.Chan)
					createTypeMapping(generic.Elem(), concrete.Elem())
				case *types.Map:
					concrete := concrete.(*types.Map)
					createTypeMapping(generic.Key(), concrete.Key())
					createTypeMapping(generic.Elem(), concrete.Elem())
				case *types.Pointer:
					concrete := concrete.(*types.Pointer)
					createTypeMapping(generic.Elem(), concrete.Elem())
				case *types.Slice:
					concrete := concrete.(*types.Slice)
					createTypeMapping(generic.Elem(), concrete.Elem())
				case *types.Named:
					if concrete, ok := concrete.(*types.Named); ok {
						for i := 0; i < generic.TypeArgs().Len(); i++ {
							createTypeMapping(generic.TypeArgs().At(i), concrete.TypeArgs().At(i))
						}
					}
				case *types.TypeParam:
					if concreteTP, ok := concrete.(*types.TypeParam); ok && currentMapping != nil {
						if resolved := currentMapping[concreteTP.Index()]; resolved != nil {
							mapping[generic.Index()] = resolved
							break
						}
					}
					mapping[generic.Index()] = concrete
				}
			}

			if signature.Recv() != nil {
				createTypeMapping(signature.Recv().Origin().Type(), signature.Recv().Type())
			}

			for obj := range signature.Params().Variables() {
				createTypeMapping(obj.Origin().Type(), obj.Type())
			}

			for obj := range signature.Results().Variables() {
				createTypeMapping(obj.Origin().Type(), obj.Type())
			}
			break
		}

		// Otherwise, treat as a method call on a receiver type.
		receiverType := info.TypeOf(Fun.X)
		if receiverType == nil {
			return nil
		}

		var namedType *types.Named
		if ptr, isPtr := receiverType.(*types.Pointer); isPtr {
			namedType, _ = ptr.Elem().(*types.Named)
		} else {
			namedType, _ = receiverType.(*types.Named)
		}

		if namedType == nil {
			return nil
		}

		typeArgs := namedType.TypeArgs()
		if typeArgs == nil || typeArgs.Len() == 0 {
			return nil
		}

		origin := namedType.Origin()
		if origin == nil {
			return nil
		}
		typeParams := origin.TypeParams()

		if typeParams.Len() != typeArgs.Len() {
			return nil
		}

		for i := 0; i < typeParams.Len(); i++ {
			param := typeParams.At(i)
			argType := typeArgs.At(i)
			switch argType := argType.(type) {
			case *types.TypeParam:
				// Look up in the current map.
				if currentMapping == nil {
					panic("type parameter cannot be resolved")
				}
				mapping[param.Index()] = currentMapping[argType.Index()]
			default:
				// Resolve any nested TypeParams through the current mapping.
				mapping[param.Index()] = resolveTypeInContext(argType, currentMapping)
			}
		}
	}

	return mapping
}

// emitMethodReceiver evaluates the receiver argument for calling (or binding,
// for method values) the method selected by sel on X. It follows embedded
// fields for promoted methods and takes the address of, or loads through, the
// receiver so that it matches the method's declared receiver type. recvT is
// sel.Recv() with any type parameters resolved. It returns the receiver value
// and its Go type.
func (b *Builder) emitMethodReceiver(ctx context.Context, X ast.Expr, sel *types.Selection, recvT types.Type,
	signature *types.Signature, location mlir.LocationLike) (mlir.ValueLike, types.Type) {
	return b.emitMethodReceiverWithIndices(ctx, X, sel.Index(), recvT, signature, location)
}

func (b *Builder) emitMethodReceiverWithIndices(ctx context.Context, X ast.Expr, indices []int, recvT types.Type,
	signature *types.Signature, location mlir.LocationLike) (mlir.ValueLike, types.Type) {
	if len(indices) == 1 {
		if exprType := baseType(recvT); isPointer(exprType) {
			// A direct method on a *T expression: use the pointer as is
			// rather than spilling it.
			ptr := b.emitExpr(ctx, X)[0]
			if isPointer(baseType(signature.Recv().Type())) {
				return ptr, recvT
			}
			return b.NewTempValue(ptr).Load(ctx, location), exprType.(*types.Pointer).Elem()
		}
	}
	return b.emitMethodReceiverAtWithIndices(ctx, b.addressOf(ctx, X, location), indices, recvT, signature, location)
}

// emitMethodReceiverAt is emitMethodReceiver for a receiver stored at addr, a
// pointer to a value of type recvT.
func (b *Builder) emitMethodReceiverAt(ctx context.Context, addr mlir.Value, sel *types.Selection, recvT types.Type,
	signature *types.Signature, location mlir.LocationLike) (mlir.ValueLike, types.Type) {
	return b.emitMethodReceiverAtWithIndices(ctx, addr, sel.Index(), recvT, signature, location)
}

func (b *Builder) emitMethodReceiverAtWithIndices(ctx context.Context, addr mlir.Value, indices []int, recvT types.Type,
	signature *types.Signature, location mlir.LocationLike) (mlir.ValueLike, types.Type) {
	wantsPtr := isPointer(baseType(signature.Recv().Type()))
	basePtr := addr
	currentType := recvT

	// For promoted methods (indices has > 1 element), navigate through
	// embedded fields to reach the effective receiver. The last element is the
	// method index; the preceding elements are field indices.
	for _, fieldIdx := range indices[:len(indices)-1] {
		if isPointer(currentType) {
			// Load through pointer.
			ptrType := b.GetType(ctx, currentType)
			basePtr = b.emitLoad(ctx, basePtr, ptrType, location)
			currentType = baseType(currentType).(*types.Pointer).Elem()
		}
		appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, basePtr, location))

		structType := baseStructTypeOf(currentType)
		fieldType := resolveType(ctx, structType.Field(fieldIdx).Type())
		if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(fieldType) {
			fieldType = resolveTypeInTypeMap(fieldType, tm)
		}
		fieldPtrType := b.pointerOf(ctx, fieldType)

		// GEP to the struct field.
		gepOp := goir.NewGepOperation(b.ctx,
			basePtr, b.GetType(ctx, structType),
			[]int{0, fieldIdx}, nil, []bool{false, false},
			fieldPtrType, location)
		appendOperation(ctx, gepOp)
		basePtr = resultOf(gepOp).AsValue()
		currentType = fieldType
	}

	// basePtr now points to the value (or field) that declares the method.
	if isPointer(currentType) {
		// It holds a pointer (e.g., *canonMap): load it to get the pointer.
		ptrType := b.GetType(ctx, currentType)
		loaded := b.emitLoad(ctx, basePtr, ptrType, location)
		if wantsPtr {
			return loaded, currentType
		}
		elemType := baseType(currentType).(*types.Pointer).Elem()
		return b.NewTempValue(loaded).Load(ctx, location), elemType
	}
	if wantsPtr {
		return basePtr, types.NewPointer(currentType)
	}
	return b.emitLoad(ctx, basePtr, b.GetStoredType(ctx, currentType), location), currentType
}

// emitMethodExprValue returns a function value for the method expression
// selected by sel (T.M, (*T).M or I.M): a function whose first parameter is
// the receiver. For a concrete type it calls calleeSymbol, the method (or its
// generic instance) with signature methodSig; for an interface (or a struct
// promoting a method from an embedded interface) it dispatches on the interface.
func (b *Builder) emitMethodExprValue(ctx context.Context, sel *types.Selection, indices []int, recvT types.Type, calleeSymbol string,
	methodSig *types.Signature, location mlir.LocationLike) mlir.Value {
	isIfaceRecv := types.IsInterface(types.Unalias(recvT))
	isIfaceMethod := isIfaceRecv || (methodSig.Recv() != nil && types.IsInterface(types.Unalias(methodSig.Recv().Type())))
	if !isIfaceMethod {
		calleeSymbol = b.resolveSymbol(calleeSymbol)
		b.queueJob(ctx, calleeSymbol)
	}

	recvStr := strings.NewReplacer("*", "ptr_", "/", "_", ".", "_", " ", "_").Replace(recvT.String())
	var shimSymbol string
	if isIfaceMethod {
		shimSymbol = fmt.Sprintf("%s.%s$methexpr", recvStr, sel.Obj().Name())
	} else {
		shimSymbol = fmt.Sprintf("%s_%s$methexpr", calleeSymbol, recvStr)
	}

	shimSig := b.getOrCreateMethodExprShim(ctx, shimSymbol, sel, indices, recvT, calleeSymbol, methodSig)
	shimAddr := b.addressOfSymbol(ctx, shimSymbol, b.funcPointerOf(ctx, shimSig), location)
	return b.createFunctionValue(ctx, shimAddr, nil, 0, location)
}

func (b *Builder) getOrCreateMethodExprShim(ctx context.Context, shimSymbol string, sel *types.Selection, indices []int, recvT types.Type,
	calleeSymbol string, methodSig *types.Signature) *types.Signature {
	b.thunkMutex.Lock()
	defer b.thunkMutex.Unlock()

	if t, ok := b.thunkTypes[shimSymbol]; ok {
		return t.s
	}

	// Closure ABI: (ctx unsafe.Pointer, recv, ...params) -> results.
	paramVars := []*types.Var{
		types.NewVar(token.NoPos, nil, "ctx", types.Typ[types.UnsafePointer]),
		types.NewVar(token.NoPos, nil, "recv", recvT),
	}
	for i := 0; i < methodSig.Params().Len(); i++ {
		paramVars = append(paramVars, types.NewVar(token.NoPos, nil, fmt.Sprintf("arg$%d", i), methodSig.Params().At(i).Type()))
	}
	resultVars := make([]*types.Var, methodSig.Results().Len())
	resultTypes := make([]mlir.TypeLike, methodSig.Results().Len())
	for i := range resultVars {
		r := methodSig.Results().At(i)
		resultVars[i] = types.NewVar(token.NoPos, nil, fmt.Sprintf("result$%d", i), r.Type())
		resultTypes[i] = b.GetStoredType(ctx, r.Type())
	}
	shimSig := types.NewSignatureType(nil, nil, nil,
		types.NewTuple(paramVars...), types.NewTuple(resultVars...), methodSig.Variadic())

	paramTypes := make([]mlir.TypeLike, len(paramVars))
	paramLocs := make([]mlir.LocationLike, len(paramVars))
	for i, p := range paramVars {
		paramTypes[i] = b.GetStoredType(ctx, p.Type())
		paramLocs[i] = b._noLoc
	}

	region := mlir.NewRegion()
	shimCtx := newContextWithRegion(ctx, region)
	shimCtx = newContextWithCurrentBlock(shimCtx)

	entryBlock := mlir.NewBlock(paramTypes, paramLocs)
	region.AppendOwnedBlock(entryBlock)
	buildBlock(shimCtx, entryBlock, func() {
		recvValue := entryBlock.Argument(1)
		args := make([]mlir.ValueLike, 0, entryBlock.NumArguments()-2)
		for i := 2; i < entryBlock.NumArguments(); i++ {
			args = append(args, entryBlock.Argument(i))
		}

		isIfaceRecv := types.IsInterface(types.Unalias(recvT))
		isIfaceMethod := isIfaceRecv || (methodSig.Recv() != nil && types.IsInterface(types.Unalias(methodSig.Recv().Type())))

		var results []mlir.ValueLike
		if isIfaceRecv {
			op := goir.NewInterfaceCall(b.ctx, sel.Obj().Id(), resultTypes, recvValue, args, b._noLoc)
			appendOperation(shimCtx, op)
			results = resultsOf(op)
		} else if isIfaceMethod {
			recvAddr := b.makeCopyOf(shimCtx, recvValue, recvT, b._noLoc)
			ifaceVal, _ := b.emitMethodReceiverAtWithIndices(shimCtx, recvAddr, indices, recvT, methodSig, b._noLoc)
			op := goir.NewInterfaceCall(b.ctx, sel.Obj().Id(), resultTypes, ifaceVal, args, b._noLoc)
			appendOperation(shimCtx, op)
			results = resultsOf(op)
		} else {
			// Adjust the receiver to what the method declares: &recv,
			// *recv, or an embedded field.
			recvAddr := b.makeCopyOf(shimCtx, recvValue, recvT, b._noLoc)
			recvArg, _ := b.emitMethodReceiverAtWithIndices(shimCtx, recvAddr, indices, recvT, methodSig, b._noLoc)
			op := goir.NewCallOperation(b.ctx, calleeSymbol, resultTypes,
				append([]mlir.ValueLike{recvArg}, args...), b._noLoc)
			appendOperation(shimCtx, op)
			results = resultsOf(op)
		}

		returnOp := goir.NewReturnOperation(b.ctx, results, b._noLoc)
		appendOperation(shimCtx, returnOp)
	})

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
	b.thunkTypes[shimSymbol] = thunkType{t: shimFuncType, s: shimSig}
	return shimSig
}

// emitBuiltinClosure returns a func() value that performs the builtin call
// `call` when invoked, with its (non-constant, non-type) arguments evaluated
// now, as defer and go require. The closure's body re-emits the call with each
// argument expression bound to its evaluated value, so every builtin gets its
// usual lowering. It also returns the type attribute of func() for the
// defer/go operation.
func (b *Builder) emitBuiltinClosure(ctx context.Context, call *ast.CallExpr, location mlir.LocationLike) (mlir.Value, mlir.AttributeLike) {
	info := currentInfo(ctx)

	// Evaluate the arguments now.
	var argExprs []ast.Expr
	var argValues []mlir.ValueLike
	var argTypes []types.Type
	for _, arg := range call.Args {
		if tv := info.Types[arg]; tv.IsType() || tv.Value != nil {
			// Types and constants need no evaluation.
			continue
		}
		argExprs = append(argExprs, arg)
		argValues = append(argValues, b.emitExpr(ctx, arg)[0])
		argTypes = append(argTypes, resolveType(ctx, b.typeOf(ctx, arg)))
	}

	// Store them in a heap-allocated argument pack.
	var packPtr mlir.Value
	var packPtrType mlir.TypeLike
	hasPack := len(argValues) > 0
	if hasPack {
		packValue, packType, ptrType := b.createArgumentPack(ctx, argValues, argTypes, location)
		allocOp := goir.NewAllocaOperation(b.ctx, ptrType, packType, 1, true, location)
		appendOperation(ctx, allocOp)
		b.emitStore(ctx, packValue, resultOf(allocOp), location)
		packPtr = resultOf(allocOp).AsValue()
		packPtrType = ptrType
	}

	// Build the closure function: func(ctx unsafe.Pointer).
	symbol := fmt.Sprintf("builtin_closure_%s_%d", b.locationHashString(call.Pos()), b.builtinClosureCount.Add(1))
	isGenericEnclosing := false
	if enclosing := currentFuncData(ctx); enclosing != nil && len(enclosing.typeMap) > 0 {
		symbol = fmt.Sprintf("%s$builtin_closure_%s", enclosing.linkname, b.locationHashString(call.Pos()))
		isGenericEnclosing = true
	}
	closureSig := types.NewSignatureType(nil, nil, nil,
		types.NewTuple(types.NewVar(token.NoPos, nil, "ctx", types.Typ[types.UnsafePointer])), nil, false)

	region := mlir.NewRegion()
	bodyCtx := newContextWithRegion(ctx, region)
	bodyCtx = newContextWithCurrentBlock(bodyCtx)
	entryBlock := mlir.NewBlock(b.types(b.ptr), b.locations(b._noLoc))
	region.AppendOwnedBlock(entryBlock)
	buildBlock(bodyCtx, entryBlock, func() {
		values := map[ast.Expr]mlir.ValueLike{}
		if hasPack {
			pack := b.bitcastTo(bodyCtx, entryBlock.Argument(0), packPtrType, location)
			for i, v := range b.unpackArgPack(bodyCtx, argTypes, pack, location) {
				values[argExprs[i]] = v
			}
		}
		callCtx := newContextWithExprValues(bodyCtx, values)
		b.emitBuiltinCall(callCtx, call)
		if !blockHasTerminator(currentBlock(callCtx)) {
			appendOperation(callCtx, goir.NewReturnOperation(b.ctx, nil, location))
		}
	})

	state := mlir.NewOperationState("go.func", location).
		AddOwnedRegions(region).
		AddAttributes(
			mlir.NewNamedAttribute("function_type", mlir.NewTypeAttr(goir.NewFunctionType(b.ctx, nil, b.types(b.ptr), nil))),
			mlir.NewNamedAttribute("sym_name", mlir.NewStringAttr(b.config.Ctx, symbol)),
			mlir.NewNamedAttribute("sym_visibility", mlir.NewStringAttr(b.config.Ctx, "private")))
	if enclosing := currentFuncData(ctx); enclosing != nil {
		if enclosing.isTrusted {
			state.AddAttributes(b.namedOf("go.trusted", mlir.NewUnitAttr(b.ctx)))
		}
		if enclosing.isSafe {
			state.AddAttributes(b.namedOf("go.safe", mlir.NewUnitAttr(b.ctx)))
		}
	}
	if isGenericEnclosing {
		state.AddAttributes(mlir.NewNamedAttribute("llvm.linkage", mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageLinkonceODR)))
	}
	funcOp := state.Create()
	b.addToModuleMutex.Lock()
	b.addToModule[symbol] = funcOp
	b.addToModuleMutex.Unlock()

	fnAddr := b.addressOfSymbol(ctx, symbol, b.funcPointerOf(ctx, closureSig), location)
	var args mlir.ValueLike
	if hasPack {
		args = packPtr
	}
	fn := b.createFunctionValue(ctx, fnAddr, args, 0, location)
	sigAttr := mlir.NewTypeAttr(b.GetType(ctx, types.NewSignatureType(nil, nil, nil, nil, nil, false)))
	return fn, sigAttr
}

// isCCallExpr reports whether call invokes a Clang-imported C function, a
// CGo helper (C.CString, etc.), or a C function pointer.
func (b *Builder) isCCallExpr(ctx context.Context, call *ast.CallExpr) bool {
	if _, _, ok := b.matchDirectCFuncCastCall(ctx, call); ok {
		return true
	}
	if funcObj, ok := b.objectOf(ctx, call.Fun).(*types.Func); ok && types.IsCObject(funcObj) {
		return true
	}
	return b.isCFuncPtrExpr(ctx, call.Fun)
}

// emitCCallClosure returns a func() value that performs a deferred or spawned
// C call with its runtime arguments (and function-pointer callee, if any)
// evaluated at the defer/go site.
func (b *Builder) emitCCallClosure(ctx context.Context, call *ast.CallExpr, location mlir.LocationLike) (mlir.Value, mlir.AttributeLike) {
	info := currentInfo(ctx)

	var argExprs []ast.Expr
	var argValues []mlir.ValueLike
	var argTypes []types.Type

	captureExpr := func(expr ast.Expr) {
		if expr == nil {
			return
		}
		tv := info.Types[expr]
		if tv.IsType() || tv.Value != nil || tv.IsNil() {
			return
		}
		argExprs = append(argExprs, expr)
		argValues = append(argValues, b.emitExpr(ctx, expr)[0])
		argTypes = append(argTypes, resolveType(ctx, b.typeOf(ctx, expr)))
	}

	if rawPtrExpr, _, ok := b.matchDirectCFuncCastCall(ctx, call); ok {
		captureExpr(rawPtrExpr)
	} else if _, isCFunc := b.objectOf(ctx, call.Fun).(*types.Func); !isCFunc && b.isCFuncPtrExpr(ctx, call.Fun) {
		captureExpr(call.Fun)
	}

	for _, arg := range call.Args {
		if rawPtrExpr, ok := b.matchRawCFuncCastExpr(ctx, arg); ok {
			captureExpr(rawPtrExpr)
			continue
		}
		// Non-capturing function identifiers / literals passed to C function-pointer
		// params are lowered to static go.c.trampoline symbols inside the body.
		switch e := ast.Unparen(arg).(type) {
		case *ast.FuncLit:
			continue
		case *ast.Ident:
			if fnObj, ok := b.objectOf(ctx, e).(*types.Func); ok && fnObj.Signature().Recv() == nil {
				continue
			}
		case *ast.SelectorExpr:
			if fnObj, ok := b.objectOf(ctx, e.Sel).(*types.Func); ok && fnObj.Signature().Recv() == nil {
				continue
			}
		}
		captureExpr(arg)
	}

	var packPtr mlir.Value
	var packPtrType mlir.TypeLike
	hasPack := len(argValues) > 0
	if hasPack {
		packValue, packType, ptrType := b.createArgumentPack(ctx, argValues, argTypes, location)
		allocOp := goir.NewAllocaOperation(b.ctx, ptrType, packType, 1, true, location)
		appendOperation(ctx, allocOp)
		b.emitStore(ctx, packValue, resultOf(allocOp), location)
		packPtr = resultOf(allocOp).AsValue()
		packPtrType = ptrType
	}

	symbol := fmt.Sprintf("c_call_closure_%s_%d", b.locationHashString(call.Pos()), b.builtinClosureCount.Add(1))
	isGenericEnclosing := false
	if enclosing := currentFuncData(ctx); enclosing != nil && len(enclosing.typeMap) > 0 {
		symbol = fmt.Sprintf("%s$c_call_closure_%s", enclosing.linkname, b.locationHashString(call.Pos()))
		isGenericEnclosing = true
	}
	closureSig := types.NewSignatureType(nil, nil, nil,
		types.NewTuple(types.NewVar(token.NoPos, nil, "ctx", types.Typ[types.UnsafePointer])), nil, false)

	region := mlir.NewRegion()
	bodyCtx := newContextWithRegion(ctx, region)
	bodyCtx = newContextWithCurrentBlock(bodyCtx)
	entryBlock := mlir.NewBlock(b.types(b.ptr), b.locations(b._noLoc))
	region.AppendOwnedBlock(entryBlock)
	buildBlock(bodyCtx, entryBlock, func() {
		values := map[ast.Expr]mlir.ValueLike{}
		if hasPack {
			pack := b.bitcastTo(bodyCtx, entryBlock.Argument(0), packPtrType, location)
			for i, v := range b.unpackArgPack(bodyCtx, argTypes, pack, location) {
				values[argExprs[i]] = v
			}
		}
		callCtx := newContextWithExprValues(bodyCtx, values)
		b.emitCallExpr(callCtx, call)
		if !blockHasTerminator(currentBlock(callCtx)) {
			appendOperation(callCtx, goir.NewReturnOperation(b.ctx, nil, location))
		}
	})

	state := mlir.NewOperationState("go.func", location).
		AddOwnedRegions(region).
		AddAttributes(
			mlir.NewNamedAttribute("function_type", mlir.NewTypeAttr(goir.NewFunctionType(b.ctx, nil, b.types(b.ptr), nil))),
			mlir.NewNamedAttribute("sym_name", mlir.NewStringAttr(b.config.Ctx, symbol)),
			mlir.NewNamedAttribute("sym_visibility", mlir.NewStringAttr(b.config.Ctx, "private")))
	if enclosing := currentFuncData(ctx); enclosing != nil {
		if enclosing.isTrusted {
			state.AddAttributes(b.namedOf("go.trusted", mlir.NewUnitAttr(b.ctx)))
		}
		if enclosing.isSafe {
			state.AddAttributes(b.namedOf("go.safe", mlir.NewUnitAttr(b.ctx)))
		}
	}
	if isGenericEnclosing {
		state.AddAttributes(mlir.NewNamedAttribute("llvm.linkage", mlir.NewLLVMLinkageAttr(b.ctx, mlir.LLVMLinkageLinkonceODR)))
	}
	funcOp := state.Create()
	b.addToModuleMutex.Lock()
	b.addToModule[symbol] = funcOp
	b.addToModuleMutex.Unlock()

	fnAddr := b.addressOfSymbol(ctx, symbol, b.funcPointerOf(ctx, closureSig), location)
	var args mlir.ValueLike
	if hasPack {
		args = packPtr
	}
	fn := b.createFunctionValue(ctx, fnAddr, args, 0, location)
	sigAttr := mlir.NewTypeAttr(b.GetType(ctx, types.NewSignatureType(nil, nil, nil, nil, nil, false)))
	return fn, sigAttr
}

// emitGenericFuncValue returns a function value for an instance of a generic
// function referenced without calling it (f2[byte], Print[string], min[T]).
// ok is false if expr does not denote such an instance.
func (b *Builder) emitGenericFuncValue(ctx context.Context, expr ast.Expr) (value mlir.Value, ok bool) {
	info := currentInfo(ctx)
	ident := genericFuncIdent(expr)
	if ident == nil {
		return mlir.Value{}, false
	}
	funcObj, isFunc := info.Uses[ident].(*types.Func)
	if !isFunc {
		return mlir.Value{}, false
	}
	signature := funcObj.Signature()
	if signature.TypeParams().Len() == 0 || signature.Recv() != nil {
		return mlir.Value{}, false
	}
	typeMap := instanceTypeParams(ctx, expr, info)
	if typeMap == nil {
		return mlir.Value{}, false
	}

	symbol, signature := b.instantiateGenericFunc(ctx, qualifiedFuncName(funcObj), signature, typeMap)
	return b.emitFuncReferenceValue(ctx, b.resolveSymbol(symbol), signature, b.location(ctx, expr.Pos())), true
}

// instantiateGenericFunc returns the symbol and signature of the instance of
// the generic function symbol (with signature) for typeMap, creating the
// instance if needed. It returns symbol and signature unchanged if the
// function's declaration is unknown.
func (b *Builder) instantiateGenericFunc(ctx context.Context, symbol string, signature *types.Signature, typeMap TypeParamMap) (string, *types.Signature) {
	data := b.ensureGenericFunc(ctx, symbol)
	if data == nil {
		return symbol, signature
	}

	targs := typeMap.IndexArgs()
	newType, err := types.Instantiate(types.NewContext(), signature, targs, false)
	if err != nil {
		panic(err.Error())
	}
	instanceData := b.createFuncInstance(ctx, newType.(*types.Signature), data, typeMap)
	return instanceData.linkname, instanceData.signature
}
