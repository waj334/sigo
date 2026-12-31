package ssa

import (
	"context"
	"fmt"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/constant"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"strconv"
	"strings"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) isIntrinsic(ctx context.Context, expr *ast.CallExpr) bool {
	obj := b.objectOf(ctx, expr.Fun)
	switch obj := obj.(type) {
	case *types.Func:
		return isIntrinsic(qualifiedFuncName(obj))
	default:
		return false
	}
}

func isIntrinsic(symbol string) bool {
	switch symbol {
	case
		"internal/abi.EscapeNonString",

		"sync/atomic.AddUint32",
		"sync/atomic.AddInt32",
		"sync/atomic.AddUint64",
		"sync/atomic.AddInt64",
		"sync/atomic.AddUintptr",

		"sync/atomic.LoadUint32",
		"sync/atomic.LoadInt32",
		"sync/atomic.LoadUint64",
		"sync/atomic.LoadInt64",
		"sync/atomic.LoadUintptr",
		"sync/atomic.LoadPointer",

		"sync/atomic.StoreUint32",
		"sync/atomic.StoreInt32",
		"sync/atomic.StoreUint64",
		"sync/atomic.StoreInt64",
		"sync/atomic.StoreUintptr",
		"sync/atomic.StorePointer",

		"sync/atomic.SwapUint32",
		"sync/atomic.SwapInt32",
		"sync/atomic.SwapUint64",
		"sync/atomic.SwapInt64",
		"sync/atomic.SwapUintptr",
		"sync/atomic.SwapPointer",

		"sync/atomic.CompareAndSwapUint32",
		"sync/atomic.CompareAndSwapInt32",
		"sync/atomic.CompareAndSwapUint64",
		"sync/atomic.CompareAndSwapInt64",
		"sync/atomic.CompareAndSwapUintptr",
		"sync/atomic.CompareAndSwapPointer",

		"volatile.LoadInt8",
		"volatile.LoadInt16",
		"volatile.LoadInt32",
		"volatile.LoadInt64",
		"volatile.LoadUint8",
		"volatile.LoadUint16",
		"volatile.LoadUint32",
		"volatile.LoadUint64",
		"volatile.LoadUintptr",
		"volatile.LoadPointer",

		"volatile.StoreInt8",
		"volatile.StoreInt16",
		"volatile.StoreInt32",
		"volatile.StoreInt64",
		"volatile.StoreUint8",
		"volatile.StoreUint16",
		"volatile.StoreUint32",
		"volatile.StoreUint64",
		"volatile.StoreUintptr",
		"volatile.StorePointer",

		"asm.In",
		"asm.Out",
		"asm.InOut",
		"asm.Clobber",
		"asm.Inline",

		"mem.HasPointers",
		"mem.NoEscape",
		"mem.typeDescriptor",

		"runtime/cgo.Func",
		"runtime/cgo.VarArgs.VAList",
		"runtime/cgo.NextArg",
		"runtime/cgo.NextVAListArg",
		"runtime/cgo.CopyVAList",

		"nonstandard.PointerOf":
		return true
	default:
		return false
	}
}

func (b *Builder) emitIntrinsic(ctx context.Context, expr *ast.CallExpr) []mlir.ValueLike {
	F := b.objectOf(ctx, expr.Fun).(*types.Func)
	signature := F.Type().Underlying().(*types.Signature)
	symbol := qualifiedFuncName(F)
	location := b.location(ctx, expr.Pos())

	switch symbol {
	case "internal/abi.EscapeNonString":
		addr := b.addressOf(ctx, expr.Args[0], location)
		result, _ := addr.AsResult()
		goir.AllocaOperationSetIsHeap(result.OwningOperation(), true)
		return nil
	case "sync/atomic.AddUint32", "sync/atomic.AddInt32", "sync/atomic.AddUint64", "sync/atomic.AddInt64", "sync/atomic.AddUintptr":
		args := b.emitCallArgs2(ctx, expr.Args)
		T := b.GetType(ctx, signature.Results().At(0).Type())
		op := goir.NewAtomicAddIOperation(b.ctx, T, args[0], args[1], location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "sync/atomic.CompareAndSwapUint32", "sync/atomic.CompareAndSwapInt32", "sync/atomic.CompareAndSwapUint64", "sync/atomic.CompareAndSwapInt64", "sync/atomic.CompareAndSwapUintptr", "sync/atomic.CompareAndSwapPointer":
		args := b.emitCallArgs2(ctx, expr.Args)
		T := b.GetType(ctx, signature.Results().At(0).Type())
		op := goir.NewAtomicCompareAndSwapOperation(b.ctx, T, args[0], args[1], args[2], location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "sync/atomic.LoadUint32", "sync/atomic.LoadInt32", "sync/atomic.LoadUint64", "sync/atomic.LoadInt64", "sync/atomic.LoadUintptr", "sync/atomic.LoadPointer":
		args := b.emitCallArgs2(ctx, expr.Args)
		T := b.GetType(ctx, signature.Results().At(0).Type())
		op := goir.NewAtomicLoadOperation(b.ctx, args[0], T, location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "sync/atomic.StoreUint32", "sync/atomic.StoreInt32", "sync/atomic.StoreUint64", "sync/atomic.StoreInt64", "sync/atomic.StoreUintptr", "sync/atomic.StorePointer":
		args := b.emitCallArgs2(ctx, expr.Args)
		op := goir.NewAtomicStoreOperation(b.ctx, args[1], args[0], location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "sync/atomic.SwapUint32", "sync/atomic.SwapInt32", "sync/atomic.SwapUint64", "sync/atomic.SwapInt64", "sync/atomic.SwapUintptr", "sync/atomic.SwapPointer":
		args := b.emitCallArgs2(ctx, expr.Args)
		T := b.GetType(ctx, signature.Results().At(0).Type())
		op := goir.NewAtomicSwapOperation(b.ctx, T, args[0], args[1], location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "volatile.LoadInt8", "volatile.LoadInt16", "volatile.LoadInt32", "volatile.LoadInt64", "volatile.LoadUint8", "volatile.LoadUint16", "volatile.LoadUint32", "volatile.LoadUint64", "volatile.LoadUintptr", "volatile.LoadPointer":
		args := b.emitCallArgs2(ctx, expr.Args)
		T := b.GetType(ctx, signature.Results().At(0).Type())
		op := goir.NewVolatileLoadOperation(b.ctx, args[0], T, location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "volatile.StoreInt8", "volatile.StoreInt16", "volatile.StoreInt32", "volatile.StoreInt64", "volatile.StoreUint8", "volatile.StoreUint16", "volatile.StoreUint32", "volatile.StoreUint64", "volatile.StoreUintptr", "volatile.StorePointer":
		args := b.emitCallArgs2(ctx, expr.Args)
		op := goir.NewVolatileStoreOperation(b.ctx, args[1], args[0], location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "asm.In", "asm.Out", "asm.InOut", "asm.Clobber":
		panic("unreachable")
	case "asm.Inline":
		b.emitInlineAssembly(ctx, expr)
		return nil
	case "mem.HasPointers":
		typeMap := resolveTypeParams(ctx, expr, currentInfo(ctx))
		targs := typeMap.IndexArgs()
		if len(targs) != 1 {
			panic("mem.HasPointers requires exactly 1 type argument")
		}
		targetT := b.GetType(ctx, targs[0])
		op := goir.NewTypeHasPointersOperation(b.ctx, b.i1, targetT, location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "runtime/cgo.Func":
		typeMap := resolveTypeParams(ctx, expr, currentInfo(ctx))
		targs := typeMap.IndexArgs()
		if len(targs) != 1 {
			panic("runtime/cgo.Func requires exactly 1 type argument")
		}
		sig, ok := baseType(targs[0]).(*types.Signature)
		if !ok {
			panic("runtime/cgo.Func type argument must be a function type")
		}
		rawPtr := b.emitExpr(ctx, expr.Args[0])[0]
		if isCFuncPtrType(targs[0]) {
			return []mlir.ValueLike{b.bitcastTo(ctx, rawPtr, b.ptr, location)}
		}
		return []mlir.ValueLike{b.emitCgoFuncValue(ctx, rawPtr, sig, location)}
	case "runtime/cgo.VarArgs.VAList":
		sel := expr.Fun.(*ast.SelectorExpr)
		var apPtr mlir.Value
		if isPointer(b.typeOf(ctx, sel.X)) {
			apPtr = b.emitExpr(ctx, sel.X)[0].AsValue()
		} else {
			apPtr = b.addressOf(ctx, sel.X, location)
		}
		vaListT := b.cgoVAListMLIRType()
		loadOp := goir.NewLoadOperation(b.ctx, apPtr, vaListT, location)
		appendOperation(ctx, loadOp)
		return resultsOf(loadOp)
	case "runtime/cgo.NextArg", "runtime/cgo.NextVAListArg":
		typeMap := resolveTypeParams(ctx, expr, currentInfo(ctx))
		targs := typeMap.IndexArgs()
		if len(targs) != 1 {
			panic("runtime/cgo.NextArg requires exactly 1 type argument")
		}
		resT := b.GetStoredType(ctx, targs[0])
		apPtr := b.emitExpr(ctx, expr.Args[0])[0]
		op := goir.NewCVaArgOperation(b.ctx, resT, apPtr, location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "runtime/cgo.CopyVAList":
		dstPtr := b.emitExpr(ctx, expr.Args[0])[0]
		srcPtr := b.emitExpr(ctx, expr.Args[1])[0]
		appendOperation(ctx, goir.NewCVaCopyOperation(b.ctx, dstPtr, srcPtr, location))
		return nil
	case "mem.NoEscape":
		typeMap := resolveTypeParams(ctx, expr, currentInfo(ctx))
		targs := typeMap.IndexArgs()
		if len(targs) != 1 {
			panic("mem.NoEscape requires exactly 1 type argument")
		}
		ptrGoT := types.NewPointer(targs[0])
		argVal := b.emitExpr(ctx, expr.Args[0])[0]
		argVal = b.emitAssignableValue(ctx, ptrGoT, b.typeOf(ctx, expr.Args[0]), argVal, location)
		resT := b.GetStoredType(ctx, ptrGoT)
		op := goir.NewNoEscapeOperation(b.ctx, resT, argVal, location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "mem.typeDescriptor":
		typeMap := resolveTypeParams(ctx, expr, currentInfo(ctx))
		targs := typeMap.IndexArgs()
		if len(targs) != 1 {
			panic("mem.typeDescriptor requires exactly 1 type argument")
		}
		dynamicT := b.GetType(ctx, targs[0])
		op := goir.NewTypeDescriptorAddrOperation(b.ctx, b.ptr, dynamicT, location)
		appendOperation(ctx, op)
		return resultsOf(op)
	case "nonstandard.PointerOf":
		arg := ast.Unparen(expr.Args[0])
		var fnObj *types.Func
		switch a := arg.(type) {
		case *ast.Ident:
			fnObj, _ = b.objectOf(ctx, a).(*types.Func)
		case *ast.SelectorExpr:
			fnObj, _ = b.objectOf(ctx, a.Sel).(*types.Func)
		}
		if fnObj == nil {
			panic("nonstandard.PointerOf requires a declared function")
		}
		qualified := qualifiedFuncName(fnObj)
		b.queueJob(ctx, qualified)
		symbolName := b.resolveSymbol(qualified)
		value := b.addressOfSymbol(ctx, symbolName, b.ptr, location)
		return b.values(value)
	default:
		panic("unhandled")
	}
}

func (b *Builder) resolveConstAsmString(ctx context.Context, expr ast.Expr) (string, bool) {
	if info := currentInfo(ctx); info != nil {
		if tv, ok := info.Types[expr]; ok && tv.Value != nil && tv.Value.Kind() == constant.String {
			return constant.StringVal(tv.Value), true
		}
	}
	if lit, ok := ast.Unparen(expr).(*ast.BasicLit); ok && lit.Kind == token.STRING {
		if unquoted, err := strconv.Unquote(lit.Value); err == nil {
			return unquoted, true
		}
		return cleanConstString(lit.Value), true
	}
	return "", false
}

func (b *Builder) emitInlineAssembly(ctx context.Context, expr *ast.CallExpr) {
	location := b.location(ctx, expr.Pos())
	asmStr, ok := b.resolveConstAsmString(ctx, expr.Args[0])
	if !ok {
		panic("asm.Inline requires a constant string expression")
	}

	var operands []mlir.ValueLike
	var clobberRegisters []mlir.AttributeLike
	var constraintAttrs []mlir.AttributeLike

	args := expr.Args[1:]
	for _, arg := range args {
		switch arg := ast.Unparen(arg).(type) {
		case *ast.CallExpr:
			obj := b.objectOf(ctx, arg.Fun)
			switch obj := obj.(type) {
			case *types.Func:
				switch obj.Name() {
				case "Out", "In", "InOut":
					class := "r"
					var operandName string
					var operandValue mlir.Value
					earlyClobber := false

					// Process call arguments.
					for _, argExpr := range arg.Args {
						switch argExpr := ast.Unparen(argExpr).(type) {
						case *ast.SelectorExpr:
							obj := b.objectOf(ctx, argExpr.Sel)
							switch obj := obj.(type) {
							case *types.Const:
								if T, ok := obj.Type().(*types.Named); ok {
									typeName := qualifiedName(T.Obj().Name(), T.Obj().Pkg())
									switch typeName {
									case "asm.RegisterClass":
										class = strings.TrimSpace(constant.StringVal(obj.Val()))
									case "asm.clobber":
										switch argExpr.Sel.Name {
										case "Reserve":
											earlyClobber = true
										}
									}
								}
							case *types.Var:
								operandValue = b.emitExpr(ctx, argExpr)[0].AsValue()
							}
						case *ast.CallExpr:
							obj := b.objectOf(ctx, argExpr.Fun)
							switch qualifiedName(obj.Name(), obj.Pkg()) {
							case "asm.Alias":
								if s, sOk := b.resolveConstAsmString(ctx, argExpr.Args[0]); sOk {
									operandName = strings.TrimSpace(s)
								}
							case "asm.RegisterClass":
								if s, sOk := b.resolveConstAsmString(ctx, argExpr.Args[0]); sOk {
									class = strings.TrimSpace(s)
								}
							}
						case *ast.UnaryExpr:
							if ident, idOk := ast.Unparen(argExpr.X).(*ast.Ident); idOk && len(operandName) == 0 {
								operandName = ident.Name
							}
							operandValue = b.emitExpr(ctx, argExpr)[0].AsValue()
						case *ast.Ident:
							if len(operandName) == 0 {
								operandName = argExpr.Name
							}
							operandValue = b.emitExpr(ctx, argExpr)[0].AsValue()
						default:
							vals := b.emitExpr(ctx, argExpr)
							if len(vals) > 0 {
								operandValue = vals[0].AsValue()
							}
						}
					}

					operandIndex := -1
					if !operandValue.IsNull() {
						operandIndex = len(operands)
						operands = append(operands, operandValue)
					}

					switch obj.Name() {
					case "InOut":
						constraintAttrs = append(constraintAttrs,
							goir.NewAsmConstraintAttr(b.ctx, class, goir.AsmConstraintDirectionInOut, operandName, operandIndex, earlyClobber))
					case "In":
						constraintAttrs = append(constraintAttrs,
							goir.NewAsmConstraintAttr(b.ctx, class, goir.AsmConstraintDirectionIn, operandName, operandIndex, false))
					case "Out":
						constraintAttrs = append(constraintAttrs,
							goir.NewAsmConstraintAttr(b.ctx, class, goir.AsmConstraintDirectionOut, operandName, operandIndex, earlyClobber))
					}
				case "Clobber":
					switch reg := ast.Unparen(arg.Args[0]).(type) {
					case *ast.CallExpr:
						if s, sOk := b.resolveConstAsmString(ctx, reg.Args[0]); sOk {
							clobberRegisters = append(clobberRegisters, mlir.NewStringAttr(b.ctx, s))
						}
					case *ast.SelectorExpr:
						if cObj, cOk := b.objectOf(ctx, reg.Sel).(*types.Const); cOk {
							clobberRegisters = append(clobberRegisters,
								mlir.NewStringAttr(b.ctx, cleanConstString(constant.StringVal(cObj.Val()))))
						}
					case *ast.Ident:
						if cObj, cOk := b.objectOf(ctx, reg).(*types.Const); cOk {
							clobberRegisters = append(clobberRegisters,
								mlir.NewStringAttr(b.ctx, cleanConstString(constant.StringVal(cObj.Val()))))
						}
					}
				}
			}
		case *ast.SelectorExpr:
			// Direct asm.Register constant clobber (e.g. register.R0), allowed by compiler/check.
			if cObj, cOk := b.objectOf(ctx, arg.Sel).(*types.Const); cOk {
				clobberRegisters = append(clobberRegisters,
					mlir.NewStringAttr(b.ctx, cleanConstString(constant.StringVal(cObj.Val()))))
			}
		case *ast.Ident:
			if cObj, cOk := b.objectOf(ctx, arg).(*types.Const); cOk {
				clobberRegisters = append(clobberRegisters,
					mlir.NewStringAttr(b.ctx, cleanConstString(constant.StringVal(cObj.Val()))))
			}
		}
	}

	asmStrAttr := mlir.NewStringAttr(b.ctx, asmStr)

	// NOTE: Output operands must appear first then input operands.
	op := goir.NewInlineAssemblyOperation(b.ctx, asmStrAttr, constraintAttrs, clobberRegisters, operands, location)
	appendOperation(ctx, op)
}

func formatInputOutputConstraint(register string) string {
	register = strings.TrimSpace(register)
	return fmt.Sprintf("*%s", register)
}

func formatOutputConstraint(register string, earlyClobber bool) string {
	register = strings.TrimSpace(register)
	if earlyClobber {
		return fmt.Sprintf("=&%s", register)
	}
	return fmt.Sprintf("=%s", register)
}

func formatClobberConstraint(register string) string {
	register = strings.TrimSpace(register)
	return fmt.Sprintf("~{%s}", register)
}
