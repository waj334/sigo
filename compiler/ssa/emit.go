package ssa

import (
	"context"
	"fmt"
	"os"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/constant"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"runtime/debug"
	"strings"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

type preparedLHSKind uint8

const (
	lhsDirect preparedLHSKind = iota
	lhsSkip
	lhsMap
	lhsSlice
	lhsArrPtr
	lhsArrayElem
	lhsSelector
	lhsCGlobal
	lhsCField
)

type preparedLHS struct {
	kind     preparedLHSKind
	lval     Value
	base     *preparedLHS
	selExpr  *ast.SelectorExpr
	cVar     *types.Var
	cBasePtr mlir.Value
	val1     mlir.ValueLike
	val2     mlir.ValueLike
	arrayLen int64
	keyAddr  mlir.Value
	auxT     mlir.TypeLike
	pointerT mlir.TypeLike
	loc      mlir.LocationLike
}

func (b *Builder) prepareAssignExpr(ctx context.Context, lhs ast.Expr) preparedLHS {
	exprLoc := b.location(ctx, lhs.Pos())
	switch expr := ast.Unparen(lhs).(type) {
	case *ast.Ident:
		if expr.Name == "_" {
			return preparedLHS{kind: lhsSkip, loc: exprLoc}
		}
		return preparedLHS{kind: lhsDirect, lval: b.valueOf(ctx, expr), loc: exprLoc}
	case *ast.StarExpr:
		return preparedLHS{kind: lhsDirect, lval: b.NewTempValue(b.emitExpr(ctx, expr.X)[0]), loc: exprLoc}
	case *ast.IndexExpr:
		loc := b.location(ctx, expr.Pos())
		pointerT := b.pointerOf(ctx, b.typeOf(ctx, expr))
		indexBaseType := baseType(b.typeOf(ctx, expr.X))
		if tp, ok := indexBaseType.(*types.TypeParam); ok {
			if typeMap := currentTypeMap(ctx); typeMap != nil {
				indexBaseType = baseType(resolveTypeInTypeMap(typeMap.Lookup(tp), typeMap))
			}
		}
		switch ut := indexBaseType.(type) {
		case *types.Map:
			mapVal := b.emitExpr(ctx, expr.X)[0]
			keyAddr := b.mapKeyValueCopy(ctx, ut.Key(), expr.Index, loc)
			return preparedLHS{
				kind:     lhsMap,
				val1:     mapVal,
				keyAddr:  keyAddr,
				pointerT: pointerT,
				loc:      loc,
			}
		case *types.Slice:
			sliceVal := b.emitExpr(ctx, expr.X)[0]
			idxVal := b.emitExpr(ctx, expr.Index)[0]
			return preparedLHS{
				kind:     lhsSlice,
				val1:     sliceVal,
				val2:     idxVal,
				pointerT: pointerT,
				loc:      loc,
			}
		case *types.Pointer:
			arrT := b.GetType(ctx, baseType(ut.Elem()))
			arrPtr := b.emitExpr(ctx, expr.X)[0]
			idxVal := b.emitExpr(ctx, expr.Index)[0]
			return preparedLHS{
				kind:     lhsArrPtr,
				val1:     arrPtr,
				val2:     idxVal,
				arrayLen: baseType(ut.Elem()).(*types.Array).Len(),
				auxT:     arrT,
				pointerT: pointerT,
				loc:      loc,
			}
		case *types.Array:
			arrT := b.GetType(ctx, ut)
			base := b.prepareAssignExpr(ctx, expr.X)
			idxVal := b.emitExpr(ctx, expr.Index)[0]
			return preparedLHS{
				kind:     lhsArrayElem,
				base:     &base,
				val2:     idxVal,
				arrayLen: ut.Len(),
				auxT:     arrT,
				pointerT: pointerT,
				loc:      loc,
			}
		default:
			return preparedLHS{kind: lhsDirect, lval: b.NewTempValue(b.emitIndexAddr(ctx, expr)), loc: loc}
		}
	case *ast.SelectorExpr:
		loc := b.location(ctx, expr.Pos())
		if cGlobal, ok := b.isCGlobalSelector(ctx, expr); ok {
			return preparedLHS{kind: lhsCGlobal, cVar: cGlobal, loc: loc}
		}
		if cSel, cFld, ok := b.isCFieldSelector(ctx, expr); ok {
			return preparedLHS{
				kind:     lhsCField,
				cVar:     cFld,
				cBasePtr: b.emitCRecvBasePtr(ctx, expr, cSel, loc),
				loc:      loc,
			}
		}
		info := currentInfo(ctx)
		if _, ok := info.Selections[expr]; ok {
			xType := resolveType(ctx, b.typeOf(ctx, expr.X))
			if isPointer(xType) {
				ptrVal := b.emitExpr(ctx, expr.X)[0].AsValue()
				copyPtr := b.makeCopyOf(ctx, ptrVal, b.typeOf(ctx, expr.X), loc)
				base := preparedLHS{kind: lhsDirect, lval: b.NewTempValue(copyPtr), loc: loc}
				return preparedLHS{
					kind:    lhsSelector,
					base:    &base,
					selExpr: expr,
					loc:     loc,
				}
			}
			base := b.prepareAssignExpr(ctx, expr.X)
			return preparedLHS{
				kind:    lhsSelector,
				base:    &base,
				selExpr: expr,
				loc:     loc,
			}
		}
		return preparedLHS{kind: lhsDirect, lval: b.NewTempValue(b.emitSelectAddr(ctx, expr)), loc: loc}
	default:
		return preparedLHS{kind: lhsDirect, lval: b.NewTempValue(b.emitExpr(ctx, expr)[0]), loc: exprLoc}
	}
}

func (b *Builder) selectFieldFromBase(ctx context.Context, expr *ast.SelectorExpr, basePtr mlir.Value, location mlir.LocationLike) mlir.Value {
	info := currentInfo(ctx)
	if selection, ok := info.Selections[expr]; ok {
		currentType := selection.Recv()
		for _, index := range selection.Index() {
			if isPointer(currentType) {
				ptrType := b.GetType(ctx, currentType)
				basePtr = b.emitLoad(ctx, basePtr, ptrType, location)
				appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, basePtr, location))
				elemType := baseType(currentType).(*types.Pointer).Elem()
				if _, ok := types.Unalias(currentType).(*types.Named); ok {
					basePtr = b.bitcastTo(ctx, basePtr, b.pointerOf(ctx, elemType), location)
				}
				currentType = elemType
			}
			structType := baseStructTypeOf(currentType)
			fieldType := structType.Field(index).Type()
			if _, isSignature := fieldType.(*types.Signature); isSignature {
				fieldType = b.config.Program.LookupType("runtime", "_func")
			}
			fieldPtrType := b.pointerOf(ctx, fieldType)
			gepOp := goir.NewGepOperation(b.ctx,
				basePtr, b.GetType(ctx, structType), []int{0, index}, nil, []bool{false, false}, fieldPtrType, location)
			appendOperation(ctx, gepOp)
			basePtr = resultOf(gepOp).AsValue()
			currentType = fieldType.Underlying()
		}
	}
	return basePtr
}

func (b *Builder) resolvePreparedAddr(ctx context.Context, p preparedLHS) mlir.Value {
	switch p.kind {
	case lhsDirect:
		return p.lval.Pointer(ctx, p.loc)
	case lhsMap:
		addrOp := goir.NewMapAddrOperation(b.ctx, p.pointerT, p.val1, p.keyAddr, p.loc)
		appendOperation(ctx, addrOp)
		return resultOf(addrOp).AsValue()
	case lhsSlice:
		addrOp := goir.NewSliceAddrOperation(b.ctx, p.pointerT, p.val1, p.val2, p.loc)
		appendOperation(ctx, addrOp)
		return resultOf(addrOp).AsValue()
	case lhsArrPtr:
		appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, p.val1, p.loc))
		b.emitBoundsCheck(ctx, p.val2, p.arrayLen, p.loc)
		gepOp := goir.NewGepOperation(b.ctx, p.val1, p.auxT, []int{0}, []mlir.ValueLike{p.val2}, []bool{false, true}, p.pointerT, p.loc)
		appendOperation(ctx, gepOp)
		return resultOf(gepOp).AsValue()
	case lhsArrayElem:
		arrPtr := b.resolvePreparedAddr(ctx, *p.base)
		b.emitBoundsCheck(ctx, p.val2, p.arrayLen, p.loc)
		gepOp := goir.NewGepOperation(b.ctx, arrPtr, p.auxT, []int{0}, []mlir.ValueLike{p.val2}, []bool{false, true}, p.pointerT, p.loc)
		appendOperation(ctx, gepOp)
		return resultOf(gepOp).AsValue()
	case lhsSelector:
		basePtr := b.resolvePreparedAddr(ctx, *p.base)
		return b.selectFieldFromBase(ctx, p.selExpr, basePtr, p.loc)
	case lhsCGlobal:
		return b.emitCGlobalAddr(ctx, p.cVar, p.loc)
	case lhsCField:
		return b.emitCFieldAddrFromBase(ctx, p.cBasePtr, p.cVar, p.loc)
	default:
		panic("unexpected preparedLHS kind")
	}
}

func (b *Builder) prepareAssignLHS(ctx context.Context, stmt *ast.AssignStmt) []preparedLHS {
	prepared := make([]preparedLHS, len(stmt.Lhs))
	for i, lhs := range stmt.Lhs {
		prepared[i] = b.prepareAssignExpr(ctx, lhs)
	}
	return prepared
}

func (b *Builder) storePreparedAssign(ctx context.Context, stmt *ast.AssignStmt, prepared []preparedLHS, rvals []mlir.ValueLike, rhsTypes []types.Type) {
	if len(prepared) > len(rvals) {
		panic("len(lvals) > len(rvals)")
	}
	location := b.location(ctx, stmt.Pos())
	for i, p := range prepared {
		if p.kind == lhsSkip {
			continue
		}
		if p.kind == lhsCGlobal {
			var rhsExpr ast.Expr
			if len(stmt.Rhs) == len(rvals) {
				rhsExpr = stmt.Rhs[i]
			}
			b.emitCGlobalStore(ctx, p.cVar, rhsExpr, rvals[i], rhsTypes[i], location)
			continue
		}
		if p.kind == lhsCField {
			var rhsExpr ast.Expr
			if len(stmt.Rhs) == len(rvals) {
				rhsExpr = stmt.Rhs[i]
			}
			b.emitCFieldStoreToBase(ctx, p.cBasePtr, p.cVar, rhsExpr, rvals[i], rhsTypes[i], location)
			continue
		}
		lhsT := b.typeOf(ctx, stmt.Lhs[i])
		rhs := b.emitAssignableValue(ctx, lhsT, rhsTypes[i], rvals[i], location)
		var rhsExpr ast.Expr
		if len(stmt.Rhs) == len(rvals) {
			rhsExpr = stmt.Rhs[i]
		}
		rhs = b.emitOwnTransfer(ctx, rhsExpr, rhs, lhsT, false, location)
		if p.kind == lhsDirect {
			p.lval.Store(ctx, rhs, location)
		} else {
			addr := b.resolvePreparedAddr(ctx, p)
			b.NewTempValue(addr).Store(ctx, rhs, location)
		}
	}
}

func (b *Builder) emitRangeAssign(ctx context.Context, stmt *ast.RangeStmt, keyVal mlir.ValueLike, keyGoType types.Type, hasVal bool, loadVal func() mlir.ValueLike, valGoType types.Type) {
	var lhs []ast.Expr
	var rtypes []types.Type
	if stmt.Key != nil {
		lhs = append(lhs, stmt.Key)
		rtypes = append(rtypes, keyGoType)
	}
	if hasVal && stmt.Value != nil {
		lhs = append(lhs, stmt.Value)
		rtypes = append(rtypes, valGoType)
	}
	if len(lhs) == 0 {
		return
	}
	assignStmt := &ast.AssignStmt{
		Lhs:    lhs,
		TokPos: stmt.TokPos,
		Tok:    token.ASSIGN,
	}
	prepared := b.prepareAssignLHS(ctx, assignStmt)
	var rvals []mlir.ValueLike
	if stmt.Key != nil {
		rvals = append(rvals, keyVal)
	}
	if hasVal && stmt.Value != nil {
		if prepared[len(rvals)].kind == lhsSkip {
			rvals = append(rvals, nil)
		} else {
			rvals = append(rvals, loadVal())
		}
	}
	b.storePreparedAssign(ctx, assignStmt, prepared, rvals, rtypes)
}

func (b *Builder) emitAssign(ctx context.Context, stmt *ast.AssignStmt) {
	switch stmt.Tok {
	case token.ADD_ASSIGN, token.SUB_ASSIGN, token.MUL_ASSIGN, token.QUO_ASSIGN, token.REM_ASSIGN, token.AND_ASSIGN,
		token.OR_ASSIGN, token.XOR_ASSIGN, token.SHL_ASSIGN, token.SHR_ASSIGN, token.AND_NOT_ASSIGN:
		b.emitCompoundAssign(ctx, stmt)
		return
	case token.ASSIGN, token.DEFINE:
		rhsTypes := make([]types.Type, 0, len(stmt.Rhs))
		for _, rhs := range stmt.Rhs {
			T := b.typeOf(ctx, rhs)
			if tupleT, ok := T.(*types.Tuple); ok {
				for i := 0; i < tupleT.Len(); i++ {
					rhsTypes = append(rhsTypes, tupleT.At(i).Type())
				}
			} else {
				rhsTypes = append(rhsTypes, T)
			}
		}

		if stmt.Tok == token.ASSIGN {
			// Per Go spec, evaluate LHS index and pointer-dereference operands
			// left-to-right before evaluating RHS expressions.
			prepared := b.prepareAssignLHS(ctx, stmt)
			rvals := make([]mlir.ValueLike, 0, len(stmt.Rhs))
			for _, rhss := range stmt.Rhs {
				rval := b.emitExpr(ctx, rhss)
				rvals = append(rvals, rval...)
			}
			b.storePreparedAssign(ctx, stmt, prepared, rvals, rhsTypes)
			return
		}

		rvals := make([]mlir.ValueLike, 0, len(stmt.Rhs))

		// Evaluate the RHS expressions first to guarantee that each is evaluated under the expected context. Otherwise,
		// doing this in the opposite order will cause incorrect parameters to be passed when define-assignments
		// "re-purpose" existing Var declarations.
		for _, rhss := range stmt.Rhs {
			rval := b.emitExpr(ctx, rhss)
			rvals = append(rvals, rval...)
		}

		b.emitAssignValues(ctx, stmt, rvals, rhsTypes)
	default:
		panic("unhandled")
	}
}

func (b *Builder) emitAssignValues(ctx context.Context, stmt *ast.AssignStmt, rvals []mlir.ValueLike, rhsTypes []types.Type) {
	if stmt.Tok == token.ASSIGN {
		prepared := b.prepareAssignLHS(ctx, stmt)
		b.storePreparedAssign(ctx, stmt, prepared, rvals, rhsTypes)
		return
	}

	location := b.location(ctx, stmt.Pos())
	info := currentInfo(ctx)

	lhsTypes := make([]types.Type, len(stmt.Lhs))
	for i, lhs := range stmt.Lhs {
		lhsTypes[i] = b.typeOf(ctx, lhs)
	}

	lvals := make([]Value, len(stmt.Lhs))
	for i, lhs := range stmt.Lhs {
		switch expr := ast.Unparen(stmt.Lhs[i]).(type) {
		case *ast.Ident:
			if expr.Name == "_" {
				// Skip evaluating this expression.
				continue
			}
		}

		// Local variables need to be emitted into the current block.
		ident := ast.Unparen(lhs).(*ast.Ident)

		// NOTE: Under some conditions an existing declaration's Var object is re-purposed for a new
		//       declaration as a Use rather than a Def.
		obj := info.ObjectOf(ident)
		if obj == nil {
			panic("no object found that anchors ident")
		}
		lvals[i] = b.emitLocalVar(ctx, obj, b.GetStoredType(ctx, lhsTypes[i]), false)
	}

	if len(lvals) > len(rvals) {
		panic("len(lvals) > len(rvals)")
	}

	// Store the RHS values into the LHS addresses.
	for i, lhs := range lvals {
		if lhs == nil {
			continue
		}
		if i < len(rvals) {
			rhs := b.emitAssignableValue(ctx, lhsTypes[i], rhsTypes[i], rvals[i], location)
			var rhsExpr ast.Expr
			if len(stmt.Rhs) == len(rvals) {
				rhsExpr = stmt.Rhs[i]
			}
			rhs = b.emitOwnTransfer(ctx, rhsExpr, rhs, lhsTypes[i], false, location)
			lhs.Store(ctx, rhs, location)
		}
	}
}

func (b *Builder) emitCompoundAssign(ctx context.Context, stmt *ast.AssignStmt) {
	location := b.location(ctx, stmt.Pos())

	var op token.Token
	switch stmt.Tok {
	case token.ADD_ASSIGN:
		op = token.ADD
	case token.SUB_ASSIGN:
		op = token.SUB
	case token.MUL_ASSIGN:
		op = token.MUL
	case token.QUO_ASSIGN:
		op = token.QUO
	case token.REM_ASSIGN:
		op = token.REM
	case token.AND_ASSIGN:
		op = token.AND
	case token.OR_ASSIGN:
		op = token.OR
	case token.XOR_ASSIGN:
		op = token.XOR
	case token.SHL_ASSIGN:
		op = token.SHL
	case token.SHR_ASSIGN:
		op = token.SHR
	case token.AND_NOT_ASSIGN:
		op = token.AND_NOT
	default:
		panic("unhandled")
	}

	// Set up type inference.
	lhsT := b.typeOf(ctx, stmt.Lhs[0])
	T := b.GetStoredType(ctx, lhsT)

	if idxExpr, ok := ast.Unparen(stmt.Lhs[0]).(*ast.IndexExpr); ok {
		indexBaseType := baseType(b.typeOf(ctx, idxExpr.X))
		if tp, isTP := indexBaseType.(*types.TypeParam); isTP {
			if typeMap := currentTypeMap(ctx); typeMap != nil {
				indexBaseType = baseType(resolveTypeInTypeMap(typeMap.Lookup(tp), typeMap))
			}
		}
		if mapType, isMap := indexBaseType.(*types.Map); isMap {
			mapVal := b.emitExpr(ctx, idxExpr.X)[0]
			keyAddr := b.mapKeyValueCopy(ctx, mapType.Key(), idxExpr.Index, location)
			lookupOp := goir.NewMapLookupOperation(b.ctx, T, mapVal, keyAddr, false, location)
			appendOperation(ctx, lookupOp)
			X := resultOf(lookupOp).AsValue()

			rhsT := resolveType(ctx, b.typeOf(ctx, stmt.Rhs[0]))
			Y := b.emitExpr(ctx, stmt.Rhs[0])[0]
			if (op == token.SHL || op == token.SHR) && isUntyped(rhsT) {
				Y = b.emitTypeConversion(ctx, Y, rhsT, types.Typ[types.Uint], location)
			}
			X = b.emitArith(ctx, op, X, Y, lhsT, T, location)

			pointerT := b.pointerOf(ctx, lhsT)
			addrOp := goir.NewMapAddrOperation(b.ctx, pointerT, mapVal, keyAddr, location)
			appendOperation(ctx, addrOp)
			b.NewTempValue(resultOf(addrOp).AsValue()).Store(ctx, X, location)
			return
		}
	}

	// Get the address of the LHS variable.
	lvar := b.lvalueOf(ctx, stmt.Lhs[0])

	// Load the current value of the LHS variable.
	X := lvar.Load(ctx, location)

	// Evaluate the RHS value.
	rhsT := resolveType(ctx, b.typeOf(ctx, stmt.Rhs[0]))
	Y := b.emitExpr(ctx, stmt.Rhs[0])[0]
	if (op == token.SHL || op == token.SHR) && isUntyped(rhsT) {
		Y = b.emitTypeConversion(ctx, Y, rhsT, types.Typ[types.Uint], location)
	}

	// Perform the respective arithmetic operation.
	X = b.emitArith(ctx, op, X, Y, lhsT, T, location)

	// Store the result at the LHS address.
	lvar.Store(ctx, X, location)
}

func (b *Builder) emitBinaryExpression(ctx context.Context, expr *ast.BinaryExpr) mlir.Value {
	// Get the types of the LHS expressions to use for type inference for untyped types.
	// NOTE: Use the type of the left-most operand if consecutive right-hand operands are also untyped.
	exprT := b.typeOf(ctx, expr)
	lhsT := b.typeOf(ctx, expr.X)
	rhsT := b.typeOf(ctx, expr.Y)

	// Resolve type parameters.
	exprT = resolveType(ctx, exprT)
	lhsT = resolveType(ctx, lhsT)
	rhsT = resolveType(ctx, rhsT)

	var resultValue mlir.Value

	// Create the respective binary expression operation.
	location := b.location(ctx, expr.Pos())
	switch expr.Op {
	case token.SHL, token.SHR:
		info := currentInfo(ctx)
		var X mlir.ValueLike
		if isUntyped(lhsT) && !isUntyped(exprT) {
			if tv, ok := info.Types[expr.X]; ok && tv.Value != nil && !b.exprUsesLayoutConst(info, expr.X) {
				X = b.emitConstantValue(ctx, tv.Value, exprT, location)
				lhsT = exprT
			}
		}
		if X == nil {
			X = b.emitExpr(ctx, expr.X)[0]
		}

		var Y mlir.ValueLike
		if isUntyped(rhsT) {
			if tv, ok := info.Types[expr.Y]; ok && tv.Value != nil && !b.exprUsesLayoutConst(info, expr.Y) {
				// Per Go spec, an untyped constant shift count is representable as uint.
				Y = b.emitConstantValue(ctx, tv.Value, types.Typ[types.Uint], location)
				rhsT = types.Typ[types.Uint]
			}
		}
		if Y == nil {
			Y = b.emitExpr(ctx, expr.Y)[0]
		}

		if isUntyped(rhsT) {
			// Per Go spec, an untyped shift count converts to uint (not lhsT).
			Y = b.emitTypeConversion(ctx, Y, rhsT, types.Typ[types.Uint], location)
		}

		// Emit the arithmetic operation.
		T := b.GetStoredType(ctx, lhsT)
		resultValue = b.emitArith(ctx, expr.Op, X, Y, lhsT, T, location)

		if !types.Identical(lhsT, exprT) {
			resultValue = b.emitTypeConversion(ctx, resultValue, lhsT, exprT, location)
		}

	case token.ADD, token.SUB, token.MUL, token.QUO, token.REM, token.AND, token.OR, token.XOR, token.AND_NOT:
		T := b.GetStoredType(ctx, lhsT)

		// Get the operand values to be used in the binary expression.
		X := b.emitExpr(ctx, expr.X)[0]
		Y := b.emitExpr(ctx, expr.Y)[0]

		if isUntyped(rhsT) && !isUntyped(lhsT) {
			// Untyped constants take the type of the typed operand per Go spec.
			Y = b.emitTypeConversion(ctx, Y, rhsT, lhsT, location)
		} else if !types.Identical(lhsT, rhsT) && (!isUntyped(lhsT) && !isUntyped(rhsT)) {
			// Cast the right side to the left assuming that the untyped type will be resolved to the default if the
			// basic kind differs.
			Y = b.emitTypeConversion(ctx, Y, rhsT, lhsT, location)
		}

		// Emit the arithmetic operation.
		resultValue = b.emitArith(ctx, expr.Op, X, Y, lhsT, T, location)
	case token.EQL, token.NEQ, token.GTR, token.LSS, token.LEQ, token.GEQ:
		resultValue = b.emitComparison(ctx, expr)
	case token.LAND, token.LOR:
		resultValue = b.emitLogicalComparison(ctx, expr)
	default:
		panic("unhandled binary expression " + expr.Op.String())
	}

	return resultValue
}

func (b *Builder) emitBlock(ctx context.Context, stmt *ast.BlockStmt) {
	if stmt == nil {
		// There are no statements nested in this block.
		return
	}

	info := currentInfo(ctx)
	if info != nil {
		scope, ok := info.Scopes[stmt]
		if ok {
			parentScope := currentScope(ctx)
			scopeAttr := b.scopeAttr(scope, parentScope)
			ctx = newContextWithScope(ctx, scopeAttr)
		}
	}

	// Emit operations for every statement in the input block.
	b.emitStatements(ctx, stmt.List)
}

func (b *Builder) emitStatements(ctx context.Context, list []ast.Stmt) {
	for _, stmt := range list {
		// NOTE: Labeled blocks are allowed to follow a terminator.
		if _, ok := stmt.(*ast.LabeledStmt); !ok {
			// Do not emit into the current block if it is already terminated.
			if blockHasTerminator(currentBlock(ctx)) {
				continue
			}
		}

		b.emitStmt(ctx, stmt)
	}
}

func (b *Builder) emitBranchStatement(ctx context.Context, stmt *ast.BranchStmt) {
	// If we're inside a range-over-func yield closure, break and continue
	// must leave the closure rather than branch out of it. For labeled
	// break/continue whose target is a rangefunc frame, encode the action
	// in the shared state slot before returning false; each frame's
	// post-iter dispatch decodes it.
	if frame := currentRangeFuncFrame(ctx); frame != nil {
		location := b.location(ctx, stmt.Pos())

		if stmt.Label == nil {
			switch stmt.Tok {
			case token.BREAK:
				b.markRangeFuncStopped(ctx, frame, location)
				falseValue := b.emitConstBool(ctx, false, b.i1, location)
				retOp := goir.NewReturnOperation(b.config.Ctx, []mlir.ValueLike{falseValue}, location)
				appendOperation(ctx, retOp)
				return
			case token.CONTINUE:
				brOp := goir.NewBranchOperation(b.ctx, frame.fallthroughBlock, nil, location)
				appendOperation(ctx, brOp)
				return
			}
		} else if stmt.Tok == token.BREAK || stmt.Tok == token.CONTINUE {
			// Resolve the label to a rangefunc frame in scope. If found,
			// use the state-encoded propagation. Otherwise, fall through
			// to the labeled-blocks path (e.g. label points at a non-
			// rangefunc for-statement).
			target := findRangeFuncFrameByLabel(frame, stmt.Label.Name)
			if target != nil && frame.stateVar != nil {
				var sentinel int64
				if stmt.Tok == token.BREAK {
					sentinel = 2 + 2*int64(target.depth)
				} else {
					sentinel = 3 + 2*int64(target.depth)
				}
				stateLV := b.lookupValue(ctx, frame.stateVar)
				if stateLV == nil {
					panic("range-over-func: state var not captured for labeled branch")
				}
				intType := b.GetStoredType(ctx, types.Typ[types.Int])
				stateLV.Store(ctx, b.emitConstInt(ctx, sentinel, intType, location), location)
				b.markRangeFuncStopped(ctx, frame, location)
				falseValue := b.emitConstBool(ctx, false, b.i1, location)
				retOp := goir.NewReturnOperation(b.config.Ctx, []mlir.ValueLike{falseValue}, location)
				appendOperation(ctx, retOp)
				return
			}
		} else if stmt.Tok == token.GOTO && frame.stateVar != nil && frame.gotoSentinels != nil {
			if _, local := currentLabeledBlocks(ctx)[stmt.Label.Name]; !local {
				if sentinel, ok := frame.gotoSentinels[stmt.Label.Name]; ok {
					stateLV := b.lookupValue(ctx, frame.stateVar)
					if stateLV == nil {
						panic("range-over-func: state var not captured for goto")
					}
					intType := b.GetStoredType(ctx, types.Typ[types.Int])
					stateLV.Store(ctx, b.emitConstInt(ctx, sentinel, intType, location), location)
					b.markRangeFuncStopped(ctx, frame, location)
					falseValue := b.emitConstBool(ctx, false, b.i1, location)
					retOp := goir.NewReturnOperation(b.config.Ctx, []mlir.ValueLike{falseValue}, location)
					appendOperation(ctx, retOp)
					return
				}
			}
		}
	}

	predecessor, predArgs := currentPredecessorBlock(ctx)
	successor, succArgs := currentSuccessorBlock(ctx)
	switch stmt.Tok {
	case token.BREAK:
		block, args := successor, succArgs
		if stmt.Label != nil {
			t, ok := currentLabeledTargets(ctx)[stmt.Label.Name]
			if !ok {
				panic("no break target with label " + stmt.Label.Name + " found")
			}
			block, args = t.breakTarget.block, t.breakTarget.args
		}
		brOp := goir.NewBranchOperation(b.ctx, block, args, b.location(ctx, stmt.Pos()))
		appendOperation(ctx, brOp)
		return
	case token.GOTO:
		labeledBlocks := currentLabeledBlocks(ctx)
		block, ok := labeledBlocks[stmt.Label.Name]
		if !ok {
			panic("no block with label " + stmt.Label.Name + " found")
		}

		brOp := goir.NewBranchOperation(b.ctx, block, nil, b.location(ctx, stmt.Pos()))
		appendOperation(ctx, brOp)
		return
	case token.FALLTHROUGH:
		block, args := currentFallthroughBlock(ctx)
		brOp := goir.NewBranchOperation(b.ctx, block, args, b.location(ctx, stmt.Pos()))
		appendOperation(ctx, brOp)
	case token.CONTINUE:
		block, args := predecessor, predArgs
		if stmt.Label != nil {
			t, ok := currentLabeledTargets(ctx)[stmt.Label.Name]
			if !ok {
				panic("no continue target with label " + stmt.Label.Name + " found")
			}
			block, args = t.continueTarget.block, t.continueTarget.args
		}
		brOp := goir.NewBranchOperation(b.ctx, block, args, b.location(ctx, stmt.Pos()))
		appendOperation(ctx, brOp)
	default:
		panic("unhandled switch branch statement")
	}
}

func (b *Builder) emitDecl(ctx context.Context, decl ast.Decl) {
	defer func() {
		if v := recover(); v != nil {
			pos := b.config.Fset.Position(decl.Pos())
			fname := b.resolveFilename(pos.Filename)
			fname = fmt.Sprintf("%s:%d:%d", fname, pos.Line, pos.Column)
			fmt.Fprintf(os.Stderr, "failure while emitting %T: %+v\n%s\n\n%s\n",
				decl, v, fname, string(debug.Stack()))
			os.Exit(-1)
		}
	}()

	switch decl := decl.(type) {
	case *ast.FuncDecl:
		// Function declarations should NOT be generated here.
		panic("unreachable")
	case *ast.GenDecl:
		b.emitGenericDecl(ctx, decl)
	default:
		panic("unhandled declaration statement")
	}
}

func (b *Builder) emitExpr(ctx context.Context, expr ast.Expr) []mlir.ValueLike {
	defer func() {
		if v := recover(); v != nil {
			pos := b.config.Fset.Position(expr.Pos())
			fname := b.resolveFilename(pos.Filename)
			fname = fmt.Sprintf("%s:%d:%d", fname, pos.Line, pos.Column)
			line := b.locationString(expr.Pos())
			fmt.Fprintf(os.Stderr, "failure while emitting %T: %+v\n%s\n\n%s\n\n%s\n",
				expr, v, fname, line, string(debug.Stack()))

			if !currentBlock(ctx).IsNull() {
				fmt.Fprint(os.Stderr, "\n\nlast emitted IR: \n\n")
				goir.DumpTail(currentBlock(ctx), 10)
			}
			os.Exit(-1)
		}
	}()

	if v, ok := exprValueOverride(ctx, expr); ok {
		return []mlir.ValueLike{v}
	}

	// Expressions the type checker folded to a constant (e.g. 1 << 3,
	// "a" == "b", complex(1, 2), -1.0) are emitted from that value with
	// their final type rather than re-evaluated from untyped operands.
	if info := currentInfo(ctx); info != nil {
		if tv, ok := info.Types[expr]; ok && tv.Value != nil {
			if _, isBasic := baseType(tv.Type).(*types.Basic); isBasic {
				switch expr.(type) {
				case *ast.BasicLit, *ast.Ident:
					// Handled below, preserving their existing lowering.
				default:
					if !b.exprUsesLayoutConst(info, expr) {
						return []mlir.ValueLike{b.emitConstantValue(ctx, tv.Value, tv.Type, b.location(ctx, expr.Pos()))}
					}
				}
			}
		}
	}

	switch expr := expr.(type) {
	case *ast.BasicLit:
		return []mlir.ValueLike{b.emitBasicLiteral(ctx, expr)}
	case *ast.BinaryExpr:
		return []mlir.ValueLike{b.emitBinaryExpression(ctx, expr)}
	case *ast.CallExpr:
		return b.emitCallExpr(ctx, expr)
	case *ast.CompositeLit:
		return []mlir.ValueLike{b.emitCompositeLiteral(ctx, expr)}
	case *ast.Ellipsis:
		panic("unreachable")
	case *ast.FuncLit:
		return []mlir.ValueLike{b.emitFuncLiteral(ctx, expr)}
	case *ast.Ident:
		return b.emitIdent(ctx, expr)
	case *ast.IndexExpr:
		if selExpr, ok := expr.X.(*ast.SelectorExpr); ok {
			if sel := currentInfo(ctx).Selections[selExpr]; sel != nil && (sel.Kind() == types.MethodVal || sel.Kind() == types.MethodExpr) {
				return b.emitSelectorExpr(ctx, selExpr)
			}
		}
		if fn, ok := b.emitGenericFuncValue(ctx, expr); ok {
			return []mlir.ValueLike{fn}
		}
		return b.emitIndexExpr(ctx, expr)
	case *ast.IndexListExpr:
		if selExpr, ok := expr.X.(*ast.SelectorExpr); ok {
			if sel := currentInfo(ctx).Selections[selExpr]; sel != nil && (sel.Kind() == types.MethodVal || sel.Kind() == types.MethodExpr) {
				return b.emitSelectorExpr(ctx, selExpr)
			}
		}
		if fn, ok := b.emitGenericFuncValue(ctx, expr); ok {
			return []mlir.ValueLike{fn}
		}
		panic("unreachable")
	case *ast.KeyValueExpr:
		panic("unreachable")
	case *ast.ParenExpr:
		return b.emitExpr(ctx, expr.X)
	case *ast.SelectorExpr:
		return b.emitSelectorExpr(ctx, expr)
	case *ast.SliceExpr:
		return b.emitSliceExpr(ctx, expr)
	case *ast.StarExpr:
		return b.emitStarExpr(ctx, expr)
	case *ast.TypeAssertExpr:
		return b.emitTypeAssertExpr(ctx, expr)
	case *ast.UnaryExpr:
		return b.emitUnaryExpr(ctx, expr)
	default:
		panic("unhandled expression statement")
	}
	return nil
}

func (b *Builder) emitGenericDecl(ctx context.Context, decl *ast.GenDecl) {
	switch decl.Tok {
	case token.CONST:
		b.emitConstantDecl(ctx, decl)
	case token.IMPORT:
		// Do nothing
	case token.TYPE:
		// Do nothing
	case token.VAR:
		for _, spec := range decl.Specs {
			spec := spec.(*ast.ValueSpec)
			vars := make([]Value, len(spec.Names))
			location := b.location(ctx, decl.Pos())

			// Local variables need to be emitted into the current block.
			for i, ident := range spec.Names {
				vars[i] = b.emitLocalVar(ctx, b.objectOf(ctx, ident), b.GetStoredType(ctx, b.typeOf(ctx, ident)), false)
			}

			// Assign initial value (if any).
			if len(spec.Values) > 0 {
				var values []mlir.ValueLike
				var valueTypes []types.Type
				if len(spec.Values) == 1 && len(spec.Names) > 1 {
					values = b.emitExpr(ctx, spec.Values[0])
					if tup, ok := b.typeOf(ctx, spec.Values[0]).(*types.Tuple); ok {
						for j := 0; j < tup.Len(); j++ {
							valueTypes = append(valueTypes, tup.At(j).Type())
						}
					} else {
						valueTypes = append(valueTypes, b.typeOf(ctx, spec.Values[0]), types.Typ[types.Bool])
					}
				} else {
					for _, expr := range spec.Values {
						values = append(values, b.emitExpr(ctx, expr)[0])
						valueTypes = append(valueTypes, b.typeOf(ctx, expr))
					}
				}
				for i := range values {
					lhsType := b.typeOf(ctx, spec.Names[i])
					rhsType := resolveType(ctx, valueTypes[i])
					result := b.emitAssignableValue(ctx, lhsType, rhsType, values[i], location)
					vars[i].Store(ctx, result, location)
				}
			}
		}
	default:
		panic("invalid generic declaration")
	}
}

func (b *Builder) emitIdent(ctx context.Context, expr *ast.Ident) []mlir.ValueLike {
	location := b.location(ctx, expr.Pos())
	obj := b.objectOf(ctx, expr)
	switch obj := obj.(type) {
	case *types.Const:
		T := obj.Type()
		if obj.Parent() == types.Universe && expr.Name == "iota" {
			if specIdx, ok := currentIotaOverride(ctx); ok {
				if info := currentInfo(ctx); info != nil {
					if tv, hasTV := info.Types[expr]; hasTV && tv.Type != nil {
						T = tv.Type
					}
				}
				return b.values(b.emitConstantValue(ctx, constant.MakeInt64(int64(specIdx)), T, location))
			}
		}
		if obj.Parent() != types.Universe && obj.Parent() == obj.Pkg().Scope() {
			// For untyped package-level constants used in a typed context, emit
			// the constant value directly at the contextual type rather than
			// referencing the global symbol — unless the constant depends on
			// unsafe.Sizeof/Alignof/Offsetof, in which case go/types' folded
			// obj.Val() may disagree with SiGo's target/runtime layout.
			targetT := T
			if isUntyped(T) {
				info := currentInfo(ctx)
				if tv, ok := info.Types[expr]; ok && tv.Type != nil && !isUntyped(tv.Type) {
					if !b.constUsesLayout(obj) {
						val := b.emitConstantValue(ctx, obj.Val(), tv.Type, location)
						return b.values(val)
					}
					targetT = tv.Type
				}
			}
			// Create a reference to the global constant.
			symbolName := qualifiedName(obj.Name(), obj.Pkg())
			constRefOp := goir.NewConstantOperation(b.ctx, nil, b.strAttr(symbolName), b.GetStoredType(ctx, targetT), location)
			appendOperation(ctx, constRefOp)
			return resultsOf(constRefOp)
		} else {
			// Prefer the contextual type recorded for this identifier over the
			// constant's declared type. For universal constants like true/false
			// obj.Type() is the untyped form, but go/types records the typed
			// type the identifier was implicitly converted to at its use site.
			info := currentInfo(ctx)
			if tv, ok := info.Types[expr]; ok && tv.Type != nil {
				T = tv.Type
			}
			if b.constUsesLayout(obj) {
				val := b.valueOf(ctx, expr).Load(ctx, location)
				targetStored := b.GetStoredType(ctx, T)
				if !val.Type().Equal(targetStored) {
					val = b.emitTypeConversion(ctx, val, obj.Type(), T, location)
				}
				return b.values(val)
			}
			val := b.emitConstantValue(ctx, obj.Val(), T, location)
			return b.values(val)
		}
	case *types.Func:
		if val, ok := b.emitGenericFuncValue(ctx, expr); ok {
			return []mlir.ValueLike{val}
		}
		symbol := b.resolveSymbol(qualifiedFuncName(obj))
		return []mlir.ValueLike{b.emitFuncReferenceValue(ctx, symbol, obj.Signature(), location)}
	case *types.Nil:
		// Create the zero value of the specified type.
		T := b.GetStoredType(ctx, obj.Type())
		op := goir.NewZeroOperation(b.ctx, T, location)
		appendOperation(ctx, op)
		return resultsOf(op)
	default:
		value := b.valueOf(ctx, expr)
		if value == nil {
			panic("value is nil")
		}

		// Evaluate the loaded value.
		result := value.Load(ctx, location)

		// Load the value
		return []mlir.ValueLike{result}
	}
}

func (b *Builder) emitIndexExpr(ctx context.Context, expr *ast.IndexExpr) []mlir.ValueLike {
	var resultType mlir.TypeLike

	// Handle various result type scenarios.
	switch T := b.typeOf(ctx, expr).(type) {
	case *types.Tuple:
		// The result type of the index operation is that of the first member of the tuple.
		resultType = b.GetStoredType(ctx, T.At(0).Type())
	default:
		resultType = b.GetStoredType(ctx, T)
	}

	location := b.location(ctx, expr.Pos())

	// Perform the specific index operation based on the input value type.
	T := baseType(b.typeOf(ctx, expr.X))
	// Resolve TypeParams to their concrete types in generic function instances.
	if tp, ok := T.(*types.TypeParam); ok {
		typeMap := currentTypeMap(ctx)
		if typeMap != nil {
			T = baseType(resolveTypeInTypeMap(typeMap.Lookup(tp), typeMap))
		}
	}
	switch T := T.(type) {
	case *types.Array:
		// Evaluate the address.
		addr := b.emitIndexAddr(ctx, expr)

		// Load the value at the resulting address and return it.
		value := b.emitLoad(ctx, addr, resultType, location)
		return []mlir.ValueLike{value}
	case *types.Basic:
		// Evaluate the address.
		addr := b.emitIndexAddr(ctx, expr)

		// Load the byte value at the address and return the result.
		value := b.emitLoad(ctx, addr, resultType, location)
		return []mlir.ValueLike{value}
	case *types.Pointer:
		// Evaluate the address.
		addr := b.emitIndexAddr(ctx, expr)

		// Load the value at the resulting address and return it.
		value := b.emitLoad(ctx, addr, resultType, location)
		return []mlir.ValueLike{value}
	case *types.Slice:
		// Evaluate the address.
		addr := b.emitIndexAddr(ctx, expr)

		// Load the slice element value at the address and return the result.
		value := b.emitLoad(ctx, addr, resultType, location)
		return []mlir.ValueLike{value}
	case *types.Map:
		// Evaluate the map value.
		X := b.emitExpr(ctx, expr.X)[0]

		// Evaluate the address of the key converted to the map's key type.
		indexAddr := b.mapKeyAddress(ctx, T.Key(), expr.Index, location)

		// Perform the map lookup.
		lookupOp := goir.NewMapLookupOperation(b.ctx, resultType, X, indexAddr, true, location)
		appendOperation(ctx, lookupOp)
		return resultsOf(lookupOp)
	default:
		panic("unhandled")
	}
}

func (b *Builder) mapKeyValueCopy(ctx context.Context, keyType types.Type, keyExpr ast.Expr, location mlir.LocationLike) mlir.Value {
	if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(keyType) {
		keyType = resolveTypeInTypeMap(keyType, tm)
	}
	keyType = resolveType(ctx, keyType)
	exprT := resolveType(ctx, b.typeOf(ctx, keyExpr))
	keyVal := b.emitExpr(ctx, keyExpr)[0]
	keyVal = b.emitAssignableValue(ctx, keyType, exprT, keyVal, location)
	return b.makeCopyOf(ctx, keyVal, keyType, location)
}

func (b *Builder) mapKeyAddress(ctx context.Context, keyType types.Type, keyExpr ast.Expr, location mlir.LocationLike) mlir.Value {
	if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(keyType) {
		keyType = resolveTypeInTypeMap(keyType, tm)
	}
	keyType = resolveType(ctx, keyType)
	exprT := resolveType(ctx, b.typeOf(ctx, keyExpr))
	if !isNil(exprT) && !isUntyped(exprT) && types.Identical(keyType, exprT) {
		return b.addressOf(ctx, keyExpr, location)
	}
	keyVal := b.emitExpr(ctx, keyExpr)[0]
	keyVal = b.emitAssignableValue(ctx, keyType, exprT, keyVal, location)
	return b.makeCopyOf(ctx, keyVal, keyType, location)
}

func (b *Builder) emitIndexAddr(ctx context.Context, expr *ast.IndexExpr) mlir.Value {
	location := b.location(ctx, expr.Pos())
	pointerT := b.pointerOf(ctx, b.typeOf(ctx, expr))

	// Perform the specific index operation based on the input value type.
	indexBaseType := baseType(b.typeOf(ctx, expr.X))
	// Resolve TypeParams to their concrete types in generic function instances.
	if tp, ok := indexBaseType.(*types.TypeParam); ok {
		typeMap := currentTypeMap(ctx)
		if typeMap != nil {
			indexBaseType = baseType(resolveTypeInTypeMap(typeMap.Lookup(tp), typeMap))
		}
	}
	switch underlyingType := indexBaseType.(type) {
	case *types.Array:
		arrayT := b.GetType(ctx, underlyingType)

		// Get the address of the array before evaluating the index.
		ptr := b.addressOf(ctx, expr.X, location)

		// Evaluate the index value and check it against the array length.
		index := b.emitExpr(ctx, expr.Index)[0]
		b.emitBoundsCheck(ctx, index, underlyingType.Len(), location)

		// GEP to the address of the element at the specified index.
		gepOp := goir.NewGepOperation(b.ctx, ptr, arrayT, []int{0}, []mlir.ValueLike{index}, []bool{false, true}, pointerT, location)
		appendOperation(ctx, gepOp)
		return resultOf(gepOp).AsValue()
	case *types.Basic:
		// This is a string.
		X := b.emitExpr(ctx, expr.X)[0]

		// Evaluate the index value.
		index := b.emitExpr(ctx, expr.Index)[0]

		addrOp := goir.NewStringAddrOperation(b.ctx, pointerT, X, index, location)
		appendOperation(ctx, addrOp)
		return resultOf(addrOp).AsValue()
	case *types.Pointer:
		// This is a pointer to an array.
		arrayT := b.GetType(ctx, baseType(underlyingType.Elem()))
		X := b.emitExpr(ctx, expr.X)[0]

		// Evaluate the index value.
		index := b.emitExpr(ctx, expr.Index)[0]

		// Check nil pointer, then the index against the array length.
		appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, X, location))
		b.emitBoundsCheck(ctx, index, baseType(underlyingType.Elem()).(*types.Array).Len(), location)

		// GEP into the array at the address.
		gepOp := goir.NewGepOperation(b.ctx, X, arrayT, []int{0}, []mlir.ValueLike{index}, []bool{false, true}, pointerT, location)
		appendOperation(ctx, gepOp)
		return resultOf(gepOp).AsValue()
	case *types.Slice:
		X := b.emitExpr(ctx, expr.X)[0]

		// Evaluate the index value.
		index := b.emitExpr(ctx, expr.Index)[0]

		addrOp := goir.NewSliceAddrOperation(b.ctx, pointerT, X, index, location)
		appendOperation(ctx, addrOp)
		return resultOf(addrOp).AsValue()
	case *types.Map:
		X := b.emitExpr(ctx, expr.X)[0]
		indexAddr := b.mapKeyAddress(ctx, underlyingType.Key(), expr.Index, location)
		addrOp := goir.NewMapAddrOperation(b.ctx, pointerT, X, indexAddr, location)
		appendOperation(ctx, addrOp)
		return resultOf(addrOp).AsValue()
	default:
		panic("attempting to index non-addressable value")
	}
}

func (b *Builder) emitReturn(ctx context.Context, stmt *ast.ReturnStmt) {
	// Phase 2B: when a range-over-func frame is active, do not emit the
	// enclosing function's Return op. Instead, store result values into the
	// captured temp slots, set state to the return-sentinel, and emit
	// `return false` from the closure. emitFuncRange's post-iter dispatch
	// will observe the sentinel and emit the actual outer Return.
	if frame := currentRangeFuncFrame(ctx); frame != nil && frame.stateVar != nil {
		location := b.location(ctx, stmt.Pos())
		// Evaluate the user's return values against the OUTER function's
		// signature, not the closure's (which is `func(...) bool`).
		results := b.evaluateReturnResults(ctx, stmt, frame.outerSig)
		if stmt.Results != nil && frame.outerFuncType != nil && frame.outerFuncType.Results != nil {
			idx := 0
			for _, field := range frame.outerFuncType.Results.List {
				if len(field.Names) == 0 {
					idx++
					continue
				}
				for _, name := range field.Names {
					if name.Name != "_" && idx < len(results) {
						if obj := b.objectOf(ctx, name); obj != nil {
							if lv := b.lookupValue(ctx, obj); lv != nil {
								lv.Store(ctx, results[idx], location)
							}
						}
					}
					idx++
				}
			}
		}
		// Inside the closure body, lookupValue returns a *FreeVar (the
		// captured pointer-to-pointer). In the outer function it would
		// return a *LocalValue. Both satisfy the Value interface, so go
		// through that.
		for i, v := range results {
			if i >= len(frame.resultTempVars) {
				break
			}
			tv := frame.resultTempVars[i]
			lv := b.lookupValue(ctx, tv)
			if lv == nil {
				panic("range-over-func: result temp var not captured")
			}
			lv.Store(ctx, v, location)
		}
		stateLV := b.lookupValue(ctx, frame.stateVar)
		if stateLV == nil {
			panic("range-over-func: state var not captured")
		}
		intType := b.GetStoredType(ctx, types.Typ[types.Int])
		stateLV.Store(ctx, b.emitConstInt(ctx, frame.returnSentinel, intType, location), location)
		b.markRangeFuncStopped(ctx, frame, location)
		falseValue := b.emitConstBool(ctx, false, b.i1, location)
		retOp := goir.NewReturnOperation(b.config.Ctx, []mlir.ValueLike{falseValue}, location)
		appendOperation(ctx, retOp)
		return
	}

	state := currentFuncData(ctx)
	results := b.evaluateReturnResults(ctx, stmt, state.signature)

	// Per Go spec, `return expr` in a function with named result parameters
	// assigns the evaluated expressions to the result parameters before
	// deferred functions execute.
	if stmt.Results != nil && state.funcType != nil && state.funcType.Results != nil {
		retLoc := b.location(ctx, stmt.Pos())
		idx := 0
		for _, field := range state.funcType.Results.List {
			if len(field.Names) == 0 {
				idx++
				continue
			}
			for _, name := range field.Names {
				if name.Name != "_" && idx < len(results) {
					if obj := b.objectOf(ctx, name); obj != nil {
						if lv := b.lookupValue(ctx, obj); lv != nil {
							lv.Store(ctx, results[idx], retLoc)
						}
					}
				}
				idx++
			}
		}
	}

	// End active C va_list before returning from a C-variadic Go function.
	if state != nil && !state.vaSlot.IsNull() {
		appendOperation(ctx, goir.NewCVaEndOperation(b.ctx, state.vaSlot, b.location(ctx, stmt.End())))
	}

	// Create the return operation in the current block.
	op := goir.NewReturnOperation(b.config.Ctx, results, b.location(ctx, stmt.End()))
	appendOperation(ctx, op)
}

// markRangeFuncStopped sets the per-frame stoppedVar to true. Called
// before emitting `return false` from a range-over-func closure so the
// next call to the closure (which would be a protocol violation by the
// iterator) panics via the prologue's check. Phase 8.
func (b *Builder) markRangeFuncStopped(ctx context.Context, frame *rangeFuncFrame, location mlir.LocationLike) {
	if frame.stoppedVar == nil {
		return
	}
	stoppedLV := b.lookupValue(ctx, frame.stoppedVar)
	if stoppedLV == nil {
		return
	}
	trueValue := b.emitConstBool(ctx, true, b.i1, location)
	stoppedLV.Store(ctx, trueValue, location)
}

// evaluateReturnResults collects the values produced by a return statement,
// applying interface and function-value conversions as the supplied
// signature's result types require. Shared between the normal return path
// (which passes the current function's signature) and the range-over-func
// frame override (which passes the enclosing function's signature, since the
// synthetic closure's own signature is `func(...) bool`).
func (b *Builder) evaluateReturnResults(ctx context.Context, stmt *ast.ReturnStmt, sig *types.Signature) []mlir.ValueLike {
	var results []mlir.ValueLike
	info := currentInfo(ctx)
	state := currentFuncData(ctx)
	funcType := state.funcType
	if frame := currentRangeFuncFrame(ctx); frame != nil && frame.outerFuncType != nil {
		funcType = frame.outerFuncType
	}

	if stmt.Results == nil {
		// Load the named results (if any) and return them.
		if funcType != nil && funcType.Results != nil {
			for _, field := range funcType.Results.List {
				for _, name := range field.Names {
					if name.Name == "_" {
						idx := len(results)
						resT := sig.Results().At(idx).Type()
						zeroOp := goir.NewZeroOperation(b.ctx, b.GetStoredType(ctx, resT), b.location(ctx, stmt.Pos()))
						appendOperation(ctx, zeroOp)
						results = append(results, resultOf(zeroOp))
					} else {
						v := b.emitExpr(ctx, name)
						results = append(results, v...)
					}
				}
			}
		}
		return results
	}

	// Collect the return values.
	returnTypes := make([]types.Type, sig.Results().Len())
	for i := range returnTypes {
		returnTypes[i] = sig.Results().At(i).Type()
	}

	returnIdx := 0
	for _, result := range stmt.Results {
		location := b.location(ctx, result.Pos())
		v := b.emitExpr(ctx, result)
		exprType := b.typeOf(ctx, result)

		// When the expression produces multiple values (tuple), extract
		// individual element types. Otherwise use the expression type directly.
		var valueTypes []types.Type
		if tuple, ok := exprType.(*types.Tuple); ok {
			for j := 0; j < tuple.Len(); j++ {
				valueTypes = append(valueTypes, tuple.At(j).Type())
			}
		} else {
			valueTypes = []types.Type{exprType}
			// Comma-ok forms (m[k], x.(T), <-ch) also produce the ok value;
			// in a single-value context only the first value is used.
			v = v[:1]
		}

		for ii := range v {
			returnType := returnTypes[returnIdx]
			valueType := resolveType(ctx, valueTypes[ii])
			switch baseType(returnType).(type) {
			case *types.Chan:
				// Bitcast to the return channel type.
				T := b.GetStoredType(ctx, returnType)
				v[ii] = b.bitcastTo(ctx, v[ii], T, location)
			case *types.Interface:
				if !isNil(valueType) && !types.Identical(valueType, returnType) {
					if types.IsInterface(baseType(valueType)) {
						// Convert from interface A to interface B.
						v[ii] = b.emitChangeType(ctx, returnType, v[ii], location)
					} else {
						// Create an interface value from the value expression.
						v[ii] = b.emitInterfaceValue(ctx, returnType, valueType, v[ii], location)
					}
				}
			case *types.Signature:
				// Only wrap raw function pointers into the _func struct.
				// Values that are already the _func struct type (e.g., closures,
				// variables of function type) must not be wrapped again.
				if _, ok := goir.AsPointerType(v[ii].Type()); !ok {
					break
				}
				if selExpr, ok := result.(*ast.SelectorExpr); ok {
					if sel, ok := info.Selections[selExpr]; ok {
						// Member variables would've been store as the func struct type.
						if _, ok := sel.Obj().(*types.Var); ok {
							break
						}
					}
				}
				v[ii] = b.createFunctionValue(ctx, v[ii], nil, 0, location)
			}
			var resExpr ast.Expr
			if len(v) == 1 {
				resExpr = result
			}
			v[ii] = b.emitOwnTransfer(ctx, resExpr, v[ii], returnType, false, location)
			returnIdx++
		}

		if len(v) > sig.Results().Len() {
			// / NOTE: Some expressions may yield more results than the return specifies. Slice the returns in order
			// /       to return the exact values expected by this return statement.
			results = append(results, v[:len(stmt.Results)]...)
		} else {
			results = append(results, v...)
		}
	}
	return results
}

func (b *Builder) emitLabeledStatement(ctx context.Context, stmt *ast.LabeledStmt) {
	if stmt.Label.Name == "_" {
		b.emitStmt(ctx, stmt.Stmt)
		return
	}
	curr := currentBlock(ctx)

	// All labeled blocks should have been created prior.
	labeledBlocks := currentLabeledBlocks(ctx)
	block, ok := labeledBlocks[stmt.Label.Name]
	if !ok {
		panic("no block with label " + stmt.Label.Name + " found")
	}

	if !blockHasTerminator(curr) {
		// Branch to the labeled block.
		brOp := goir.NewBranchOperation(b.ctx, block, nil, b.location(ctx, stmt.Pos()))
		appendOperation(ctx, brOp)
	}

	// Move block after current block.
	block.Detach()
	curr.ParentRegion().InsertOwnedBlockAfter(curr, block)

	// Continue emission in the labeled block.
	setCurrentBlock(ctx, block)

	innerCtx := ctx
	switch inner := stmt.Stmt.(type) {
	case *ast.ForStmt, *ast.SwitchStmt, *ast.TypeSwitchStmt, *ast.SelectStmt:
		innerCtx = newContextWithPendingStmtLabel(ctx, stmt.Label.Name)
	case *ast.RangeStmt:
		if _, ok := b.rangeOperandType(ctx, inner).(*types.Signature); ok {
			innerCtx = newContextWithPendingRangeLabel(ctx, stmt.Label.Name)
		} else {
			innerCtx = newContextWithPendingStmtLabel(ctx, stmt.Label.Name)
		}
	}

	// Emit the labeled statement's statement
	b.emitStmt(innerCtx, stmt.Stmt)
}

func (b *Builder) emitSelectorExpr(ctx context.Context, expr *ast.SelectorExpr) []mlir.ValueLike {
	location := b.location(ctx, expr.Pos())
	info := currentInfo(ctx)
	sel := info.Selections[expr]
	if sel == nil {
		// This is actually a qualified identifier.
		switch obj := b.objectOf(ctx, expr.Sel).(type) {
		case *types.Func:
			if val, ok := b.emitGenericFuncValue(ctx, expr); ok {
				return b.values(val)
			}
			symbol := b.resolveSymbol(qualifiedFuncName(obj))
			return b.values(b.emitFuncReferenceValue(ctx, symbol, obj.Signature(), location))
		case *types.Const:
			T := obj.Type()
			if tv, ok := info.Types[expr]; ok && tv.Type != nil {
				T = tv.Type
			}
			if !b.constUsesLayout(obj) {
				return b.values(b.emitConstantValue(ctx, obj.Val(), T, location))
			}
			value := b.valueOf(ctx, expr.Sel)
			val := value.Load(ctx, location)
			targetStored := b.GetStoredType(ctx, T)
			if !val.Type().Equal(targetStored) {
				val = b.emitTypeConversion(ctx, val, obj.Type(), T, location)
			}
			return b.values(val)
		default:
			if v, ok := obj.(*types.Var); ok && types.IsCObject(v) {
				return b.values(b.emitCGlobalLoad(ctx, v, location))
			}
			value := b.valueOf(ctx, expr.Sel)
			return b.values(value.Load(ctx, location))
		}
	}

	selRecv := sel.Recv()
	if outerTypeMap := currentTypeMap(ctx); outerTypeMap != nil && containsTypeParam(selRecv) {
		selRecv = resolveTypeInTypeMap(selRecv, outerTypeMap)
	}
	selRecv = resolveType(ctx, selRecv)

	switch baseType(selRecv).(type) {
	case *types.Interface:
		if sel.Kind() == types.MethodExpr {
			// I.M: a function taking the interface value as its first
			// parameter.
			methodSig := sel.Obj().(*types.Func).Signature()
			return b.values(b.emitMethodExprValue(ctx, sel, sel.Index(), selRecv, "", methodSig, location))
		}
		signature := sel.Type().(*types.Signature)

		// Evaluate the interface value and verify it is non-nil per Go spec.
		ifaceValue := b.emitExpr(ctx, expr.X)
		appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, ifaceValue[0], location))

		// Create the argument pack (captures only the interface value).
		argsValue, argsType, argsPtrType := b.createArgumentPack(ctx, ifaceValue, []types.Type{selRecv}, location)

		// Allocate heap to store the argument pack.
		allocOp := goir.NewAllocaOperation(b.ctx, argsPtrType, argsType, 1, true, location)
		appendOperation(ctx, allocOp)

		// Store the argument pack value at the heap address.
		b.emitStore(ctx, argsValue, resultOf(allocOp), location)
		argsValue = resultOf(allocOp)

		// Format the wrapper function symbol name.
		recvStr := strings.NewReplacer("*", "ptr_", "/", "_", ".", "_", " ", "_").Replace(selRecv.String())
		wrapperSymbol := fmt.Sprintf("%s.%s.%s$wrapper$2", sel.Obj().Id(), recvStr, expr.Sel.Name)

		// Create an interface call wrapper.
		thunk := b.createInterfaceCallWrapper2(ctx, wrapperSymbol, sel.Obj().Id(), selRecv, signature, nil)

		// Get the address of the thunk.
		fptrType := b.funcPointerOf(ctx, thunk.s)
		wrapperAddr := b.addressOfSymbol(ctx, wrapperSymbol, fptrType, b._noLoc)

		// Create the function value.
		return []mlir.ValueLike{b.createFunctionValue(ctx, wrapperAddr, argsValue, 0, location)}
	default:
		switch obj := sel.Obj().(type) {
		case *types.Func:
			// This is a method value or method expression.
			funcObj := obj
			signature := funcObj.Type().(*types.Signature)
			calleeSymbol := qualifiedFuncName(funcObj)

			recvT := selRecv
			origRecvT := sel.Recv()
			indices := sel.Index()

			if recvT != origRecvT && !types.IsInterface(types.Unalias(recvT)) {
				pkg := funcObj.Pkg()
				lookupT := types.Unalias(recvT)
				if ptr, ok := lookupT.(*types.Pointer); ok {
					lookupT = types.Unalias(ptr.Elem())
				}
				if namedRecvT, ok := lookupT.(*types.Named); ok {
					pkg = namedRecvT.Obj().Pkg()
				}
				fObj, index, _ := types.LookupFieldOrMethod(recvT, true, pkg, funcObj.Name())
				if method, ok := fObj.(*types.Func); ok {
					funcObj = method
					indices = index
				}
			}

			signature = funcObj.Signature()
			calleeSymbol = qualifiedFuncName(funcObj)

			isIfaceMethod := signature.Recv() != nil && types.IsInterface(types.Unalias(signature.Recv().Type()))
			if !isIfaceMethod {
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
							if origin.Method(i).Name() == funcObj.Name() {
								originMethod = origin.Method(i)
								break
							}
						}

						if originMethod == nil {
							sigRecvT := funcObj.Type().(*types.Signature).Recv().Type()
							if ptr, ok := sigRecvT.(*types.Pointer); ok {
								sigRecvT = ptr.Elem()
							}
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
									for j := 0; j < embeddedNamed.NumMethods(); j++ {
										if embeddedNamed.Method(j).Name() == funcObj.Name() {
											signature = embeddedNamed.Method(j).Type().(*types.Signature)
											break
										}
									}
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
							// (e.g. func (s S[A, B]) n[C, D any]()), populate typeMap by
							// *types.TypeParam identity so receiver and method type params
							// do not collide, and instantiate the method signature.
							origSig := originMethod.Signature()
							if origSig.TypeParams().Len() > 0 {
								if inst, ok := info.Instances[expr.Sel]; ok && inst.TypeArgs.Len() == origSig.TypeParams().Len() {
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

									instSigObj, err := types.Instantiate(types.NewContext(), signature, mTargs, false)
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

							if genericData := b.ensureGenericFunc(ctx, genericSymbol); genericData != nil {
								instanceData := b.findFuncInstance(genericData, typeMap)
								if instanceData == nil {
									instanceData = b.createFuncInstance(ctx, signature, genericData, typeMap)
								}
								calleeSymbol = instanceData.linkname
								signature = instanceData.signature
							}
						}
					}
				} else if signature.TypeParams().Len() > 0 {
					// Generic method on a non-generic receiver type.
					if inst, ok := info.Instances[expr.Sel]; ok && inst.TypeArgs.Len() == signature.TypeParams().Len() {
						outerTypeMap := currentTypeMap(ctx)
						mTypeMap := make(TypeParamMap)
						mTargs := make([]types.Type, inst.TypeArgs.Len())
						for i := 0; i < inst.TypeArgs.Len(); i++ {
							mt := inst.TypeArgs.At(i)
							if outerTypeMap != nil && containsTypeParam(mt) {
								mt = resolveTypeInTypeMap(mt, outerTypeMap)
							}
							mTargs[i] = mt
							mTypeMap[signature.TypeParams().At(i)] = mt
						}
						instSigObj, err := types.Instantiate(types.NewContext(), signature, mTargs, false)
						if err != nil {
							panic(err.Error())
						}
						instSig := instSigObj.(*types.Signature)
						recvVar := signature.Recv()
						if recvVar != nil && outerTypeMap != nil && containsTypeParam(recvVar.Type()) {
							recvVar = types.NewVar(recvVar.Pos(), recvVar.Pkg(), recvVar.Name(), resolveTypeInTypeMap(recvVar.Type(), outerTypeMap))
						}
						signature = types.NewSignatureType(recvVar, nil, nil, instSig.Params(), instSig.Results(), instSig.Variadic())

						if genericData := b.ensureGenericFunc(ctx, calleeSymbol); genericData != nil {
							instanceData := b.findFuncInstance(genericData, mTypeMap)
							if instanceData == nil {
								instanceData = b.createFuncInstance(ctx, signature, genericData, mTypeMap)
							}
							calleeSymbol = instanceData.linkname
							signature = instanceData.signature
						}
					}
				}
			}

			if sel.Kind() == types.MethodExpr {
				// T.M or (*T).M: a function taking the receiver as its first
				// parameter.
				return b.values(b.emitMethodExprValue(ctx, sel, indices, recvT, calleeSymbol, signature, location))
			}

			if isIfaceMethod {
				// Method value promoted from an embedded interface field.
				ifaceVal, ifaceGoType := b.emitMethodReceiverWithIndices(ctx, expr.X, indices, recvT, signature, location)
				appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, ifaceVal, location))
				argsValue, argsType, argsPtrType := b.createArgumentPack(ctx, []mlir.ValueLike{ifaceVal}, []types.Type{ifaceGoType}, location)
				allocOp := goir.NewAllocaOperation(b.ctx, argsPtrType, argsType, 1, true, location)
				appendOperation(ctx, allocOp)
				b.emitStore(ctx, argsValue, resultOf(allocOp), location)
				argsValue = resultOf(allocOp)

				recvStr := strings.NewReplacer("*", "ptr_", "/", "_", ".", "_", " ", "_").Replace(ifaceGoType.String())
				wrapperSymbol := fmt.Sprintf("%s.%s.%s$wrapper$2", sel.Obj().Id(), recvStr, expr.Sel.Name)
				thunk := b.createInterfaceCallWrapper2(ctx, wrapperSymbol, sel.Obj().Id(), ifaceGoType, signature, nil)
				fptrType := b.funcPointerOf(ctx, thunk.s)
				wrapperAddr := b.addressOfSymbol(ctx, wrapperSymbol, fptrType, b._noLoc)
				return []mlir.ValueLike{b.createFunctionValue(ctx, wrapperAddr, argsValue, 0, location)}
			}

			// Evaluate the receiver as the method expects it: &x for a
			// pointer method on an addressable value, *p for a value method
			// through a pointer, and through embedded fields for promoted
			// methods.
			receiverValue, receiverType := b.emitMethodReceiverWithIndices(ctx, expr.X, indices, recvT, signature, location)

			// Collect argument types for the thunk. This will just be the receiver.
			argTypes := []types.Type{receiverType}

			// Create the argument pack.
			argsValue, argsType, argsPtrType := b.createArgumentPack(ctx, []mlir.ValueLike{receiverValue}, argTypes, location)

			// Allocate heap to store the argument pack.
			allocOp := goir.NewAllocaOperation(b.ctx, argsPtrType, argsType, 1, true, location)
			appendOperation(ctx, allocOp)

			// Store the argument pack value at the heap address.
			b.emitStore(ctx, argsValue, resultOf(allocOp), location)
			argsValue = resultOf(allocOp)

			// Format the wrapper function symbol name.
			recvStr := strings.ReplaceAll(sel.Recv().String(), "*", "ptr_")
			recvStr = strings.ReplaceAll(recvStr, "/", "_")
			recvStr = strings.ReplaceAll(recvStr, ".", "_")
			wrapperSymbol := fmt.Sprintf("%s_%s$methwrapper", calleeSymbol, recvStr)

			// Create the thunk.
			thunk := b.createThunk2(ctx, wrapperSymbol, calleeSymbol, signature, argTypes, true)

			// Get the address of the thunk.
			fptrType := b.funcPointerOf(ctx, thunk.s)
			wrapperAddr := b.addressOfSymbol(ctx, wrapperSymbol, fptrType, b._noLoc)

			// Create the function value.
			return []mlir.ValueLike{b.createFunctionValue(ctx, wrapperAddr, argsValue, 0, location)}
		case *types.Var:
			if types.IsCObject(obj) {
				return []mlir.ValueLike{b.emitCFieldLoad(ctx, expr, sel, obj, location)}
			}
			if value, ok := b.emitSelectFromValue(ctx, expr, sel, location); ok {
				return []mlir.ValueLike{value}
			}

			// Evaluate the address of the selected member.
			baseAddr := b.emitSelectAddr(ctx, expr)

			// Load the member value.
			value := b.emitLoad(ctx, baseAddr, b.GetStoredType(ctx, b.typeOf(ctx, expr)), location)
			return []mlir.ValueLike{value}
		default:
			panic("unhandled")
		}
	}
}

// emitSelectFromValue reads x.f straight out of x's value when x is a local
// with no stack slot (a read-only parameter of an inline function) and
// reaching f follows no pointer. Going through emitSelectAddr would copy x to
// the stack just to load the field back.
func (b *Builder) emitSelectFromValue(ctx context.Context, expr *ast.SelectorExpr, sel *types.Selection, location mlir.LocationLike) (mlir.Value, bool) {
	ident, ok := ast.Unparen(expr.X).(*ast.Ident)
	if !ok || sel.Kind() != types.FieldVal || sel.Indirect() {
		return mlir.Value{}, false
	}
	if _, ok := currentInfo(ctx).ObjectOf(ident).(*types.Var); !ok {
		return mlir.Value{}, false
	}
	local, ok := b.valueOf(ctx, ident).(ConstantValue)
	if !ok {
		return mlir.Value{}, false
	}

	// Check the whole path before emitting anything: an embedded pointer
	// on the way needs a load and a nil check.
	fieldTypes := make([]types.Type, 0, len(sel.Index()))
	currentType := sel.Recv()
	for _, index := range sel.Index() {
		if isPointer(currentType) {
			return mlir.Value{}, false
		}
		fieldType := baseStructTypeOf(currentType).Field(index).Type()
		if _, isSignature := fieldType.(*types.Signature); isSignature {
			// Functions are stored as the func struct type.
			fieldType = b.config.Program.LookupType("runtime", "_func")
		}
		fieldTypes = append(fieldTypes, fieldType)
		currentType = fieldType.Underlying()
	}

	value := local.Load(ctx, location)
	for i, index := range sel.Index() {
		extractOp := goir.NewExtractOperation(b.ctx, uint64(index), b.GetStoredType(ctx, fieldTypes[i]), value, location)
		appendOperation(ctx, extractOp)
		value = resultOf(extractOp).AsValue()
	}
	return value, true
}

func (b *Builder) emitSelectAddr(ctx context.Context, expr *ast.SelectorExpr) mlir.Value {
	info := currentInfo(ctx)
	location := b.location(ctx, expr.Pos())
	if cGlobal, ok := b.isCGlobalSelector(ctx, expr); ok {
		return b.emitCGlobalAddr(ctx, cGlobal, location)
	}
	if cSel, cFld, ok := b.isCFieldSelector(ctx, expr); ok {
		return b.emitCFieldAddr(ctx, expr, cSel, cFld, location)
	}
	selectedType := b.typeOf(ctx, expr)

	// Handle declared functions separately.
	if _, isFunc := selectedType.(*types.Signature); isFunc {
		if funcObj, ok := info.ObjectOf(expr.Sel).(*types.Func); ok {
			symbol := b.resolveSymbol(qualifiedFuncName(funcObj))
			b.queueJob(ctx, symbol)
			fptrType := b.funcPointerOf(ctx, funcObj.Signature())
			return b.addressOfSymbol(ctx, symbol, fptrType, location)
		}
	}

	var basePtr mlir.Value

	// Handle acquiring the address of some constant.
	// TODO: valueOf could probably handle all cases here, thus eliminating the nil check below.
	if obj, ok := info.Uses[expr.Sel]; ok {
		if constObj, ok := obj.(*types.Const); ok {
			var val mlir.Value
			if b.constUsesLayout(constObj) {
				val = b.valueOf(ctx, expr.Sel).Load(ctx, location)
			} else {
				val = b.emitConstantValue(ctx, constObj.Val(), constObj.Type(), location)
			}
			basePtr = b.makeCopyOf(ctx, val, constObj.Type(), location)
		}
	}

	if basePtr.IsNull() {
		// Get the base pointer to begin pointer arithmetic on.
		basePtr = b.baseAddressOf(ctx, expr, location)
	}

	if selection, ok := info.Selections[expr]; ok {
		// Emit GEP operations to derive the address of the selected identifier starting with the receiver type as
		// specified by the type checker.
		currentType := selection.Recv()
		for _, index := range selection.Index() {
			if isPointer(currentType) {
				// Load the pointer value.
				ptrType := b.GetType(ctx, currentType)
				basePtr = b.emitLoad(ctx, basePtr, ptrType, location)
				appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, basePtr, location))
				elemType := baseType(currentType).(*types.Pointer).Elem()
				if _, ok := types.Unalias(currentType).(*types.Named); ok {
					basePtr = b.bitcastTo(ctx, basePtr, b.pointerOf(ctx, elemType), location)
				}
				currentType = elemType
			}

			// Get the field type currently selected.
			structType := baseStructTypeOf(currentType)
			fieldType := structType.Field(index).Type()
			if _, isSignature := fieldType.(*types.Signature); isSignature {
				// Functions are stored as the func struct type.
				fieldType = b.config.Program.LookupType("runtime", "_func")
			}
			fieldPtrType := b.pointerOf(ctx, fieldType)

			// GEP to the struct field at the specified index.
			gepOp := goir.NewGepOperation(b.ctx,
				basePtr, b.GetType(ctx, structType), []int{0, index}, nil, []bool{false, false}, fieldPtrType, location)
			appendOperation(ctx, gepOp)
			basePtr = resultOf(gepOp).AsValue()

			// Update the current type.
			currentType = fieldType.Underlying()
		}
	}

	// Return the resulting pointer.
	return basePtr
}

func (b *Builder) baseAddressOf(ctx context.Context, expr *ast.SelectorExpr, location mlir.LocationLike) mlir.Value {
	info := currentInfo(ctx)
	switch X := expr.X.(type) {
	case *ast.Ident:
		baseObj := info.ObjectOf(X)
		switch baseObj := baseObj.(type) {
		case *types.Var:
			return b.valueOf(ctx, X).Pointer(ctx, location)
		case *types.PkgName:
			symbol := qualifiedName2(baseObj.Imported().Path(), expr.Sel.Name)
			globalT := b.typeOf(ctx, expr)
			addressOfOp := goir.NewAddressOfOperation(b.ctx, symbol, b.pointerOf(ctx, globalT), location)
			appendOperation(ctx, addressOfOp)
			return resultOf(addressOfOp).AsValue()
		default:
			panic("unhandled")
		}
	case *ast.SelectorExpr:
		return b.emitSelectAddr(ctx, X)
	default:
		// Store the value on the stack and return the stack address.
		return b.addressOf(ctx, X, location)
	}
}

func (b *Builder) emitSliceExpr(ctx context.Context, expr *ast.SliceExpr) []mlir.ValueLike {
	var lowValue, highValue, maxValue mlir.Value
	location := b.location(ctx, expr.Pos())

	// Evaluate the input to slice.
	var X mlir.Value
	// Unwrap named and alias types: a named array type (type T [N]E) is
	// sliced through its address like any other array, not as a loaded copy.
	switch baseType(b.typeOf(ctx, expr.X)).(type) {
	case *types.Array:
		// Use the base address of the array (pointer to array).
		X = b.addressOf(ctx, expr.X, location)
	default:
		// Evaluate a slice or string.
		X = b.emitExpr(ctx, expr.X)[0].AsValue()
	}

	// Determine the result type from the expression. Use the input type for
	// slicing so that the result matches the input (e.g., untyped string
	// constants produce string-typed values that must stay consistent).
	resultGoType := b.typeOf(ctx, expr)
	if typeHasFlags(b.typeOf(ctx, expr.X), types.IsString) && typeHasFlags(resultGoType, types.IsString) {
		// Both input and result are string types — use the input's MLIR type
		// so the slice op sees consistent string types.
		resultGoType = b.typeOf(ctx, expr.X)
	}
	T := b.GetStoredType(ctx, resultGoType)

	// Evaluate each available index.
	if expr.Low != nil {
		lowValue = b.emitExpr(ctx, expr.Low)[0].AsValue()
	}

	if expr.High != nil {
		highValue = b.emitExpr(ctx, expr.High)[0].AsValue()
	}

	if expr.Max != nil {
		maxValue = b.emitExpr(ctx, expr.Max)[0].AsValue()
	}

	// Emit the slice operation.
	sliceOp := goir.NewSliceOperation(b.ctx, X, lowValue, highValue, maxValue, T, location)
	appendOperation(ctx, sliceOp)
	return resultsOf(sliceOp)
}

func (b *Builder) emitStarExpr(ctx context.Context, expr *ast.StarExpr) []mlir.ValueLike {
	elementType := b.GetStoredType(ctx, b.typeOf(ctx, expr))
	X := b.emitExpr(ctx, expr.X)[0].AsValue()

	// Load and return the value at the address.
	value := b.emitLoad(ctx, X, elementType, b.location(ctx, expr.Pos()))
	return []mlir.ValueLike{value}
}

func (b *Builder) emitStmt(ctx context.Context, stmt ast.Stmt) {
	defer func() {
		if v := recover(); v != nil {
			pos := b.config.Fset.Position(stmt.Pos())
			fname := b.resolveFilename(pos.Filename)
			fname = fmt.Sprintf("%s:%d:%d", fname, pos.Line, pos.Column)
			line := b.locationString(stmt.Pos())
			fmt.Fprintf(os.Stderr, "failure while emitting %T: %+v\n%s\n\n%s\n\n%s\n",
				stmt, v, fname, line, string(debug.Stack()))
			os.Exit(-1)
		}
	}()

	switch stmt := stmt.(type) {
	case *ast.AssignStmt:
		b.emitAssign(ctx, stmt)
	case *ast.BlockStmt:
		// Fill the current block.
		// NOTE: The caller is expected to construct the block to be emitted into.
		b.emitBlock(ctx, stmt)
	case *ast.BranchStmt:
		b.emitBranchStatement(ctx, stmt)
	case *ast.CaseClause:
		panic("unreachable")
	case *ast.CommClause:
		panic("unreachable")
	case *ast.DeclStmt:
		b.emitDecl(ctx, stmt.Decl)
	case *ast.DeferStmt:
		b.emitDeferStatement(ctx, stmt)
	case *ast.EmptyStmt:
		// Do nothing.
	case *ast.ExprStmt:
		b.emitExpr(ctx, stmt.X)
	case *ast.ForStmt:
		// Emit the switch statement.
		b.emitForStatement(ctx, stmt)
	case *ast.GoStmt:
		b.emitGoStatement(ctx, stmt)
	case *ast.IfStmt:
		b.emitIfStatement(ctx, stmt)
	case *ast.IncDecStmt:
		b.emitIncDecStatement(ctx, stmt)
	case *ast.LabeledStmt:
		b.emitLabeledStatement(ctx, stmt)
	case *ast.RangeStmt:
		b.emitRangeStatement(ctx, stmt)
	case *ast.ReturnStmt:
		b.emitReturn(ctx, stmt)
	case *ast.SelectStmt:
		b.emitSelectStatement(ctx, stmt)
	case *ast.SendStmt:
		b.emitSendStatement(ctx, stmt)
	case *ast.SwitchStmt:
		b.emitExpressionSwitchStatement(ctx, stmt)
	case *ast.TypeSwitchStmt:
		b.emitTypeSwitchStatement(ctx, stmt)
	default:
		panic("unhandled statement")
	}
}

func (b *Builder) emitTypeAssertExpr(ctx context.Context, expr *ast.TypeAssertExpr) []mlir.ValueLike {
	location := b.location(ctx, expr.Pos())

	// Evaluate the interface value to type assert on.
	X := b.emitExpr(ctx, expr.X)[0]

	// Create the type assertion operation.
	op := goir.NewTypeAssertOperation(b.ctx, X, b.exprTypes(ctx, expr), location)
	if expr.Type != nil {
		assertedGoType := resolveType(ctx, b.typeOf(ctx, expr.Type))
		if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(assertedGoType) {
			assertedGoType = resolveTypeInTypeMap(assertedGoType, typeMap)
		}
		op.SetAttributeByName("assertedType", mlir.NewTypeAttr(b.GetType(ctx, assertedGoType)))
	}
	appendOperation(ctx, op)
	return resultsOf(op)
}

func (b *Builder) emitUnaryExpr(ctx context.Context, expr *ast.UnaryExpr) []mlir.ValueLike {
	location := b.location(ctx, expr.Pos())

	switch expr.Op {
	case token.ADD:
		// This basically returns the same value as its input.
		X := b.emitExpr(ctx, expr.X)[0]
		return []mlir.ValueLike{X}
	case token.SUB:
		var op mlir.Operation
		X := b.emitExpr(ctx, expr.X)[0]
		switch {
		case b.exprTypeHasFlags(ctx, expr, types.IsInteger):
			op = goir.NewNegIOperation(b.ctx, X, location)
		case b.exprTypeHasFlags(ctx, expr, types.IsFloat):
			op = goir.NewNegFOperation(b.ctx, X, location)
		case b.exprTypeHasFlags(ctx, expr, types.IsComplex):
			op = goir.NewNegCOperation(b.ctx, X, location)
		default:
			panic("unhandled negation operand type")
		}
		appendOperation(ctx, op)
		return []mlir.ValueLike{resultOf(op)}
	case token.NOT:
		X := b.emitExpr(ctx, expr.X)[0]
		op := goir.NewNotOperation(b.ctx, X, location)
		appendOperation(ctx, op)
		return []mlir.ValueLike{resultOf(op)}
	case token.XOR:
		X := b.emitExpr(ctx, expr.X)[0]
		op := goir.NewComplementOperation(b.ctx, X, location)
		appendOperation(ctx, op)
		return []mlir.ValueLike{resultOf(op)}
	case token.MUL:
		panic("unreachable")
	case token.AND:
		T := b.typeOf(ctx, expr.X)
		if T, ok := T.(*types.Named); ok {
			b.queueNamedTypeJobs(ctx, T)
		}
		return []mlir.ValueLike{b.addressOf(ctx, expr.X, location)}
	case token.ARROW:
		return b.emitReceiveExpression(ctx, expr)
	default:
		panic("invalid unary expression operator")
	}
}

// namedRecvType extracts the *types.Named from a receiver type,
// unwrapping a *types.Pointer if needed.
func namedRecvType(T types.Type) (*types.Named, bool) {
	if ptr, ok := T.(*types.Pointer); ok {
		T = ptr.Elem()
	}
	named, ok := T.(*types.Named)
	return named, ok
}
