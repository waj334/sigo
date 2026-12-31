package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/token"

	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/types"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) emitSelectStatement(ctx context.Context, stmt *ast.SelectStmt) {
	stmtLabel, ctx := consumePendingStmtLabel(ctx)
	stmtLoc := b.location(ctx, stmt.Pos())
	bodyBlocks := make([]mlir.Block, 0, len(stmt.Body.List))
	chans := make([]mlir.ValueLike, 0, len(stmt.Body.List))
	elems := make([]mlir.ValueLike, 0, len(stmt.Body.List))
	isSend := make([]bool, 0, len(stmt.Body.List))

	var defaultBlock mlir.Block
	hasDefault := false
	needRecvOk := false

	// Create the successor block for this statement.
	successor := mlir.NewBlock(nil, nil)

	type preparedClause struct {
		clause   *ast.CommClause
		block    mlir.Block
		chanType *types.Chan
		elemT    mlir.TypeLike
		elemPtr  mlir.Value
		recvExpr *ast.UnaryExpr
	}
	prepared := make([]preparedClause, 0, len(stmt.Body.List))

	// Evaluate all channel expressions and send RHS expressions in source order
	// before entering the select operation, as required by the Go spec.
	for _, c := range stmt.Body.List {
		clause := c.(*ast.CommClause)
		if clause.Comm == nil {
			hasDefault = true
			defaultBlock = mlir.NewBlock(nil, nil)
			prepared = append(prepared, preparedClause{
				clause: clause,
				block:  defaultBlock,
			})
			continue
		}

		var chanExpr ast.Expr
		var recvExpr *ast.UnaryExpr
		send := false
		isAssign := false

		switch comm := clause.Comm.(type) {
		case *ast.AssignStmt:
			// x := <-ch, x, ok := <-ch, or x = (<-ch).
			recvExpr = ast.Unparen(comm.Rhs[0]).(*ast.UnaryExpr)
			chanExpr = recvExpr.X
			isAssign = true
			if _, isTuple := b.typeOf(ctx, comm.Rhs[0]).(*types.Tuple); isTuple {
				needRecvOk = true
			}
		case *ast.ExprStmt:
			recvExpr = ast.Unparen(comm.X).(*ast.UnaryExpr)
			chanExpr = recvExpr.X
		case *ast.SendStmt:
			chanExpr = comm.Chan
			send = true
		}

		chanLoc := b.location(ctx, chanExpr.Pos())
		chanType := b.chanTypeOf(ctx, chanExpr)
		chVal := b.emitChanValue(ctx, chanExpr, chanType, chanLoc)
		elemT := b.GetStoredType(ctx, chanType.Elem())

		var elemPtr mlir.Value
		if send {
			sendStmt := clause.Comm.(*ast.SendStmt)
			valLoc := b.location(ctx, sendStmt.Value.Pos())
			v := b.emitExpr(ctx, sendStmt.Value)[0]
			sendVal := b.emitAssignableValue(ctx, chanType.Elem(), b.typeOf(ctx, sendStmt.Value), v, valLoc)
			allocaOp := goir.NewAllocaOperation(b.ctx, goir.NewPointerType(elemT), elemT, 1, false, valLoc)
			appendOperation(ctx, allocaOp)
			elemPtr = resultOf(allocaOp).AsValue()
			b.emitStore(ctx, sendVal, elemPtr, valLoc)
		} else if isAssign {
			recvLoc := b.location(ctx, recvExpr.Pos())
			allocaOp := goir.NewAllocaOperation(b.ctx, goir.NewPointerType(elemT), elemT, 1, false, recvLoc)
			appendOperation(ctx, allocaOp)
			elemPtr = resultOf(allocaOp).AsValue()
		} else {
			zeroOp := goir.NewZeroOperation(b.ctx, b.ptr, chanLoc)
			appendOperation(ctx, zeroOp)
			elemPtr = resultOf(zeroOp).AsValue()
		}

		// All channel directions are identical at runtime. If the channel
		// is directional, bitcast it to the bidirectional (SendRecv) type
		// so the variadic channel array has a uniform element type.
		selectChanVal := mlir.ValueLike(chVal)
		if chanType.Dir() != types.SendRecv {
			sendRecvT := b.GetType(ctx, types.NewChan(types.SendRecv, chanType.Elem()))
			selectChanVal = b.bitcastTo(ctx, chVal, sendRecvT, chanLoc)
		}

		chans = append(chans, selectChanVal)
		elems = append(elems, elemPtr)
		isSend = append(isSend, send)
		block := mlir.NewBlock(nil, nil)
		bodyBlocks = append(bodyBlocks, block)
		prepared = append(prepared, preparedClause{
			clause:   clause,
			block:    block,
			chanType: chanType,
			elemT:    elemT,
			elemPtr:  elemPtr,
			recvExpr: recvExpr,
		})
	}

	var recvOkPtr mlir.Value
	if needRecvOk {
		okAlloca := goir.NewAllocaOperation(b.ctx, goir.NewPointerType(b.i1), b.i1, 1, false, stmtLoc)
		appendOperation(ctx, okAlloca)
		recvOkPtr = resultOf(okAlloca).AsValue()
	} else {
		zeroOp := goir.NewZeroOperation(b.ctx, b.ptr, stmtLoc)
		appendOperation(ctx, zeroOp)
		recvOkPtr = resultOf(zeroOp).AsValue()
	}

	// Build each clause body block. The channel send or receive itself was
	// completed atomically inside ChanSelectOp; receive assignments simply
	// load the transferred value (and optional ok flag) from their stack slots.
	for _, pc := range prepared {
		buildBlock(ctx, pc.block, func() {
			// Break statements should branch to this statement's immediate successor.
			ctx = newContextWithSuccessorBlock(ctx, successor, nil)
			ctx = newContextWithLabeledTarget(ctx, stmtLabel, blockWithArgs{successor, nil}, blockWithArgs{})

			if comm, ok := pc.clause.Comm.(*ast.AssignStmt); ok {
				recvLoc := b.location(ctx, pc.recvExpr.Pos())
				val := b.emitLoad(ctx, pc.elemPtr, pc.elemT, recvLoc)
				var rhsVals []mlir.ValueLike
				var rhsTypes []types.Type
				if tupleT, ok := b.typeOf(ctx, comm.Rhs[0]).(*types.Tuple); ok {
					okVal := b.emitLoad(ctx, recvOkPtr, b.i1, recvLoc)
					rhsVals = []mlir.ValueLike{val, okVal}
					for i := 0; i < tupleT.Len(); i++ {
						rhsTypes = append(rhsTypes, tupleT.At(i).Type())
					}
				} else {
					rhsVals = []mlir.ValueLike{val}
					rhsTypes = []types.Type{b.typeOf(ctx, comm.Rhs[0])}
				}
				b.emitAssignValues(ctx, comm, rhsVals, rhsTypes)
			}

			// Emit the body block statements.
			b.emitStatements(ctx, pc.clause.Body)

			if !blockHasTerminator(currentBlock(ctx)) {
				// Branch to the successor block.
				brOp := goir.NewBranchOperation(b.ctx, successor, nil, b.location(ctx, pc.clause.End()))
				appendOperation(ctx, brOp)
			}
		})
		appendBlock(ctx, pc.block)
	}

	sendArr := mlir.NewDenseBoolArrayAttr(b.ctx, isSend)
	if !hasDefault {
		// Create a dummy block for the non-existent default case. It'll just get optimized out later.
		defaultBlock = mlir.NewBlock(nil, nil)
		buildBlock(ctx, defaultBlock, func() {
			// Branch to the successor block.
			brOp := goir.NewBranchOperation(b.ctx, successor, nil, b._noLoc)
			appendOperation(ctx, brOp)
		})
		appendBlock(ctx, defaultBlock)
	}

	// Create the select operation.
	op := goir.NewChanSelectOp(b.ctx, hasDefault, sendArr, chans, elems, recvOkPtr, defaultBlock, successor, bodyBlocks, stmtLoc)
	appendOperation(ctx, op)

	// Continue emission in the successor block.
	appendBlock(ctx, successor)
	setCurrentBlock(ctx, successor)
}

func (b *Builder) emitReceiveExpression(ctx context.Context, expr *ast.UnaryExpr) []mlir.ValueLike {
	loc := b.location(ctx, expr.Pos())

	// Get the channel type (the underlying type of a named channel type or
	// type parameter).
	chanType := b.chanTypeOf(ctx, expr.X)

	// Get the element type of the channel.
	elementType := b.GetStoredType(ctx, chanType.Elem())

	// Evaluate the channel over which the value will be received.
	channel := b.emitChanValue(ctx, expr.X, chanType, loc)

	var resultT []mlir.TypeLike
	resultType := b.typeOf(ctx, expr)
	if _, ok := resultType.(*types.Tuple); ok {
		resultT = b.types(elementType, b.i1)
	} else {
		resultT = b.types(elementType)
	}

	// Emit the channel receive operation.
	op := goir.NewChanRecvOp(b.ctx, resultT, channel, loc)
	appendOperation(ctx, op)
	return resultsOf(op)
}

func (b *Builder) emitSendStatement(ctx context.Context, stmt *ast.SendStmt) {
	loc := b.location(ctx, stmt.Pos())

	// Evaluate the channel over which the value will be sent.
	chanType := b.chanTypeOf(ctx, stmt.Chan)
	channel := b.emitChanValue(ctx, stmt.Chan, chanType, loc)

	// Evaluate the value to send as the channel's element type.
	value := b.emitExpr(ctx, stmt.Value)[0]
	value = b.emitAssignableValue(ctx, chanType.Elem(), b.typeOf(ctx, stmt.Value), value, loc)

	// Emit the channel send operation.
	op := goir.NewChanSendOp(b.ctx, channel, value, loc)
	appendOperation(ctx, op)
}

func (b *Builder) emitChanRange(ctx context.Context, stmt *ast.RangeStmt) {
	stmtLabel, ctx := consumePendingStmtLabel(ctx)
	location := b.location(ctx, stmt.Pos())
	endLocation := b.location(ctx, stmt.End())
	tokLocation := b.location(ctx, stmt.TokPos)

	chanType := b.rangeOperandType(ctx, stmt).(*types.Chan)
	elementT := b.GetStoredType(ctx, chanType.Elem())

	// Create the exit block where execution will continue following the range statement.
	exitBlock := mlir.NewBlock(nil, nil)

	// Create all blocks involved with the for loop.
	rangeBlock := mlir.NewBlock(nil, nil)
	appendBlock(ctx, rangeBlock)

	bodyBlock := mlir.NewBlock(b.types(elementT), b.locations(b._noLoc))
	appendBlock(ctx, bodyBlock)

	// Evaluate the chan value that will be iterated over.
	X := b.emitExpr(ctx, stmt.X)[0]

	// Branch to the condition block from the current block.
	brOp := goir.NewBranchOperation(b.ctx, rangeBlock, nil, location)
	appendOperation(ctx, brOp)

	// The range operation must be emitted into a block by itself.
	buildBlock(ctx, rangeBlock, func() {
		// Emit the channel range operation.
		op := goir.NewChanRangeOp(b.ctx, X, bodyBlock, exitBlock, location)
		appendOperation(ctx, op)
	})

	// Build the loop body block.
	buildBlock(ctx, bodyBlock, func() {
		value := bodyBlock.Argument(0)

		// Any break statement immediately branch to the exit block.
		ctx = newContextWithSuccessorBlock(ctx, exitBlock, nil)

		// Any continue statement should branch to the condition block.
		ctx = newContextWithPredecessorBlock(ctx, rangeBlock, nil)
		ctx = newContextWithLabeledTarget(ctx, stmtLabel, blockWithArgs{exitBlock, nil}, blockWithArgs{rangeBlock, nil})

		if stmt.Tok == token.ASSIGN {
			b.emitRangeAssign(ctx, stmt, value, chanType.Elem(), false, nil, nil)
		} else if stmt.Tok == token.DEFINE && stmt.Key != nil {
			ident := stmt.Key.(*ast.Ident)
			if identIsValid(ident) {
				// A copy should be emitted into this block. Heap escape analysis should handle converting the stack
				// allocation to a heap allocation in the event that the loop variable escapes the current scope.
				copyAddr := b.emitNamedAlloca(ctx, ident.Name, elementT, chanType.Elem(), b.location(ctx, stmt.Key.Pos()))
				elementVar := b.NewTempValue(copyAddr)
				b.setAddr(ctx, ident, elementVar)
				elementVar.Store(ctx, value, tokLocation)
			}
		}

		// Emit the loop body.
		b.emitBlock(ctx, stmt.Body)

		if !blockHasTerminator(currentBlock(ctx)) {
			// Branch to the post iteration block.
			brOp := goir.NewBranchOperation(b.ctx, rangeBlock, nil, endLocation)
			appendOperation(ctx, brOp)
		}
	})

	// Continue emission in the successor block.
	appendBlock(ctx, exitBlock)
	setCurrentBlock(ctx, exitBlock)
}

// chanTypeOf returns the channel type of expr, looking through named channel
// types and type parameters.
func (b *Builder) chanTypeOf(ctx context.Context, expr ast.Expr) *types.Chan {
	T := b.typeOf(ctx, expr)
	if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(T) {
		T = resolveTypeInTypeMap(T, typeMap)
	}
	return baseType(resolveType(ctx, T)).(*types.Chan)
}

// emitChanValue evaluates the channel expression expr as a value of its
// underlying (unnamed) channel type chanType, which channel operations take.
func (b *Builder) emitChanValue(ctx context.Context, expr ast.Expr, chanType *types.Chan, location mlir.LocationLike) mlir.Value {
	channel := b.emitExpr(ctx, expr)[0].AsValue()
	if _, named := types.Unalias(b.typeOf(ctx, expr)).(*types.Named); named {
		channel = b.bitcastTo(ctx, channel, b.GetStoredType(ctx, chanType), location)
	}
	return channel
}
