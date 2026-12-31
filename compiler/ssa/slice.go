package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) emitSliceRange(ctx context.Context, stmt *ast.RangeStmt) {
	stmtLabel, ctx := consumePendingStmtLabel(ctx)
	location := b.location(ctx, stmt.Pos())
	endLocation := b.location(ctx, stmt.End())
	tokLocation := b.location(ctx, stmt.TokPos)

	sliceType := b.rangeOperandType(ctx, stmt).(*types.Slice)
	elementT := b.GetStoredType(ctx, sliceType.Elem())
	ptrT := b.pointerOf(ctx, sliceType.Elem())

	var keyT mlir.TypeLike = b.si
	keyGoType := types.Type(types.Typ[types.Int])
	keyType := b.typeOf(ctx, stmt.Key)
	if keyType != nil && typeHasFlags(resolveType(ctx, keyType), types.IsInteger) {
		keyT = b.GetStoredType(ctx, keyType)
		keyGoType = keyType
	}

	// Create the exit block where execution will continue following the range statement.
	exitBlock := mlir.NewBlock(nil, nil)

	// Create all blocks involved with the for loop.
	condBlock := mlir.NewBlock(b.types(keyT), b.locations(b._noLoc))
	appendBlock(ctx, condBlock)

	bodyBlock := mlir.NewBlock(b.types(keyT), b.locations(b._noLoc))
	appendBlock(ctx, bodyBlock)

	postIterBlock := mlir.NewBlock(b.types(keyT), b.locations(b._noLoc))
	appendBlock(ctx, postIterBlock)

	// Evaluate the slice value that will be iterated over.
	X := b.emitExpr(ctx, stmt.X)[0]

	// Get the underlying array of the slice
	sliceDataCallOp := goir.NewBuiltInCallOperation(b.ctx, "unsafe.SliceData", b.types(b.ptr), b.values(X), location)
	appendOperation(ctx, sliceDataCallOp)
	arrValue := resultOf(sliceDataCallOp)

	// Get the length of the slice.
	lenCallOp := goir.NewBuiltInCallOperation(b.ctx, "len", b.types(b.si), b.values(X), location)
	appendOperation(ctx, lenCallOp)
	lenValue := mlir.ValueLike(resultOf(lenCallOp))
	if keyType != nil && !types.Identical(keyType, types.Typ[types.Int]) {
		lenValue = b.emitTypeConversion(ctx, lenValue, types.Typ[types.Int], keyType, location)
	}

	// Branch to the condition block from the current block.
	zeroValue := b.emitConstInt(ctx, 0, keyT, location)
	brOp := goir.NewBranchOperation(b.ctx, condBlock, b.values(zeroValue), location)
	appendOperation(ctx, brOp)

	// Build the condition block where the loop condition will continuously be evaluated in.
	buildBlock(ctx, condBlock, func() {
		keyValue := condBlock.Argument(0)

		// Compare the iterator value against the array length value.
		cmpOp := goir.NewCmpIOperation(b.ctx, b.i1, b.cmpIPredicate(token.LSS, isUnsigned(keyT)), keyValue, lenValue, location)
		appendOperation(ctx, cmpOp)
		cond := resultOf(cmpOp)

		// Conditionally branch to the loop body block if the loop condition evaluates to true. Otherwise, branch to the
		// exit block.
		condBrOp := goir.NewCondBranchOperation(b.ctx, cond, bodyBlock, b.values(keyValue), exitBlock, nil, location)
		appendOperation(ctx, condBrOp)
	})

	// Build the loop body block.
	buildBlock(ctx, bodyBlock, func() {
		keyValue := bodyBlock.Argument(0)

		// Any break statement immediately branch to the exit block.
		ctx = newContextWithSuccessorBlock(ctx, exitBlock, nil)

		// Set the predecessor block to the post loop iteration block where any continue statement will branch to.
		ctx = newContextWithPredecessorBlock(ctx, postIterBlock, b.values(keyValue))
		ctx = newContextWithLabeledTarget(ctx, stmtLabel, blockWithArgs{exitBlock, nil}, blockWithArgs{postIterBlock, b.values(keyValue)})

		if stmt.Tok == token.ASSIGN {
			b.emitRangeAssign(ctx, stmt, keyValue, keyGoType, true, func() mlir.ValueLike {
				appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, arrValue, location))
				gepOp := goir.NewGepOperation(b.ctx, arrValue, elementT, nil, []mlir.ValueLike{keyValue}, []bool{true}, ptrT, location)
				appendOperation(ctx, gepOp)
				return b.emitLoad(ctx, resultOf(gepOp), elementT, location)
			}, sliceType.Elem())
		} else {
			var keyVar, elementVar Value
			if stmt.Tok == token.DEFINE && stmt.Key != nil {
				ident := stmt.Key.(*ast.Ident)
				if identIsValid(ident) {
					// A copy should be emitted into this block. Heap escape analysis should handle converting the stack
					// allocation to a heap allocation in the event that the loop variable escapes the current scope.
					copyAddr := b.emitNamedAlloca(ctx, ident.Name, keyT, b.typeOf(ctx, stmt.Key), b.location(ctx, stmt.Key.Pos()))
					keyVar = b.NewTempValue(copyAddr)
					b.setAddr(ctx, ident, keyVar)
				}
			}

			if stmt.Tok == token.DEFINE && stmt.Value != nil {
				ident := stmt.Value.(*ast.Ident)
				if identIsValid(ident) {
					// A copy should be emitted into this block. Heap escape analysis should handle converting the stack
					// allocation to a heap allocation in the event that the loop variable escapes the current scope.
					copyAddr := b.emitNamedAlloca(ctx, ident.Name, elementT, sliceType.Elem(), b.location(ctx, stmt.Value.Pos()))
					elementVar = b.NewTempValue(copyAddr)
					b.setAddr(ctx, ident, elementVar)
				}
			}

			// Store the loop variable values before executing the loop body.
			if keyVar != nil {
				keyVar.Store(ctx, keyValue, tokLocation)
			}

			if elementVar != nil {
				// Check the slice base pointer once (len > 0 here) so
				// EliminateRedundantNilChecksPass drops the per-iteration GEP
				// nil check and LLVM avoids pointer-wraparound guards.
				appendOperation(ctx, goir.NewNilPointerCheckOperation(b.ctx, arrValue, location))

				// Get the address of the array element at the current iterator index.
				gepOp := goir.NewGepOperation(b.ctx, arrValue, elementT, nil, []mlir.ValueLike{keyValue}, []bool{true}, ptrT, location)
				appendOperation(ctx, gepOp)

				// Load the value from the array.
				value := b.emitLoad(ctx, resultOf(gepOp), elementT, location)

				// Store it at the element variable address.
				elementVar.Store(ctx, value, tokLocation)
			}
		}

		// Emit the loop body.
		b.emitBlock(ctx, stmt.Body)

		if !blockHasTerminator(currentBlock(ctx)) {
			// Branch to the post iteration block.
			brOp := goir.NewBranchOperation(b.ctx, postIterBlock, b.values(keyValue), endLocation)
			appendOperation(ctx, brOp)
		}
	})

	// Build the post iteration block.
	buildBlock(ctx, postIterBlock, func() {
		keyValue := postIterBlock.Argument(0)

		// Increment the iterator value by one.
		oneValue := b.emitConstInt(ctx, 1, keyT, endLocation)
		addOp := goir.NewAddIOperation(b.ctx, keyT, keyValue, oneValue, endLocation)
		appendOperation(ctx, addOp)

		// branch to the condition block.
		brOp := goir.NewBranchOperation(b.ctx, condBlock, b.values(resultOf(addOp)), endLocation)
		appendOperation(ctx, brOp)
	})

	// Continue emission in the successor block.
	appendBlock(ctx, exitBlock)
	setCurrentBlock(ctx, exitBlock)
}
