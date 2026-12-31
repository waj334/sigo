package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) emitMapRange(ctx context.Context, stmt *ast.RangeStmt) {
	stmtLabel, ctx := consumePendingStmtLabel(ctx)
	location := b.location(ctx, stmt.Pos())
	endLocation := b.location(ctx, stmt.End())
	tokLocation := b.location(ctx, stmt.TokPos)

	mapType := b.rangeOperandType(ctx, stmt).(*types.Map)
	keyT := b.GetStoredType(ctx, mapType.Key())
	elementT := b.GetStoredType(ctx, mapType.Elem())

	// Create the exit block where execution will continue following the range statement.
	exitBlock := mlir.NewBlock(nil, nil)

	// Create all blocks involved with the for loop.
	rangeBlock := mlir.NewBlock(nil, nil)
	appendBlock(ctx, rangeBlock)

	bodyBlock := mlir.NewBlock(
		b.types(b.GetStoredType(ctx, mapType.Key()), b.GetStoredType(ctx, mapType.Elem())),
		b.locations(location, location))
	appendBlock(ctx, bodyBlock)

	// Evaluate the map value that will be iterated over.
	X := b.emitExpr(ctx, stmt.X)[0]

	// Branch to the condition block from the current block.
	brOp := goir.NewBranchOperation(b.ctx, rangeBlock, nil, location)
	appendOperation(ctx, brOp)

	// Build the condition block where the loop condition will continuously be evaluated in.
	buildBlock(ctx, rangeBlock, func() {
		// Create the map range operation.
		op := goir.NewMapRangeOp(b.ctx, X, bodyBlock, exitBlock, location)
		appendOperation(ctx, op)
	})

	// Build the loop body block.
	buildBlock(ctx, bodyBlock, func() {
		keyValue := bodyBlock.Argument(0)
		elementValue := bodyBlock.Argument(1)

		// Any break statement immediately branch to the exit block.
		ctx = newContextWithSuccessorBlock(ctx, exitBlock, nil)

		// Set the predecessor block to the post loop iteration block where any continue statement will branch to.
		ctx = newContextWithPredecessorBlock(ctx, rangeBlock, nil)
		ctx = newContextWithLabeledTarget(ctx, stmtLabel, blockWithArgs{exitBlock, nil}, blockWithArgs{rangeBlock, nil})

		if stmt.Tok == token.ASSIGN {
			b.emitRangeAssign(ctx, stmt, keyValue, mapType.Key(), true, func() mlir.ValueLike {
				return elementValue
			}, mapType.Elem())
		} else {
			var keyVar, elementVar Value
			if stmt.Tok == token.DEFINE && stmt.Key != nil {
				ident := stmt.Key.(*ast.Ident)
				if identIsValid(ident) {
					// A copy should be emitted into this block. Heap escape analysis should handle converting the stack
					// allocation to a heap allocation in the event that the loop variable escapes the current scope.
					copyAddr := b.emitNamedAlloca(ctx, ident.Name, keyT, mapType.Key(), b.location(ctx, stmt.Key.Pos()))
					keyVar = b.NewTempValue(copyAddr)
					b.setAddr(ctx, ident, keyVar)
				}
			}

			if stmt.Tok == token.DEFINE && stmt.Value != nil {
				ident := stmt.Value.(*ast.Ident)
				if identIsValid(ident) {
					// A copy should be emitted into this block. Heap escape analysis should handle converting the stack
					// allocation to a heap allocation in the event that the loop variable escapes the current scope.
					copyAddr := b.emitNamedAlloca(ctx, ident.Name, elementT, mapType.Elem(), b.location(ctx, stmt.Value.Pos()))
					elementVar = b.NewTempValue(copyAddr)
					b.setAddr(ctx, ident, elementVar)
				}
			}

			// Store the loop variable values before executing the loop body.
			if keyVar != nil {
				keyVar.Store(ctx, keyValue, tokLocation)
			}

			if elementVar != nil {
				// Store it at the element variable address.
				elementVar.Store(ctx, elementValue, tokLocation)
			}
		}

		// Emit the loop body
		b.emitBlock(ctx, stmt.Body)

		// NOTE: The loop body can either explicitly terminate or fall off.
		if !blockHasTerminator(currentBlock(ctx)) {
			// Control has fallen off. Branch to the post iteration block.
			brOp := goir.NewBranchOperation(b.ctx, rangeBlock, nil, endLocation)
			appendOperation(ctx, brOp)
		}
	})

	// Continue emission in the successor block.
	appendBlock(ctx, exitBlock)
	setCurrentBlock(ctx, exitBlock)
}
