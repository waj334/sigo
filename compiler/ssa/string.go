package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) emitStringRange(ctx context.Context, stmt *ast.RangeStmt) {
	stmtLabel, ctx := consumePendingStmtLabel(ctx)
	location := b.location(ctx, stmt.Pos())
	endLocation := b.location(ctx, stmt.End())
	tokLocation := b.location(ctx, stmt.TokPos)

	var keyT mlir.TypeLike = b.si
	keyGoType := types.Type(types.Typ[types.Int])
	if keyType := b.typeOf(ctx, stmt.Key); keyType != nil && typeHasFlags(resolveType(ctx, keyType), types.IsInteger) {
		keyT = b.GetStoredType(ctx, keyType)
		keyGoType = keyType
	}

	// Create the exit block where execution will continue following the range statement.
	exitBlock := mlir.NewBlock(nil, nil)

	// Create all blocks involved with the for loop.
	rangeBlock := mlir.NewBlock(nil, nil)
	appendBlock(ctx, rangeBlock)

	bodyBlock := mlir.NewBlock(b.types(keyT, b.si32), b.locations(location, location))
	appendBlock(ctx, bodyBlock)

	// Evaluate the string value that will be iterated over.
	X := b.emitExpr(ctx, stmt.X)[0]

	// Branch to the condition block from the current block.
	brOp := goir.NewBranchOperation(b.ctx, rangeBlock, nil, location)
	appendOperation(ctx, brOp)

	// Build the condition block where the loop condition will continuously be evaluated in.
	buildBlock(ctx, rangeBlock, func() {
		op := goir.NewStringRangeOp(b.ctx, X, bodyBlock, exitBlock, location)
		appendOperation(ctx, op)
	})

	// Build the loop body block.
	buildBlock(ctx, bodyBlock, func() {
		keyValue := bodyBlock.Argument(0)
		elementValue := bodyBlock.Argument(1)

		// Any break statement immediately branch to the exit block.
		ctx = newContextWithSuccessorBlock(ctx, exitBlock, nil)

		// Any continue statement should branch to the condition block.
		ctx = newContextWithPredecessorBlock(ctx, rangeBlock, nil)
		ctx = newContextWithLabeledTarget(ctx, stmtLabel, blockWithArgs{exitBlock, nil}, blockWithArgs{rangeBlock, nil})

		if stmt.Tok == token.ASSIGN {
			b.emitRangeAssign(ctx, stmt, keyValue, keyGoType, true, func() mlir.ValueLike {
				return elementValue
			}, types.Typ[types.Rune])
		} else {
			var keyVar, valueVar Value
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
					elementT := b.GetStoredType(ctx, b.typeOf(ctx, stmt.Value))
					copyAddr := b.emitNamedAlloca(ctx, ident.Name, elementT, b.typeOf(ctx, stmt.Value), b.location(ctx, stmt.Value.Pos()))
					valueVar = b.NewTempValue(copyAddr)
					b.setAddr(ctx, ident, valueVar)
				}
			}

			// Store the loop variable values before executing the loop body.
			if keyVar != nil {
				keyVar.Store(ctx, keyValue, tokLocation)
			}

			if valueVar != nil {
				valueVar.Store(ctx, elementValue, tokLocation)
			}
		}

		// Emit the loop body
		b.emitBlock(ctx, stmt.Body)

		// NOTE: The loop body can either explicitly terminate or falls off.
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
