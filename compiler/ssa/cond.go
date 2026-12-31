package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) emitIfStatement(ctx context.Context, stmt *ast.IfStmt) {
	// Create the block that will be branched to if the condition is true.
	thenBlock := mlir.NewBlock(nil, nil)

	// Create the block that will be branched to if the condition is false.
	elseBlock := mlir.NewBlock(nil, nil)

	// Create the block that will be branched to following either condition.
	exitBlock := mlir.NewBlock(nil, nil)

	// Evaluate the init statement first.
	if stmt.Init != nil {
		b.emitStmt(ctx, stmt.Init)
	}

	// Evaluate the if-statement condition.
	condValue := b.emitExpr(ctx, stmt.Cond)[0]

	// Conditionally branch to either the then block of the else block.
	condBrOp := goir.NewCondBranchOperation(b.ctx, condValue, thenBlock, nil, elseBlock, nil,
		b.location(ctx, stmt.Cond.End()))
	appendOperation(ctx, condBrOp)

	// Build the then block.
	appendBlock(ctx, thenBlock)
	buildBlock(ctx, thenBlock, func() {
		b.emitBlock(ctx, stmt.Body)
		if !blockHasTerminator(currentBlock(ctx)) {
			// Branch to the exit block.
			brOp := goir.NewBranchOperation(b.ctx, exitBlock, nil, b.location(ctx, stmt.End()))
			appendOperation(ctx, brOp)
		}
	})

	// Build the else block.
	appendBlock(ctx, elseBlock)
	buildBlock(ctx, elseBlock, func() {
		// NOTE: An else condition is optional.
		if stmt.Else != nil {
			b.emitStmt(ctx, stmt.Else)
		}

		// NOTE: An if-statement may change the current block to a new one that is not the else-block.
		if !blockHasTerminator(currentBlock(ctx)) {
			// Branch to the exit block.
			brOp := goir.NewBranchOperation(b.ctx, exitBlock, nil, b.location(ctx, stmt.End()))
			appendOperation(ctx, brOp)
		}
	})

	// Append the exit block.
	appendBlock(ctx, exitBlock)

	// Continue emission in the exit block.
	setCurrentBlock(ctx, exitBlock)
}

func (b *Builder) emitExpressionSwitchStatement(ctx context.Context, stmt *ast.SwitchStmt) {
	stmtLabel, ctx := consumePendingStmtLabel(ctx)
	// Evaluate the init statement first.
	if stmt.Init != nil {
		b.emitStmt(ctx, stmt.Init)
	}

	// Do no further emission if there are no clauses. The initializer is at least guaranteed to be emitted if one was
	// specified though.
	if len(stmt.Body.List) == 0 {
		// NOOP
		return
	}

	var tagValue mlir.ValueLike
	if stmt.Tag != nil {
		// Evaluate the tag expression
		tagValue = b.emitExpr(ctx, stmt.Tag)[0]
	}

	// Create the block where execution will be continued following the switch statement.
	exitBlock := mlir.NewBlock(nil, nil)

	// Create the done block where control flow will either branch to the default block body or the exit block.
	doneBlock := mlir.NewBlock(nil, nil)

	// Create all the case clause condition and body blocks.
	defaultBlock := -1
	bodyMap := map[int]int{}
	bodyBlocks := make([]mlir.Block, 0, len(stmt.Body.List))
	condBlocks := make([]mlir.Block, 0, len(stmt.Body.List))
	expressions := make([]ast.Expr, 0, len(stmt.Body.List))
	for i, clause := range stmt.Body.List {
		clause := clause.(*ast.CaseClause)
		if clause.List == nil {
			// NOTE: The default case does not have a condition block.
			defaultBlock = i
		} else {
			// A case may have more than a single clause expression, so create a new block for each.
			for _, expr := range clause.List {
				// Map this index to the expected clause body block. This eliminates the need for complicated
				// comparisons below.
				bodyMap[len(condBlocks)] = i

				// Append the expression to the expression slice for lookup later.
				expressions = append(expressions, expr)

				// Create the block where this case clause condition will be evaluated.
				condBlocks = append(condBlocks, mlir.NewBlock(nil, nil))
			}
		}

		// Create the block where the case clause body will be executed.
		bodyBlocks = append(bodyBlocks, mlir.NewBlock(nil, nil))
	}

	// Append the done block to the clause condition block slice so that it is jumped to last.
	condBlocks = append(condBlocks, doneBlock)

	// Branch to the first clause condition block to start.
	brOp := goir.NewBranchOperation(b.ctx, condBlocks[0], nil, b.location(ctx, stmt.Pos()))
	appendOperation(ctx, brOp)

	// Emit all the clause blocks stopping before the done block.
	for i, condBlock := range condBlocks[:len(condBlocks)-1] {
		// Emit the clause condition block.
		appendBlock(ctx, condBlock)
		buildBlock(ctx, condBlock, func() {
			expr := expressions[i]
			location := b.location(ctx, expr.Pos())
			bodyBlock := bodyBlocks[bodyMap[i]]

			// Evaluate the clause expression.
			value := b.emitExpr(ctx, expr)[0]

			if tagValue != nil {
				// Compare the clause value with the tag value. Either may be
				// an interface while the other is not (switch x { case 1: }
				// with x of type any): compare as the interface type.
				T := resolveType(ctx, b.typeOf(ctx, stmt.Tag))
				caseT := resolveType(ctx, b.typeOf(ctx, expr))
				tag := tagValue
				if isNil(caseT) {
					// case nil: also for maps, slices and funcs, which are
					// only comparable to nil.
					value = b.emitIsNil(ctx, T, tag, location)
				} else {
					switch {
					case types.IsInterface(T) && !types.IsInterface(caseT):
						value = b.emitInterfaceValue(ctx, T, caseT, value, location)
					case !types.IsInterface(T) && types.IsInterface(caseT):
						tag = b.emitInterfaceValue(ctx, caseT, T, tagValue, location)
						T = caseT
					}
					value = b.emitEqual(ctx, T, value, tag, location)
				}
			} else if caseT := resolveType(ctx, b.typeOf(ctx, expr)); types.IsInterface(caseT) {
				// A switch without a tag compares each case with true; an
				// interface-typed case (case i: with i of type any) is
				// compared as an interface.
				boolT := types.Typ[types.Bool]
				trueValue := b.emitInterfaceValue(ctx, caseT, boolT, b.emitConstBool(ctx, true, b.GetStoredType(ctx, boolT), location), location)
				value = b.emitEqual(ctx, caseT, value, trueValue, location)
			}

			// Conditionally branch to the respective clause body block (EXPR = true) or the next clause condition block
			//	(EXPR = false).
			condBrOp := goir.NewCondBranchOperation(b.ctx, value, bodyBlock, nil, condBlocks[i+1], nil,
				location)
			appendOperation(ctx, condBrOp)
		})
	}

	// Append the done block.
	appendBlock(ctx, doneBlock)

	// Emit the done block.
	buildBlock(ctx, doneBlock, func() {
		// Determine where the end of the clauses currently is.
		location := b.location(ctx, stmt.End())
		if lastIndex := len(stmt.Body.List) - 1; lastIndex > 0 {
			location = b.location(ctx, stmt.Body.List[lastIndex].End())
		}

		// NOTE: The position of the default block in the body block slice would have been determined earlier when all
		//       clause blocks were created.
		if defaultBlock >= 0 {
			// Branch to the default body block.
			brOp := goir.NewBranchOperation(b.ctx, bodyBlocks[defaultBlock], nil, location)
			appendOperation(ctx, brOp)
		} else {
			// Branch to the exit block.
			brOp := goir.NewBranchOperation(b.ctx, exitBlock, nil, location)
			appendOperation(ctx, brOp)
		}
	})

	// Emit all body blocks.
	for i, clause := range stmt.Body.List {
		scope := currentInfo(ctx).Scopes[clause]
		ctx := newContextWithScope(ctx, b.scopeAttr(scope, currentScope(ctx)))

		// Any break statement should immediately branch to the exit block.
		ctx = newContextWithSuccessorBlock(ctx, exitBlock, nil)
		ctx = newContextWithLabeledTarget(ctx, stmtLabel, blockWithArgs{exitBlock, nil}, blockWithArgs{})

		if i+1 < len(stmt.Body.List) {
			// Fallthrough should go the next block.
			ctx = newContextWithFallthroughBlock(ctx, bodyBlocks[i+1], nil)
		}

		clause := clause.(*ast.CaseClause)
		bodyBlock := bodyBlocks[i]

		// Append the body block.
		appendBlock(ctx, bodyBlock)

		// Build the body block.
		buildBlock(ctx, bodyBlock, func() {
			// Emit clause body statements.
			b.emitStatements(ctx, clause.Body)

			// Some statement could have created a different terminator (IE panic, etc...)
			if !blockHasTerminator(currentBlock(ctx)) {
				// Branch to the exit block.
				brOp := goir.NewBranchOperation(b.ctx, exitBlock, nil, b.location(ctx, clause.End()))
				appendOperation(ctx, brOp)
			}
		})
	}

	// Append the exit block.
	appendBlock(ctx, exitBlock)

	// Continue emission in the exit block.
	setCurrentBlock(ctx, exitBlock)
}

func (b *Builder) emitForStatement(ctx context.Context, stmt *ast.ForStmt) {
	stmtLabel, ctx := consumePendingStmtLabel(ctx)
	// Create the loop header block where the loop condition will be evaluated.
	headerBlock := mlir.NewBlock(nil, nil)

	// Create the body block where the loop body will be executed.
	bodyBlock := mlir.NewBlock(nil, nil)

	postIterationBlock := headerBlock
	if stmt.Post != nil {
		// Create the block where the post iteration statement will be executed.
		postIterationBlock = mlir.NewBlock(nil, nil)
	}

	// Create the exit block where execution should continue following the loop.
	exitBlock := mlir.NewBlock(nil, nil)

	// Evaluate the init statement first.
	if stmt.Init != nil {
		b.emitStmt(ctx, stmt.Init)
	}

	// Branch to the loop header block to start the loop.
	brOp := goir.NewBranchOperation(b.ctx, headerBlock, nil, b.location(ctx, stmt.Pos()))
	appendOperation(ctx, brOp)

	// Emit the header block.
	appendBlock(ctx, headerBlock)
	buildBlock(ctx, headerBlock, func() {
		// NOTE: The loop condition can be omitted which results in an infinite loop.
		if stmt.Cond != nil {
			// Evaluate the loop condition.
			condValue := b.emitExpr(ctx, stmt.Cond)[0]

			// Conditionally branch to either the body block or the exit block.
			condBrOp := goir.NewCondBranchOperation(b.config.Ctx, condValue, bodyBlock, nil, exitBlock, nil,
				b.location(ctx, stmt.Cond.Pos()))
			appendOperation(ctx, condBrOp)
		} else {
			// Unconditionally branch to the body block.
			brOp := goir.NewBranchOperation(b.ctx, bodyBlock, nil, b.location(ctx, stmt.Pos()))
			appendOperation(ctx, brOp)
		}
	})

	// Emit the loop body block.
	appendBlock(ctx, bodyBlock)
	buildBlock(ctx, bodyBlock, func() {
		// The continue statement should immediately branch to the post iteration block.
		// NOTE: The post iteration block may be a dedicated block or the header block if no post-iteration expression is
		//       present.
		ctx = newContextWithPredecessorBlock(ctx, postIterationBlock, nil)

		// The break statement should immediately branch to the exit block.
		ctx = newContextWithSuccessorBlock(ctx, exitBlock, nil)
		ctx = newContextWithLabeledTarget(ctx, stmtLabel, blockWithArgs{exitBlock, nil}, blockWithArgs{postIterationBlock, nil})

		b.emitBlock(ctx, stmt.Body)
		if !blockHasTerminator(currentBlock(ctx)) {
			// Branch to the post-iteration block.
			// NOTE: This may be directly to the header block if there is no post-iteration expression.
			brOp := goir.NewBranchOperation(b.ctx, postIterationBlock, nil, b.location(ctx, stmt.Body.End()))
			appendOperation(ctx, brOp)
		}
	})

	// NOTE: The post-iteration statement is optional.
	if stmt.Post != nil {
		// Emit the post iteration block.
		appendBlock(ctx, postIterationBlock)
		buildBlock(ctx, postIterationBlock, func() {
			b.emitStmt(ctx, stmt.Post)

			// Branch to the header block.
			brOp := goir.NewBranchOperation(b.ctx, headerBlock, nil, b.location(ctx, stmt.Post.Pos()))
			appendOperation(ctx, brOp)
		})
	}

	// Append the exit block.
	appendBlock(ctx, exitBlock)

	// Continue emission in the exit block.
	setCurrentBlock(ctx, exitBlock)
}

// rangeOperandType returns the underlying type of a range statement's operand,
// with type parameters resolved, so that ranging over named types (type S
// []int) and type parameters (S ~[]E) behaves like ranging over their
// underlying types.
func (b *Builder) rangeOperandType(ctx context.Context, stmt *ast.RangeStmt) types.Type {
	T := b.typeOf(ctx, stmt.X)
	if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(T) {
		T = resolveTypeInTypeMap(T, typeMap)
	}
	return baseType(resolveType(ctx, T))
}

func (b *Builder) emitRangeStatement(ctx context.Context, stmt *ast.RangeStmt) {
	T := b.rangeOperandType(ctx, stmt)
	switch T := T.(type) {
	case *types.Array:
		b.emitArrayRange(ctx, stmt)
	case *types.Pointer:
		if _, ok := baseType(T.Elem()).(*types.Array); ok {
			b.emitArrayRange(ctx, stmt)
		} else {
			panic("unhandled range type: " + T.String())
		}
	case *types.Basic:
		// Includes untyped string and integer constants (range "abc").
		if typeHasFlags(T, types.IsString) {
			b.emitStringRange(ctx, stmt)
		} else {
			b.emitIntRange(ctx, stmt)
		}
	case *types.Chan:
		b.emitChanRange(ctx, stmt)
	case *types.Map:
		b.emitMapRange(ctx, stmt)
	case *types.Slice:
		b.emitSliceRange(ctx, stmt)
	case *types.Signature:
		b.emitFuncRange(ctx, stmt)
	default:
		panic("unhandled range type: " + T.String())
	}
}

func (b *Builder) emitIntRange(ctx context.Context, stmt *ast.RangeStmt) {
	stmtLabel, ctx := consumePendingStmtLabel(ctx)
	location := b.location(ctx, stmt.Pos())
	endLocation := b.location(ctx, stmt.End())
	tokLocation := b.location(ctx, stmt.TokPos)

	// The loop variable has the operand's type; an untyped constant operand
	// (range 10) takes the type of the key variable, or int.
	elementType := resolveType(ctx, b.typeOf(ctx, stmt.X))
	if typeHasFlags(elementType, types.IsUntyped) {
		elementType = types.Typ[types.Int]
		if keyType := b.typeOf(ctx, stmt.Key); keyType != nil && !typeHasFlags(keyType, types.IsUntyped) {
			elementType = keyType
		}
	}
	elementT := b.GetStoredType(ctx, elementType)

	// Create the exit block where execution will continue following the range statement.
	exitBlock := mlir.NewBlock(nil, nil)

	// Create all blocks involved with the for loop.
	condBlock := mlir.NewBlock(b.types(elementT), b.locations(b._noLoc))
	appendBlock(ctx, condBlock)

	bodyBlock := mlir.NewBlock(b.types(elementT), b.locations(b._noLoc))
	appendBlock(ctx, bodyBlock)

	postIterBlock := mlir.NewBlock(b.types(elementT), b.locations(b._noLoc))
	appendBlock(ctx, postIterBlock)

	// Evaluate the upper limit of the range.
	X := b.emitExpr(ctx, stmt.X)[0]

	// Branch to the condition block from the current block.
	zeroValue := b.emitConstInt(ctx, 0, elementT, location)
	brOp := goir.NewBranchOperation(b.ctx, condBlock, b.values(zeroValue), location)
	appendOperation(ctx, brOp)

	// Build the condition block where the loop condition will continuously be evaluated in.
	buildBlock(ctx, condBlock, func() {
		value := condBlock.Argument(0)

		// Compare the iterator value against the array length value.
		cmpOp := goir.NewCmpIOperation(b.ctx, b.i1, b.cmpIPredicate(token.LSS, isUnsigned(elementT)), value, X, location)
		appendOperation(ctx, cmpOp)
		cond := resultOf(cmpOp)

		// Conditionally branch to the loop body block if the loop condition evaluates to true. Otherwise, branch to the
		// exit block.
		condBrOp := goir.NewCondBranchOperation(b.ctx, cond, bodyBlock, b.values(value), exitBlock, nil, location)
		appendOperation(ctx, condBrOp)
	})

	// Build the loop body block.
	buildBlock(ctx, bodyBlock, func() {
		value := bodyBlock.Argument(0)

		// Any break statement immediately branch to the exit block.
		ctx = newContextWithSuccessorBlock(ctx, exitBlock, nil)

		// Set the predecessor block to the post loop iteration block where any continue statement will branch to.
		ctx = newContextWithPredecessorBlock(ctx, postIterBlock, b.values(value))
		ctx = newContextWithLabeledTarget(ctx, stmtLabel, blockWithArgs{exitBlock, nil}, blockWithArgs{postIterBlock, b.values(value)})

		if stmt.Tok == token.ASSIGN {
			b.emitRangeAssign(ctx, stmt, value, elementType, false, nil, nil)
		} else if stmt.Tok == token.DEFINE && stmt.Key != nil {
			ident := stmt.Key.(*ast.Ident)
			if identIsValid(ident) {
				// A copy should be emitted into this block. Heap escape analysis should handle converting the stack
				// allocation to a heap allocation in the event that the loop variable escapes the current scope.
				copyAddr := b.emitNamedAlloca(ctx, ident.Name, elementT, elementType, b.location(ctx, stmt.Key.Pos()))
				valueVar := b.NewTempValue(copyAddr)
				b.setAddr(ctx, ident, valueVar)
				valueVar.Store(ctx, value, tokLocation)
			}
		}

		// Emit the loop body.
		b.emitBlock(ctx, stmt.Body)

		if !blockHasTerminator(currentBlock(ctx)) {
			// Branch to the post iteration block.
			brOp := goir.NewBranchOperation(b.ctx, postIterBlock, b.values(value), endLocation)
			appendOperation(ctx, brOp)
		}
	})

	// Build the post iteration block.
	buildBlock(ctx, postIterBlock, func() {
		value := postIterBlock.Argument(0)

		// Increment the iterator value by one.
		oneValue := b.emitConstInt(ctx, 1, elementT, endLocation)
		addOp := goir.NewAddIOperation(b.ctx, elementT, value, oneValue, endLocation)
		appendOperation(ctx, addOp)

		// branch to the condition block.
		brOp := goir.NewBranchOperation(b.ctx, condBlock, resultsOf(addOp), endLocation)
		appendOperation(ctx, brOp)
	})

	// Continue emission in the successor block.
	appendBlock(ctx, exitBlock)
	setCurrentBlock(ctx, exitBlock)
}

func (b *Builder) emitTypeSwitchStatement(ctx context.Context, stmt *ast.TypeSwitchStmt) {
	stmtLabel, ctx := consumePendingStmtLabel(ctx)
	// Create the successor block for this statement.
	successor := mlir.NewBlock(nil, nil)

	// Evaluate the init statement first.
	if stmt.Init != nil {
		b.emitStmt(ctx, stmt.Init)
	}

	// Get the interface value and/or the storage location for the resulting interface.
	var ifaceValue mlir.ValueLike
	var typeAssertExpr *ast.TypeAssertExpr
	switch assign := stmt.Assign.(type) {
	case *ast.ExprStmt:
		typeAssertExpr = ast.Unparen(assign.X).(*ast.TypeAssertExpr)
	case *ast.AssignStmt:
		typeAssertExpr = ast.Unparen(assign.Rhs[0]).(*ast.TypeAssertExpr)
	}

	ifaceValue = b.emitExpr(ctx, typeAssertExpr.X)[0]

	// Bitcast the interface value to the runtime interface type so it matches the body block argument type.
	ifaceForBlock := b.bitcastTo(ctx, ifaceValue, b._interface, b.location(ctx, typeAssertExpr.Pos()))

	// Create the clause blocks.
	defaultIdx := -1
	bodyBlocks := make([]mlir.Block, len(stmt.Body.List))
	bodyTakesAsserted := make([]bool, len(stmt.Body.List))
	for i, clause := range stmt.Body.List {
		clause := clause.(*ast.CaseClause)

		// NOTE: List is nil for the default clause.
		if clause.List == nil {
			defaultIdx = i
		}

		// Determine the body block argument type. Single-type non-nil clauses
		// (both concrete and interface) receive the result produced by
		// go.type.assert directly, so direct-in-word scalars, pointers, boxed
		// values, empty interfaces, and non-empty interfaces (with *_itab) all
		// share the single TypeAssertOp lowering path.
		var blockArgType mlir.TypeLike = b._interface
		obj := b.objectOf(ctx, clause)
		if obj != nil && len(clause.List) == 1 {
			caseType := resolveType(ctx, b.typeOf(ctx, clause.List[0]))
			if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(caseType) {
				caseType = resolveTypeInTypeMap(caseType, tm)
			}
			if !isNil(caseType) {
				assertedGoType := resolveType(ctx, obj.Type())
				if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(assertedGoType) {
					assertedGoType = resolveTypeInTypeMap(assertedGoType, tm)
				}
				blockArgType = b.GetStoredType(ctx, assertedGoType)
				bodyTakesAsserted[i] = true
			}
		}

		// Create the body block
		bodyBlocks[i] = mlir.NewBlock([]mlir.TypeLike{blockArgType}, []mlir.LocationLike{b.location(ctx, clause.Pos())})
		buildBlock(ctx, bodyBlocks[i], func() {
			if obj != nil {
				var local *LocalValue
				location := b.location(ctx, obj.Pos())
				value := bodyBlocks[i].Argument(0).AsValue()
				if bodyTakesAsserted[i] {
					assertedGoType := resolveType(ctx, obj.Type())
					if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(assertedGoType) {
						assertedGoType = resolveTypeInTypeMap(assertedGoType, tm)
					}
					assertedType := b.GetStoredType(ctx, assertedGoType)
					// Target value is already unboxed or converted (with *_itab for
					// non-empty interfaces) by go.type.assert.
					local = b.emitLocalVar(ctx, obj, assertedType, false)
					local.Store(ctx, value, location)
				} else {
					// Multi-case clauses and the default clause: per the Go
					// spec, the variable has the type of the type-switch
					// expression — NOT the empty interface. Use that type
					// for both the bitcast target and the alloca element so
					// the alloca's element type matches the result pointer's
					// element (which `emitLocalVar` derives from
					// `obj.Type()`). Otherwise the alloca verifier rejects
					// the IR with "must return either !go.ptr or !go.ptr<X>".
					assertedType := b.GetStoredType(ctx, obj.Type())
					value = b.bitcastTo(ctx, value, assertedType, location)

					// Allocate local storage for the interface value.
					local = b.emitLocalVar(ctx, obj, assertedType, false)

					// Store the interface value.
					local.Store(ctx, value, location)
				}
			}

			scope := currentInfo(ctx).Scopes[clause]
			ctx := newContextWithScope(ctx, b.scopeAttr(scope, currentScope(ctx)))
			ctx = newContextWithSuccessorBlock(ctx, successor, nil)
			ctx = newContextWithLabeledTarget(ctx, stmtLabel, blockWithArgs{successor, nil}, blockWithArgs{})

			// Emit the body block statements.
			b.emitStatements(ctx, clause.Body)

			// Branch to the successor block only if the body doesn't already have a terminator (e.g. return).
			if !blockHasTerminator(currentBlock(ctx)) {
				brOp := goir.NewBranchOperation(b.ctx, successor, nil, b.location(ctx, clause.End()))
				appendOperation(ctx, brOp)
			}
		})
	}

	// Create the clause evaluator blocks.
	lastCaseLoc := b.location(ctx, stmt.Pos())
	for i, clause := range stmt.Body.List {
		clause := clause.(*ast.CaseClause)

		// Append the body block.
		appendBlock(ctx, bodyBlocks[i])

		// Skip creating a conditional branch for the default block.
		if i == defaultIdx {
			continue
		}

		for _, expr := range clause.List {
			lastCaseLoc = b.location(ctx, clause.Pos())

			// Create the successor block in which will compute the next case comparison.
			exprSuccessor := mlir.NewBlock(nil, nil)

			caseType := resolveType(ctx, b.typeOf(ctx, expr))
			if tm := currentTypeMap(ctx); tm != nil && containsTypeParam(caseType) {
				caseType = resolveTypeInTypeMap(caseType, tm)
			}

			var condVal mlir.ValueLike
			var bodyArg mlir.ValueLike = ifaceForBlock
			if isNil(caseType) {
				ifaceGoType := resolveType(ctx, b.typeOf(ctx, typeAssertExpr.X))
				condVal = b.emitIsNil(ctx, ifaceGoType, ifaceValue, b.location(ctx, expr.Pos()))
			} else {
				// Emit the operation to perform the type assertion.
				assertedT := b.GetStoredType(ctx, caseType)
				op := goir.NewTypeAssertOperation(b.ctx, ifaceValue, b.types(assertedT, b.i1), b.location(ctx, expr.Pos()))
				op.SetAttributeByName("assertedType", mlir.NewTypeAttr(b.GetType(ctx, caseType)))
				appendOperation(ctx, op)
				res := resultsOf(op)
				condVal = res[1]
				if bodyTakesAsserted[i] {
					bodyArg = res[0]
				}
			}

			// Conditionally branch to the body block if the type assertion was successful. Otherwise, branch to the
			// next expression evaluator block.
			condBrOp := goir.NewCondBranchOperation(b.ctx, condVal, bodyBlocks[i], []mlir.ValueLike{bodyArg}, exprSuccessor, nil,
				b.location(ctx, clause.Pos()))
			appendOperation(ctx, condBrOp)

			// Continue emission in the expression successor block.
			setCurrentBlock(ctx, exprSuccessor)

			// Append the expression successor block.
			appendBlock(ctx, exprSuccessor)
		}
	}

	// NOTE: Should be at the empty final expression successor block.
	// Branch to the default case body or the successor block if there is no default.
	if defaultIdx != -1 {
		brOp := goir.NewBranchOperation(b.ctx, bodyBlocks[defaultIdx], []mlir.ValueLike{ifaceForBlock}, lastCaseLoc)
		appendOperation(ctx, brOp)
	} else {
		brOp := goir.NewBranchOperation(b.ctx, successor, nil, lastCaseLoc)
		appendOperation(ctx, brOp)
	}

	// Continue emission in the successor block.
	appendBlock(ctx, successor)
	setCurrentBlock(ctx, successor)
}
