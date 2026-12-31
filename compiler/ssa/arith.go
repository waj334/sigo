package ssa

import (
	"context"
	"fmt"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/constant"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func (b *Builder) emitArith(ctx context.Context, op token.Token, X, Y mlir.ValueLike, XT types.Type, T mlir.TypeLike, location mlir.LocationLike) mlir.Value {
	var result mlir.ValueLike

	// In a generic function instance the operand type may be a type
	// parameter; the operation depends on its concrete type.
	if typeMap := currentTypeMap(ctx); typeMap != nil && containsTypeParam(XT) {
		XT = resolveTypeInTypeMap(XT, typeMap)
	}
	XT = resolveType(ctx, XT)

	// Create the respective binary expression operation.
	switch op {
	case token.ADD:
		switch {
		case typeHasFlags(XT, types.IsInteger):
			op := goir.NewAddIOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsString):
			op := goir.NewAddStrOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsFloat):
			op := goir.NewAddFOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsComplex):
			op := goir.NewAddCOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		}
	case token.SUB:
		switch {
		case typeHasFlags(XT, types.IsInteger):
			op := goir.NewSubIOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsFloat):
			op := goir.NewSubFOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsComplex):
			op := goir.NewSubCOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		}
	case token.MUL:
		switch {
		case typeHasFlags(XT, types.IsInteger):
			op := goir.NewMulIOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsFloat):
			op := goir.NewMulFOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsComplex):
			op := goir.NewMulCOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		}
	case token.QUO:
		if typeHasFlags(XT, types.IsInteger) {
			b.emitDivCheck(ctx, Y, location)
		}
		switch {
		case typeHasFlags(XT, types.IsInteger, types.IsUnsigned):
			op := goir.NewDivUIOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsInteger):
			op := goir.NewDivSIOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsFloat):
			op := goir.NewDivFOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsComplex):
			op := goir.NewDivCOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		}
	case token.REM:
		if typeHasFlags(XT, types.IsInteger) {
			b.emitDivCheck(ctx, Y, location)
		}
		switch {
		case typeHasFlags(XT, types.IsInteger, types.IsUnsigned):
			op := goir.NewRemUIOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsInteger):
			op := goir.NewRemSIOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsFloat):
			op := goir.NewRemFOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		}
	case token.AND:
		op := goir.NewAndOperation(b.ctx, T, X, Y, location)
		appendOperation(ctx, op)
		result = op.Result(0)
	case token.OR:
		op := goir.NewOrOperation(b.ctx, T, X, Y, location)
		appendOperation(ctx, op)
		result = op.Result(0)
	case token.XOR:
		op := goir.NewXorOperation(b.ctx, T, X, Y, location)
		appendOperation(ctx, op)
		result = op.Result(0)
	case token.AND_NOT:
		op := goir.NewAndNotOperation(b.ctx, T, X, Y, location)
		appendOperation(ctx, op)
		result = op.Result(0)
	case token.SHL:
		b.emitShiftCheck(ctx, Y, location)
		op := goir.NewShlOperation(b.ctx, T, X, Y, location)
		appendOperation(ctx, op)
		result = op.Result(0)
	case token.SHR:
		b.emitShiftCheck(ctx, Y, location)
		switch {
		case typeHasFlags(XT, types.IsInteger, types.IsUnsigned):
			op := goir.NewShrUIOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		case typeHasFlags(XT, types.IsInteger):
			op := goir.NewShrSIOperation(b.ctx, T, X, Y, location)
			appendOperation(ctx, op)
			result = op.Result(0)
		}
	default:
		panic("unhandled arithmetic operation")
	}

	if result == nil {
		panic("operation yielded no result")
	}

	return result.AsValue()
}

func (b *Builder) emitIncDecStatement(ctx context.Context, stmt *ast.IncDecStmt) {
	location := b.location(ctx, stmt.Pos())

	var op token.Token
	switch stmt.Tok {
	case token.INC:
		op = token.ADD
	case token.DEC:
		op = token.SUB
	default:
		panic("unhandled increment/decrement statement")
	}

	// Resolve the operand's storage once so that any index or pointer
	// expressions inside it are evaluated exactly once, as x++ is defined to
	// behave like x += 1.
	value := b.lvalueOf(ctx, stmt.X)
	lhs := value.Load(ctx, location)

	// The untyped constant 1 converted to the operand's type, which may be
	// any integer, floating-point or complex type.
	T := resolveType(ctx, b.typeOf(ctx, stmt.X))
	storedT := b.GetStoredType(ctx, T)
	one := b.emitConstantValue(ctx, constant.MakeInt64(1), T, location)

	result := b.emitArith(ctx, op, lhs, one, T, storedT, location)
	value.Store(ctx, result, location)
}

// lvalueOf returns the storage location denoted by an assignable operand of
// an increment, decrement or compound assignment statement: a variable, a
// field selector, an index expression (array, pointer to array, slice or
// map) or a pointer indirection, optionally parenthesized. Operands inside
// expr are evaluated when the location is resolved, not on each Load/Store.
func (b *Builder) lvalueOf(ctx context.Context, expr ast.Expr) Value {
	switch node := expr.(type) {
	case *ast.ParenExpr:
		return b.lvalueOf(ctx, node.X)
	case *ast.StarExpr:
		// The pointer operand is the address to load from and store to.
		return b.NewTempValue(b.emitExpr(ctx, node.X)[0])
	case *ast.SelectorExpr:
		if value := b.valueOf(ctx, node); value != nil {
			return value
		}
		// Qualified identifier (pkg.Var).
		if value := b.valueOf(ctx, node.Sel); value != nil {
			return value
		}
	default:
		if value := b.valueOf(ctx, expr); value != nil {
			return value
		}
	}
	panic(fmt.Sprintf("unhandled assignment operand %T", expr))
}
