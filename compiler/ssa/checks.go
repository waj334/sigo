package ssa

import (
	"context"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// Safety checks are explicit GoIR operations emitted beside the operation
// they guard. GoIR lowering decides what each becomes: a compare, branch and
// runtime panic call in a normal build, nothing in a freestanding build.
//
// A check is not emitted for a constant operand: the type checker already
// rejects a constant division by zero, a negative constant shift count and a
// constant array index out of range.

// isGoConstant reports whether v is the result of a go.constant operation.
func isGoConstant(v mlir.ValueLike) bool {
	result, ok := v.AsValue().AsResult()
	if !ok {
		return false
	}
	return result.OwningOperation().Name().String() == "go.constant"
}

// emitBoundsCheck emits a check that 0 <= index < length for an array of
// the given length.
func (b *Builder) emitBoundsCheck(ctx context.Context, index mlir.ValueLike, length int64, location mlir.LocationLike) {
	if isGoConstant(index) {
		return
	}
	lengthValue := b.emitConstInt(ctx, length, b.si, location)
	appendOperation(ctx, goir.NewBoundsCheckOperation(b.ctx, index, lengthValue, location))
}

// emitDivCheck emits a check that an integer divisor is not zero.
func (b *Builder) emitDivCheck(ctx context.Context, divisor mlir.ValueLike, location mlir.LocationLike) {
	if isGoConstant(divisor) {
		return
	}
	appendOperation(ctx, goir.NewDivCheckOperation(b.ctx, divisor, location))
}

// emitShiftCheck emits a check that a shift count is not negative. Only a
// signed count can be negative.
func (b *Builder) emitShiftCheck(ctx context.Context, count mlir.ValueLike, location mlir.LocationLike) {
	if isGoConstant(count) {
		return
	}
	countT := count.AsValue().Type()
	if goir.TypeIsUntyped(countT) {
		return
	}
	intT, ok := goir.AsIntegerType(goir.GetBaseType(countT))
	if !ok || !intT.IsSigned() {
		return
	}
	appendOperation(ctx, goir.NewShiftCheckOperation(b.ctx, count, location))
}

// emitSliceToArrayCheck emits a check that slice holds at least arrayLength
// elements.
func (b *Builder) emitSliceToArrayCheck(ctx context.Context, slice mlir.ValueLike, arrayLength int64, location mlir.LocationLike) {
	if arrayLength <= 0 {
		return
	}
	appendOperation(ctx, goir.NewSliceToArrayCheckOperation(b.ctx, slice, arrayLength, location))
}
