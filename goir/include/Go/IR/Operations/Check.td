#ifndef GO_OPERATIONS_CHECK_TD
#define GO_OPERATIONS_CHECK_TD

include "Go/IR/GoOpBase.td"
include "Go/IR/GoTypes.td"

// Safety checks are explicit operations emitted by the frontend beside the
// operation they guard. A normal build lowers each one to a compare, a branch
// and a runtime panic call; a freestanding build erases them. None has a
// result or a memory-effect trait, so dead-code elimination never removes one.

//===----------------------------------------------------------------------===//
// NilPointerCheckOp
//===----------------------------------------------------------------------===//

def NilPointerCheckOp : Go_Op<"check.nilPtr"> {
    let summary = "Panics if a pointer or interface is nil";
    let description = [{
        The `go.check.nilPtr` operation panics if `addr` is nil. The optional
        `offset` is the byte offset from `addr` of the last byte of the access
        it guards; without it the offset is unknown. It lowers to an
        always-inlined call to `runtime.nilcheck(addr, offset)`, so the runtime
        decides how to check.
    }];
    let arguments = (ins AnyTypeOrNamedOf<[PointerType, InterfaceType]>:$addr,
                         OptionalAttr<I64Attr>:$offset);
    let builders = [
        OpBuilder<(ins "::mlir::Value":$addr), [{
            build($_builder, $_state, addr, ::mlir::IntegerAttr());
        }]>
    ];
    let assemblyFormat = "$addr attr-dict `:` functional-type(operands, results)";
}

//===----------------------------------------------------------------------===//
// BoundsCheckOp
//===----------------------------------------------------------------------===//

def BoundsCheckOp : Go_Op<"check.bounds"> {
    let summary = "Panics unless an index is in the range [0, length)";
    let description = [{
        The `go.check.bounds` operation panics with an index-out-of-range
        runtime error unless `0 <= index < length`. A negative index is only
        possible, and only tested for, when the index type is signed. The
        frontend emits it before an array element access whose index is not
        a constant.

        Example:
        ```mlir
        go.check.bounds %i, %len : (!go.si, !go.si) -> ()
        ```
    }];
    let arguments = (ins Go_Integer:$index, Go_Integer:$length);
    let assemblyFormat = "$index `,` $length attr-dict `:` functional-type(operands, results)";
    let hasCanonicalizer = 1;
}

//===----------------------------------------------------------------------===//
// DivCheckOp
//===----------------------------------------------------------------------===//

def DivCheckOp : Go_Op<"check.div"> {
    let summary = "Panics if an integer divisor is zero";
    let description = [{
        The `go.check.div` operation panics with an integer-divide-by-zero
        runtime error when `divisor` is zero. The frontend emits it before an
        integer division or remainder whose divisor is not a constant. The
        result of `MinInt / -1` is defined in Go and is not a check; the
        division lowering keeps handling it.

        Example:
        ```mlir
        go.check.div %b : (!go.si32) -> ()
        ```
    }];
    let arguments = (ins Go_Integer:$divisor);
    let assemblyFormat = "$divisor attr-dict `:` functional-type(operands, results)";
}

//===----------------------------------------------------------------------===//
// ShiftCheckOp
//===----------------------------------------------------------------------===//

def ShiftCheckOp : Go_Op<"check.shift"> {
    let summary = "Panics if a signed shift count is negative";
    let description = [{
        The `go.check.shift` operation panics with a negative-shift-amount
        runtime error when `count` is less than zero. The frontend emits it
        only for a shift whose count has a signed type and is not a constant.
        Counts of at least the operand width are not a check: Go defines
        their result, and the shift lowering keeps producing it.

        Example:
        ```mlir
        go.check.shift %n : (!go.si) -> ()
        ```
    }];
    let arguments = (ins Go_Integer:$count);
    let assemblyFormat = "$count attr-dict `:` functional-type(operands, results)";
    let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// SliceToArrayCheckOp
//===----------------------------------------------------------------------===//

def SliceToArrayCheckOp : Go_Op<"check.sliceToArray"> {
    let summary = "Panics if a slice is shorter than the array it converts to";
    let description = [{
        The `go.check.sliceToArray` operation panics with a
        slice-to-array-conversion runtime error when the length of `slice` is
        less than `arrayLength`. The frontend emits it before each
        `go.slicetoarr`, to an array or to an array pointer. It takes the
        slice rather than its length so that no `len` builtin call is needed.

        Example:
        ```mlir
        go.check.sliceToArray %s [4] : !go.slice<!go.ui8>
        ```
    }];
    let arguments = (ins Go_Slice:$slice, I64Attr:$arrayLength);
    let assemblyFormat = "$slice `[` $arrayLength `]` attr-dict `:` type($slice)";
}

#endif // GO_OPERATIONS_CHECK_TD
