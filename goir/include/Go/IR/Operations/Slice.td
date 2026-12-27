#ifndef GO_OPERATIONS_SLICE_TD
#define GO_OPERATIONS_SLICE_TD

include "Go/IR/GoOpBase.td"
include "Go/IR/GoTypes.td"

include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// SliceAddrOp
//===----------------------------------------------------------------------===//

def SliceAddrOp : Go_Op<"slice.addr", [AlwaysSpeculatable]> {
    let arguments = (ins
        Go_Slice:$slice,
        Go_Integer:$index
    );
    let results = (outs
        Go_Pointer:$result
    );
    let assemblyFormat = [{
        `(` $slice `:` type($slice) `)` `` `[` $index  `:` type($index) `]` attr-dict-with-keyword `:` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// SliceOfArrayOp
//===----------------------------------------------------------------------===//

def SliceOfArrayOp : Go_Op<"slice.ofArray", [Pure]> {
    let summary = "Slice of an array at a known non-nil address";
    let description = [{
        The `go.slice.ofArray` operation makes a slice over the array at a
        non-nil address without a nil check or runtime call, so it may be used
        both in global static initializers and for stack-promoted slices.
        When `length` is omitted, the slice length equals the array length;
        otherwise `length` sets the initial slice length (with capacity equal
        to the array length).

        Example:
        ```mlir
        %0 = go.addressOf @tbl$lit : !go.ptr<!go.array<!go.ui16[4]>>
        %1 = go.slice.ofArray(%0 : !go.ptr<!go.array<!go.ui16[4]>>) : !go.slice<!go.ui16>
        ```
    }];
    let arguments = (ins Go_Pointer:$array, OptionalAttr<I64Attr>:$length);
    let results = (outs Go_Slice:$result);
    let assemblyFormat = [{
        `(` $array `:` type($array) `)` attr-dict `:` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// SliceOp
//===----------------------------------------------------------------------===//

def SliceOp : Go_Op<"slice", [
        DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>,
        AttrSizedOperandSegments]> {
    let summary = "Slice operation";
    let description = [{
        The `go.slice` operation yields a slice of an existing string, slice
        or *array X between optional integer bounds Low and High.

        Example:
        ```milr
            %0 = go.slice %1[%2:] : (!go.slice, i32) -> (!go.slice<i32>)
            %0 = go.slice %1[%2:%3] : (!go.slice, i32, i32) -> (!go.slice<i32>)
            %0 = go.slice %1[:%2] : (!go.slice, i32) -> (!go.slice<i32>)
            %0 = go.slice %1[%2:%3:%4] : (!go.slice, i32, i32, i32) -> (!go.slice<i32>)
            %0 = go.slice %1[%2:%3] : (!go.string, i32, i32) -> (!go.slice<i32>)
            %0 = go.slice %1[%2:%3] : (!go.ptr<!go.array<i32[8]>>, i32, i32) -> (!go.slice<i32>)
        ```
    }];
    let arguments = (ins
        AnyTypeOrNamedOf<[Go_Array, Go_Slice,Go_String,Go_Pointer]>:$input,
        Optional<Go_Integer>:$low,
        Optional<Go_Integer>:$high,
        Optional<Go_Integer>:$max);
    let results = (outs AnyTypeOrNamedOf<[Go_Slice, Go_String]>:$result);
    let assemblyFormat = [{
        `(` $input `:` type($input) `)````[```( `(` $low^`:` type($low) `)` )?```:```( `(` $high^ `:` type($high) `)` )? (```:````(` $max^ `:` type($max) `)` )?```]` attr-dict-with-keyword `:` type($result)
    }];
    let hasVerifier = 1;
}

#endif // GO_OPERATIONS_SLICE_TD