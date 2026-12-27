#ifndef GO_OPERATIONS_INTRINSICS_TD
#define GO_OPERATIONS_INTRINSICS_TD

include "Go/IR/GoOpBase.td"
include "Go/IR/GoEnums.td"
include "Go/IR/GoTypes.td"

include "mlir/Interfaces/InferIntRangeInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// RunDefersOp
//===----------------------------------------------------------------------===//

def RunDefersOp : Go_Op<"intrinsic.run_defers"> {
    let assemblyFormat = [{
        attr-dict
    }];
}

//===----------------------------------------------------------------------===//
// TypeHasPointersOp
//===----------------------------------------------------------------------===//

def TypeHasPointersOp : Go_Op<"type.has_pointers", [Pure]> {
    let summary = "Compile-time query for whether a Go type contains pointers";
    let description = [{
        Evaluates at compile time to `true` if `$target_type` is or transitively
        contains any pointer-bearing Go value (pointer, unsafe.Pointer, slice,
        string, map, chan, interface, or function/closure), and `false` otherwise.
        Folds to a boolean literal during canonicalization.
    }];
    let arguments = (ins TypeAttr:$target_type);
    let results = (outs Go_Bool:$result);
    let hasFolder = 1;
    let assemblyFormat = [{
        $target_type attr-dict `:` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// NoEscapeOp
//===----------------------------------------------------------------------===//

def NoEscapeOp : Go_Op<"noescape", [Pure]> {
    let summary = "Hide a pointer from escape analysis";
    let description = [{
        Identity operation on a pointer value that breaks escape-analysis dataflow
        in `HeapEscapePass`. Erased during Go-to-Core lowering.
    }];
    let arguments = (ins Go_Pointer:$value);
    let results = (outs Go_Pointer:$result);
    let assemblyFormat = [{
        $value attr-dict `:` type($value) `->` type($result)
    }];
}

#endif // GO_OPERATIONS_INTRINSICS_TD