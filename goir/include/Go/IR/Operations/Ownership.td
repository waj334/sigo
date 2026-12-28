#ifndef GO_OPERATIONS_OWNERSHIP_TD
#define GO_OPERATIONS_OWNERSHIP_TD

include "Go/IR/GoOpBase.td"
include "Go/IR/GoEnums.td"
include "Go/IR/GoTypes.td"

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// OwnMoveOp
//===----------------------------------------------------------------------===//

def OwnMoveOp : Go_Op<"own.move", []> {
    let summary = "Ownership move transfer marker";
    let description = [{
        The `go.own.move` operation marks a move of an affine value. When
        `$place` is provided, it identifies the source slot whose ownership
        state transitions to `Moved` in the borrow checker. Lowered to a
        zero-cost passthrough of `$value` in LowerToCore.
    }];
    let arguments = (ins
        Go_Type:$value,
        Optional<Go_Pointer>:$place
    );
    let results = (outs Go_Type:$result);
    let assemblyFormat = [{
        $value (`from` $place^)? attr-dict `:` functional-type(operands, results)
    }];
}

//===----------------------------------------------------------------------===//
// OwnBorrowOp
//===----------------------------------------------------------------------===//

def OwnBorrowOp : Go_Op<"own.borrow", []> {
    let summary = "Ownership borrow creation marker";
    let description = [{
        The `go.own.borrow` operation anchors a borrow handle `$value` to a
        borrowed `$place` with kind `shared`, `mut`, or `region`. Optional
        `$field_indices` preserve struct field paths (with `-1` denoting a
        dynamic array/slice index) for disjoint field borrowing. Lowered to a
        zero-cost passthrough of `$value` in LowerToCore.
    }];
    let arguments = (ins
        Go_Type:$value,
        Go_Pointer:$place,
        Go_BorrowKind:$kind,
        OptionalAttr<DenseI64ArrayAttr>:$field_indices
    );
    let results = (outs Go_Type:$result);
    let assemblyFormat = [{
        $kind $value `of` $place (`fields` $field_indices^)? attr-dict `:` functional-type(operands, results)
    }];
}

//===----------------------------------------------------------------------===//
// OwnReborrowOp
//===----------------------------------------------------------------------===//

def OwnReborrowOp : Go_Op<"own.reborrow", []> {
    let summary = "Ownership sub-borrow derivation marker";
    let description = [{
        The `go.own.reborrow` operation derives a sub-borrow `$result` whose
        lifetime is bounded by `$parent` (e.g. `Mut.Ref()`, `Mut.Reborrow()`,
        `RefSlice.Sub()`, `MutSlice.SplitAt()`, or field projection through a
        borrow). Optional `$field_indices` record struct field projections and
        `$disjoint` marks non-overlapping splits. Lowered to a zero-cost
        passthrough of `$value` in LowerToCore.
    }];
    let arguments = (ins
        Go_Type:$value,
        Go_Type:$parent,
        Go_BorrowKind:$kind,
        OptionalAttr<DenseI64ArrayAttr>:$field_indices,
        OptionalAttr<UnitAttr>:$disjoint
    );
    let results = (outs Go_Type:$result);
    let assemblyFormat = [{
        $kind $value `from` $parent (`fields` $field_indices^)? (`disjoint` $disjoint^)? attr-dict `:` functional-type(operands, results)
    }];
}

//===----------------------------------------------------------------------===//
// OwnDropOp
//===----------------------------------------------------------------------===//

def OwnDropOp : Go_Op<"own.drop", []> {
    let summary = "Ownership drop marker";
    let description = [{
        The `go.own.drop` operation marks `$place` as dropped/freed, invalidating
        any active loans anchored at `$place`. Explicit markers emitted alongside
        user `.Free()` calls are erased in LowerToCore.
    }];
    let arguments = (ins
        Go_Pointer:$place,
        OptionalAttr<FlatSymbolRefAttr>:$dropFn,
        OptionalAttr<UnitAttr>:$isExplicit
    );
    let assemblyFormat = [{
        $place ($dropFn^)? (`explicit` $isExplicit^)? attr-dict `:` type($place)
    }];
}

//===----------------------------------------------------------------------===//
// OwnRegionResetOp
//===----------------------------------------------------------------------===//

def OwnRegionResetOp : Go_Op<"own.region_reset", []> {
    let summary = "Arena region invalidation marker";
    let description = [{
        The `go.own.region_reset` operation invalidates all active `region`
        loans anchored at arena handle `$region`. Erased in LowerToCore.
    }];
    let arguments = (ins
        Go_Pointer:$region
    );
    let assemblyFormat = [{
        $region attr-dict `:` type($region)
    }];
}

//===----------------------------------------------------------------------===//
// OwnCheckAccessOp
//===----------------------------------------------------------------------===//

def OwnCheckAccessOp : Go_Op<"own.check_access", []> {
    let summary = "Ownership read/write access marker";
    let description = [{
        The `go.own.check_access` operation marks a read or write access
        performed through a borrow handle `$target`. Erased in LowerToCore.
    }];
    let arguments = (ins
        Go_Type:$target,
        Go_AccessKind:$kind
    );
    let assemblyFormat = [{
        $kind $target attr-dict `:` type($target)
    }];
}

#endif // GO_OPERATIONS_OWNERSHIP_TD
