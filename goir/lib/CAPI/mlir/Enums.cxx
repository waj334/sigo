
#include "Go-c/mlir/Enums.h"
#include "Go/IR/GoDialect.h"

#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/CAPI/IR.h>
#include <mlir/CAPI/Support.h>

#include <llvm/Support/ErrorHandling.h>

MlirAttribute mlirGoCreateCmpFPredicate(MlirContext context, mlirGoCmpFPredicate predicate) {
    switch (predicate) {
        case mlirGoCmpFPredicate_eq:
            return wrap(::mlir::go::CmpFPredicateAttr::get(unwrap(context), ::mlir::go::CmpFPredicate::eq));
        case mlirGoCmpFPredicate_gt:
            return wrap(::mlir::go::CmpFPredicateAttr::get(unwrap(context), ::mlir::go::CmpFPredicate::gt));
        case mlirGoCmpFPredicate_ge:
            return wrap(::mlir::go::CmpFPredicateAttr::get(unwrap(context), ::mlir::go::CmpFPredicate::ge));
        case mlirGoCmpFPredicate_lt:
            return wrap(::mlir::go::CmpFPredicateAttr::get(unwrap(context), ::mlir::go::CmpFPredicate::lt));
        case mlirGoCmpFPredicate_le:
            return wrap(::mlir::go::CmpFPredicateAttr::get(unwrap(context), ::mlir::go::CmpFPredicate::le));
        case mlirGoCmpFPredicate_ne:
            return wrap(::mlir::go::CmpFPredicateAttr::get(unwrap(context), ::mlir::go::CmpFPredicate::ne));
    }
    llvm_unreachable("unknown CmpFPredicate value");
}

MlirAttribute mlirGoCreateCmpIPredicate(MlirContext context, mlirGoCmpIPredicate predicate) {
    switch (predicate) {
        case mlirGoCmpIPredicate_eq:
            return wrap(::mlir::go::CmpIPredicateAttr::get(unwrap(context), ::mlir::go::CmpIPredicate::eq));
        case mlirGoCmpIPredicate_ne:
            return wrap(::mlir::go::CmpIPredicateAttr::get(unwrap(context), ::mlir::go::CmpIPredicate::ne));
        case mlirGoCmpIPredicate_slt:
            return wrap(::mlir::go::CmpIPredicateAttr::get(unwrap(context), ::mlir::go::CmpIPredicate::slt));
        case mlirGoCmpIPredicate_sle:
            return wrap(::mlir::go::CmpIPredicateAttr::get(unwrap(context), ::mlir::go::CmpIPredicate::sle));
        case mlirGoCmpIPredicate_sgt:
            return wrap(::mlir::go::CmpIPredicateAttr::get(unwrap(context), ::mlir::go::CmpIPredicate::sgt));
        case mlirGoCmpIPredicate_sge:
            return wrap(::mlir::go::CmpIPredicateAttr::get(unwrap(context), ::mlir::go::CmpIPredicate::sge));
        case mlirGoCmpIPredicate_ult:
            return wrap(::mlir::go::CmpIPredicateAttr::get(unwrap(context), ::mlir::go::CmpIPredicate::ult));
        case mlirGoCmpIPredicate_ule:
            return wrap(::mlir::go::CmpIPredicateAttr::get(unwrap(context), ::mlir::go::CmpIPredicate::ule));
        case mlirGoCmpIPredicate_ugt:
            return wrap(::mlir::go::CmpIPredicateAttr::get(unwrap(context), ::mlir::go::CmpIPredicate::ugt));
        case mlirGoCmpIPredicate_uge:
            return wrap(::mlir::go::CmpIPredicateAttr::get(unwrap(context), ::mlir::go::CmpIPredicate::uge));
    }
    llvm_unreachable("unknown CmpIPredicate value");
}

MlirAttribute mlirGoCreateCmpPredicate(MlirContext context, enum mlirGoCmpPredicate predicate)
{
  switch (predicate) {
    case mlirGoCmpPredicate_eq:
      return wrap(::mlir::go::CmpPredicateAttr::get(unwrap(context), ::mlir::go::CmpPredicate::eq));
    case mlirGoCmpPredicate_ne:
      return wrap(::mlir::go::CmpPredicateAttr::get(unwrap(context), ::mlir::go::CmpPredicate::ne));
    case mlirGoCmpPredicate_lt:
      return wrap(::mlir::go::CmpPredicateAttr::get(unwrap(context), ::mlir::go::CmpPredicate::lt));
    case mlirGoCmpPredicate_le:
      return wrap(::mlir::go::CmpPredicateAttr::get(unwrap(context), ::mlir::go::CmpPredicate::le));
    case mlirGoCmpPredicate_gt:
      return wrap(::mlir::go::CmpPredicateAttr::get(unwrap(context), ::mlir::go::CmpPredicate::gt));
    case mlirGoCmpPredicate_ge:
      return wrap(::mlir::go::CmpPredicateAttr::get(unwrap(context), ::mlir::go::CmpPredicate::ge));
  }
  llvm_unreachable("unknown CmpPredicate value");
}

MlirAttribute mlirGoCreateChanDirection(MlirContext context, mlirGoChanDirection direction) {
    switch (direction) {
        case mlirGoChanDirection_SendRecv:
            return wrap(::mlir::go::ChanDirectionAttr::get(unwrap(context), ::mlir::go::ChanDirection::SendRecv));
        case mlirGoChanDirection_SendOnly:
            return wrap(::mlir::go::ChanDirectionAttr::get(unwrap(context), ::mlir::go::ChanDirection::SendOnly));
        case mlirGoChanDirection_RecvOnly:
            return wrap(::mlir::go::ChanDirectionAttr::get(unwrap(context), ::mlir::go::ChanDirection::RecvOnly));
    }
    llvm_unreachable("unknown ChanDirection value");
}

MlirAttribute mlirGoCreateBorrowKind(MlirContext context, mlirGoBorrowKind kind) {
    switch (kind) {
        case mlirGoBorrowKind_Shared:
            return wrap(::mlir::go::BorrowKindAttr::get(unwrap(context), ::mlir::go::BorrowKind::Shared));
        case mlirGoBorrowKind_Mut:
            return wrap(::mlir::go::BorrowKindAttr::get(unwrap(context), ::mlir::go::BorrowKind::Mut));
        case mlirGoBorrowKind_Region:
            return wrap(::mlir::go::BorrowKindAttr::get(unwrap(context), ::mlir::go::BorrowKind::Region));
    }
    llvm_unreachable("unknown BorrowKind value");
}

MlirAttribute mlirGoCreateAccessKind(MlirContext context, mlirGoAccessKind kind) {
    switch (kind) {
        case mlirGoAccessKind_Read:
            return wrap(::mlir::go::AccessKindAttr::get(unwrap(context), ::mlir::go::AccessKind::Read));
        case mlirGoAccessKind_Write:
            return wrap(::mlir::go::AccessKindAttr::get(unwrap(context), ::mlir::go::AccessKind::Write));
    }
    llvm_unreachable("unknown AccessKind value");
}