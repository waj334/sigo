#pragma once

#include <Go/Transforms/TypeConverter.h>

#include <mlir/IR/Builders.h>
#include <mlir/IR/Attributes.h>
#include <llvm/ADT/DenseMap.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>

namespace mlir::go {
    /// The attribute that marks a contiguous method dispatch table global
    /// ([M x runtime._methodDispatch]) with an ArrayAttr of its method names
    /// until pruneUncalledMethods has run.
    constexpr llvm::StringLiteral kMethodRecordAttrName = "goMethodRecord";

    /// Attributes marking a static .rodata itab global (@__itab.*) with its
    /// slot method names and dense 16-bit method IDs until pruneUncalledMethods runs.
    constexpr llvm::StringLiteral kItabRecordAttrName = "goItabRecord";
    constexpr llvm::StringLiteral kItabMethodIDsAttrName = "goItabMethodIDs";
    /// Attribute marking an itab slot load emitted by InterfaceCallOpLowering with
    /// the called dense 16-bit method ID until pruneUncalledMethods consumes it.
    constexpr llvm::StringLiteral kItabCallMethodIDAttrName = "goItabCallMethodID";

    struct SortedInterfaceMethod {
        uint16_t id;
        std::string name;
        mlir::go::FunctionType signature;
    };

    std::string typeInfoSymbol(const mlir::Type &type, const std::string &prefix = "");

    llvm::SmallVector<SortedInterfaceMethod> getSortedInterfaceMethods(
        mlir::go::InterfaceType ifaceType,
        const mlir::go::LLVMTypeConverter &converter);

    /// Returns {slotIndex, denseMethodID} for `callee` in `ifaceType`.
    std::pair<size_t, uint16_t> getInterfaceMethodSlot(
        mlir::go::InterfaceType ifaceType,
        llvm::StringRef callee,
        const mlir::go::LLVMTypeConverter &converter);

    mlir::LLVM::GlobalOp createTypeInfo(mlir::OpBuilder &builder, mlir::ModuleOp module, const mlir::Location &loc,
                                        const mlir::Type T, const mlir::go::LLVMTypeConverter &converter);

    /// Emits (or returns cached) immutable .rodata static itab global
    /// `@__itab.<concrete>.<iface>` of type `{ ptr, ptr, [N x ptr] }`.
    mlir::LLVM::GlobalOp createStaticItab(
        mlir::OpBuilder &builder,
        mlir::ModuleOp module,
        const mlir::Location &loc,
        mlir::Type concreteType,
        mlir::Type interfaceType,
        const mlir::go::LLVMTypeConverter &converter);
}
