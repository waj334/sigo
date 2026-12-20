#include <filesystem>

#include <llvm/BinaryFormat/Dwarf.h>

#include <mlir/Dialect/LLVMIR/LLVMDialect.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/BaseAttachDebugInfoPass.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/TypeConverter.h"
#include "Go/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_ATTACHDEBUGINFOTOCONSTANTPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

struct AttachDebugInfoToConstantPass final
  : ::mlir::go::impl::AttachDebugInfoToConstantPassBase<AttachDebugInfoToConstantPass>
  , BaseAttachDebugInfoPass
{
  using AttachDebugInfoToConstantPassBase<
    AttachDebugInfoToConstantPass>::AttachDebugInfoToConstantPassBase;

  void runOnOperation() override
  {
    const auto context = &this->getContext();
    auto module = this->getOperation();

    const auto runtimeTypes = RuntimeTypeLookUp(module);
    const DataLayout dataLayout(module);
    // One table for every lookup: Operation::lookupSymbol scans the module.
    mlir::SymbolTable symbolTable(module);

    for (auto op : module.getOps<GlobalConstantOp>())
    {
      if (op->hasAttr("go.no_debug"))
      {
        continue;
      }

      const auto fusedLocWithCompileUnit =
        op->getLoc()->findInstanceOf<mlir::FusedLocWith<LLVM::DICompileUnitAttr>>();
      const auto fileLoc = op->getLoc()->findInstanceOf<FileLineColLoc>();
      if (!fusedLocWithCompileUnit || !fileLoc)
      {
        continue;
      }

      mlir::Type elementT;
      mlir::Attribute valueAttr;

      if (op.getValue())
      {
        valueAttr = *op.getValue();
        elementT = mlir::TypeSwitch<mlir::Attribute, mlir::Type>(valueAttr)
                     .Case([&](const mlir::go::ComplexNumberAttr attr)
                           { return mlir::ComplexType::get(attr.getImag().getType()); })
                     .Case([&](const mlir::FloatAttr attr) { return attr.getType(); })
                     .Case(
                       [&](const mlir::IntegerAttr attr) -> mlir::Type
                       {
                         if (mlir::cast<mlir::IntegerType>(attr.getType()).getWidth() == 1)
                         {
                           return mlir::go::BooleanType::get(context);
                         }
                         return mlir::go::IntegerType::get(
                           context, mlir::go::IntegerType::Signed, 64);
                       })
                     .Case([&](const mlir::StringAttr)
                           { return mlir::go::StringType::get(context); })
                     .Default([](mlir::Attribute) { return mlir::Type(); });
      }
      else if (!op.getBody().empty())
      {
        auto yieldOp = mlir::dyn_cast<YieldOp>(op.getBody().front().getTerminator());
        if (!yieldOp)
        {
          continue;
        }
        elementT = yieldOp.getOperand().getType();
        if (const auto debugVal = op->getAttr("go.debug_value"))
        {
          valueAttr = debugVal;
        }
        else
        {
          valueAttr = foldConstantValue(
            [&](llvm::StringRef name) { return symbolTable.lookup<GlobalConstantOp>(name); },
            yieldOp.getOperand(),
            dataLayout);
          if (valueAttr && !mlir::isa<PointerType>(baseType(elementT)))
          {
            op.setValueAttr(valueAttr);
            op.getBody().getBlocks().clear();
          }
        }
      }

      if (!elementT || !valueAttr)
      {
        continue;
      }

      const bool forceUnsigned = op->hasAttr("go.unsigned");
      mlir::Type diSourceType = elementT;
      if (forceUnsigned && mlir::isa<UntypedType>(diSourceType))
      {
        diSourceType = mlir::go::IntegerType::get(context, mlir::go::IntegerType::Unsigned, 64);
      }

      const auto filePath = std::filesystem::path(fileLoc.getFilename().str());
      const auto fileName = filePath.filename().generic_string();
      const auto fileDir = filePath.parent_path().generic_string();
      const auto fileAttr = LLVM::DIFileAttr::get(context, fileName, fileDir);

      const auto baseTypeAttr = this->getDITypeAttr(
        context,
        diSourceType,
        fileAttr,
        fileLoc.getLine(),
        LLVM::DIScopeAttr(),
        dataLayout,
        runtimeTypes);
      const auto constTypeAttr = getConstDITypeAttr(context, baseTypeAttr);
      if (!constTypeAttr)
      {
        continue;
      }

      const auto compileUnitAttr = fusedLocWithCompileUnit.getMetadata();
      const auto linknameAttr = op.getSymNameAttr();

      llvm::StringRef shortName = op.getSymName();
      if (const auto lastDot = shortName.rfind('.'); lastDot != llvm::StringRef::npos)
      {
        shortName = shortName.substr(lastDot + 1);
      }
      if (shortName.empty() || shortName == "_")
      {
        continue;
      }

      const bool isLocalToUnit = !op->hasAttr("go.exported");
      const auto nameAttr = StringAttr::get(context, shortName);

      if (const auto strAttr = mlir::dyn_cast<mlir::StringAttr>(valueAttr))
      {
        const auto diGlobalAttr = LLVM::DIGlobalVariableAttr::get(
          context,
          compileUnitAttr,
          nameAttr,
          linknameAttr,
          fileAttr,
          fileLoc.getLine(),
          constTypeAttr,
          isLocalToUnit,
          /*isDefined=*/true,
          /*alignInBits=*/0);
        const auto diGlobalExprAttr = LLVM::DIGlobalVariableExpressionAttr::get(
          context,
          diGlobalAttr,
          LLVM::DIExpressionAttr::get(context, ArrayRef<LLVM::DIExpressionElemAttr>{}));
        op->setAttr("go.const_string_value", strAttr);
        op->setLoc(FusedLoc::get(context, { op.getLoc() }, diGlobalExprAttr));
        continue;
      }

      const auto diExprAttr =
        buildConstantDIExpression(context, elementT, valueAttr, dataLayout, forceUnsigned);
      if (!diExprAttr)
      {
        continue;
      }

      const auto diGlobalAttr = LLVM::DIGlobalVariableAttr::get(
        context,
        compileUnitAttr,
        nameAttr,
        linknameAttr,
        fileAttr,
        fileLoc.getLine(),
        constTypeAttr,
        isLocalToUnit,
        /*isDefined=*/true,
        /*alignInBits=*/0);
      const auto diGlobalExprAttr =
        LLVM::DIGlobalVariableExpressionAttr::get(context, diGlobalAttr, diExprAttr);
      op->setLoc(FusedLoc::get(context, { op.getLoc() }, diGlobalExprAttr));
    }
  }
};

} // namespace
} // namespace mlir::go
