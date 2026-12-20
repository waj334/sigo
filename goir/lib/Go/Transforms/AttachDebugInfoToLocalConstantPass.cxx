#include <filesystem>

#include <llvm/BinaryFormat/Dwarf.h>

#include <mlir/Dialect/LLVMIR/LLVMDialect.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/BaseAttachDebugInfoPass.h"
#include "Go/Transforms/ModuleSymbols.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/TypeConverter.h"
#include "Go/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_ATTACHDEBUGINFOTOLOCALCONSTANTPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

struct AttachDebugInfoToLocalConstantPass final
  : ::mlir::go::impl::AttachDebugInfoToLocalConstantPassBase<AttachDebugInfoToLocalConstantPass>
  , BaseAttachDebugInfoPass
{
  using AttachDebugInfoToLocalConstantPassBase<
    AttachDebugInfoToLocalConstantPass>::AttachDebugInfoToLocalConstantPassBase;

  void runOnOperation() override
  {
    const auto context = &this->getContext();
    auto op = this->getOperation();
    const auto module = op->getParentOfType<mlir::ModuleOp>();
    const DataLayout dataLayout(module);

    if (!op.getValue() && !op.getBody().empty())
    {
      if (auto yieldOp = mlir::dyn_cast<YieldOp>(op.getBody().front().getTerminator()))
      {
        // Global constants come from the module's ModuleSymbols: this pass
        // runs in parallel and must not look at the module's other ops.
        // Folding may change the ops it folds, so each is folded in a copy of
        // this pass's own, not in the copy the threads share.
        const auto* symbols =
          requireModuleSymbols(getCachedParentAnalysis<ModuleSymbols>(module), op);
        if (!symbols)
        {
          return signalPassFailure();
        }
        llvm::StringMap<mlir::OwningOpRef<GlobalConstantOp>> copies;
        const auto lookupGlobalConstant = [&](llvm::StringRef name) -> GlobalConstantOp
        {
          auto& copy = copies[name];
          if (!copy)
          {
            if (auto shared = symbols->lookupGlobalConstant(name))
            {
              copy = shared.clone();
            }
          }
          return copy.get();
        };
        if (const auto folded = foldConstantValue(lookupGlobalConstant, yieldOp.getOperand(), dataLayout))
        {
          op.setValueAttr(folded);
        }
      }
      op.getBody().getBlocks().clear();
    }
    else if (!op.getBody().empty())
    {
      op.getBody().getBlocks().clear();
    }

    const auto name = op.getName();
    if (name.empty() || name == "_" || op->hasAttr("go.no_debug") || !op.getValue())
    {
      return;
    }

    const auto locSubprogram =
      op->getParentOp()->getLoc()->findInstanceOf<FusedLocWith<LLVM::DISubprogramAttr>>();
    const auto loc = op->getLoc()->findInstanceOf<FileLineColLoc>();
    if (!locSubprogram || !loc)
    {
      return;
    }

    const auto runtimeTypes = RuntimeTypeLookUp(module);

    const auto path = std::filesystem::path(loc.getFilename().str());
    const auto diFile = LLVM::DIFileAttr::get(
      context, path.filename().generic_string(), path.parent_path().generic_string());

    LLVM::DIScopeAttr scope = locSubprogram.getMetadata();
    if (const auto locScope = op->getLoc()->findInstanceOf<FusedLocWith<mlir::go::ScopeAttr>>())
    {
      scope = resolveLexicalScope(locScope.getMetadata(), locSubprogram.getMetadata(), diFile);
    }

    mlir::Type diSourceType = op.getConstType();
    if (op->hasAttr("go.unsigned") && mlir::isa<UntypedType>(diSourceType))
    {
      diSourceType = mlir::go::IntegerType::get(context, mlir::go::IntegerType::Unsigned, 64);
    }

    const auto baseDIType =
      getDITypeAttr(context, diSourceType, diFile, loc.getLine(), scope, dataLayout, runtimeTypes);
    const auto constDIType = getConstDITypeAttr(context, baseDIType);
    if (!constDIType)
    {
      return;
    }

    const auto diLocalVarAttr = LLVM::DILocalVariableAttr::get(
      scope,
      name,
      diFile,
      loc.getLine(),
      /*arg=*/0,
      /*alignInBits=*/0,
      constDIType,
      mlir::LLVM::DIFlags::Zero);

    // Ensure the lexical DIScopeAttr is fused so the lowered llvm.intr.dbg.value
    // carries a matching DILocation scope.
    mlir::Location baseLoc = op.getLoc();
    if (!baseLoc->findInstanceOf<FusedLocWith<LLVM::DIScopeAttr>>())
    {
      baseLoc = FusedLoc::get(context, { baseLoc }, scope);
    }
    op->setLoc(FusedLoc::get(context, { baseLoc }, diLocalVarAttr));
  }
};

} // namespace
} // namespace mlir::go
