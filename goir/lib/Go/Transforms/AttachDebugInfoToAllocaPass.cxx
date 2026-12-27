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
#define GEN_PASS_DEF_ATTACHDEBUGINFOTOALLOCAPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

struct AttachDebugInfoToAllocaPass final
  : ::mlir::go::impl::AttachDebugInfoToAllocaPassBase<AttachDebugInfoToAllocaPass>
  , BaseAttachDebugInfoPass
{
  using AttachDebugInfoToAllocaPassBase<
    AttachDebugInfoToAllocaPass>::AttachDebugInfoToAllocaPassBase;

  void runOnOperation() override
  {
    const auto context = &this->getContext();
    auto op = this->getOperation();
    const auto module = getOperation()->getParentOfType<mlir::ModuleOp>();

    const auto runtimeTypes = RuntimeTypeLookUp(module);
    const DataLayout dataLayout(module);

    const auto name = op.getVarName();

    // Get the allocated type that the debug information will be associated
    // with.
    const Type elementType = mlir::cast<TypeAttr>(op->getAttr("element")).getValue();

    // Not all allocs have debug information associated with them. Process
    // only the ones that do.
    if (name && !name->empty())
    {
      const auto locSubprogram =
        op->getParentOp()->getLoc()->findInstanceOf<FusedLocWith<LLVM::DISubprogramAttr>>();
      if (!locSubprogram)
        return;

      const auto loc = op->getLoc()->findInstanceOf<FileLineColLoc>();
      const auto path = std::filesystem::path(loc.getFilename().str());
      const auto diFile =
        LLVM::DIFileAttr::get(context, path.filename().string(), path.parent_path().string());

      // Apply scoping information if present.
      mlir::LLVM::DIScopeAttr scope = locSubprogram.getMetadata();
      if (const auto locScope = op->getLoc()->findInstanceOf<FusedLocWith<mlir::go::ScopeAttr>>())
      {
        scope = resolveLexicalScope(locScope.getMetadata(), locSubprogram.getMetadata(), diFile);
      }

      const LLVM::DITypeAttr diType =
        getDITypeAttr(context, elementType, diFile, loc.getLine(), scope, dataLayout, runtimeTypes);

      if (!diType)
        return;

      const auto diLocalVarAttr = LLVM::DILocalVariableAttr::get(
        scope,
        *name,
        diFile,
        loc.getLine(),                  // LINE
        0,                              // ARG,
        dataLayout.getStackAlignment(), // ALIGN
        diType,
        mlir::LLVM::DIFlags::Zero);

      // Ensure the lexical DIScopeAttr is fused so the lowered
      // llvm.intr.dbg.declare carries a matching DILocation scope (including
      // when inlined inside a CallSiteLoc).
      mlir::Location baseLoc = op.getLoc();
      if (!baseLoc->findInstanceOf<FusedLocWith<LLVM::DIScopeAttr>>())
      {
        baseLoc = FusedLoc::get(context, { baseLoc }, scope);
      }

      // Attach the debug information to the operation. The LLVM lowering pass
      // will actually create the required operations.
      op->setLoc(FusedLoc::get(context, { baseLoc }, diLocalVarAttr));
    }
  }
};

} // namespace

} // namespace mlir::go