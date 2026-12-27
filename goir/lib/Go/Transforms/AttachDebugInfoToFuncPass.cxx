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
#define GEN_PASS_DEF_ATTACHDEBUGINFOTOFUNCPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{
struct AttachDebugInfoToFuncPass final
  : ::mlir::go::impl::AttachDebugInfoToFuncPassBase<AttachDebugInfoToFuncPass>
  , BaseAttachDebugInfoPass
{
  using AttachDebugInfoToFuncPassBase<
    AttachDebugInfoToFuncPass>::AttachDebugInfoToFuncPassBase;

  void runOnOperation() override
  {
    const auto context = &this->getContext();
    auto op = this->getOperation();
    if (op.getBody().empty())
    {
      // Skip forward declared functions.
      return;
    }

    // Functions that should generate debug information have a compile unit
    // fused with its location.
    if (const auto fusedLocWithCompileUnit =
          op->getLoc()->findInstanceOf<mlir::FusedLocWith<LLVM::DICompileUnitAttr>>();
        fusedLocWithCompileUnit)
    {
      const auto compileUnitAttr = fusedLocWithCompileUnit.getMetadata();
      const auto funcNameAttr = op.getSymNameAttr();

      auto baseFuncName = funcNameAttr.strref();
      if (baseFuncName.contains("."))
      {
        // Extract the function's unqualified name.
        baseFuncName = baseFuncName.substr(baseFuncName.find_last_of(".") + 1);
      }
      auto baseFuncNameAttr = StringAttr::get(context, baseFuncName);

      const auto loc = op->getLoc()->findInstanceOf<FileLineColLoc>();
      const auto filePath = std::filesystem::path(loc.getFilename().str());
      const auto fileName = filePath.filename().generic_string();
      const auto fileDir = filePath.parent_path().generic_string();
      const auto fileAttr = LLVM::DIFileAttr::get(context, fileName, fileDir);
      const auto subprogramIdAttr = DistinctAttr::create(UnitAttr::get(context));
      const auto subroutineTypeAttr =
        LLVM::DISubroutineTypeAttr::get(context, llvm::dwarf::DW_CC_normal, {});
      const auto subprogramAttr = LLVM::DISubprogramAttr::get(
        context,
        subprogramIdAttr,
        compileUnitAttr,
        fileAttr,
        baseFuncNameAttr,
        funcNameAttr,
        fileAttr,
        /*line=*/loc.getLine(),
        /*scopeline=*/loc.getLine(),
        LLVM::DISubprogramFlags::Definition | LLVM::DISubprogramFlags::Optimized,
        subroutineTypeAttr,
        {},
        {});
      op->setLoc(FusedLoc::get(context, { op.getLoc() }, subprogramAttr));

      // Stamp every operation inside this function with its resolved LLVM
      // DIScopeAttr (DILexicalBlockAttr from go::ScopeAttr, or this function's
      // DISubprogramAttr) before inlining runs. When GoInlinePass clones ops
      // into a caller via CallSiteLoc(calleeOpLoc, callSiteLoc), MLIR's
      // DebugTranslation preserves this callee scope with `inlinedAt` pointing
      // to the caller, emitting valid DWARF DW_TAG_inlined_subroutine entries.
      const auto zeroLoc = FileLineColLoc::get(loc.getFilename(), 0, 0);
      op.getBody().walk(
        [&](Operation* childOp)
        {
          if (childOp->getLoc()->findInstanceOf<FusedLocWith<LLVM::DIScopeAttr>>())
          {
            return;
          }
          mlir::Location baseLoc = childOp->getLoc();
          if (mlir::isa<UnknownLoc>(baseLoc))
          {
            if (!mlir::isa<CallOp>(childOp))
            {
              return;
            }
            baseLoc = zeroLoc;
          }
          LLVM::DIScopeAttr scope = subprogramAttr;
          if (const auto locScope =
                baseLoc->findInstanceOf<FusedLocWith<mlir::go::ScopeAttr>>())
          {
            if (const auto lexicalScope =
                  resolveLexicalScope(locScope.getMetadata(), subprogramAttr, fileAttr))
            {
              scope = lexicalScope;
            }
          }
          childOp->setLoc(FusedLoc::get(context, { baseLoc }, scope));
        });
    }
  }
};

} // namespace

} // namespace mlir::go