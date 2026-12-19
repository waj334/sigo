#include "Go-c/mlir/Passes.h"

#include <llvm/Target/TargetMachine.h>
#include <mlir/CAPI/IR.h>
#include <mlir/CAPI/Pass.h>
#include <mlir/CAPI/Support.h>

#include "Go/Transforms/Passes.h"

using namespace mlir::go;
#include "Go/Transforms/Passes.capi.cpp.inc"

extern "C" void mlirGoEnableTargetSectionGC(void *targetMachine) {
  auto *tm = reinterpret_cast<llvm::TargetMachine *>(targetMachine);
  if (tm) {
    tm->Options.FunctionSections = true;
    tm->Options.DataSections = true;
    // Mark the symbols whose addresses are significant, so the linker's
    // --icf=safe may fold identical sections that no one compares by address.
    tm->Options.EmitAddrsig = true;
  }
}
