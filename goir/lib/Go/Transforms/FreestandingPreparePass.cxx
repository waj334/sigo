#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/StringSet.h>

#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_FREESTANDINGPREPAREPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

// Runtime helpers that only report a failed check. In a freestanding build a
// call to one of them becomes a trap.
constexpr llvm::StringLiteral kPanicHelpers[] = {
  "runtime.panicdivide", "runtime.panicindex",        "runtime.panicmem",
  "runtime.panicshift",  "runtime.panicslice",        "runtime.panicSliceConvert",
};

bool isPanicHelper(StringRef callee)
{
  return llvm::is_contained(kPanicHelpers, callee);
}

// Returns the global that addr points into, looking through GEPs and bitcasts.
StringRef storedGlobal(Value addr)
{
  while (Operation* defOp = addr.getDefiningOp())
  {
    if (auto addressOf = dyn_cast<AddressOfOp>(defOp))
      return addressOf.getSymbol();
    if (auto gep = dyn_cast<GetElementPointerOp>(defOp))
    {
      addr = gep.getValue();
      continue;
    }
    if (auto bitcast = dyn_cast<BitcastOp>(defOp))
    {
      addr = bitcast.getValue();
      continue;
    }
    break;
  }
  return {};
}

// Erases ops that only computed operands of something already erased.
// MakeInterfaceOp is not marked pure but has no effect a dead result needs.
void eraseDeadDefs(llvm::SetVector<Operation*>& worklist)
{
  while (!worklist.empty())
  {
    Operation* op = worklist.pop_back_val();
    if (!op->use_empty())
      continue;
    if (!isOpTriviallyDead(op) && !isa<MakeInterfaceOp>(op))
      continue;
    for (Value operand : op->getOperands())
    {
      if (Operation* defOp = operand.getDefiningOp())
        worklist.insert(defOp);
    }
    op->erase();
  }
}

void collectOperandDefs(Operation* op, llvm::SetVector<Operation*>& worklist)
{
  for (Value operand : op->getOperands())
  {
    if (Operation* defOp = operand.getDefiningOp())
      worklist.insert(defOp);
  }
}

} // namespace

// FreestandingPreparePass runs first in a freestanding build, before any
// pass that could pull runtime services in:
//  - Package initializers are erased: they never run. Globals that a
//    compiler-generated $varinit function stored to are marked go.needsInit.
//  - go.panic becomes a trap, and its operand is dropped before
//    HeapEscapePass sees it escape into the panic.
//  - Calls to the runtime's check-failure helpers become traps.
struct FreestandingPreparePass : impl::FreestandingPreparePassBase<FreestandingPreparePass>
{
  using FreestandingPreparePassBase::FreestandingPreparePassBase;

  void getDependentDialects(DialectRegistry& registry) const override
  {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() final
  {
    ModuleOp module = getOperation();
    if (!isFreestanding(module))
      return;

    MLIRContext* context = &getContext();

    // Erase package initializers, marking the globals $varinit functions set.
    llvm::StringSet<> needsInit;
    SmallVector<FuncOp> initializers;
    for (auto funcOp : module.getOps<FuncOp>())
    {
      if (!funcOp->hasAttr("package_initializer"))
        continue;
      initializers.push_back(funcOp);
      if (!funcOp.getSymName().contains("$varinit"))
        continue;
      funcOp.walk(
        [&](StoreOp storeOp)
        {
          if (StringRef sym = storedGlobal(storeOp.getAddr()); !sym.empty())
            needsInit.insert(sym);
        });
    }
    for (FuncOp funcOp : initializers)
      funcOp.erase();

    for (auto globalOp : module.getOps<GlobalOp>())
    {
      if (needsInit.contains(globalOp.getSymName()))
        globalOp->setAttr(kNeedsInitAttr, UnitAttr::get(context));
    }

    // Panics and check-failure helper calls become traps.
    llvm::SetVector<Operation*> deadDefs;
    SmallVector<Operation*> traps;
    module.walk(
      [&](Operation* op)
      {
        if (isa<PanicOp>(op))
        {
          traps.push_back(op);
        }
        else if (auto callOp = dyn_cast<CallOp>(op))
        {
          if (auto callee = callOp.getCallee(); callee && isPanicHelper(*callee))
            traps.push_back(op);
        }
      });

    OpBuilder builder(context);
    for (Operation* op : traps)
    {
      builder.setInsertionPoint(op);
      LLVM::Trap::create(builder, op->getLoc());
      if (isa<PanicOp>(op))
        LLVM::UnreachableOp::create(builder, op->getLoc());
      collectOperandDefs(op, deadDefs);
      op->dropAllReferences();
      op->erase();
    }
    eraseDeadDefs(deadDefs);
  }
};

} // namespace mlir::go
