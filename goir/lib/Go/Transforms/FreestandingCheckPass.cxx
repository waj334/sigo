#include <deque>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/StringMap.h>

#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/Diagnostics.h>

#include "Go/Transforms/Passes.h"
#include "Go/Transforms/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_FREESTANDINGCHECKPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

// A reference to a symbol: the op that names it and the symbol (function or
// global) whose body holds that op.
struct SymbolUse
{
  Operation* user;
  StringRef owner;
};

bool isRuntimeSymbol(StringRef name)
{
  return name.starts_with("runtime.") || name.starts_with("runtime/");
}

bool isAllowedExtern(StringRef name)
{
  return name == "memcpy" || name == "memmove" || name == "memset" ||
    name == "__sigo_memiszero" || name == "__sigo_memequal" || name.starts_with("llvm.");
}

bool isAllocator(StringRef name)
{
  return name == "malloc" || name == "calloc" || name == "realloc" || name == "free";
}

// Explains why sym may not appear in a freestanding build, or returns an
// empty string if it may.
std::string forbiddenReason(Operation* sym, StringRef name)
{
  if (auto funcOp = dyn_cast<LLVM::LLVMFuncOp>(sym))
  {
    if (name == "runtime.alloc" || name == "runtime.allocNoscan")
      return "heap allocation";
    if (isAllocator(name))
      return "call to the C allocator '" + name.str() + "'";
    if (funcOp.isExternal() && !isAllowedExtern(name))
      return "call to external function '" + name.str() + "'";
    return {};
  }

  if (auto globalOp = dyn_cast<LLVM::GlobalOp>(sym))
  {
    if (globalOp->hasAttr(kNeedsInitAttr))
      return "global '" + name.str() +
             "' needs package initialization, which never runs in a freestanding build";
    if (name.starts_with("type_"))
      return "type descriptor (interface conversion, type switch, or reflection)";
  }
  return {};
}

// Returns the source position in loc. Locations of globals and functions are
// fused with their debug-info metadata, which would otherwise be printed in
// full with the diagnostic.
Location sourceLoc(Location loc)
{
  if (auto fileLoc = loc->findInstanceOf<FileLineColLoc>())
    return fileLoc;
  return loc;
}

} // namespace

// FreestandingCheckPass runs after the closing SymbolDCE. Whatever survived is
// reachable from the built package's exports, so any runtime service left in
// the module is one the package really uses. Rather than name the runtime
// function that needs the service, each error points at the first call site
// outside package runtime that leads to it.
struct FreestandingCheckPass : impl::FreestandingCheckPassBase<FreestandingCheckPass>
{
  using FreestandingCheckPassBase::FreestandingCheckPassBase;

  void runOnOperation() final
  {
    ModuleOp module = getOperation();
    if (!isFreestanding(module))
      return;
    forbidden.clear();

    // Index every symbol reference by the symbol it names.
    llvm::StringMap<SmallVector<SymbolUse>> uses;
    for (Operation& top : module.getBody()->getOperations())
    {
      auto owner = top.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
      if (!owner)
        continue;
      top.walk(
        [&](Operation* op)
        {
          if (op == &top)
            return;
          for (NamedAttribute attr : op->getAttrs())
          {
            attr.getValue().walk(
              [&](SymbolRefAttr ref)
              {
                uses[ref.getRootReference().getValue()].push_back(
                  SymbolUse{ op, owner.getValue() });
              });
          }
        });
    }

    SmallVector<std::pair<Operation*, std::string>> found;
    for (Operation& top : module.getBody()->getOperations())
    {
      auto nameAttr = top.getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
      if (!nameAttr)
        continue;
      std::string reason = forbiddenReason(&top, nameAttr.getValue());

      // Hosts load only PrgCode and PrgData into target RAM. The descriptor
      // in DevDscr is read by the host from the file, so code that reads it
      // reads whatever is in RAM there.
      if (auto globalOp = dyn_cast<LLVM::GlobalOp>(top);
          globalOp && globalOp.getSection() == StringRef("DevDscr") && uses.count(nameAttr.getValue()))
      {
        reason = "'" + nameAttr.getValue().str() +
                 "' is in DevDscr, which hosts do not load into target RAM; use constants for "
                 "the values the code needs";
      }

      if (reason.empty())
        continue;
      forbidden.insert(nameAttr.getValue());
      found.emplace_back(&top, std::move(reason));
    }

    for (auto& [sym, reason] : found)
      report(*sym, SymbolTable::getSymbolName(sym).getValue(), reason, uses);

    if (!found.empty())
      signalPassFailure();
  }

  llvm::DenseSet<StringRef> forbidden;

  // Walks uses outward from name, through runtime functions only, and reports
  // at the first use outside package runtime.
  void report(
    Operation& sym,
    StringRef name,
    const std::string& reason,
    const llvm::StringMap<SmallVector<SymbolUse>>& uses)
  {
    llvm::DenseSet<StringRef> visited{ name };
    llvm::DenseMap<StringRef, StringRef> via;
    std::deque<StringRef> queue{ name };
    bool usedByForbidden = false;
    while (!queue.empty())
    {
      StringRef current = queue.front();
      queue.pop_front();
      auto it = uses.find(current);
      if (it == uses.end())
        continue;
      for (const SymbolUse& use : it->second)
      {
        // A use from another forbidden symbol is reported with that symbol.
        if (forbidden.contains(use.owner))
        {
          usedByForbidden = true;
          continue;
        }
        if (!isRuntimeSymbol(use.owner))
        {
          auto diag = mlir::emitError(sourceLoc(use.user->getLoc()), "freestanding build: ") << reason;
          if (current != name)
          {
            diag << ", reached through";
            for (StringRef step = current; step != name; step = via.lookup(step))
              diag << " '" << step << "'";
          }
          return;
        }
        if (visited.insert(use.owner).second)
        {
          via[use.owner] = current;
          queue.push_back(use.owner);
        }
      }
    }

    // Nothing outside package runtime leads here.
    if (!usedByForbidden)
      mlir::emitError(sourceLoc(sym.getLoc()), "freestanding build: ") << reason;
  }
};

} // namespace mlir::go
