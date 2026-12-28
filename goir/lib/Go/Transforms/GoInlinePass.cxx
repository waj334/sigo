#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringSet.h>

#include <mlir/Dialect/LLVMIR/LLVMAttrs.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Dominance.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/Interfaces/DataLayoutInterfaces.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Transforms/InliningUtils.h>

#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_GOINLINEPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

struct OptConfig
{
  unsigned optLevel = 0;
  bool optimizeForSize = false;
  int baseBudget = 0;
};

OptConfig parseOptConfig(StringRef levelStr)
{
  const std::string lower = levelStr.trim().lower();
  if (lower == "z")
  {
    return { 2, true, 20 };
  }
  if (lower == "s")
  {
    return { 2, true, 32 };
  }
  if (lower == "1")
  {
    return { 1, false, 32 };
  }
  if (lower == "2")
  {
    return { 2, false, 60 };
  }
  if (lower == "3")
  {
    return { 3, false, 90 };
  }
  return { 0, false, 0 };
}

bool isWeakLinkage(FuncOp funcOp)
{
  const auto linkageAttr = funcOp->getAttrOfType<LLVM::LinkageAttr>("llvm.linkage");
  if (!linkageAttr)
  {
    return false;
  }
  switch (linkageAttr.getLinkage())
  {
    case LLVM::linkage::Linkage::Weak:
    case LLVM::linkage::Linkage::WeakODR:
    case LLVM::linkage::Linkage::ExternWeak:
    case LLVM::linkage::Linkage::Common:
      return true;
    default:
      return false;
  }
}

bool isInternalOrPrivateLinkage(FuncOp funcOp)
{
  const auto linkageAttr = funcOp->getAttrOfType<LLVM::LinkageAttr>("llvm.linkage");
  if (!linkageAttr)
  {
    return false;
  }
  switch (linkageAttr.getLinkage())
  {
    case LLVM::linkage::Linkage::Internal:
    case LLVM::linkage::Linkage::Private:
      return true;
    default:
      return false;
  }
}

bool isProtectedRuntimeCallee(StringRef name)
{
  if (name.starts_with("runtime.panic") || name.starts_with("runtime.defer"))
  {
    return true;
  }
  return name == "runtime.throw" || name == "runtime.abort" || name == "runtime.callerPC" ||
         name == "runtime.gopark" || name == "runtime.gosched" || name == "runtime.goexit" ||
         name == "runtime.morestack" || name == "runtime.yield" || name == "runtime.schedule" ||
         name == "setjmp" || name == "longjmp";
}

bool hasDebugSubprogram(FuncOp funcOp)
{
  return static_cast<bool>(
    funcOp.getLoc()->findInstanceOf<FusedLocWith<LLVM::DISubprogramAttr>>());
}

Location stripDebugAttrs(Location loc)
{
  if (auto callSite = mlir::dyn_cast<CallSiteLoc>(loc))
  {
    return stripDebugAttrs(callSite.getCaller());
  }
  if (auto nameLoc = mlir::dyn_cast<NameLoc>(loc))
  {
    return NameLoc::get(nameLoc.getName(), stripDebugAttrs(nameLoc.getChildLoc()));
  }
  if (auto fused = mlir::dyn_cast<FusedLoc>(loc))
  {
    if (fused.getLocations().empty())
    {
      return UnknownLoc::get(loc.getContext());
    }
    SmallVector<Location> stripped;
    stripped.reserve(fused.getLocations().size());
    for (Location inner : fused.getLocations())
    {
      stripped.push_back(stripDebugAttrs(inner));
    }
    Attribute meta = fused.getMetadata();
    if (mlir::isa_and_nonnull<LLVM::DIScopeAttr, LLVM::DILocalVariableAttr>(meta))
    {
      if (stripped.size() == 1)
      {
        return stripped.front();
      }
      return FusedLoc::get(loc.getContext(), stripped);
    }
    return FusedLoc::get(loc.getContext(), stripped, meta);
  }
  return loc;
}

/// Checks whether `val` traces locally to a concrete `MakeInterfaceOp`
/// (through `ChangeInterfaceOp` chains or a single-store local `AllocaOp`).
bool tracesToMakeInterface(Value val, unsigned depth = 0)
{
  if (!val || depth > 6)
  {
    return false;
  }
  Operation* def = val.getDefiningOp();
  if (!def)
  {
    return false;
  }
  if (mlir::isa<MakeInterfaceOp>(def))
  {
    return true;
  }
  if (auto changeOp = mlir::dyn_cast<ChangeInterfaceOp>(def))
  {
    return tracesToMakeInterface(changeOp.getValue(), depth + 1);
  }
  if (auto loadOp = mlir::dyn_cast<LoadOp>(def))
  {
    if (loadOp.getIsVolatile() || loadOp.getIsAtomic())
    {
      return false;
    }
    auto allocaOp = loadOp.getOperand().getDefiningOp<AllocaOp>();
    if (!allocaOp)
    {
      return false;
    }
    StoreOp singleStore;
    for (Operation* user : allocaOp->getUsers())
    {
      if (auto storeOp = mlir::dyn_cast<StoreOp>(user))
      {
        if (storeOp.getAddr() != allocaOp || singleStore)
        {
          return false;
        }
        singleStore = storeOp;
      }
      else if (!mlir::isa<LoadOp>(user))
      {
        return false;
      }
    }
    if (singleStore && singleStore->getBlock() == loadOp->getBlock() &&
        singleStore->isBeforeInBlock(loadOp))
    {
      return tracesToMakeInterface(singleStore.getValue(), depth + 1);
    }
  }
  return false;
}

/// Checks whether `val` traces locally to a statically known function symbol
/// (e.g. a closure struct constructed with `InsertOp(..., AddressOfOp/FunctionToPointerOp)`).
bool tracesToStaticFunc(Value val, unsigned depth = 0)
{
  if (!val || depth > 6)
  {
    return false;
  }
  Operation* def = val.getDefiningOp();
  if (!def)
  {
    return false;
  }
  if (mlir::isa<AddressOfOp, FunctionToPointerOp>(def))
  {
    return true;
  }
  if (auto bitcastOp = mlir::dyn_cast<BitcastOp>(def))
  {
    return tracesToStaticFunc(bitcastOp.getValue(), depth + 1);
  }
  if (auto insertOp = mlir::dyn_cast<InsertOp>(def))
  {
    return tracesToStaticFunc(insertOp.getValue(), depth + 1) ||
           tracesToStaticFunc(insertOp.getAggregate(), depth + 1);
  }
  return false;
}

bool isConstantValue(Value val)
{
  if (!val)
  {
    return false;
  }
  Operation* def = val.getDefiningOp();
  return def && mlir::isa<ConstantOp, LiteralOp, ZeroOp, NilOp>(def);
}

struct FuncSummary
{
  unsigned opCount = 0;
  unsigned blockCount = 0;
  unsigned inlineAsmCount = 0;
  unsigned allocaCount = 0;
  uint64_t nonParamAllocaBytes = 0;
  bool hasDeferOrRecover = false;
  bool hasPanic = false;
  bool hasRangeInit = false;
  bool hasReturn = false;
  bool hasNestedFunc = false;
  bool isInline = false;
  bool isNoInline = false;
  bool isInterrupt = false;
  bool isNoSplit = false;
  bool isNoWriteBarrier = false;
  bool isWeak = false;
  bool isInternal = false;
  StringRef section;
  uint64_t interfaceUseArgMask = 0;
  uint64_t indirectCallArgMask = 0;
  uint64_t constantFoldArgMask = 0;
};

void classifyArgUses(Value root, unsigned argIdx, FuncSummary& summary)
{
  if (argIdx >= 64)
  {
    return;
  }
  const uint64_t bit = 1ULL << argIdx;
  SmallVector<Value, 8> worklist{ root };
  SmallPtrSet<Value, 16> visited;
  visited.insert(root);

  while (!worklist.empty())
  {
    Value cur = worklist.pop_back_val();
    for (OpOperand& use : cur.getUses())
    {
      Operation* user = use.getOwner();
      if (auto icall = mlir::dyn_cast<InterfaceCallOp>(user))
      {
        if (use.get() == icall.getIface())
        {
          summary.interfaceUseArgMask |= bit;
        }
      }
      else if (mlir::isa<TypeAssertOp, ChangeInterfaceOp>(user))
      {
        summary.interfaceUseArgMask |= bit;
      }
      else if (auto goOp = mlir::dyn_cast<GoOp>(user))
      {
        if (goOp.getIfaceValue() && use.get() == goOp.getIfaceValue())
        {
          summary.interfaceUseArgMask |= bit;
        }
        else if (goOp.getCalleeValue() && use.get() == goOp.getCalleeValue())
        {
          summary.indirectCallArgMask |= bit;
        }
      }
      else if (auto deferOp = mlir::dyn_cast<DeferOp>(user))
      {
        if (deferOp.getIfaceValue() && use.get() == deferOp.getIfaceValue())
        {
          summary.interfaceUseArgMask |= bit;
        }
        else if (deferOp.getCalleeValue() && use.get() == deferOp.getCalleeValue())
        {
          summary.indirectCallArgMask |= bit;
        }
      }
      else if (auto callOp = mlir::dyn_cast<CallOp>(user))
      {
        if (callOp.getCalleeValue() && use.get() == callOp.getCalleeValue())
        {
          summary.indirectCallArgMask |= bit;
        }
      }
      else if (mlir::isa<CmpArrayOp, CmpIOp, CmpFOp, CmpCOp, CmpNilOp, CmpStringOp, CondBranchOp>(user))
      {
        summary.constantFoldArgMask |= bit;
      }
      else if (auto storeOp = mlir::dyn_cast<StoreOp>(user))
      {
        // Follow through a single-store parameter-spill alloca so arg uses
        // remain visible even when compiler/ssa spilled the parameter.
        if (use.get() == storeOp.getValue())
        {
          if (auto allocaOp = storeOp.getAddr().getDefiningOp<AllocaOp>())
          {
            if (allocaOp->hasAttr("prologueInit") && visited.insert(allocaOp.getResult()).second)
            {
              for (Operation* slotUser : allocaOp->getUsers())
              {
                if (auto loadOp = mlir::dyn_cast<LoadOp>(slotUser))
                {
                  if (visited.insert(loadOp.getResult()).second)
                  {
                    worklist.push_back(loadOp.getResult());
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

FuncSummary computeFuncSummary(FuncOp funcOp, const DataLayout& dataLayout)
{
  FuncSummary s;
  s.isInline = funcOp->hasAttr("inline");
  s.isNoInline = funcOp->hasAttr("noinline");
  s.isInterrupt = funcOp->hasAttr("interrupt");
  s.isNoSplit = funcOp->hasAttr("nosplit");
  s.isNoWriteBarrier = funcOp->hasAttr("nowritebarrier") || funcOp->hasAttr("nowritebarrierrec");
  s.isWeak = isWeakLinkage(funcOp);
  s.isInternal = isInternalOrPrivateLinkage(funcOp);
  if (auto secAttr = funcOp->getAttrOfType<StringAttr>("go.section"))
  {
    s.section = secAttr.getValue();
  }

  if (funcOp.isExternal() || funcOp.getBody().empty())
  {
    return s;
  }

  s.blockCount = funcOp.getBody().getBlocks().size();

  // Identify single-store prologue parameter spills so they don't inflate
  // op/alloca cost (they are promoted immediately upon inlining).
  SmallPtrSet<Operation*, 8> paramSpillOps;
  for (Operation& op : funcOp.getBody().front())
  {
    if (auto allocaOp = mlir::dyn_cast<AllocaOp>(&op))
    {
      if (allocaOp->hasAttr("prologueInit"))
      {
        StoreOp singleStore;
        bool simple = true;
        for (Operation* u : allocaOp->getUsers())
        {
          if (auto st = mlir::dyn_cast<StoreOp>(u))
          {
            if (st.getAddr() != allocaOp || st.getIsVolatile() || st.getIsAtomic() || singleStore)
            {
              simple = false;
              break;
            }
            singleStore = st;
          }
          else if (auto ld = mlir::dyn_cast<LoadOp>(u))
          {
            if (ld.getIsVolatile() || ld.getIsAtomic())
            {
              simple = false;
              break;
            }
          }
          else
          {
            simple = false;
            break;
          }
        }
        if (simple && singleStore)
        {
          paramSpillOps.insert(allocaOp);
          paramSpillOps.insert(singleStore);
          for (Operation* u : allocaOp->getUsers())
          {
            if (mlir::isa<LoadOp>(u))
            {
              paramSpillOps.insert(u);
            }
          }
        }
      }
    }
  }

  funcOp.getBody().walk(
    [&](Operation* op)
    {
      if (mlir::isa<FuncOp>(op))
      {
        s.hasNestedFunc = true;
        return;
      }
      if (mlir::isa<DeferOp, RunDefersOp, RecoverOp>(op))
      {
        s.hasDeferOrRecover = true;
      }
      else if (mlir::isa<PanicOp>(op))
      {
        s.hasPanic = true;
      }
      else if (mlir::isa<StringRangeOp, MapRangeOp>(op))
      {
        // StringRangeOp/MapRangeOp lowering places iterator init at the operand's
        // definition site; keep callees containing them out-of-line so init is
        // never hoisted outside an enclosing caller loop.
        s.hasRangeInit = true;
      }
      else if (mlir::isa<ReturnOp>(op))
      {
        s.hasReturn = true;
      }
      else if (auto builtin = mlir::dyn_cast<BuiltInCallOp>(op))
      {
        if (builtin.getCallee() == "recover")
        {
          s.hasDeferOrRecover = true;
        }
      }

      if (mlir::isa<InlineAsmOp>(op))
      {
        ++s.inlineAsmCount;
      }

      if (auto allocaOp = mlir::dyn_cast<AllocaOp>(op))
      {
        if (!paramSpillOps.contains(allocaOp))
        {
          ++s.allocaCount;
          if (!allocaOp.getHeap())
          {
            const auto sz = dataLayout.getTypeSize(allocaOp.getElement());
            if (!sz.isScalable())
            {
              const uint64_t count = std::max<int64_t>(1, allocaOp.getNumElements());
              const uint64_t bytes = sz.getFixedValue() * count;
              if (std::numeric_limits<uint64_t>::max() - s.nonParamAllocaBytes < bytes)
              {
                s.nonParamAllocaBytes = std::numeric_limits<uint64_t>::max();
              }
              else
              {
                s.nonParamAllocaBytes += bytes;
              }
            }
          }
        }
      }

      if (paramSpillOps.contains(op) ||
          mlir::isa<ConstantOp, LiteralOp, BranchOp, ReturnOp, ConstantDeclOp, DebugValueOp>(op))
      {
        return;
      }
      ++s.opCount;
    });

  Block& entry = funcOp.getBody().front();
  for (unsigned i = 0, e = entry.getNumArguments(); i < e && i < 64; ++i)
  {
    classifyArgUses(entry.getArgument(i), i, s);
  }

  return s;
}

/// Computes blocks inside natural CFG loops (blocks that can reach a back-edge
/// target dominating them).
DenseSet<Block*> computeLoopBlocks(FuncOp funcOp)
{
  DenseSet<Block*> loopBlocks;
  if (funcOp.getBody().getBlocks().size() <= 1)
  {
    // A single block can still self-loop via a branch to itself.
    Block& entry = funcOp.getBody().front();
    for (Block* succ : entry.getSuccessors())
    {
      if (succ == &entry)
      {
        loopBlocks.insert(&entry);
      }
    }
    return loopBlocks;
  }

  DominanceInfo domInfo(funcOp);
  for (Block& block : funcOp.getBody())
  {
    for (Block* succ : block.getSuccessors())
    {
      if (domInfo.dominates(succ, &block))
      {
        // Back-edge block -> succ: mark all blocks that can reach `block`
        // without passing through `succ`.
        loopBlocks.insert(succ);
        if (loopBlocks.insert(&block).second)
        {
          SmallVector<Block*, 8> worklist{ &block };
          while (!worklist.empty())
          {
            Block* cur = worklist.pop_back_val();
            for (Block* pred : cur->getPredecessors())
            {
              if (loopBlocks.insert(pred).second)
              {
                worklist.push_back(pred);
              }
            }
          }
        }
      }
    }
  }
  return loopBlocks;
}

/// Custom InlinerInterface that records the exact cloned blocks/operations
/// so GoInlinePass can run post-clone cleanup on only the newly inlined IR.
struct GoPassInlinerInterface final : public InlinerInterface
{
  using InlinerInterface::InlinerInterface;

  SmallVector<Operation*> clonedNonTerminators;
  SmallVector<AllocaOp> clonedAllocas;
  SmallVector<CallOp> clonedDirectCalls;
  SmallVector<Block*> clonedMultiBlocks;

  void processInlinedBlocks(iterator_range<Region::iterator> inlinedBlocks) override
  {
    unsigned numBlocks = 0;
    for (Block& block : inlinedBlocks)
    {
      ++numBlocks;
      // MLIR's inlineRegion always splices the first inlined block into
      // inlineBlock and deletes it; only subsequent blocks survive as distinct
      // blocks after inlineRegion returns.
      if (numBlocks > 1)
      {
        clonedMultiBlocks.push_back(&block);
      }
      for (Operation& op : block)
      {
        if (mlir::isa<ReturnOp>(&op))
        {
          continue;
        }
        clonedNonTerminators.push_back(&op);
        if (auto allocaOp = mlir::dyn_cast<AllocaOp>(&op))
        {
          clonedAllocas.push_back(allocaOp);
        }
        else if (auto callOp = mlir::dyn_cast<CallOp>(&op))
        {
          if (callOp.getCallee().has_value() && !callOp.getCalleeValue())
          {
            clonedDirectCalls.push_back(callOp);
          }
        }
      }
    }
  }
};

/// Promotes a cloned single-store AllocaOp (such as a callee parameter spill)
/// to its stored SSA value, emitting `go.dbg_value` to preserve parameter
/// DWARF debug metadata at the full `CallSiteLoc`.
bool tryPromoteClonedAlloca(
  AllocaOp allocaOp,
  FuncOp caller,
  bool callerHasDebug,
  std::optional<DominanceInfo>& domInfo)
{
  if (allocaOp.getHeap() || allocaOp.getNumElements() != 1)
  {
    return false;
  }

  StoreOp singleStore;
  SmallVector<LoadOp, 4> loads;
  for (Operation* user : allocaOp->getUsers())
  {
    if (auto storeOp = mlir::dyn_cast<StoreOp>(user))
    {
      if (storeOp.getAddr() != allocaOp || storeOp.getIsVolatile() || storeOp.getIsAtomic() ||
          storeOp.getValue() == allocaOp || singleStore)
      {
        return false;
      }
      if (storeOp.getValue().getType() != allocaOp.getElement())
      {
        return false;
      }
      singleStore = storeOp;
    }
    else if (auto loadOp = mlir::dyn_cast<LoadOp>(user))
    {
      if (loadOp.getOperand() != allocaOp || loadOp.getIsVolatile() || loadOp.getIsAtomic())
      {
        return false;
      }
      if (loadOp.getType() != allocaOp.getElement())
      {
        return false;
      }
      loads.push_back(loadOp);
    }
    else
    {
      // Address escapes (GEP, Bitcast, Call, MakeInterface, etc.) — keep alloca.
      return false;
    }
  }

  if (!singleStore)
  {
    return false;
  }

  // Verify the single store strictly dominates every load.
  for (LoadOp loadOp : loads)
  {
    if (loadOp->getBlock() == singleStore->getBlock())
    {
      if (!singleStore->isBeforeInBlock(loadOp))
      {
        return false;
      }
    }
    else
    {
      if (!domInfo.has_value())
      {
        domInfo.emplace(caller);
      }
      if (!domInfo->properlyDominates(singleStore->getBlock(), loadOp->getBlock()))
      {
        return false;
      }
    }
  }

  Value storedVal = singleStore.getValue();

  // Preserve the callee parameter's DWARF variable info (with full CallSiteLoc)
  // before erasing the parameter-spill slot.
  if (callerHasDebug &&
      allocaOp.getLoc()->findInstanceOf<FusedLocWith<LLVM::DILocalVariableAttr>>())
  {
    OpBuilder builder(singleStore);
    builder.setInsertionPointAfter(singleStore);
    DebugValueOp::create(builder, allocaOp.getLoc(), storedVal);
  }

  for (LoadOp loadOp : loads)
  {
    loadOp.replaceAllUsesWith(storedVal);
    loadOp.erase();
  }
  singleStore.erase();
  allocaOp.erase();
  return true;
}

/// Computes SCCs in bottom-up topological order (callees before callers) via
/// Tarjan's algorithm over indices [0, N).
SmallVector<SmallVector<unsigned>>
computeBottomUpSCCs(unsigned numNodes, ArrayRef<SmallVector<unsigned>> adj)
{
  SmallVector<int> index(numNodes, -1);
  SmallVector<int> lowlink(numNodes, 0);
  SmallVector<bool> onStack(numNodes, false);
  SmallVector<unsigned> stack;
  SmallVector<SmallVector<unsigned>> sccs;
  int currentIndex = 0;

  // Iterative Tarjan to avoid stack overflow on deep call graphs.
  struct Frame
  {
    unsigned v;
    unsigned nextEdge;
  };
  SmallVector<Frame> frames;

  for (unsigned start = 0; start < numNodes; ++start)
  {
    if (index[start] != -1)
    {
      continue;
    }
    index[start] = lowlink[start] = currentIndex++;
    stack.push_back(start);
    onStack[start] = true;
    frames.push_back({ start, 0 });

    while (!frames.empty())
    {
      Frame& top = frames.back();
      const unsigned v = top.v;
      if (top.nextEdge < adj[v].size())
      {
        const unsigned w = adj[v][top.nextEdge++];
        if (index[w] == -1)
        {
          index[w] = lowlink[w] = currentIndex++;
          stack.push_back(w);
          onStack[w] = true;
          frames.push_back({ w, 0 });
        }
        else if (onStack[w])
        {
          lowlink[v] = std::min(lowlink[v], index[w]);
        }
      }
      else
      {
        if (lowlink[v] == index[v])
        {
          SmallVector<unsigned> scc;
          while (true)
          {
            const unsigned w = stack.pop_back_val();
            onStack[w] = false;
            scc.push_back(w);
            if (w == v)
            {
              break;
            }
          }
          // Tarjan naturally emits sink SCCs (callees) first!
          sccs.push_back(std::move(scc));
        }
        frames.pop_back();
        if (!frames.empty())
        {
          const unsigned parent = frames.back().v;
          lowlink[parent] = std::min(lowlink[parent], lowlink[v]);
        }
      }
    }
  }

  return sccs;
}

struct GoInlinePass final : public impl::GoInlinePassBase<GoInlinePass>
{
  using GoInlinePassBase<GoInlinePass>::GoInlinePassBase;

  void runOnOperation() override
  {
    ModuleOp module = getOperation();

    std::string effectiveOptStr = this->optLevel;
    if (effectiveOptStr.empty())
    {
      if (auto attr = module->getAttrOfType<StringAttr>("go.opt_level"))
      {
        effectiveOptStr = attr.getValue().str();
      }
      else
      {
        effectiveOptStr = "0";
      }
    }
    const OptConfig optCfg = parseOptConfig(effectiveOptStr);
    const DataLayout dataLayout(module);

    // 1. Collect all defined go.func operations in deterministic module order.
    SmallVector<FuncOp> funcs;
    llvm::StringMap<unsigned> funcIndex;
    for (Operation& op : module.getBody()->getOperations())
    {
      if (auto funcOp = mlir::dyn_cast<FuncOp>(&op))
      {
        if (!funcOp.isExternal() && !funcOp.getBody().empty())
        {
          const unsigned idx = funcs.size();
          if (funcIndex.try_emplace(funcOp.getSymName(), idx).second)
          {
            funcs.push_back(funcOp);
          }
        }
      }
    }

    if (funcs.empty())
    {
      return;
    }

    // 2. Compute per-function summaries, direct call graph, call site counts,
    //    and address-taken symbol set.
    SmallVector<FuncSummary> summaries(funcs.size());
    SmallVector<SmallVector<unsigned>> callGraph(funcs.size());
    SmallVector<unsigned> callSiteCount(funcs.size(), 0);
    llvm::StringSet<> addressTaken;

    // Any SymbolRefAttr outside direct CallOp::callee (e.g. AddressOfOp, GoOp,
    // DeferOp, GlobalOp initializers, NamedType method tables) marks the target
    // as address-taken so single-caller heuristics don't assume it's dead after
    // inlining one direct call.
    module.walk(
      [&](Operation* op)
      {
        auto callOp = mlir::dyn_cast<CallOp>(op);
        for (NamedAttribute attr : op->getAttrs())
        {
          if (callOp && attr.getName() == "callee")
          {
            continue;
          }
          attr.getValue().walk(
            [&](FlatSymbolRefAttr sym)
            {
              addressTaken.insert(sym.getValue());
            });
        }
        // Also scan NamedType method tables on operand/result types.
        auto scanType = [&](Type t)
        {
          t.walk(
            [&](NamedType nt)
            {
              for (Attribute m : nt.getMethods())
              {
                if (auto sym = mlir::dyn_cast<FlatSymbolRefAttr>(m))
                {
                  addressTaken.insert(sym.getValue());
                }
              }
            });
        };
        for (Type t : op->getOperandTypes())
        {
          scanType(t);
        }
        for (Type t : op->getResultTypes())
        {
          scanType(t);
        }
      });

    for (unsigned i = 0; i < funcs.size(); ++i)
    {
      summaries[i] = computeFuncSummary(funcs[i], dataLayout);
      llvm::SmallDenseSet<unsigned, 8> seenCallees;
      funcs[i].getBody().walk(
        [&](CallOp callOp)
        {
          if (callOp.getCallee().has_value() && !callOp.getCalleeValue())
          {
            if (auto it = funcIndex.find(*callOp.getCallee()); it != funcIndex.end())
            {
              const unsigned calleeIdx = it->second;
              ++callSiteCount[calleeIdx];
              if (seenCallees.insert(calleeIdx).second)
              {
                callGraph[i].push_back(calleeIdx);
              }
            }
          }
        });
    }

    // 3. Compute bottom-up SCC order (callees before callers).
    const auto sccs = computeBottomUpSCCs(funcs.size(), callGraph);
    SmallVector<unsigned> sccOf(funcs.size(), 0);
    for (unsigned sccId = 0; sccId < sccs.size(); ++sccId)
    {
      for (unsigned node : sccs[sccId])
      {
        sccOf[node] = sccId;
      }
    }

    const InlinerInterface::CloneCallbackTy cloneCallback =
      [](OpBuilder&,
         Region* src,
         Block* inlineBlock,
         Block* postInsertBlock,
         IRMapping& mapper,
         bool shouldCloneInlinedRegion)
    {
      Region* insertRegion = inlineBlock->getParent();
      if (shouldCloneInlinedRegion)
      {
        src->cloneInto(insertRegion, postInsertBlock->getIterator(), mapper);
      }
      else
      {
        insertRegion->getBlocks().splice(
          postInsertBlock->getIterator(), src->getBlocks(), src->begin(), src->end());
      }
    };

    // 4. Process SCCs bottom-up.
    for (unsigned sccId = 0; sccId < sccs.size(); ++sccId)
    {
      for (unsigned callerIdx : sccs[sccId])
      {
        FuncOp caller = funcs[callerIdx];
        FuncSummary& callerSummary = summaries[callerIdx];
        const bool callerHasDebug = hasDebugSubprogram(caller);

        DenseSet<Block*> loopBlocks;
        bool loopBlocksComputed = false;

        struct WorkItem
        {
          CallOp callOp;
          unsigned depth;
        };
        SmallVector<WorkItem> worklist;
        caller.getBody().walk(
          [&](CallOp callOp)
          {
            if (callOp.getCallee().has_value() && !callOp.getCalleeValue())
            {
              worklist.push_back({ callOp, 0 });
            }
          });

        unsigned heuristicInlines = 0;
        size_t cursor = 0;
        while (cursor < worklist.size())
        {
          WorkItem item = worklist[cursor++];
          CallOp callOp = item.callOp;
          if (!callOp || !callOp->getParentOp())
          {
            continue;
          }
          if (item.depth >= this->maxInlineDepth)
          {
            continue;
          }
          if (!callOp.getCallee().has_value() || callOp.getCalleeValue())
          {
            continue;
          }
          const StringRef calleeName = *callOp.getCallee();
          auto it = funcIndex.find(calleeName);
          if (it == funcIndex.end())
          {
            continue;
          }
          const unsigned calleeIdx = it->second;

          // Never inline self or intra-SCC recursive calls (guarantees termination).
          if (calleeIdx == callerIdx || sccOf[calleeIdx] == sccId)
          {
            continue;
          }

          FuncOp callee = funcs[calleeIdx];
          const FuncSummary& calleeSummary = summaries[calleeIdx];

          // --- Hard safety checks ---
          if (callee.isExternal() || callee.getBody().empty())
          {
            continue;
          }
          if (calleeSummary.isNoInline)
          {
            continue;
          }
          if (calleeSummary.isWeak || calleeSummary.isInterrupt || calleeSummary.hasDeferOrRecover ||
              calleeSummary.hasPanic || calleeSummary.hasRangeInit || !calleeSummary.hasReturn ||
              calleeSummary.hasNestedFunc)
          {
            continue;
          }
          if (calleeSummary.blockCount == 1 &&
              !mlir::isa<ReturnOp>(callee.getBody().front().getTerminator()))
          {
            continue;
          }
          if (isProtectedRuntimeCallee(calleeName))
          {
            continue;
          }
          if (!calleeSummary.section.empty() && calleeSummary.section != callerSummary.section)
          {
            continue;
          }
          if (callerSummary.isNoWriteBarrier && !calleeSummary.isNoWriteBarrier)
          {
            continue;
          }
          if (callerSummary.isNoSplit && !calleeSummary.isNoSplit)
          {
            continue;
          }

          // Exact operand and result signature verification (handles N+1 method receivers).
          Block& calleeEntry = callee.getBody().front();
          const auto callArgs = callOp.getCallOperands();
          if (callArgs.size() != calleeEntry.getNumArguments())
          {
            continue;
          }
          bool sigMatches = true;
          for (auto [arg, param] : llvm::zip(callArgs, calleeEntry.getArguments()))
          {
            if (arg.getType() != param.getType())
            {
              sigMatches = false;
              break;
            }
          }
          const auto calleeResultTypes = callee.getFunctionType().getResults();
          if (sigMatches && callOp.getNumResults() != calleeResultTypes.size())
          {
            sigMatches = false;
          }
          if (sigMatches)
          {
            for (auto [resT, calleeResT] : llvm::zip(callOp.getResultTypes(), calleeResultTypes))
            {
              if (resT != calleeResT)
              {
                sigMatches = false;
                break;
              }
            }
          }
          if (!sigMatches)
          {
            continue;
          }

          // --- Cost model & directive decision ---
          bool shouldInline = false;
          const bool isForcedInline = calleeSummary.isInline;

          if (isForcedInline)
          {
            shouldInline = true;
          }
          else if (optCfg.optLevel > 0 && heuristicInlines < this->maxInlinesPerFunc)
          {
            // Stack-frame safety for heuristic inlining on tight MCU goroutine stacks.
            if (calleeSummary.nonParamAllocaBytes > this->maxAllocaBytes)
            {
              continue;
            }
            if (calleeSummary.nonParamAllocaBytes > 0)
            {
              if (!loopBlocksComputed)
              {
                loopBlocks = computeLoopBlocks(caller);
                loopBlocksComputed = true;
              }
              if (loopBlocks.contains(callOp->getBlock()))
              {
                continue;
              }
            }

            if (callerSummary.opCount + calleeSummary.opCount > this->maxCallerOps)
            {
              continue;
            }

            int effectiveBudget = optCfg.baseBudget;

            // Single-caller internal function bonus (net zero/negative flash impact).
            if (calleeSummary.isInternal && !addressTaken.contains(calleeName) &&
                callSiteCount[calleeIdx] == 1)
            {
              effectiveBudget = std::max(effectiveBudget * 4, 160);
            }

            // Interface devirtualization bonus: caller passes locally known
            // concrete MakeInterfaceOp into a parameter callee dispatches or
            // type-asserts on.
            for (unsigned i = 0, e = std::min<unsigned>(callArgs.size(), 64); i < e; ++i)
            {
              if ((calleeSummary.interfaceUseArgMask & (1ULL << i)) &&
                  tracesToMakeInterface(callArgs[i]))
              {
                effectiveBudget += (optCfg.optimizeForSize ? 45 : 100);
                break;
              }
            }

            // Indirect closure/callback devirtualization bonus.
            for (unsigned i = 0, e = std::min<unsigned>(callArgs.size(), 64); i < e; ++i)
            {
              if ((calleeSummary.indirectCallArgMask & (1ULL << i)) &&
                  tracesToStaticFunc(callArgs[i]))
              {
                effectiveBudget += (optCfg.optimizeForSize ? 30 : 70);
                break;
              }
            }

            // Constant-argument branch-folding bonus.
            for (unsigned i = 0, e = std::min<unsigned>(callArgs.size(), 64); i < e; ++i)
            {
              if ((calleeSummary.constantFoldArgMask & (1ULL << i)) &&
                  isConstantValue(callArgs[i]))
              {
                effectiveBudget += 15;
                break;
              }
            }

            int cost = static_cast<int>(calleeSummary.opCount) +
                       static_cast<int>(calleeSummary.inlineAsmCount) * 8 +
                       static_cast<int>(calleeSummary.allocaCount) * 3;
            if (calleeSummary.blockCount > 6)
            {
              cost += static_cast<int>(calleeSummary.blockCount - 6) * 2;
            }

            shouldInline = (cost <= effectiveBudget);
          }

          if (!shouldInline)
          {
            continue;
          }

          // --- Perform inlining via mlir::inlineRegion ---
          const Location callOpLoc = callOp.getLoc();
          const bool calleeHasDebug = hasDebugSubprogram(callee);
          const bool callWasInLoop = loopBlocksComputed && loopBlocks.contains(callOp->getBlock());

          GoPassInlinerInterface inliner(&getContext());
          if (failed(mlir::inlineRegion(
                inliner,
                cloneCallback,
                &callee.getBody(),
                callOp,
                callArgs,
                callOp.getResults(),
                /*inlineLoc=*/callOpLoc,
                /*shouldCloneInlinedRegion=*/true)))
          {
            continue;
          }

          // --- Post-clone cleanup ---
          // 1. Strip callee-specific attributes from cloned AllocaOps so
          //    FuncPass/CallPass never confuse callee named returns with
          //    caller named returns.
          for (AllocaOp allocaOp : inliner.clonedAllocas)
          {
            allocaOp->removeAttr("go.named_return_index");
            allocaOp->removeAttr("isArgument");
          }

          // 2. Asymmetric debug-info fixups so LLVM's verifier always sees
          //    consistent subprogram/inlinedAt attachments (including any
          //    BranchOps created by handleTerminator in multi-block callees).
          if (!callerHasDebug)
          {
            for (Operation* op : inliner.clonedNonTerminators)
            {
              op->setLoc(stripDebugAttrs(op->getLoc()));
            }
            for (Block* block : inliner.clonedMultiBlocks)
            {
              if (Operation* term = block->getTerminator())
              {
                term->setLoc(stripDebugAttrs(term->getLoc()));
              }
            }
          }
          else if (!calleeHasDebug)
          {
            for (Operation* op : inliner.clonedNonTerminators)
            {
              op->setLoc(callOpLoc);
            }
            for (Block* block : inliner.clonedMultiBlocks)
            {
              if (Operation* term = block->getTerminator())
              {
                term->setLoc(callOpLoc);
              }
            }
          }

          // 3. Promote cloned single-store parameter-spill AllocaOps while
          //    emitting go.dbg_value to keep parameter DWARF info intact.
          std::optional<DominanceInfo> domInfo;
          for (AllocaOp allocaOp : inliner.clonedAllocas)
          {
            tryPromoteClonedAlloca(allocaOp, caller, callerHasDebug, domInfo);
          }

          // 4. Erase the original CallOp.
          callOp.erase();

          // 5. Update book-keeping & enqueue newly cloned direct calls.
          if (callSiteCount[calleeIdx] > 0)
          {
            --callSiteCount[calleeIdx];
          }
          callerSummary.opCount += calleeSummary.opCount;
          if (!isForcedInline)
          {
            ++heuristicInlines;
          }
          // Invalidate cached loop blocks if multi-block CFG changed.
          if (calleeSummary.blockCount > 1 || callWasInLoop)
          {
            loopBlocksComputed = false;
          }

          for (CallOp nestedCall : inliner.clonedDirectCalls)
          {
            worklist.push_back({ nestedCall, item.depth + 1 });
          }
        }

        // Refresh caller summary after all inlines into caller so callers
        // higher in the call graph see accurate opCount and arg-use masks!
        if (heuristicInlines > 0 || worklist.size() > 0)
        {
          summaries[callerIdx] = computeFuncSummary(caller, dataLayout);
        }
      }
    }
  }
};

} // namespace

} // namespace mlir::go
