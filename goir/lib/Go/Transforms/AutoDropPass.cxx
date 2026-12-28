#include "Go/Transforms/Passes.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>

#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"
#include "Go/Transforms/Util.h"

#include <vector>

namespace mlir::go
{
#define GEN_PASS_DEF_AUTODROPPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

bool isInternalSkipSymbol(StringRef sym)
{
  if (sym.starts_with("runtime.") || sym.starts_with("runtime/") ||
      sym.starts_with("internal/") || sym.starts_with("mem.") ||
      sym.starts_with("arena.") || sym.starts_with("sync.") ||
      sym.starts_with("syscall.") || sym.starts_with("unsafe.") ||
      sym.starts_with("testing.") || sym.starts_with("fmt.") ||
      sym.starts_with("errors.") || sym.starts_with("os.") ||
      sym.starts_with("io.") || sym.starts_with("reflect.") ||
      sym.starts_with("math.") || sym.starts_with("strconv.") ||
      sym.starts_with("strings.") || sym.starts_with("bytes.") ||
      sym.starts_with("unicode.") || sym.starts_with("sort."))
  {
    return true;
  }
  if (sym.contains(".$varinit.") || sym.ends_with("$shim") || sym.contains("$thunk"))
    return true;
  return false;
}

enum class DropState : uint8_t
{
  Uninit = 0,
  Live = 1,
  MovedOrFreed = 2,
  MaybeLive = 3,
};

DropState joinDropState(DropState a, DropState b)
{
  if (a == b)
    return a;
  if (a == DropState::MaybeLive || b == DropState::MaybeLive)
    return DropState::MaybeLive;
  // Uninit + MovedOrFreed -> neither needs dropping!
  if ((a == DropState::Uninit && b == DropState::MovedOrFreed) ||
      (b == DropState::Uninit && a == DropState::MovedOrFreed))
  {
    return DropState::MovedOrFreed;
  }
  // Live joined with Uninit or MovedOrFreed -> dynamically live on some paths.
  return DropState::MaybeLive;
}

// Peels casts/GEPs to find root alloca + whether access is whole-slot.
std::pair<Value, bool> resolveRootAlloca(Value ptr)
{
  bool wholeSlot = true;
  Value cur = ptr;
  llvm::DenseSet<Value> visited;
  while (cur && visited.insert(cur).second)
  {
    if (auto gep = cur.getDefiningOp<GetElementPointerOp>())
    {
      wholeSlot = false;
      cur = gep.getValue();
      continue;
    }
    if (auto cast = cur.getDefiningOp<BitcastOp>())
    {
      cur = cast.getValue();
      continue;
    }
    if (auto noEsc = cur.getDefiningOp<NoEscapeOp>())
    {
      cur = noEsc.getValue();
      continue;
    }
    break;
  }
  return { cur, wholeSlot };
}

struct DroppableSlot
{
  AllocaOp alloca;
  StringRef dropFn;
  bool needsDropFlag = false;
  AllocaOp flagAlloca; // created lazily if needsDropFlag == true
};

void emitDropCall(OpBuilder& builder, Location loc, Value slot, StringRef dropFn)
{
  CallOp::create(builder, loc, TypeRange{}, dropFn, ValueRange{ slot });
}

Value emitConstBool(OpBuilder& builder, Location loc, BooleanType boolType, bool val)
{
  return ConstantOp::create(
           builder, loc, boolType, builder.getBoolAttr(val), StringAttr())
    .getResult();
}

// Splits `curBlock` right before `insertBefore`, inserting:
//   %f = go.load %flagAlloca
//   go.cond_br %f, ^drop, ^cont
// ^drop:
//   go.call @dropFn(%slot)
//   go.br ^cont
// ^cont:
//   <insertBefore and remaining ops>
// Returns the continuation block (where `insertBefore` now lives).
Block* emitGuardedDrop(
  Operation* insertBefore,
  Location loc,
  Value slot,
  StringRef dropFn,
  Value flagAlloca,
  BooleanType boolType)
{
  Block* origBlock = insertBefore->getBlock();
  Block* contBlock = origBlock->splitBlock(insertBefore);

  Region* region = origBlock->getParent();
  Block* dropBlock = new Block();
  region->getBlocks().insert(contBlock->getIterator(), dropBlock);

  OpBuilder builder(insertBefore->getContext());

  // Branch from origBlock to dropBlock if flag is true, else contBlock.
  builder.setInsertionPointToEnd(origBlock);
  Value flagVal = LoadOp::create(builder, loc, boolType, flagAlloca, UnitAttr(), UnitAttr()).getResult();
  CondBranchOp::create(builder, loc, flagVal, ValueRange{}, ValueRange{}, dropBlock, contBlock);

  // Drop block calls dropFn(%slot), clears flag to false, then branches to contBlock.
  builder.setInsertionPointToStart(dropBlock);
  emitDropCall(builder, loc, slot, dropFn);
  Value falseVal = emitConstBool(builder, loc, boolType, false);
  StoreOp::create(builder, loc, falseVal, flagAlloca, UnitAttr(), UnitAttr());
  BranchOp::create(builder, loc, ValueRange{}, contBlock);

  return contBlock;
}

void processFunction(FuncOp fn)
{
  if (fn.isExternal() || fn.getBody().empty())
    return;

  // Collect slots explicitly handled by `defer` (e.g. `defer b.Free()`) so we
  // never emit a duplicate drop.
  llvm::DenseSet<Value> deferredSlots;
  fn.walk(
    [&](DeferOp deferOp)
    {
      for (Value opnd : deferOp.getCalleeOperands())
      {
        auto [root, _] = resolveRootAlloca(opnd);
        if (root)
          deferredSlots.insert(root);
      }
    });

  // Collect all local non-argument allocas tagged with go.drop_fn.
  std::vector<DroppableSlot> slots;
  llvm::DenseMap<Value, size_t> slotIndex;

  fn.walk(
    [&](AllocaOp alloca)
    {
      if (alloca->hasAttr("isArgument"))
        return;
      auto dropAttr = alloca->getAttrOfType<FlatSymbolRefAttr>("go.drop_fn");
      if (!dropAttr || dropAttr.getValue().empty())
        return;
      if (deferredSlots.contains(alloca.getResult()))
        return;

      size_t idx = slots.size();
      slotIndex[alloca.getResult()] = idx;
      slots.push_back(DroppableSlot{ alloca, dropAttr.getValue(), false, AllocaOp() });
    });

  if (slots.empty())
    return;

  // Hoist any droppable allocas located in non-entry blocks (e.g. loop bodies
  // or conditional blocks) to the entry block so they dominate all exit edges.
  Block& entryBlock = fn.front();
  for (DroppableSlot& s : slots)
  {
    if (s.alloca->getBlock() != &entryBlock)
      s.alloca->moveBefore(&entryBlock, entryBlock.begin());
  }

  const size_t numSlots = slots.size();
  using StateVec = SmallVector<DropState, 8>;

  llvm::DenseMap<Block*, StateVec> blockOut;
  for (Block& block : fn.getBody())
    blockOut[&block] = StateVec(numSlots, DropState::Uninit);

  // Compute forward fixed-point DropState across the CFG.
  auto computeBlockIn = [&](Block& block) -> StateVec
  {
    if (&block == &entryBlock)
      return StateVec(numSlots, DropState::Uninit);

    bool first = true;
    StateVec state(numSlots, DropState::Uninit);
    for (Block* pred : block.getPredecessors())
    {
      const StateVec& pOut = blockOut[pred];
      if (first)
      {
        state = pOut;
        first = false;
      }
      else
      {
        for (size_t i = 0; i < numSlots; ++i)
          state[i] = joinDropState(state[i], pOut[i]);
      }
    }
    return state;
  };

  auto stepOp = [&](Operation& op, StateVec& state)
  {
    if (auto store = mlir::dyn_cast<StoreOp>(&op))
    {
      auto [root, whole] = resolveRootAlloca(store.getAddr());
      if (whole)
      {
        if (auto it = slotIndex.find(root); it != slotIndex.end())
          state[it->second] = DropState::Live;
      }
    }
    else if (auto ownMove = mlir::dyn_cast<OwnMoveOp>(&op))
    {
      if (ownMove.getPlace())
      {
        auto [root, whole] = resolveRootAlloca(ownMove.getPlace());
        if (whole)
        {
          if (auto it = slotIndex.find(root); it != slotIndex.end())
            state[it->second] = DropState::MovedOrFreed;
        }
      }
    }
    else if (auto ownDrop = mlir::dyn_cast<OwnDropOp>(&op))
    {
      auto [root, whole] = resolveRootAlloca(ownDrop.getPlace());
      if (whole)
      {
        if (auto it = slotIndex.find(root); it != slotIndex.end())
          state[it->second] = DropState::MovedOrFreed;
      }
    }
  };

  bool changed = true;
  unsigned iter = 0;
  while (changed && iter < 32)
  {
    changed = false;
    ++iter;
    for (Block& block : fn.getBody())
    {
      StateVec state = computeBlockIn(block);
      for (Operation& op : block)
        stepOp(op, state);
      if (state != blockOut[&block])
      {
        blockOut[&block] = std::move(state);
        changed = true;
      }
    }
  }

  // Record all drop sites (overwriting stores and ReturnOps) before mutating IR.
  struct StoreDropSite
  {
    StoreOp store;
    size_t slotIdx;
    DropState stateBeforeStore;
  };
  struct ReturnDropSite
  {
    ReturnOp ret;
    SmallVector<std::pair<size_t, DropState>, 4> drops; // in LIFO order
  };

  SmallVector<StoreDropSite, 8> storeDropSites;
  SmallVector<ReturnDropSite, 4> returnDropSites;

  for (Block& block : fn.getBody())
  {
    StateVec state = computeBlockIn(block);
    for (Operation& op : block)
    {
      if (auto store = mlir::dyn_cast<StoreOp>(&op))
      {
        auto [root, whole] = resolveRootAlloca(store.getAddr());
        if (whole)
        {
          if (auto it = slotIndex.find(root); it != slotIndex.end())
          {
            DropState prev = state[it->second];
            if (prev == DropState::Live || prev == DropState::MaybeLive)
            {
              storeDropSites.push_back({ store, it->second, prev });
              if (prev == DropState::MaybeLive)
                slots[it->second].needsDropFlag = true;
            }
          }
        }
      }
      else if (auto ret = mlir::dyn_cast<ReturnOp>(&op))
      {
        ReturnDropSite site{ ret, {} };
        // Reverse declaration order (LIFO).
        for (size_t rev = numSlots; rev > 0; --rev)
        {
          size_t idx = rev - 1;
          DropState st = state[idx];
          if (st == DropState::Live || st == DropState::MaybeLive)
          {
            site.drops.emplace_back(idx, st);
            if (st == DropState::MaybeLive)
              slots[idx].needsDropFlag = true;
          }
        }
        if (!site.drops.empty())
          returnDropSites.push_back(std::move(site));
      }

      stepOp(op, state);
    }
  }

  if (storeDropSites.empty() && returnDropSites.empty())
    return;

  MLIRContext* ctx = fn.getContext();
  OpBuilder builder(ctx);
  auto boolType = BooleanType::get(ctx);
  auto boolPtrType = PointerType::get(ctx, boolType);

  // Materialize stack drop flags (initialized to false in entry block) and
  // update them at every whole-slot Store / OwnMove / OwnDrop for flagged slots.
  bool anyFlags = false;
  for (DroppableSlot& s : slots)
  {
    if (!s.needsDropFlag)
      continue;
    anyFlags = true;
    builder.setInsertionPointToStart(&entryBlock);
    Location loc = s.alloca.getLoc();
    s.flagAlloca = AllocaOp::create(
      builder, loc, boolPtrType, boolType, 1, UnitAttr(), StringAttr());
    Value falseVal = emitConstBool(builder, loc, boolType, false);
    StoreOp::create(builder, loc, falseVal, s.flagAlloca.getResult(), UnitAttr(), UnitAttr());
  }

  if (anyFlags)
  {
    // Collect update sites first so we don't mutate while iterating.
    SmallVector<std::pair<Operation*, std::pair<size_t, bool>>, 16> flagUpdates;
    fn.walk(
      [&](Operation* op)
      {
        if (auto store = mlir::dyn_cast<StoreOp>(op))
        {
          auto [root, whole] = resolveRootAlloca(store.getAddr());
          if (whole)
          {
            if (auto it = slotIndex.find(root); it != slotIndex.end() && slots[it->second].needsDropFlag)
              flagUpdates.push_back({ op, { it->second, true } });
          }
        }
        else if (auto ownMove = mlir::dyn_cast<OwnMoveOp>(op))
        {
          if (ownMove.getPlace())
          {
            auto [root, whole] = resolveRootAlloca(ownMove.getPlace());
            if (whole)
            {
              if (auto it = slotIndex.find(root); it != slotIndex.end() && slots[it->second].needsDropFlag)
                flagUpdates.push_back({ op, { it->second, false } });
            }
          }
        }
        else if (auto ownDrop = mlir::dyn_cast<OwnDropOp>(op))
        {
          auto [root, whole] = resolveRootAlloca(ownDrop.getPlace());
          if (whole)
          {
            if (auto it = slotIndex.find(root); it != slotIndex.end() && slots[it->second].needsDropFlag)
              flagUpdates.push_back({ op, { it->second, false } });
          }
        }
      });

    for (auto& [op, info] : flagUpdates)
    {
      builder.setInsertionPointAfter(op);
      Value flagVal = emitConstBool(builder, op->getLoc(), boolType, info.second);
      StoreOp::create(
        builder, op->getLoc(), flagVal, slots[info.first].flagAlloca.getResult(), UnitAttr(), UnitAttr());
    }
  }

  // Emit drops before overwriting stores (e.g. loop re-entry / reassignment).
  for (StoreDropSite& site : storeDropSites)
  {
    DroppableSlot& s = slots[site.slotIdx];
    Location loc = site.store.getLoc();
    if (site.stateBeforeStore == DropState::Live)
    {
      builder.setInsertionPoint(site.store);
      emitDropCall(builder, loc, s.alloca.getResult(), s.dropFn);
    }
    else
    {
      emitGuardedDrop(
        site.store, loc, s.alloca.getResult(), s.dropFn, s.flagAlloca.getResult(), boolType);
    }
  }

  // Emit LIFO drops before every ReturnOp.
  for (ReturnDropSite& site : returnDropSites)
  {
    Location loc = site.ret.getLoc();
    for (auto [idx, st] : site.drops)
    {
      DroppableSlot& s = slots[idx];
      if (st == DropState::Live)
      {
        builder.setInsertionPoint(site.ret);
        emitDropCall(builder, loc, s.alloca.getResult(), s.dropFn);
      }
      else
      {
        emitGuardedDrop(
          site.ret, loc, s.alloca.getResult(), s.dropFn, s.flagAlloca.getResult(), boolType);
      }
    }
  }
}

} // namespace

struct AutoDropPass : impl::AutoDropPassBase<AutoDropPass>
{
  using AutoDropPassBase::AutoDropPassBase;

  void runOnOperation() final
  {
    ModuleOp module = getOperation();

    StringRef safetyMode = "off";
    if (auto modeAttr = module->getAttrOfType<StringAttr>(kSafetyAttr))
      safetyMode = modeAttr.getValue();
    const bool checkAll = (safetyMode == "check" || safetyMode == "strict");

    for (Operation& op : module.getBody()->getOperations())
    {
      auto fn = mlir::dyn_cast<FuncOp>(&op);
      if (!fn || fn.isExternal() || fn.getBody().empty())
        continue;
      if (isInternalSkipSymbol(fn.getSymName()))
        continue;
      if (fn->hasAttr("go.trusted"))
        continue;
      if (fn->hasAttr("go.safe") || checkAll)
        processFunction(fn);
    }
  }
};

} // namespace mlir::go
