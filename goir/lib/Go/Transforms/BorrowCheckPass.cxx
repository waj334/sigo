#include "Go/Transforms/Passes.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallBitVector.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Operation.h>

#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"
#include "Go/Transforms/Util.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace mlir::go
{
#define GEN_PASS_DEF_BORROWCHECKPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

Location cleanLoc(Location loc)
{
  if (auto fileLoc = loc->findInstanceOf<FileLineColLoc>())
    return fileLoc;
  return loc;
}

StringRef baseSymbolName(StringRef sym)
{
  if (auto pos = sym.find("$instance_"); pos != StringRef::npos)
    return sym.substr(0, pos);
  return sym;
}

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

bool isBorrowHandleType(Type t)
{
  if (!t)
    return false;
  if (auto namedT = mlir::dyn_cast<NamedType>(t))
  {
    const StringRef name = namedT.getName();
    return name.starts_with("mem.Ref[") || name.starts_with("mem.Mut[") ||
           name.starts_with("mem.RefSlice[") || name.starts_with("mem.MutSlice[");
  }
  return false;
}

bool isReadOnlyBorrowType(Type t)
{
  if (!t)
    return false;
  if (auto namedT = mlir::dyn_cast<NamedType>(t))
  {
    const StringRef name = namedT.getName();
    return name.starts_with("mem.Ref[") || name.starts_with("mem.RefSlice[");
  }
  return false;
}

bool isTrustedBridgeSymbol(StringRef sym)
{
  const StringRef base = baseSymbolName(sym);
  return base == "mem.UnsafeRawPtr" || base == "mem.UnsafeRawMutPtr" ||
         base == "mem.UnsafeRawSlice" || base == "mem.UnsafeRawMutSlice" ||
         base == "mem.UnsafeRawSlicePtr" || base == "mem.UnsafeRawMutSlicePtr" ||
         base == "mem.UnsafeFromRawSlice" || base == "mem.UnsafeFromRawMutSlice";
}

bool isReadOnlyMemAccessor(StringRef sym)
{
  const StringRef base = baseSymbolName(sym);
  return base == "mem.Ref.Load" || base == "mem.Ref.Ptr" || base == "mem.Ref.IsNil" ||
         base == "mem.RefSlice.Len" || base == "mem.RefSlice.IsNil" ||
         base == "mem.RefSlice.At" || base == "mem.RefSlice.BorrowAt" ||
         base == "mem.RefSlice.Sub" || base == "mem.RefSlice.From" || base == "mem.RefSlice.To" ||
         base == "mem.Mut.Load" || base == "mem.Mut.Ptr" ||
         base == "mem.Mut.IsNil" || base == "mem.Mut.Ref" || base == "mem.Mut.Reborrow" ||
         base == "mem.MutSlice.Len" || base == "mem.MutSlice.IsNil" ||
         base == "mem.MutSlice.At" || base == "mem.MutSlice.BorrowAt" ||
         base == "mem.MutSlice.Ref" || base == "mem.MutSlice.Reborrow" ||
         base == "mem.MutSlice.Sub" || base == "mem.MutSlice.From" || base == "mem.MutSlice.To" ||
         base == "mem.MutSlice.SplitAt" ||
         base == "mem.Box.Ref" || base == "mem.Box.Get" || base == "mem.Box.Value" ||
         base == "mem.Box.IsNil" || base == "mem.Slice.Ref" || base == "mem.Slice.Len" ||
         base == "mem.Slice.Cap" || base == "mem.Slice.IsNil" || base == "mem.Slice.Get" ||
         base == "mem.Slice.View" || base == "mem.Slice.SubView" || base == "mem.Slice.Clone" ||
         base == "mem.Map.Get" || base == "mem.Map.Lookup" || base == "mem.Map.Len" ||
         base == "mem.Map.IsNil" || base == "mem.Chan.Len" || base == "mem.Chan.Cap" ||
         base == "mem.Chan.IsNil" || base == "arena.Arena.Used" || base == "arena.Arena.Cap";
}

bool isMutatingMemMethod(StringRef sym)
{
  const StringRef base = baseSymbolName(sym);
  return base == "mem.Box.Mut" || base == "mem.Box.Set" || base == "mem.Box.Free" ||
         base == "mem.Slice.Mut" || base == "mem.Slice.Append" || base == "mem.Slice.Resize" ||
         base == "mem.Slice.SetLen" || base == "mem.Slice.Reset" || base == "mem.Slice.Set" ||
         base == "mem.Slice.Free" || base == "mem.Map.Set" || base == "mem.Map.Delete" ||
         base == "mem.Map.Clear" || base == "mem.Map.Free" || base == "mem.Chan.Send" ||
         base == "mem.Chan.Close" || base == "mem.Chan.Free" ||
         base == "mem.Mut.Set" || base == "mem.MutSlice.Set" ||
         base == "mem.MutSlice.Clear" || base == "mem.MutSlice.Fill" ||
         base == "mem.MutSlice.CopyFrom" || base == "mem.Replace" ||
         base == "mem.CopySlice" || base == "mem.ClearSlice" ||
         base == "arena.Arena.Reset" || base == "arena.Arena.Free";
}

std::string placeDisplayName(Value root)
{
  if (!root)
    return "<value>";
  if (auto alloca = root.getDefiningOp<AllocaOp>())
  {
    if (auto name = alloca.getVarName(); name && !name->empty())
      return name->str();
  }
  if (auto addrOf = root.getDefiningOp<AddressOfOp>())
  {
    return addrOf.getSymbol().str();
  }
  if (auto arg = mlir::dyn_cast<BlockArgument>(root))
  {
    return "param#" + std::to_string(arg.getArgNumber());
  }
  return "<value>";
}

// ---------------------------------------------------------------------------
// Place representation (root + field path; -1 = dynamic index)
// ---------------------------------------------------------------------------

struct Place
{
  Value root;
  SmallVector<int64_t, 4> path;

  bool isValid() const { return static_cast<bool>(root); }

  bool operator==(const Place& other) const
  {
    return root == other.root && path == other.path;
  }
};

// Resolves a pointer SSA value back to its root (AllocaOp, BlockArgument,
// AddressOfOp, etc.) and collects struct field indices along GEP chains.
Place resolvePlace(Value ptr)
{
  Place result;
  if (!ptr)
    return result;

  SmallVector<int64_t, 8> reversedPath;
  Value cur = ptr;
  llvm::DenseSet<Value> visited;

  while (cur && visited.insert(cur).second)
  {
    if (auto gep = cur.getDefiningOp<GetElementPointerOp>())
    {
      const auto flags = gep.getIndexFlags();
      const auto consts = gep.getConstIndices();
      // Collect indices in reverse order (skip leading index 0 which is base deref).
      SmallVector<int64_t, 4> stepIndices;
      size_t constIdx = 0;
      for (size_t i = 0; i < flags.size(); ++i)
      {
        int64_t idxVal = -1;
        if (!flags[i])
        {
          if (constIdx < consts.size())
            idxVal = consts[constIdx++];
        }
        if (i == 0 && idxVal == 0)
          continue;
        stepIndices.push_back(idxVal);
      }
      for (auto it = stepIndices.rbegin(); it != stepIndices.rend(); ++it)
        reversedPath.push_back(*it);
      cur = gep.getValue();
      continue;
    }
    if (auto cgep = cur.getDefiningOp<CByteGEPOp>())
    {
      reversedPath.push_back(-1);
      cur = cgep.getPtr();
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
    if (auto sliceAddr = cur.getDefiningOp<SliceAddrOp>())
    {
      reversedPath.push_back(-1);
      cur = sliceAddr.getSlice();
      continue;
    }
    if (auto ownMove = cur.getDefiningOp<OwnMoveOp>())
    {
      if (ownMove.getPlace())
      {
        cur = ownMove.getPlace();
        continue;
      }
      cur = ownMove.getValue();
      continue;
    }
    if (auto ownBorrow = cur.getDefiningOp<OwnBorrowOp>())
    {
      cur = ownBorrow.getValue();
      continue;
    }
    if (auto ownReborrow = cur.getDefiningOp<OwnReborrowOp>())
    {
      cur = ownReborrow.getValue();
      continue;
    }
    break;
  }

  result.root = cur;
  for (auto it = reversedPath.rbegin(); it != reversedPath.rend(); ++it)
    result.path.push_back(*it);
  return result;
}

// Resolves an arena handle (`*arena.Arena`) to a canonical root (unwrapping
// LoadOp from the local variable slot so multiple loads of `a` share one root).
Value resolveRegionRoot(Value v)
{
  llvm::DenseSet<Value> visited;
  Value cur = v;
  while (cur && visited.insert(cur).second)
  {
    if (auto load = cur.getDefiningOp<LoadOp>())
    {
      cur = load.getOperand();
      continue;
    }
    if (auto cgep = cur.getDefiningOp<CByteGEPOp>())
    {
      cur = cgep.getPtr();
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
  return cur;
}

// Two places overlap iff they share the same root and one path is a prefix of
// the other (with -1 matching any element index at that position).
bool placesOverlap(const Place& a, const Place& b)
{
  if (!a.isValid() || !b.isValid() || a.root != b.root)
    return false;
  const size_t n = std::min(a.path.size(), b.path.size());
  for (size_t i = 0; i < n; ++i)
  {
    if (a.path[i] == -1 || b.path[i] == -1)
      continue;
    if (a.path[i] != b.path[i])
      return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Lifetime map helpers
// ---------------------------------------------------------------------------

struct LifetimeInfo
{
  SmallVector<std::pair<int64_t, int64_t>, 4> pairs; // (resultIdx, paramIdx)
  bool disjoint = false;
  bool isExplicit = false;
};

LifetimeInfo readLifetimeInfo(FuncOp fn)
{
  LifetimeInfo info;
  if (auto mapAttr = fn->getAttrOfType<ArrayAttr>("go.lifetime_map"))
  {
    info.isExplicit = !fn->hasAttr("go.lifetime_inferred");
    for (Attribute entry : mapAttr)
    {
      if (auto pairAttr = mlir::dyn_cast<ArrayAttr>(entry); pairAttr && pairAttr.size() == 2)
      {
        auto rAttr = mlir::dyn_cast<IntegerAttr>(pairAttr[0]);
        auto pAttr = mlir::dyn_cast<IntegerAttr>(pairAttr[1]);
        if (rAttr && pAttr)
          info.pairs.emplace_back(rAttr.getInt(), pAttr.getInt());
      }
    }
  }
  info.disjoint = fn->hasAttr("go.lifetime_disjoint");
  return info;
}

// ---------------------------------------------------------------------------
// Bottom-up concrete function lifetime inference
// ---------------------------------------------------------------------------

void inferConcreteLifetimes(
  ModuleOp module,
  const llvm::StringMap<FuncOp>& funcMap,
  llvm::StringMap<LifetimeInfo>& lifetimeCache)
{
  // Seed cache with all explicit go.lifetime_map attributes first.
  for (const auto& entry : funcMap)
  {
    FuncOp fn = entry.getValue();
    LifetimeInfo info = readLifetimeInfo(fn);
    if (!info.pairs.empty())
      lifetimeCache[entry.getKey()] = std::move(info);
  }

  // Fixed-point bottom-up propagation across concrete functions that return at
  // least one borrow handle and have no explicit go.lifetime_map.
  bool changed = true;
  unsigned rounds = 0;
  while (changed && rounds < 8)
  {
    changed = false;
    ++rounds;

    for (const auto& entry : funcMap)
    {
      FuncOp fn = entry.getValue();
      if (fn.isExternal() || fn.getBody().empty())
        continue;
      if (fn->hasAttr("go.lifetime_map") && !fn->hasAttr("go.lifetime_inferred"))
        continue;

      const auto fnType = fn.getFunctionType();
      const auto results = fnType.getResults();
      SmallVector<int64_t, 4> borrowResultIndices;
      for (size_t i = 0; i < results.size(); ++i)
      {
        if (isBorrowHandleType(results[i]))
          borrowResultIndices.push_back(static_cast<int64_t>(i));
      }
      if (borrowResultIndices.empty())
        continue;

      // Track which input parameter indices flow into each SSA value and local slot.
      llvm::DenseMap<Value, SmallVector<int64_t, 4>> valParams;
      llvm::DenseMap<Value, SmallVector<int64_t, 4>> slotParams;

      auto addParams = [](SmallVector<int64_t, 4>& dst, ArrayRef<int64_t> src) -> bool
      {
        bool added = false;
        for (int64_t p : src)
        {
          if (!llvm::is_contained(dst, p))
          {
            dst.push_back(p);
            added = true;
          }
        }
        return added;
      };

      Block& entryBlock = fn.front();
      for (unsigned i = 0; i < entryBlock.getNumArguments(); ++i)
      {
        valParams[entryBlock.getArgument(i)].push_back(static_cast<int64_t>(i));
      }

      // Propagate parameter provenance inside the function body.
      bool localChanged = true;
      unsigned iter = 0;
      while (localChanged && iter < 16)
      {
        localChanged = false;
        ++iter;
        for (Block& block : fn.getBody())
        {
          for (Operation& op : block)
          {
            if (auto store = mlir::dyn_cast<StoreOp>(&op))
            {
              auto it = valParams.find(store.getValue());
              if (it != valParams.end())
              {
                Value slot = resolvePlace(store.getAddr()).root;
                if (slot && addParams(slotParams[slot], it->second))
                  localChanged = true;
              }
            }
            else if (auto load = mlir::dyn_cast<LoadOp>(&op))
            {
              Value slot = resolvePlace(load.getOperand()).root;
              if (auto it = slotParams.find(slot); it != slotParams.end())
              {
                if (addParams(valParams[load.getResult()], it->second))
                  localChanged = true;
              }
              if (auto it = valParams.find(load.getOperand()); it != valParams.end())
              {
                if (addParams(valParams[load.getResult()], it->second))
                  localChanged = true;
              }
            }
            else if (auto ownMove = mlir::dyn_cast<OwnMoveOp>(&op))
            {
              if (auto it = valParams.find(ownMove.getValue()); it != valParams.end())
              {
                if (addParams(valParams[ownMove.getResult()], it->second))
                  localChanged = true;
              }
            }
            else if (auto ownBorrow = mlir::dyn_cast<OwnBorrowOp>(&op))
            {
              Value root = resolvePlace(ownBorrow.getPlace()).root;
              if (auto it = valParams.find(root); it != valParams.end())
              {
                if (addParams(valParams[ownBorrow.getResult()], it->second))
                  localChanged = true;
              }
              if (auto it = slotParams.find(root); it != slotParams.end())
              {
                if (addParams(valParams[ownBorrow.getResult()], it->second))
                  localChanged = true;
              }
            }
            else if (auto ownReborrow = mlir::dyn_cast<OwnReborrowOp>(&op))
            {
              if (auto it = valParams.find(ownReborrow.getParent()); it != valParams.end())
              {
                if (addParams(valParams[ownReborrow.getResult()], it->second))
                  localChanged = true;
              }
              Value parentRoot = resolvePlace(ownReborrow.getParent()).root;
              if (auto it = slotParams.find(parentRoot); it != slotParams.end())
              {
                if (addParams(valParams[ownReborrow.getResult()], it->second))
                  localChanged = true;
              }
            }
            else if (auto bitcast = mlir::dyn_cast<BitcastOp>(&op))
            {
              if (auto it = valParams.find(bitcast.getValue()); it != valParams.end())
              {
                if (addParams(valParams[bitcast.getResult()], it->second))
                  localChanged = true;
              }
            }
            else if (auto gep = mlir::dyn_cast<GetElementPointerOp>(&op))
            {
              if (auto it = valParams.find(gep.getValue()); it != valParams.end())
              {
                if (addParams(valParams[gep.getResult()], it->second))
                  localChanged = true;
              }
            }
            else if (auto call = mlir::dyn_cast<CallOp>(&op))
            {
              if (auto calleeAttr = call.getCallee())
              {
                auto ltIt = lifetimeCache.find(*calleeAttr);
                if (ltIt != lifetimeCache.end())
                {
                  for (auto [resIdx, paramIdx] : ltIt->second.pairs)
                  {
                    if (resIdx < static_cast<int64_t>(call.getNumResults()) &&
                        paramIdx < static_cast<int64_t>(call.getCallOperands().size()))
                    {
                      Value argVal = call.getCallOperands()[paramIdx];
                      if (auto it = valParams.find(argVal); it != valParams.end())
                      {
                        if (addParams(valParams[call.getResult(resIdx)], it->second))
                          localChanged = true;
                      }
                      Value argRoot = resolvePlace(argVal).root;
                      if (auto it = slotParams.find(argRoot); it != slotParams.end())
                      {
                        if (addParams(valParams[call.getResult(resIdx)], it->second))
                          localChanged = true;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      // Collect parameter indices reaching ReturnOp operands.
      LifetimeInfo inferred;
      inferred.isExplicit = false;
      for (Block& block : fn.getBody())
      {
        if (auto ret = mlir::dyn_cast<ReturnOp>(block.getTerminator()))
        {
          for (int64_t resIdx : borrowResultIndices)
          {
            if (resIdx >= static_cast<int64_t>(ret.getNumOperands()))
              continue;
            Value retVal = ret.getOperand(resIdx);
            if (auto it = valParams.find(retVal); it != valParams.end())
            {
              for (int64_t p : it->second)
              {
                std::pair<int64_t, int64_t> pair{ resIdx, p };
                if (!llvm::is_contained(inferred.pairs, pair))
                  inferred.pairs.push_back(pair);
              }
            }
          }
        }
      }

      if (!inferred.pairs.empty())
      {
        std::sort(inferred.pairs.begin(), inferred.pairs.end());
        auto existingIt = lifetimeCache.find(entry.getKey());
        if (existingIt == lifetimeCache.end() || existingIt->second.pairs != inferred.pairs)
        {
          lifetimeCache[entry.getKey()] = inferred;
          changed = true;

          // Attach inferred go.lifetime_map onto the FuncOp for downstream tools/passes.
          MLIRContext* ctx = module.getContext();
          auto i64Type = mlir::IntegerType::get(ctx, 64);
          SmallVector<Attribute, 4> pairAttrs;
          for (auto [r, p] : inferred.pairs)
          {
            SmallVector<Attribute, 2> elems{
              IntegerAttr::get(i64Type, r),
              IntegerAttr::get(i64Type, p),
            };
            pairAttrs.push_back(ArrayAttr::get(ctx, elems));
          }
          fn->setAttr("go.lifetime_map", ArrayAttr::get(ctx, pairAttrs));
          fn->setAttr("go.lifetime_inferred", UnitAttr::get(ctx));
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Bottom-up concrete pointer-receiver mutability inference (//sigo:ro vs mut)
// ---------------------------------------------------------------------------

void inferReceiverModes(ModuleOp module, const llvm::StringMap<FuncOp>& funcMap)
{
  // Monotonically grow the set of proven read-only pointer-receiver methods,
  // seeded with explicit //sigo:ro methods and known read-only mem/arena methods.
  llvm::StringSet<> roFuncs;
  for (const auto& entry : funcMap)
  {
    FuncOp fn = entry.getValue();
    if (auto modeAttr = fn->getAttrOfType<StringAttr>("go.receiver_mode"))
    {
      if (modeAttr.getValue() == "ro" && !fn->hasAttr("go.receiver_inferred"))
        roFuncs.insert(entry.getKey());
    }
  }

  auto isPointerReceiverFunc = [](FuncOp fn) -> bool
  {
    if (fn.isExternal() || fn.getBody().empty())
      return false;
    auto fnType = fn.getFunctionType();
    if (!fnType.getReceiver())
      return false;
    Block& entry = fn.getBody().front();
    if (entry.getNumArguments() == 0)
      return false;
    return go::isa<PointerType>(entry.getArgument(0).getType());
  };

  bool changed = true;
  unsigned rounds = 0;
  while (changed && rounds < 6)
  {
    changed = false;
    ++rounds;

    for (const auto& entry : funcMap)
    {
      FuncOp fn = entry.getValue();
      if (!isPointerReceiverFunc(fn))
        continue;
      if (fn->hasAttr("go.receiver_mode") && !fn->hasAttr("go.receiver_inferred"))
        continue;
      if (roFuncs.contains(entry.getKey()))
        continue;

      Block& entryBlock = fn.getBody().front();
      Value recvArg = entryBlock.getArgument(0);

      // Collect the receiver's local stack slot (if spilled) and all pointer
      // values derived from the receiver.
      SmallPtrSet<Value, 16> recvPtrs;
      SmallPtrSet<Operation*, 4> recvSlots;
      recvPtrs.insert(recvArg);

      bool ptrsChanged = true;
      while (ptrsChanged)
      {
        ptrsChanged = false;
        fn.walk(
          [&](Operation* op)
          {
            if (auto store = mlir::dyn_cast<StoreOp>(op))
            {
              if (store.getValue() == recvArg)
              {
                if (auto slot = store.getAddr().getDefiningOp<AllocaOp>())
                {
                  if (recvSlots.insert(slot).second)
                    ptrsChanged = true;
                }
              }
            }
            else if (auto load = mlir::dyn_cast<LoadOp>(op))
            {
              if (auto slot = load.getOperand().getDefiningOp<AllocaOp>();
                  slot && recvSlots.contains(slot))
              {
                if (recvPtrs.insert(load.getResult()).second)
                  ptrsChanged = true;
              }
            }
            else if (auto gep = mlir::dyn_cast<GetElementPointerOp>(op))
            {
              if (recvPtrs.contains(gep.getValue()) && recvPtrs.insert(gep.getResult()).second)
                ptrsChanged = true;
            }
            else if (auto cast = mlir::dyn_cast<BitcastOp>(op))
            {
              if (recvPtrs.contains(cast.getValue()) && recvPtrs.insert(cast.getResult()).second)
                ptrsChanged = true;
            }
            else if (auto noEsc = mlir::dyn_cast<NoEscapeOp>(op))
            {
              if (recvPtrs.contains(noEsc.getValue()) && recvPtrs.insert(noEsc.getResult()).second)
                ptrsChanged = true;
            }
            else if (auto borrow = mlir::dyn_cast<OwnBorrowOp>(op))
            {
              if (recvPtrs.contains(borrow.getValue()) && recvPtrs.insert(borrow.getResult()).second)
                ptrsChanged = true;
            }
            else if (auto reborrow = mlir::dyn_cast<OwnReborrowOp>(op))
            {
              if (recvPtrs.contains(reborrow.getValue()) &&
                  recvPtrs.insert(reborrow.getResult()).second)
                ptrsChanged = true;
            }
          });
      }

      bool mutates = false;
      fn.walk(
        [&](Operation* op)
        {
          if (mutates)
            return;
          if (auto store = mlir::dyn_cast<StoreOp>(op))
          {
            if (recvPtrs.contains(store.getAddr()))
            {
              mutates = true;
            }
            else if (
              store.getValue() != recvArg && recvPtrs.contains(store.getValue()))
            {
              // Storing a receiver-derived pointer elsewhere may allow mutation.
              mutates = true;
            }
          }
          else if (auto borrow = mlir::dyn_cast<OwnBorrowOp>(op))
          {
            if (borrow.getKind() == BorrowKind::Mut && recvPtrs.contains(borrow.getValue()))
              mutates = true;
          }
          else if (auto reborrow = mlir::dyn_cast<OwnReborrowOp>(op))
          {
            if (reborrow.getKind() == BorrowKind::Mut && recvPtrs.contains(reborrow.getValue()))
              mutates = true;
          }
          else if (auto check = mlir::dyn_cast<OwnCheckAccessOp>(op))
          {
            if (check.getKind() == AccessKind::Write && recvPtrs.contains(check.getTarget()))
              mutates = true;
          }
          else if (auto drop = mlir::dyn_cast<OwnDropOp>(op))
          {
            if (recvPtrs.contains(drop.getPlace()))
              mutates = true;
          }
          else if (auto reset = mlir::dyn_cast<OwnRegionResetOp>(op))
          {
            if (recvPtrs.contains(reset.getRegion()))
              mutates = true;
          }
          else if (auto call = mlir::dyn_cast<CallOp>(op))
          {
            auto symOpt = call.getCallee();
            for (unsigned i = 0; i < call.getNumOperands(); ++i)
            {
              Value arg = call.getOperand(i);
              if (!recvPtrs.contains(arg))
                continue;
              if (!symOpt)
              {
                mutates = true;
                break;
              }
              StringRef calleeSym = *symOpt;
              if (i == 0 && (isReadOnlyMemAccessor(calleeSym) || roFuncs.contains(calleeSym)))
              {
                continue;
              }
              if (isReadOnlyBorrowType(arg.getType()))
              {
                continue;
              }
              mutates = true;
              break;
            }
          }
          else if (auto ccall = mlir::dyn_cast<CCallOp>(op))
          {
            const uint64_t readonlyMask = static_cast<uint64_t>(ccall.getReadonlyMask());
            const auto ops = ccall.getCallOperands();
            for (unsigned i = 0; i < ops.size(); ++i)
            {
              if (!recvPtrs.contains(ops[i]))
                continue;
              if (i >= 64 || (readonlyMask & (uint64_t(1) << i)) == 0)
              {
                mutates = true;
                break;
              }
            }
          }
          else if (mlir::isa<CallIndirectOp, InterfaceCallOp, InlineAsmOp>(op))
          {
            for (Value arg : op->getOperands())
            {
              if (recvPtrs.contains(arg))
              {
                mutates = true;
                break;
              }
            }
          }
        });

      if (!mutates)
      {
        roFuncs.insert(entry.getKey());
        changed = true;
      }
    }
  }

  MLIRContext* ctx = module.getContext();
  for (const auto& entry : funcMap)
  {
    FuncOp fn = entry.getValue();
    if (!isPointerReceiverFunc(fn))
      continue;
    if (fn->hasAttr("go.receiver_mode") && !fn->hasAttr("go.receiver_inferred"))
      continue;
    const StringRef mode = roFuncs.contains(entry.getKey()) ? "ro" : "mut";
    fn->setAttr("go.receiver_mode", StringAttr::get(ctx, mode));
    fn->setAttr("go.receiver_inferred", UnitAttr::get(ctx));
  }
}

// ---------------------------------------------------------------------------
// Per-function Borrow Checker (NLL Liveness + MoveState + ActiveLoans)
// ---------------------------------------------------------------------------

enum class MoveState : uint8_t
{
  Uninit = 0,
  Live = 1,
  Moved = 2,
  Freed = 3,
  MaybeMoved = 4,
};

MoveState joinMoveState(MoveState a, MoveState b)
{
  if (a == b)
    return a;
  if (a == MoveState::Uninit)
    return b;
  if (b == MoveState::Uninit)
    return a;
  if (a == MoveState::MaybeMoved || b == MoveState::MaybeMoved)
    return MoveState::MaybeMoved;
  if ((a == MoveState::Live && (b == MoveState::Moved || b == MoveState::Freed)) ||
      (b == MoveState::Live && (a == MoveState::Moved || a == MoveState::Freed)))
  {
    return MoveState::MaybeMoved;
  }
  // Moved + Freed -> Moved (unusable in either case)
  return MoveState::Moved;
}

struct Loan
{
  unsigned id = 0;
  Place place;
  BorrowKind kind = BorrowKind::Shared;
  LocationAttr originLoc;
  int parentLoanId = -1;
  Value disjointGroup;
  int disjointBranch = -1;
  bool isFromLocalAlloca = false;
  int paramSourceIdx = -1; // >= 0 when derived from a function input param
};

struct FuncBorrowChecker
{
  FuncOp fn;
  const llvm::StringMap<FuncOp>& funcMap;
  const llvm::StringMap<LifetimeInfo>& lifetimeCache;
  bool strictMode = false;
  bool hadError = false;

  // Loans created within this function.
  std::vector<Loan> loans;
  llvm::DenseMap<Operation*, unsigned> opToLoanId;

  // Loan provenance: which loans each SSA value or local alloca slot can carry.
  llvm::DenseMap<Value, SmallVector<unsigned, 4>> valLoans;
  llvm::DenseMap<Value, SmallVector<unsigned, 4>> slotLoans;

  // Read-only pointer tracking (derived from Ref.Ptr() or //sigo:ro receiver).
  llvm::DenseMap<Value, LocationAttr> readOnlyPtrs;
  llvm::DenseMap<Value, LocationAttr> readOnlySlots;

  // Affine slots tracked for move/drop state.
  llvm::DenseSet<Value> affineSlots;
  llvm::DenseSet<Value> deferredSlots;

  // NLL backward liveness: for each op, bitset of loans live AFTER op.
  llvm::DenseMap<Operation*, llvm::SmallBitVector> liveLoansAfterOp;
  llvm::DenseMap<unsigned, LocationAttr> lastUseLocOfLoan;

  // Diagnostic deduplication per (op, message).
  llvm::DenseSet<std::pair<Operation*, StringRef>> reportedOps;

  FuncBorrowChecker(
    FuncOp fn,
    const llvm::StringMap<FuncOp>& funcMap,
    const llvm::StringMap<LifetimeInfo>& lifetimeCache,
    bool strictMode)
    : fn(fn), funcMap(funcMap), lifetimeCache(lifetimeCache), strictMode(strictMode)
  {
  }

  void addLoanTo(SmallVector<unsigned, 4>& vec, unsigned id)
  {
    if (!llvm::is_contained(vec, id))
      vec.push_back(id);
  }

  bool isAncestorLoan(unsigned ancestorId, unsigned childId) const
  {
    int cur = static_cast<int>(childId);
    unsigned guard = 0;
    while (cur >= 0 && cur < static_cast<int>(loans.size()) && guard < 32)
    {
      if (static_cast<unsigned>(cur) == ancestorId)
        return true;
      cur = loans[cur].parentLoanId;
      ++guard;
    }
    return false;
  }

  bool loansAreDisjointSiblings(const Loan& a, const Loan& b) const
  {
    return a.disjointGroup && a.disjointGroup == b.disjointGroup &&
           a.disjointBranch >= 0 && b.disjointBranch >= 0 &&
           a.disjointBranch != b.disjointBranch;
  }

  bool isImplicitAutoReborrowForPtr(OwnReborrowOp op) const
  {
    if (op.getValue() != op.getParent())
      return false;
    if (op.getFieldIndices() || op.getDisjoint())
      return false;
    bool hasUsers = false;
    for (Operation* user : op.getResult().getUsers())
    {
      if (mlir::isa<OwnCheckAccessOp>(user))
        continue;
      hasUsers = true;
      auto call = mlir::dyn_cast<CallOp>(user);
      if (!call || !call.getCallee())
        return false;
      StringRef base = baseSymbolName(*call.getCallee());
      if (base != "mem.Mut.Ptr" && base != "mem.Ref.Ptr" &&
          base != "mem.Mut.Ref" && base != "mem.Mut.Reborrow" &&
          base != "mem.MutSlice.Ref" && base != "mem.MutSlice.Reborrow" &&
          base != "mem.MutSlice.Sub" && base != "mem.MutSlice.SplitAt" &&
          base != "mem.MutSlice.BorrowAt" && base != "mem.Mut.Set" &&
          base != "mem.MutSlice.Set" && base != "mem.Mut.Load" &&
          base != "mem.MutSlice.At" && base != "mem.MutSlice.Len")
      {
        return false;
      }
    }
    return hasUsers;
  }

  // Step 1: Discover loans, affine slots, read-only pointers, and value/slot loan sets.
  void collectLoansAndProvenance()
  {
    Block& entryBlock = fn.front();

    // Seed parameter loans so returning borrows tied to parameters works cleanly.
    const bool isRoRecv =
      fn->getAttrOfType<StringAttr>("go.receiver_mode") &&
      fn->getAttrOfType<StringAttr>("go.receiver_mode").getValue() == "ro";

    for (unsigned i = 0; i < entryBlock.getNumArguments(); ++i)
    {
      BlockArgument arg = entryBlock.getArgument(i);
      if (i == 0 && isRoRecv)
        readOnlyPtrs[arg] = cleanLoc(fn.getLoc());

      if (isBorrowHandleType(arg.getType()) || mlir::isa<PointerType>(arg.getType()))
      {
        Loan l;
        l.id = static_cast<unsigned>(loans.size());
        l.place = Place{ arg, {} };
        l.kind = isReadOnlyBorrowType(arg.getType()) || (i == 0 && isRoRecv)
          ? BorrowKind::Shared
          : BorrowKind::Mut;
        l.originLoc = cleanLoc(arg.getLoc());
        l.isFromLocalAlloca = false;
        l.paramSourceIdx = static_cast<int>(i);
        loans.push_back(l);
        valLoans[arg].push_back(l.id);
      }
    }

    // Track split branches per disjoint group.
    llvm::DenseMap<Value, int> disjointNextBranch;

    // First scan: discover affine slots, deferred slots, and create Loan records.
    fn.walk(
      [&](Operation* op)
      {
        if (auto alloca = mlir::dyn_cast<AllocaOp>(op))
        {
          if (alloca->hasAttr("go.drop_fn") || alloca->hasAttr("go.affine"))
            affineSlots.insert(alloca.getResult());
        }
        else if (auto ownMove = mlir::dyn_cast<OwnMoveOp>(op))
        {
          if (ownMove.getPlace())
          {
            Value slot = resolvePlace(ownMove.getPlace()).root;
            if (slot && mlir::isa_and_nonnull<AllocaOp>(slot.getDefiningOp()))
              affineSlots.insert(slot);
          }
        }
        else if (auto ownDrop = mlir::dyn_cast<OwnDropOp>(op))
        {
          Value slot = resolvePlace(ownDrop.getPlace()).root;
          if (slot && mlir::isa_and_nonnull<AllocaOp>(slot.getDefiningOp()))
            affineSlots.insert(slot);
        }
        else if (auto deferOp = mlir::dyn_cast<DeferOp>(op))
        {
          for (Value operand : deferOp.getCalleeOperands())
          {
            Value slot = resolvePlace(operand).root;
            if (slot)
              deferredSlots.insert(slot);
          }
        }
        else if (auto ownBorrow = mlir::dyn_cast<OwnBorrowOp>(op))
        {
          Loan l;
          l.id = static_cast<unsigned>(loans.size());
          l.kind = ownBorrow.getKind();
          l.originLoc = cleanLoc(ownBorrow.getLoc());

          if (l.kind == BorrowKind::Region)
          {
            Value regionRoot = resolveRegionRoot(ownBorrow.getPlace());
            l.place = Place{ regionRoot, {} };
            l.isFromLocalAlloca = false;
          }
          else
          {
            l.place = resolvePlace(ownBorrow.getPlace());
            if (auto fields = ownBorrow.getFieldIndices())
            {
              for (int64_t f : *fields)
                l.place.path.push_back(f);
            }
            if (auto alloca = l.place.root.getDefiningOp<AllocaOp>())
            {
              // A parameter-spill alloca (`isArgument`) holds a pointer passed
              // in by the caller if it's a pointer type, whereas a local stack
              // value variable is local to this function.
              l.isFromLocalAlloca = !alloca->hasAttr("isArgument");
            }
          }

          loans.push_back(l);
          opToLoanId[op] = l.id;
          valLoans[ownBorrow.getResult()].push_back(l.id);
        }
        else if (auto ownReborrow = mlir::dyn_cast<OwnReborrowOp>(op))
        {
          if (isImplicitAutoReborrowForPtr(ownReborrow))
            return;

          Loan l;
          l.id = static_cast<unsigned>(loans.size());
          l.kind = ownReborrow.getKind();
          l.originLoc = cleanLoc(ownReborrow.getLoc());
          if (ownReborrow.getDisjoint())
          {
            l.disjointGroup = ownReborrow.getParent();
            l.disjointBranch = disjointNextBranch[ownReborrow.getParent()]++;
          }
          loans.push_back(l);
          opToLoanId[op] = l.id;
          valLoans[ownReborrow.getResult()].push_back(l.id);
        }
      });

    // Propagate loan membership & read-only provenance to a fixed point.
    bool changed = true;
    unsigned rounds = 0;
    while (changed && rounds < 16)
    {
      changed = false;
      ++rounds;

      for (Block& block : fn.getBody())
      {
        for (Operation& op : block)
        {
          if (auto store = mlir::dyn_cast<StoreOp>(&op))
          {
            Value val = store.getValue();
            Value slot = resolvePlace(store.getAddr()).root;
            if (slot)
            {
              if (auto it = valLoans.find(val); it != valLoans.end())
              {
                auto& dst = slotLoans[slot];
                for (unsigned id : it->second)
                {
                  if (!llvm::is_contained(dst, id))
                  {
                    dst.push_back(id);
                    changed = true;
                  }
                }
              }
              if (auto roIt = readOnlyPtrs.find(val); roIt != readOnlyPtrs.end())
              {
                if (!readOnlySlots.count(slot))
                {
                  readOnlySlots[slot] = roIt->second;
                  changed = true;
                }
              }
            }
          }
          else if (auto load = mlir::dyn_cast<LoadOp>(&op))
          {
            Value slot = resolvePlace(load.getOperand()).root;
            Value res = load.getResult();
            if (slot)
            {
              if (auto it = slotLoans.find(slot); it != slotLoans.end())
              {
                auto& dst = valLoans[res];
                for (unsigned id : it->second)
                {
                  if (!llvm::is_contained(dst, id))
                  {
                    dst.push_back(id);
                    changed = true;
                  }
                }
              }
              if (auto roIt = readOnlySlots.find(slot); roIt != readOnlySlots.end())
              {
                if (!readOnlyPtrs.count(res))
                {
                  readOnlyPtrs[res] = roIt->second;
                  changed = true;
                }
              }
            }
          }
          else if (auto ownMove = mlir::dyn_cast<OwnMoveOp>(&op))
          {
            if (auto it = valLoans.find(ownMove.getValue()); it != valLoans.end())
            {
              auto& dst = valLoans[ownMove.getResult()];
              for (unsigned id : it->second)
              {
                if (!llvm::is_contained(dst, id))
                {
                  dst.push_back(id);
                  changed = true;
                }
              }
            }
          }
          else if (auto ownBorrow = mlir::dyn_cast<OwnBorrowOp>(&op))
          {
            // Link paramSourceIdx if borrowing a parameter-derived pointer.
            auto lidIt = opToLoanId.find(&op);
            if (lidIt != opToLoanId.end())
            {
              Loan& l = loans[lidIt->second];
              if (l.paramSourceIdx < 0)
              {
                Value root = l.place.root;
                if (auto it = valLoans.find(root); it != valLoans.end() && !it->second.empty())
                {
                  const Loan& srcLoan = loans[it->second.front()];
                  if (srcLoan.paramSourceIdx >= 0)
                  {
                    l.paramSourceIdx = srcLoan.paramSourceIdx;
                    l.isFromLocalAlloca = false;
                  }
                }
                else if (auto it = slotLoans.find(root); it != slotLoans.end() && !it->second.empty())
                {
                  const Loan& srcLoan = loans[it->second.front()];
                  if (srcLoan.paramSourceIdx >= 0)
                  {
                    l.paramSourceIdx = srcLoan.paramSourceIdx;
                    l.isFromLocalAlloca = false;
                  }
                }
              }
            }
          }
          else if (auto ownReborrow = mlir::dyn_cast<OwnReborrowOp>(&op))
          {
            // Gather parent loans from either SSA value or slot.
            SmallVector<unsigned, 4> parentLoanIds;
            if (auto it = valLoans.find(ownReborrow.getParent()); it != valLoans.end())
              parentLoanIds.append(it->second.begin(), it->second.end());
            Value parentSlot = resolvePlace(ownReborrow.getParent()).root;
            if (auto it = slotLoans.find(parentSlot); it != slotLoans.end())
            {
              for (unsigned id : it->second)
                addLoanTo(parentLoanIds, id);
            }

            if (isImplicitAutoReborrowForPtr(ownReborrow))
            {
              auto& dst = valLoans[ownReborrow.getResult()];
              for (unsigned id : parentLoanIds)
              {
                if (!llvm::is_contained(dst, id))
                {
                  dst.push_back(id);
                  changed = true;
                }
              }
              continue;
            }

            auto lidIt = opToLoanId.find(&op);
            if (lidIt != opToLoanId.end() && !parentLoanIds.empty())
            {
              Loan& child = loans[lidIt->second];
              const Loan& parent = loans[parentLoanIds.front()];
              if (!child.place.isValid() && parent.place.isValid())
              {
                child.place = parent.place;
                if (auto fields = ownReborrow.getFieldIndices())
                {
                  for (int64_t f : *fields)
                    child.place.path.push_back(f);
                }
                child.parentLoanId = static_cast<int>(parent.id);
                child.isFromLocalAlloca = parent.isFromLocalAlloca;
                child.paramSourceIdx = parent.paramSourceIdx;
                if (!ownReborrow.getDisjoint() && parent.disjointGroup)
                {
                  child.disjointGroup = parent.disjointGroup;
                  child.disjointBranch = parent.disjointBranch;
                }
                changed = true;
              }
            }
          }
          else if (auto bitcast = mlir::dyn_cast<BitcastOp>(&op))
          {
            if (auto it = valLoans.find(bitcast.getValue()); it != valLoans.end())
            {
              auto& dst = valLoans[bitcast.getResult()];
              for (unsigned id : it->second)
              {
                if (!llvm::is_contained(dst, id))
                {
                  dst.push_back(id);
                  changed = true;
                }
              }
            }
            if (auto roIt = readOnlyPtrs.find(bitcast.getValue()); roIt != readOnlyPtrs.end())
            {
              if (!readOnlyPtrs.count(bitcast.getResult()))
              {
                readOnlyPtrs[bitcast.getResult()] = roIt->second;
                changed = true;
              }
            }
          }
          else if (auto gep = mlir::dyn_cast<GetElementPointerOp>(&op))
          {
            if (auto it = valLoans.find(gep.getValue()); it != valLoans.end())
            {
              auto& dst = valLoans[gep.getResult()];
              for (unsigned id : it->second)
              {
                if (!llvm::is_contained(dst, id))
                {
                  dst.push_back(id);
                  changed = true;
                }
              }
            }
            if (auto roIt = readOnlyPtrs.find(gep.getValue()); roIt != readOnlyPtrs.end())
            {
              if (!readOnlyPtrs.count(gep.getResult()))
              {
                readOnlyPtrs[gep.getResult()] = roIt->second;
                changed = true;
              }
            }
          }
          else if (auto cgep = mlir::dyn_cast<CByteGEPOp>(&op))
          {
            if (auto it = valLoans.find(cgep.getPtr()); it != valLoans.end())
            {
              auto& dst = valLoans[cgep.getResult()];
              for (unsigned id : it->second)
              {
                if (!llvm::is_contained(dst, id))
                {
                  dst.push_back(id);
                  changed = true;
                }
              }
            }
            if (auto roIt = readOnlyPtrs.find(cgep.getPtr()); roIt != readOnlyPtrs.end())
            {
              if (!readOnlyPtrs.count(cgep.getResult()))
              {
                readOnlyPtrs[cgep.getResult()] = roIt->second;
                changed = true;
              }
            }
          }
          else if (auto sliceAddr = mlir::dyn_cast<SliceAddrOp>(&op))
          {
            if (auto it = valLoans.find(sliceAddr.getSlice()); it != valLoans.end())
            {
              auto& dst = valLoans[sliceAddr.getResult()];
              for (unsigned id : it->second)
              {
                if (!llvm::is_contained(dst, id))
                {
                  dst.push_back(id);
                  changed = true;
                }
              }
            }
            if (auto roIt = readOnlyPtrs.find(sliceAddr.getSlice()); roIt != readOnlyPtrs.end())
            {
              if (!readOnlyPtrs.count(sliceAddr.getResult()))
              {
                readOnlyPtrs[sliceAddr.getResult()] = roIt->second;
                changed = true;
              }
            }
          }
          else if (auto insert = mlir::dyn_cast<InsertOp>(&op))
          {
            for (Value operand : { insert.getValue(), insert.getAggregate() })
            {
              if (auto it = valLoans.find(operand); it != valLoans.end())
              {
                auto& dst = valLoans[insert.getResult()];
                for (unsigned id : it->second)
                {
                  if (!llvm::is_contained(dst, id))
                  {
                    dst.push_back(id);
                    changed = true;
                  }
                }
              }
            }
          }
          else if (auto extract = mlir::dyn_cast<ExtractOp>(&op))
          {
            if (auto it = valLoans.find(extract.getAggregate()); it != valLoans.end())
            {
              auto& dst = valLoans[extract.getResult()];
              for (unsigned id : it->second)
              {
                if (!llvm::is_contained(dst, id))
                {
                  dst.push_back(id);
                  changed = true;
                }
              }
            }
            if (isReadOnlyBorrowType(extract.getAggregate().getType()) ||
                readOnlyPtrs.count(extract.getAggregate()))
            {
              if (!readOnlyPtrs.count(extract.getResult()))
              {
                LocationAttr loc = cleanLoc(extract.getLoc());
                if (auto roIt = readOnlyPtrs.find(extract.getAggregate()); roIt != readOnlyPtrs.end())
                  loc = roIt->second;
                readOnlyPtrs[extract.getResult()] = loc;
                changed = true;
              }
            }
          }
          else if (auto call = mlir::dyn_cast<CallOp>(&op))
          {
            if (!call.getCallee())
              continue;
            const StringRef callee = *call.getCallee();
            const StringRef base = baseSymbolName(callee);

            // Track mem.Ref.Ptr() -> result is a read-only pointer carrying the Ref's loan!
            if (base == "mem.Ref.Ptr" && call.getNumResults() == 1 &&
                !call.getCallOperands().empty())
            {
              Value recv = call.getCallOperands()[0];
              if (!readOnlyPtrs.count(call.getResult(0)))
              {
                readOnlyPtrs[call.getResult(0)] = cleanLoc(call.getLoc());
                changed = true;
              }
              if (auto it = valLoans.find(recv); it != valLoans.end())
              {
                auto& dst = valLoans[call.getResult(0)];
                for (unsigned id : it->second)
                {
                  if (!llvm::is_contained(dst, id))
                  {
                    dst.push_back(id);
                    changed = true;
                  }
                }
              }
            }
            else if (base == "mem.Mut.Ptr" && call.getNumResults() == 1 &&
                     !call.getCallOperands().empty())
            {
              Value recv = call.getCallOperands()[0];
              if (auto it = valLoans.find(recv); it != valLoans.end())
              {
                auto& dst = valLoans[call.getResult(0)];
                for (unsigned id : it->second)
                {
                  if (!llvm::is_contained(dst, id))
                  {
                    dst.push_back(id);
                    changed = true;
                  }
                }
              }
            }

            // Propagate loans through callee's go.lifetime_map (explicit or inferred).
            auto ltIt = lifetimeCache.find(callee);
            if (ltIt != lifetimeCache.end())
            {
              for (auto [resIdx, paramIdx] : ltIt->second.pairs)
              {
                if (resIdx < static_cast<int64_t>(call.getNumResults()) &&
                    paramIdx < static_cast<int64_t>(call.getCallOperands().size()))
                {
                  Value argVal = call.getCallOperands()[paramIdx];
                  auto& dst = valLoans[call.getResult(resIdx)];
                  if (auto it = valLoans.find(argVal); it != valLoans.end())
                  {
                    for (unsigned id : it->second)
                    {
                      if (!llvm::is_contained(dst, id))
                      {
                        dst.push_back(id);
                        changed = true;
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
  }

  // Mark a loan and all its ancestor loans in a live bitset.
  void markLoanAndAncestors(llvm::SmallBitVector& live, unsigned id, Location useLoc)
  {
    int cur = static_cast<int>(id);
    unsigned guard = 0;
    while (cur >= 0 && cur < static_cast<int>(loans.size()) && guard < 32)
    {
      live.set(static_cast<unsigned>(cur));
      if (!lastUseLocOfLoan.count(static_cast<unsigned>(cur)))
        lastUseLocOfLoan[static_cast<unsigned>(cur)] = useLoc;
      cur = loans[cur].parentLoanId;
      ++guard;
    }
  }

  // Step 2: Backward NLL liveness analysis over CFG blocks.
  void computeBackwardLiveness()
  {
    const unsigned numLoans = static_cast<unsigned>(loans.size());
    if (numLoans == 0)
      return;

    llvm::DenseMap<Block*, llvm::SmallBitVector> liveIn;
    llvm::DenseMap<Block*, llvm::SmallBitVector> liveOut;
    for (Block& block : fn.getBody())
    {
      liveIn[&block] = llvm::SmallBitVector(numLoans, false);
      liveOut[&block] = llvm::SmallBitVector(numLoans, false);
    }

    auto transferBlock = [&](Block& block, bool recordPerOp) -> bool
    {
      llvm::SmallBitVector cur(numLoans, false);
      for (Block* succ : block.getSuccessors())
        cur |= liveIn[succ];
      liveOut[&block] = cur;

      for (auto it = block.rbegin(); it != block.rend(); ++it)
      {
        Operation& op = *it;
        if (recordPerOp)
          liveLoansAfterOp[&op] = cur;

        const Location useLoc = cleanLoc(op.getLoc());

        // Overwriting a local borrow slot kills previous loans stored in that slot
        // before the store, then adds the new RHS value's loans.
        if (auto store = mlir::dyn_cast<StoreOp>(&op))
        {
          Value dstSlot = resolvePlace(store.getAddr()).root;
          if (dstSlot && !mlir::isa<OwnBorrowOp>(store.getValue().getDefiningOp()))
          {
            // If overwriting a borrow-handle slot with a new value, the old
            // loans held solely in that slot are overwritten (unless another SSA
            // value still holds them). Keep analysis conservative for multi-alias
            // slots; add RHS loans and pointer-base loans.
          }
          if (auto vIt = valLoans.find(store.getValue()); vIt != valLoans.end())
          {
            for (unsigned id : vIt->second)
              markLoanAndAncestors(cur, id, useLoc);
          }
          if (auto aIt = valLoans.find(store.getAddr()); aIt != valLoans.end())
          {
            for (unsigned id : aIt->second)
              markLoanAndAncestors(cur, id, useLoc);
          }
          continue;
        }

        // Metadata-only ownership ops do NOT keep their place/target loans alive.
        if (mlir::isa<OwnDropOp, OwnRegionResetOp>(&op))
          continue;

        if (auto ownBorrow = mlir::dyn_cast<OwnBorrowOp>(&op))
        {
          // Creating a loan ends its backward propagation at its origin.
          if (auto lidIt = opToLoanId.find(&op); lidIt != opToLoanId.end())
            cur.reset(lidIt->second);
          continue;
        }

        if (auto ownReborrow = mlir::dyn_cast<OwnReborrowOp>(&op))
        {
          if (auto lidIt = opToLoanId.find(&op); lidIt != opToLoanId.end())
            cur.reset(lidIt->second);
          if (auto pIt = valLoans.find(ownReborrow.getParent()); pIt != valLoans.end())
          {
            for (unsigned id : pIt->second)
              markLoanAndAncestors(cur, id, useLoc);
          }
          Value parentSlot = resolvePlace(ownReborrow.getParent()).root;
          if (auto sIt = slotLoans.find(parentSlot); sIt != slotLoans.end())
          {
            for (unsigned id : sIt->second)
              markLoanAndAncestors(cur, id, useLoc);
          }
          continue;
        }

        if (auto ownMove = mlir::dyn_cast<OwnMoveOp>(&op))
        {
          if (auto vIt = valLoans.find(ownMove.getValue()); vIt != valLoans.end())
          {
            for (unsigned id : vIt->second)
              markLoanAndAncestors(cur, id, useLoc);
          }
          continue;
        }

        // Reading a borrow-holding slot via LoadOp makes its loans live!
        if (auto load = mlir::dyn_cast<LoadOp>(&op))
        {
          Value slot = resolvePlace(load.getOperand()).root;
          if (auto sIt = slotLoans.find(slot); sIt != slotLoans.end())
          {
            for (unsigned id : sIt->second)
              markLoanAndAncestors(cur, id, useLoc);
          }
          if (auto vIt = valLoans.find(load.getOperand()); vIt != valLoans.end())
          {
            for (unsigned id : vIt->second)
              markLoanAndAncestors(cur, id, useLoc);
          }
          continue;
        }

        // Any other op using an SSA value carrying a loan keeps that loan live.
        for (Value operand : op.getOperands())
        {
          if (auto vIt = valLoans.find(operand); vIt != valLoans.end())
          {
            for (unsigned id : vIt->second)
              markLoanAndAncestors(cur, id, useLoc);
          }
        }
      }

      if (cur != liveIn[&block])
      {
        liveIn[&block] = cur;
        return true;
      }
      return false;
    };

    bool changed = true;
    unsigned iter = 0;
    while (changed && iter < 32)
    {
      changed = false;
      ++iter;
      for (Block& block : llvm::reverse(fn.getBody()))
      {
        if (transferBlock(block, false))
          changed = true;
      }
    }

    // Final recording pass to populate liveLoansAfterOp cleanly.
    for (Block& block : fn.getBody())
      transferBlock(block, true);
  }

  // Helper to emit a structured diagnostic with optional notes.
  void emitBorrowError(
    Operation* op,
    StringRef key,
    const std::string& msg,
    std::optional<std::pair<LocationAttr, std::string>> note1 = std::nullopt,
    std::optional<std::pair<LocationAttr, std::string>> note2 = std::nullopt)
  {
    if (!reportedOps.insert({ op, key }).second)
      return;
    hadError = true;
    auto diag = mlir::emitError(cleanLoc(op->getLoc()), msg);
    if (note1 && note1->first)
      diag.attachNote(Location(note1->first)) << note1->second;
    if (note2 && note2->first)
      diag.attachNote(Location(note2->first)) << note2->second;
  }

  void checkLoanConflict(
    Operation* op,
    const llvm::SmallBitVector& activeLiveLoans,
    const Place& targetPlace,
    bool isWrite,
    StringRef actionDesc,
    int ignoreLoanId = -1,
    const Loan* newLoan = nullptr)
  {
    if (!targetPlace.isValid())
      return;

    for (int id = activeLiveLoans.find_first(); id >= 0; id = activeLiveLoans.find_next(id))
    {
      if (id == ignoreLoanId)
        continue;
      const Loan& active = loans[id];
      if (active.kind == BorrowKind::Region)
        continue;
      if (ignoreLoanId >= 0 && isAncestorLoan(static_cast<unsigned>(id), static_cast<unsigned>(ignoreLoanId)))
        continue;
      if (newLoan && loansAreDisjointSiblings(active, *newLoan))
        continue;
      if (!placesOverlap(active.place, targetPlace))
        continue;

      const bool conflict = isWrite || active.kind == BorrowKind::Mut;
      if (!conflict)
        continue;

      const std::string name = placeDisplayName(targetPlace.root);
      const std::string activeKindStr =
        active.kind == BorrowKind::Mut ? "mutable borrow" : "shared borrow";
      std::string msg = "cannot " + actionDesc.str() + " `" + name + "` while it has an active " +
                        activeKindStr;
      std::optional<std::pair<LocationAttr, std::string>> n1(
        { active.originLoc, activeKindStr + " starts here" });
      std::optional<std::pair<LocationAttr, std::string>> n2;
      if (auto useIt = lastUseLocOfLoan.find(static_cast<unsigned>(id));
          useIt != lastUseLocOfLoan.end())
      {
        n2 = { useIt->second, activeKindStr + " is later used here" };
      }
      emitBorrowError(op, "loan_conflict", msg, n1, n2);
      return;
    }
  }

  // Step 3: Forward fixed-point MoveState + ActiveLoans verification.
  void verifyForward()
  {
    struct SlotState
    {
      MoveState state = MoveState::Uninit;
      LocationAttr lastTransitionLoc;
    };

    using MoveMap = llvm::DenseMap<Value, SlotState>;
    const unsigned numLoans = static_cast<unsigned>(loans.size());

    llvm::DenseMap<Block*, MoveMap> blockMoveIn;
    llvm::DenseMap<Block*, MoveMap> blockMoveOut;
    llvm::DenseMap<Block*, llvm::SmallBitVector> blockLoansIn;
    llvm::DenseMap<Block*, llvm::SmallBitVector> blockLoansOut;

    for (Block& block : fn.getBody())
    {
      blockLoansIn[&block] = llvm::SmallBitVector(numLoans, false);
      blockLoansOut[&block] = llvm::SmallBitVector(numLoans, false);
    }

    // Seed entry block: parameter allocas and entry parameter loans start active.
    Block& entryBlock = fn.front();
    for (const Loan& l : loans)
    {
      if (l.paramSourceIdx >= 0 && l.place.isValid() &&
          mlir::isa<BlockArgument>(l.place.root))
      {
        blockLoansIn[&entryBlock].set(l.id);
      }
    }

    auto transferBlock = [&](Block& block, bool emitDiagnostics) -> bool
    {
      MoveMap moveState;
      llvm::SmallBitVector activeLoans(numLoans, false);

      if (&block == &entryBlock)
      {
        activeLoans = blockLoansIn[&entryBlock];
      }
      else
      {
        bool firstPred = true;
        for (Block* pred : block.getPredecessors())
        {
          activeLoans |= blockLoansOut[pred];
          const MoveMap& predMap = blockMoveOut[pred];
          if (firstPred)
          {
            moveState = predMap;
            firstPred = false;
          }
          else
          {
            // Join all keys present in either map.
            llvm::DenseSet<Value> allKeys;
            for (const auto& kv : moveState)
              allKeys.insert(kv.first);
            for (const auto& kv : predMap)
              allKeys.insert(kv.first);
            for (Value k : allKeys)
            {
              SlotState a = moveState.lookup(k);
              SlotState b = predMap.lookup(k);
              SlotState joined;
              joined.state = joinMoveState(a.state, b.state);
              joined.lastTransitionLoc =
                (a.state == MoveState::Moved || a.state == MoveState::Freed)
                ? a.lastTransitionLoc
                : b.lastTransitionLoc;
              moveState[k] = joined;
            }
          }
        }
      }

      // Track whether a block has already started seeing parameter/local stores.
      for (Operation& op : block)
      {
        // Prune active loans to ONLY those live AFTER this op (NLL!).
        llvm::SmallBitVector liveAfter(numLoans, false);
        if (auto lIt = liveLoansAfterOp.find(&op); lIt != liveLoansAfterOp.end())
          liveAfter = lIt->second;

        llvm::SmallBitVector activeLive = activeLoans;
        if (numLoans > 0)
          activeLive &= liveAfter;

        // 1. AllocaOp for affine local starts Live (Go zero-initializes locals).
        if (auto alloca = mlir::dyn_cast<AllocaOp>(&op))
        {
          if (affineSlots.contains(alloca.getResult()))
          {
            moveState[alloca.getResult()] = { MoveState::Live, cleanLoc(alloca.getLoc()) };
          }
          continue;
        }

        // 2. OwnMoveOp: requires Live, checks no active loans, transitions to Moved.
        if (auto ownMove = mlir::dyn_cast<OwnMoveOp>(&op))
        {
          if (ownMove.getPlace())
          {
            Place place = resolvePlace(ownMove.getPlace());
            Value slot = place.root;
            if (emitDiagnostics)
            {
              checkLoanConflict(&op, activeLive, place, /*isWrite=*/true, "move");
              if (affineSlots.contains(slot))
              {
                SlotState st = moveState.lookup(slot);
                const std::string name = placeDisplayName(slot);
                if (st.state == MoveState::Moved)
                {
                  emitBorrowError(
                    &op,
                    "use_after_move",
                    "use of moved value `" + name + "`",
                    std::make_pair(st.lastTransitionLoc, "value previously moved here"));
                }
                else if (st.state == MoveState::MaybeMoved)
                {
                  emitBorrowError(
                    &op,
                    "use_after_maybe_move",
                    "use of possibly-moved value `" + name + "`",
                    std::make_pair(st.lastTransitionLoc, "value moved on a path here"));
                }
                else if (st.state == MoveState::Freed)
                {
                  emitBorrowError(
                    &op,
                    "use_after_free",
                    "use of freed value `" + name + "`",
                    std::make_pair(st.lastTransitionLoc, "value freed here"));
                }
              }
            }
            if (affineSlots.contains(slot))
              moveState[slot] = { MoveState::Moved, cleanLoc(op.getLoc()) };
          }
          continue;
        }

        // 3. OwnDropOp: requires Live, checks no active loans, transitions to Freed.
        if (auto ownDrop = mlir::dyn_cast<OwnDropOp>(&op))
        {
          Place place = resolvePlace(ownDrop.getPlace());
          Value slot = place.root;
          if (emitDiagnostics)
          {
            checkLoanConflict(&op, activeLive, place, /*isWrite=*/true, "free");
            if (affineSlots.contains(slot))
            {
              SlotState st = moveState.lookup(slot);
              const std::string name = placeDisplayName(slot);
              if (st.state == MoveState::Moved)
              {
                emitBorrowError(
                  &op,
                  "drop_moved",
                  "cannot free moved value `" + name + "`",
                  std::make_pair(st.lastTransitionLoc, "value moved here"));
              }
              else if (st.state == MoveState::MaybeMoved)
              {
                emitBorrowError(
                  &op,
                  "drop_maybe_moved",
                  "cannot free possibly-moved value `" + name + "`",
                  std::make_pair(st.lastTransitionLoc, "value moved on a path here"));
              }
              else if (st.state == MoveState::Freed)
              {
                emitBorrowError(
                  &op,
                  "double_free",
                  "double free of `" + name + "`",
                  std::make_pair(st.lastTransitionLoc, "value already freed here"));
              }
            }
          }
          if (affineSlots.contains(slot))
            moveState[slot] = { MoveState::Freed, cleanLoc(op.getLoc()) };
          continue;
        }

        // 4. OwnBorrowOp: checks target is Live, checks loan conflict, activates loan.
        if (auto ownBorrow = mlir::dyn_cast<OwnBorrowOp>(&op))
        {
          auto lidIt = opToLoanId.find(&op);
          if (lidIt != opToLoanId.end())
          {
            const Loan& l = loans[lidIt->second];
            if (emitDiagnostics && l.kind != BorrowKind::Region)
            {
              const bool isMut = l.kind == BorrowKind::Mut;
              checkLoanConflict(
                &op,
                activeLive,
                l.place,
                isMut,
                isMut ? "mutably borrow" : "borrow",
                static_cast<int>(l.id),
                &l);
              if (affineSlots.contains(l.place.root))
              {
                SlotState st = moveState.lookup(l.place.root);
                const std::string name = placeDisplayName(l.place.root);
                if (st.state == MoveState::Moved || st.state == MoveState::MaybeMoved)
                {
                  emitBorrowError(
                    &op,
                    "borrow_moved",
                    "cannot borrow moved value `" + name + "`",
                    std::make_pair(st.lastTransitionLoc, "value moved here"));
                }
                else if (st.state == MoveState::Freed)
                {
                  emitBorrowError(
                    &op,
                    "borrow_freed",
                    "cannot borrow freed value `" + name + "`",
                    std::make_pair(st.lastTransitionLoc, "value freed here"));
                }
              }
            }
            activeLoans.set(l.id);
          }
          continue;
        }

        // 5. OwnReborrowOp: checks parent compatibility, checks conflicts, activates child loan.
        if (auto ownReborrow = mlir::dyn_cast<OwnReborrowOp>(&op))
        {
          if (isImplicitAutoReborrowForPtr(ownReborrow))
            continue;
          auto lidIt = opToLoanId.find(&op);
          if (lidIt != opToLoanId.end())
          {
            const Loan& child = loans[lidIt->second];
            if (emitDiagnostics)
            {
              if (child.parentLoanId >= 0)
              {
                const Loan& parent = loans[child.parentLoanId];
                if (parent.kind == BorrowKind::Shared && child.kind == BorrowKind::Mut)
                {
                  emitBorrowError(
                    &op,
                    "upgrade_shared_to_mut",
                    "cannot create mutable borrow from read-only borrow",
                    std::make_pair(parent.originLoc, "read-only borrow originates here"));
                }
              }
              if (!ownReborrow.getDisjoint())
              {
                const bool isMut = child.kind == BorrowKind::Mut;
                checkLoanConflict(
                  &op,
                  activeLive,
                  child.place,
                  isMut,
                  isMut ? "mutably reborrow" : "reborrow",
                  static_cast<int>(child.id),
                  &child);
              }
            }
            activeLoans.set(child.id);
          }
          continue;
        }

        // 6. OwnRegionResetOp: reject if any active live Region loan matches regionRoot.
        if (auto resetOp = mlir::dyn_cast<OwnRegionResetOp>(&op))
        {
          if (emitDiagnostics)
          {
            Value regionRoot = resolveRegionRoot(resetOp.getRegion());
            for (int id = activeLive.find_first(); id >= 0; id = activeLive.find_next(id))
            {
              const Loan& l = loans[id];
              if (l.kind == BorrowKind::Region && l.place.root == regionRoot)
              {
                std::optional<std::pair<LocationAttr, std::string>> n2;
                if (auto uIt = lastUseLocOfLoan.find(static_cast<unsigned>(id));
                    uIt != lastUseLocOfLoan.end())
                {
                  n2 = { uIt->second, "arena-allocated value is still used here" };
                }
                emitBorrowError(
                  &op,
                  "arena_reset_while_live",
                  "cannot reset or free arena while arena-allocated value is still live",
                  std::make_pair(l.originLoc, "arena allocation occurs here"),
                  n2);
                break;
              }
            }
          }
          continue;
        }

        // 7. OwnCheckAccessOp: reject Write access on Shared / read-only borrow.
        if (auto checkOp = mlir::dyn_cast<OwnCheckAccessOp>(&op))
        {
          if (emitDiagnostics && checkOp.getKind() == AccessKind::Write)
          {
            Value target = checkOp.getTarget();
            if (isReadOnlyBorrowType(target.getType()) || readOnlyPtrs.count(target))
            {
              emitBorrowError(&op, "write_through_ref", "cannot mutate through read-only borrow");
            }
          }
          continue;
        }

        // 8. StoreOp: check immutability, check active loans, re-initialize affine slots.
        if (auto storeOp = mlir::dyn_cast<StoreOp>(&op))
        {
          Value addr = storeOp.getAddr();
          Place dstPlace = resolvePlace(addr);

          if (emitDiagnostics)
          {
            // Writing through a read-only pointer (Ref.Ptr() or //sigo:ro receiver).
            if (auto roIt = readOnlyPtrs.find(addr); roIt != readOnlyPtrs.end())
            {
              emitBorrowError(
                &op,
                "write_through_ro",
                "cannot assign through read-only borrow or //sigo:ro receiver",
                std::make_pair(roIt->second, "read-only pointer originates here"));
            }
            else if (dstPlace.isValid() && !readOnlyPtrs.count(addr))
            {
              // Direct mutation of a local variable while it is borrowed.
              if (mlir::isa_and_nonnull<AllocaOp>(dstPlace.root.getDefiningOp()))
              {
                checkLoanConflict(&op, activeLive, dstPlace, /*isWrite=*/true, "mutate");
              }
            }
          }

          // Whole-slot store into an affine alloca re-initializes it to Live.
          if (dstPlace.isValid() && dstPlace.path.empty() && affineSlots.contains(dstPlace.root))
          {
            moveState[dstPlace.root] = { MoveState::Live, cleanLoc(op.getLoc()) };
          }
          continue;
        }

        // 9. LoadOp: reject reading a Moved/Freed affine slot or reading a mutably-borrowed place.
        if (auto loadOp = mlir::dyn_cast<LoadOp>(&op))
        {
          if (emitDiagnostics)
          {
            Place srcPlace = resolvePlace(loadOp.getOperand());
            if (srcPlace.isValid() && mlir::isa_and_nonnull<AllocaOp>(srcPlace.root.getDefiningOp()))
            {
              // Check use-after-move / use-after-free on affine slot.
              if (affineSlots.contains(srcPlace.root))
              {
                SlotState st = moveState.lookup(srcPlace.root);
                const std::string name = placeDisplayName(srcPlace.root);
                if (st.state == MoveState::Moved)
                {
                  emitBorrowError(
                    &op,
                    "load_moved",
                    "use of moved value `" + name + "`",
                    std::make_pair(st.lastTransitionLoc, "value moved here"));
                }
                else if (st.state == MoveState::MaybeMoved)
                {
                  emitBorrowError(
                    &op,
                    "load_maybe_moved",
                    "use of possibly-moved value `" + name + "`",
                    std::make_pair(st.lastTransitionLoc, "value moved on a path here"));
                }
                else if (st.state == MoveState::Freed)
                {
                  emitBorrowError(
                    &op,
                    "load_freed",
                    "use of freed value `" + name + "`",
                    std::make_pair(st.lastTransitionLoc, "value freed here"));
                }
              }

              // Direct read of a variable while it has an active Mut loan
              // (skipping loads that are merely loading a borrow handle slot itself).
              if (!slotLoans.count(srcPlace.root))
              {
                checkLoanConflict(&op, activeLive, srcPlace, /*isWrite=*/false, "read");
              }
            }
          }
          continue;
        }

        // 10. CallOp: check trusted bridges, mutating methods on read-only ptrs,
        //     mutating pointer-receiver methods while borrowed, and affine args.
        if (auto callOp = mlir::dyn_cast<CallOp>(&op))
        {
          if (emitDiagnostics && callOp.getCallee())
          {
            const StringRef callee = *callOp.getCallee();
            const StringRef base = baseSymbolName(callee);

            // Reject mem.UnsafeRaw* outside //sigo:trusted functions.
            if (isTrustedBridgeSymbol(callee) && !fn->hasAttr("go.trusted"))
            {
              emitBorrowError(
                &op,
                "untrusted_raw_bridge",
                "call to `" + base.str() + "` is only allowed inside //sigo:trusted functions");
            }

            // Check pointer-receiver method calls.
            auto calleeIt = funcMap.find(callee);
            if (!callOp.getCallOperands().empty())
            {
              Value recv = callOp.getCallOperands()[0];
              bool isPtrRecvCall = false;
              bool calleeIsRo = false;

              if (calleeIt != funcMap.end())
              {
                FuncOp calleeFn = calleeIt->second;
                if (Type rType = calleeFn.getFunctionType().getReceiver())
                {
                  isPtrRecvCall = mlir::isa<PointerType>(rType);
                  if (auto modeAttr = calleeFn->getAttrOfType<StringAttr>("go.receiver_mode"))
                    calleeIsRo = (modeAttr.getValue() == "ro");
                }
              }
              if (isReadOnlyMemAccessor(callee))
                calleeIsRo = true;
              if (isMutatingMemMethod(callee))
              {
                isPtrRecvCall = mlir::isa<PointerType>(recv.getType());
                calleeIsRo = false;
              }

              if (isPtrRecvCall)
              {
                // Calling a mutating method through a read-only pointer (Ref.Ptr() or //sigo:ro).
                if (!calleeIsRo)
                {
                  if (auto roIt = readOnlyPtrs.find(recv); roIt != readOnlyPtrs.end())
                  {
                    emitBorrowError(
                      &op,
                      "mut_method_on_ro",
                      "cannot call mutating method `" + base.str() + "` through read-only borrow",
                      std::make_pair(roIt->second, "read-only pointer originates here"));
                  }
                }

                // Calling a method directly on a local variable while it is borrowed.
                // Skip mem.Box/Slice.Ref/Mut and Drop methods (checked by OwnBorrowOp/OwnDropOp).
                if (base != "mem.Box.Ref" && base != "mem.Box.Mut" &&
                    base != "mem.Slice.Ref" && base != "mem.Slice.Mut" &&
                    base != "mem.Box.Free" && base != "mem.Slice.Free" &&
                    base != "mem.Map.Free" && base != "mem.Chan.Free" &&
                    base != "arena.Arena.Reset" && base != "arena.Arena.Free")
                {
                  Place recvPlace = resolvePlace(recv);
                  if (recvPlace.isValid() &&
                      mlir::isa_and_nonnull<AllocaOp>(recvPlace.root.getDefiningOp()))
                  {
                    if (affineSlots.contains(recvPlace.root))
                    {
                      SlotState st = moveState.lookup(recvPlace.root);
                      const std::string name = placeDisplayName(recvPlace.root);
                      if (st.state == MoveState::Moved || st.state == MoveState::MaybeMoved)
                      {
                        emitBorrowError(
                          &op,
                          "call_on_moved",
                          "use of moved value `" + name + "`",
                          std::make_pair(st.lastTransitionLoc, "value moved here"));
                      }
                      else if (st.state == MoveState::Freed)
                      {
                        emitBorrowError(
                          &op,
                          "call_on_freed",
                          "use of freed value `" + name + "`",
                          std::make_pair(st.lastTransitionLoc, "value freed here"));
                      }
                    }
                    checkLoanConflict(
                      &op,
                      activeLive,
                      recvPlace,
                      /*isWrite=*/!calleeIsRo,
                      calleeIsRo ? "read" : "mutate");
                  }
                }
              }
            }
          }
          continue;
        }

        // 10b. CCallOp: enforce const/mut borrow safety and noescape rules on
        //      pointers passed to C functions inside checked/safe functions.
        if (auto ccallOp = mlir::dyn_cast<CCallOp>(&op))
        {
          if (emitDiagnostics)
          {
            const StringRef callee = ccallOp.getCallee();
            const uint64_t noescapeMask = static_cast<uint64_t>(ccallOp.getNoescapeMask());
            const uint64_t readonlyMask = static_cast<uint64_t>(ccallOp.getReadonlyMask());
            const bool isTrusted = fn->hasAttr("go.trusted");
            const auto args = ccallOp.getCallOperands();

            for (unsigned i = 0; i < args.size(); ++i)
            {
              Value arg = args[i];
              const bool isPtrArg = mlir::isa<PointerType>(arg.getType()) || isBorrowHandleType(arg.getType());
              if (!isPtrArg)
                continue;

              const bool isNoEscape = (i < 64) && ((noescapeMask & (uint64_t(1) << i)) != 0);
              const bool isReadOnly = (i < 64) && ((readonlyMask & (uint64_t(1) << i)) != 0);

              // Reject passing a read-only borrow (mem.Ref / Ref.Ptr()) to a
              // mutable (non-const) C pointer parameter.
              if (!isReadOnly)
              {
                if (auto roIt = readOnlyPtrs.find(arg); roIt != readOnlyPtrs.end())
                {
                  emitBorrowError(
                    &op,
                    "c_mut_on_ro",
                    "cannot pass read-only borrow to mutable C parameter of `" + callee.str() + "`",
                    std::make_pair(roIt->second, "read-only borrow originates here"));
                }
              }

              // Check loan conflicts against local stack places passed to C.
              Place argPlace = resolvePlace(arg);
              if (argPlace.isValid() &&
                  mlir::isa_and_nonnull<AllocaOp>(argPlace.root.getDefiningOp()))
              {
                checkLoanConflict(
                  &op,
                  activeLive,
                  argPlace,
                  /*isWrite=*/!isReadOnly,
                  isReadOnly ? "read" : "mutate");
              }

              // In //sigo:safe (non-trusted) functions, reject passing a Go
              // pointer to an escaping C pointer parameter (e.g. void *user_data
              // without noescape); allow safe non-GC pointers (nil, .rodata
              // cstrings, C trampolines, C globals, and integer-cast handles).
              if (!isNoEscape && !isTrusted)
              {
                Operation* defOp = arg.getDefiningOp();
                const bool isNonGCPtr =
                  mlir::isa_and_nonnull<CCStringOp, CTrampolineOp, CGlobalOp, ZeroOp, IntToPtrOp>(defOp);
                if (!isNonGCPtr)
                {
                  std::optional<std::pair<LocationAttr, std::string>> note;
                  if (auto it = valLoans.find(arg); it != valLoans.end() && !it->second.empty())
                    note = { loans[it->second.front()].originLoc, "borrow originates here" };
                  emitBorrowError(
                    &op,
                    "c_escaping_pointer",
                    "cannot pass Go pointer to escaping C parameter #" + std::to_string(i) +
                      " of `" + callee.str() + "` in //sigo:safe function; mark C parameter noescape or pass a cgo.Handle / mem.Box",
                    note);
                }
              }
            }
          }
          continue;
        }

        // 11. GoOp: forbid sending borrowed references across goroutine boundary.
        if (auto goOp = mlir::dyn_cast<GoOp>(&op))
        {
          if (emitDiagnostics)
          {
            for (Value arg : goOp.getCalleeOperands())
            {
              if (isBorrowHandleType(arg.getType()) ||
                  (valLoans.count(arg) && !valLoans[arg].empty()))
              {
                std::optional<std::pair<LocationAttr, std::string>> n1;
                if (auto it = valLoans.find(arg); it != valLoans.end() && !it->second.empty())
                  n1 = { loans[it->second.front()].originLoc, "borrow originates here" };
                emitBorrowError(
                  &op,
                  "go_borrowed_arg",
                  "cannot pass borrowed reference to goroutine (`go` statement)",
                  n1);
              }
            }
          }
          continue;
        }

        // 12. ReturnOp: reject returning a borrow of a local stack variable, and
        //     verify returned borrows against explicit go.lifetime_map if present.
        if (auto retOp = mlir::dyn_cast<ReturnOp>(&op))
        {
          if (emitDiagnostics)
          {
            LifetimeInfo fnLt = readLifetimeInfo(fn);
            for (unsigned i = 0; i < retOp.getNumOperands(); ++i)
            {
              Value retVal = retOp.getOperand(i);
              auto it = valLoans.find(retVal);
              if (it == valLoans.end())
                continue;
              for (unsigned id : it->second)
              {
                const Loan& l = loans[id];
                if (l.isFromLocalAlloca)
                {
                  const std::string name = placeDisplayName(l.place.root);
                  emitBorrowError(
                    &op,
                    "return_local_borrow",
                    "cannot return borrow of local variable `" + name + "`",
                    std::make_pair(l.originLoc, "borrow of local variable starts here"));
                  continue;
                }
                if (fnLt.isExplicit && l.paramSourceIdx >= 0)
                {
                  bool permitted = false;
                  for (auto [rIdx, pIdx] : fnLt.pairs)
                  {
                    if (rIdx == static_cast<int64_t>(i) && pIdx == l.paramSourceIdx)
                    {
                      permitted = true;
                      break;
                    }
                  }
                  if (!permitted)
                  {
                    emitBorrowError(
                      &op,
                      "lifetime_mismatch",
                      "returned borrow does not match declared //sigo:lifetime contract",
                      std::make_pair(l.originLoc, "returned borrow originates here"));
                  }
                }
              }
            }
          }
          continue;
        }
      }

      bool changed = false;
      if (activeLoans != blockLoansOut[&block])
      {
        blockLoansOut[&block] = activeLoans;
        changed = true;
      }
      MoveMap& prevOut = blockMoveOut[&block];
      if (prevOut.size() != moveState.size())
      {
        prevOut = std::move(moveState);
        changed = true;
      }
      else
      {
        for (const auto& kv : moveState)
        {
          auto pIt = prevOut.find(kv.first);
          if (pIt == prevOut.end() || pIt->second.state != kv.second.state)
          {
            prevOut = std::move(moveState);
            changed = true;
            break;
          }
        }
      }
      return changed;
    };

    // Iterate forward dataflow to fixed point (handles branches and loops).
    bool changed = true;
    unsigned iter = 0;
    while (changed && iter < 32)
    {
      changed = false;
      ++iter;
      for (Block& block : fn.getBody())
      {
        if (transferBlock(block, false))
          changed = true;
      }
    }

    // Final verification pass with diagnostics enabled.
    for (Block& block : fn.getBody())
      transferBlock(block, true);
  }

  bool run()
  {
    collectLoansAndProvenance();
    computeBackwardLiveness();
    verifyForward();
    return !hadError;
  }
};

} // namespace

struct BorrowCheckPass : impl::BorrowCheckPassBase<BorrowCheckPass>
{
  using BorrowCheckPassBase::BorrowCheckPassBase;

  void runOnOperation() final
  {
    ModuleOp module = getOperation();

    StringRef safetyMode = "off";
    if (auto modeAttr = module->getAttrOfType<StringAttr>(kSafetyAttr))
      safetyMode = modeAttr.getValue();
    const bool checkAll = (safetyMode == "check" || safetyMode == "strict");
    const bool strictMode = (safetyMode == "strict");

    // Index all GoIR functions in the module.
    llvm::StringMap<FuncOp> funcMap;
    SmallVector<FuncOp, 32> toCheck;
    for (Operation& op : module.getBody()->getOperations())
    {
      auto fn = mlir::dyn_cast<FuncOp>(&op);
      if (!fn)
        continue;
      funcMap[fn.getSymName()] = fn;

      if (fn.isExternal() || fn.getBody().empty())
        continue;
      if (isInternalSkipSymbol(fn.getSymName()))
        continue;
      if (fn->hasAttr("go.trusted"))
        continue;
      if (fn->hasAttr("go.safe") || checkAll)
        toCheck.push_back(fn);
    }

    if (toCheck.empty())
      return;

    // Infer lifetimes and pointer-receiver mutability bottom-up across concrete
    // functions before checking callers.
    llvm::StringMap<LifetimeInfo> lifetimeCache;
    inferConcreteLifetimes(module, funcMap, lifetimeCache);
    inferReceiverModes(module, funcMap);

    bool anyFailed = false;
    for (FuncOp fn : toCheck)
    {
      FuncBorrowChecker checker(fn, funcMap, lifetimeCache, strictMode);
      if (!checker.run())
        anyFailed = true;
    }

    if (anyFailed)
      signalPassFailure();
  }
};

} // namespace mlir::go
