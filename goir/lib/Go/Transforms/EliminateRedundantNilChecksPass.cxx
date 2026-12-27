/// =========================================================================
/// Eliminate Redundant Nil Pointer Checks Pass
/// =========================================================================
///
/// This pass erases nil pointer checks that can never fail:
///
/// 1. Checks on pointers that are never nil: allocations (go.alloca),
///    addresses of globals (go.addressOf), interfaces just made, and
///    element addresses from the runtime's indexing helpers.
/// 2. Checks dominated by a check on the same value, or on the pointer a
///    chain of GEPs starts from. An SSA value never changes, so a check
///    proves it non-nil everywhere the check dominates, across blocks and
///    whatever stores or calls come between.
/// 3. The same through a local variable: a non-escaping stack slot stored
///    once, before every load (a parameter or receiver the prologue stores,
///    a variable assigned once), yields that stored value at each load, so
///    every load of it shares one check.
///
/// A check on the address of a field, p.f, is erased by 2 when p itself was
/// checked: the frontend checks p before taking the address. A check on &p.f
/// alone would not prove p non-nil (p.f's address is not nil when p is nil
/// and the offset isn't 0), so it is never used as proof for p.
///
/// =========================================================================

#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"

#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"

namespace mlir::go
{
#define GEN_PASS_DEF_ELIMINATEREDUNDANTNILCHECKSPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

/// Whether a pointer from this value is never nil, by what defines it.
bool isProvablyNonNull(Value v)
{
  Operation* def = v.getDefiningOp();
  if (!def)
    return false;
  // String and slice indexing helpers either panic or return a valid
  // pointer. Type descriptor globals are always valid non-null addresses.
  return isa<
    go::AddressOfOp,
    go::AllocaOp,
    go::MakeInterfaceOp,
    go::StringAddrOp,
    go::SliceAddrOp,
    go::TypeDescriptorAddrOp>(def);
}

class NilCheckEliminator
{
public:
  NilCheckEliminator(Operation* func, DominanceInfo& dom)
    : dom(dom)
  {
    func->walk([&](go::AllocaOp alloca) { recordSingleStore(alloca); });
  }

  /// canon follows bitcasts, and loads of single-store slots to the value
  /// they hold.
  Value canon(Value v) const
  {
    for (unsigned depth = 0; depth < 16; ++depth)
    {
      if (auto cast = v.getDefiningOp<go::BitcastOp>())
      {
        v = cast.getValue();
        continue;
      }
      if (auto change = v.getDefiningOp<go::ChangeInterfaceOp>())
      {
        v = change.getValue();
        continue;
      }
      if (auto ifaceType = v.getDefiningOp<go::InterfaceTypeOp>())
      {
        // An interface's type descriptor pointer is nil iff the interface is nil.
        v = ifaceType.getIface();
        continue;
      }
      if (auto ifaceData = v.getDefiningOp<go::InterfaceDataOp>())
      {
        // Only unwrap the data word when the interface's origin is a concrete
        // MakeInterfaceOp; the boxed pointer itself may still be a typed nil.
        Value origin = canon(ifaceData.getIface());
        if (auto makeOp = origin.getDefiningOp<go::MakeInterfaceOp>())
        {
          v = makeOp.getValue();
          continue;
        }
        return v;
      }
      auto load = v.getDefiningOp<go::LoadOp>();
      if (!load || load.getIsVolatile() || load.getIsAtomic())
        return v;
      auto alloca = load.getOperand().getDefiningOp<go::AllocaOp>();
      if (!alloca)
        return v;
      auto it = singleStore.find(alloca.getOperation());
      if (it == singleStore.end())
        return v;
      go::StoreOp store = it->second;
      if (!dom.properlyDominates(store.getOperation(), load.getOperation()))
        return v;
      v = store.getValue();
    }
    return v;
  }

  /// root is the pointer v's chain of GEPs starts from.
  Value root(Value v) const
  {
    v = canon(v);
    for (unsigned depth = 0; depth < 16; ++depth)
    {
      auto gep = v.getDefiningOp<go::GetElementPointerOp>();
      if (!gep)
        break;
      v = canon(gep.getValue());
    }
    return v;
  }

  void run(Operation* func)
  {
    // Every check is recorded before any is judged: blocks are visited in
    // region order, not dominance order. Dominance is a strict partial
    // order, so the checks no other check on the same value dominates stay,
    // and every check erased is dominated by one of them.
    SmallVector<go::NilPointerCheckOp> checks;
    func->walk(
      [&](go::NilPointerCheckOp check)
      {
        checks.push_back(check);
        checksOf[canon(check.getAddr())].push_back(check.getOperation());
      });

    SmallVector<go::NilPointerCheckOp> redundant;
    for (go::NilPointerCheckOp check : checks)
    {
      const Value key = canon(check.getAddr());
      const Value base = root(check.getAddr());
      if (isProvablyNonNull(key) || isProvablyNonNull(base) || provenBy(key, check) ||
          (base != key && provenBy(base, check)))
        redundant.push_back(check);
    }
    for (go::NilPointerCheckOp check : redundant)
      check.erase();
  }

private:
  /// recordSingleStore records alloca's one store if alloca is a stack slot
  /// nothing but direct loads, stores to it and nil checks use.
  void recordSingleStore(go::AllocaOp alloca)
  {
    go::StoreOp store;
    for (Operation* user : alloca->getUsers())
    {
      if (auto s = dyn_cast<go::StoreOp>(user))
      {
        // Stored as a value, the address escapes.
        if (s.getAddr() != alloca.getResult() || s.getValue() == alloca.getResult() || store ||
            s.getIsVolatile() || s.getIsAtomic())
          return;
        store = s;
        continue;
      }
      if (isa<go::LoadOp, go::NilPointerCheckOp>(user))
        continue;
      return;
    }
    if (store)
      singleStore[alloca.getOperation()] = store;
  }

  bool provenBy(Value key, go::NilPointerCheckOp check) const
  {
    auto it = checksOf.find(key);
    if (it == checksOf.end())
      return false;
    for (Operation* prior : it->second)
      if (dom.properlyDominates(prior, check.getOperation()))
        return true;
    return false;
  }

  DominanceInfo& dom;
  DenseMap<Operation*, go::StoreOp> singleStore;
  DenseMap<Value, SmallVector<Operation*, 2>> checksOf;
};

} // namespace

struct EliminateRedundantNilChecksPass
  : public impl::EliminateRedundantNilChecksPassBase<EliminateRedundantNilChecksPass>
{
  using Base::Base;

  void runOnOperation() override
  {
    DominanceInfo& dom = getAnalysis<DominanceInfo>();
    NilCheckEliminator eliminator(getOperation(), dom);
    eliminator.run(getOperation());
    markAnalysesPreserved<DominanceInfo>();
  }
};

} // namespace mlir::go
