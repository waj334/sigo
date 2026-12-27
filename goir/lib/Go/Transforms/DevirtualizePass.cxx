#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/ADT/StringSet.h>

#include <mlir/IR/Builders.h>
#include <mlir/IR/Dominance.h>
#include <mlir/Pass/Pass.h>

#include "Go/IR/GoOps.h"
#include "Go/IR/GoTypes.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/Util.h"
#include "Go/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_DEVIRTUALIZEPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

struct DevirtOptConfig
{
  bool enabled = false;
  bool enablePolymorphic = false;
  bool enableOpenWorldSpeculative = false;
  bool enablePolymorphicSpecialCalls = false;
  unsigned maxPolymorphicTargets = 0;
};

DevirtOptConfig parseOptConfig(StringRef level, unsigned userMaxPoly)
{
  DevirtOptConfig cfg;
  if (level.empty() || level == "0")
  {
    cfg.enabled = false;
    return cfg;
  }

  cfg.enabled = true;
  if (level == "z")
  {
    // Under -Oz: local + closed-world monomorphic always shrink code size;
    // closed-world 2-way inline dispatch avoids interfaceLookUp without bloat.
    cfg.enablePolymorphic = userMaxPoly >= 2;
    cfg.enableOpenWorldSpeculative = false;
    cfg.enablePolymorphicSpecialCalls = false;
    cfg.maxPolymorphicTargets = std::min<unsigned>(userMaxPoly, 2);
  }
  else if (level == "s" || level == "1")
  {
    cfg.enablePolymorphic = userMaxPoly >= 2;
    cfg.enableOpenWorldSpeculative = false;
    cfg.enablePolymorphicSpecialCalls = false;
    cfg.maxPolymorphicTargets = std::min<unsigned>(userMaxPoly, 2);
  }
  else
  {
    // -O2 / -O3
    cfg.enablePolymorphic = userMaxPoly >= 2;
    cfg.enableOpenWorldSpeculative = true;
    cfg.enablePolymorphicSpecialCalls = userMaxPoly >= 2;
    cfg.maxPolymorphicTargets = userMaxPoly;
  }
  return cfg;
}

struct MethodCandidate
{
  mlir::Type concreteType;
  FuncOp calleeFunc;
  bool concreteIsPtr = false;
  bool logicalPtrRecv = false;
  bool actualPtrRecv = false;
};

struct KnownConcrete
{
  mlir::Type dynamicType;
  // Non-null only when a single dominating MakeInterfaceOp provides the data pointer.
  mlir::Value directDataPtr;
  // True when directDataPtr already holds a packed direct-in-word scalar (go.direct).
  bool directDataIsPacked = false;
};

/// Returns the logical Go method signature for a go.func (matching TypeConverter.cxx).
FunctionType getLogicalFuncType(FuncOp funcOp)
{
  if (auto origAttr = funcOp->getAttrOfType<TypeAttr>("originalType"))
  {
    if (auto fnT = dyn_cast<FunctionType>(origAttr.getValue()))
    {
      return fnT;
    }
  }
  return funcOp.getFunctionType();
}

/// Computes the interface method name for a method go.func (matching TypeInfo.cxx).
StringRef getMethodName(FuncOp funcOp, StringRef methodSymName)
{
  if (auto promoted = funcOp->getAttrOfType<StringAttr>("promotedFrom"))
  {
    return promoted.getValue();
  }
  if (auto methodId = funcOp->getAttrOfType<StringAttr>("methodId"))
  {
    return methodId.getValue();
  }
  const size_t dotPos = methodSymName.find_last_of('.');
  if (dotPos != StringRef::npos)
  {
    return methodSymName.substr(dotPos + 1);
  }
  return methodSymName;
}

/// Returns true if `funcOp` directly contains a `go.recover` operation.
bool hasDirectRecover(FuncOp funcOp)
{
  bool found = false;
  funcOp.walk(
    [&](RecoverOp)
    {
      found = true;
      return WalkResult::interrupt();
    });
  return found;
}

/// Returns true if `v` is statically known to be a nil interface (`go.nil` or `go.zero`).
bool isStaticallyNilInterface(Value v)
{
  for (unsigned depth = 0; depth < 8; ++depth)
  {
    if (auto change = v.getDefiningOp<ChangeInterfaceOp>())
    {
      v = change.getValue();
      continue;
    }
    break;
  }
  return v.getDefiningOp<NilOp>() != nullptr || v.getDefiningOp<ZeroOp>() != nullptr;
}

/// Whole-program RTA & method-set index for a GoIR module.
class ModuleMethodIndex
{
public:
  explicit ModuleMethodIndex(ModuleOp module) : m_module(module)
  {
    // 1. Index all go.func symbols and generic $instance_N specializations,
    //    and detect whether reflection can synthesize arbitrary interface values.
    for (Operation& op : module.getBody()->getOperations())
    {
      auto funcOp = dyn_cast<FuncOp>(&op);
      if (!funcOp)
      {
        continue;
      }
      const StringRef symName = funcOp.getSymName();
      m_funcs[symName] = funcOp;

      if (const size_t dollarPos = symName.find("$instance_"); dollarPos != StringRef::npos)
      {
        m_genericInstances[symName.substr(0, dollarPos)].push_back(funcOp);
      }

      if (
        symName == "reflect.packEface" || symName == "reflect.Value.Interface" ||
        symName == "reflect.MakeFunc")
      {
        m_hasReflectPacking = true;
      }
    }

    // 2. Collect all instantiated boxed concrete types from every MakeInterfaceOp
    //    in the module (including global initializers and function bodies).
    module.walk(
      [&](MakeInterfaceOp makeOp)
      {
        const mlir::Type dynT = makeOp.getDynamicType();
        if (m_instantiatedSet.insert(dynT).second)
        {
          m_instantiatedTypes.push_back(dynT);
        }
      });
  }

  bool isClosedWorld() const { return !m_hasReflectPacking; }

  /// Ensures method entries for `concreteT` are populated in `m_methodsByType`.
  const DenseMap<uint32_t, MethodCandidate>& getMethodsForType(mlir::Type concreteT)
  {
    auto it = m_methodsByType.find(concreteT);
    if (it != m_methodsByType.end())
    {
      return it->second;
    }

    auto& methodMap = m_methodsByType[concreteT];

    bool isPtr = false;
    mlir::Type elemT = concreteT;
    if (auto ptrT = ::mlir::dyn_cast<PointerType>(concreteT))
    {
      isPtr = true;
      if (!ptrT.getElementType().has_value())
      {
        return methodMap;
      }
      elemT = *ptrT.getElementType();
    }

    auto namedT = ::mlir::dyn_cast<NamedType>(elemT);
    if (!namedT)
    {
      return methodMap;
    }

    // Named interfaces and pointers to interfaces do not have concrete method tables
    // (matches runtime.interfaceIsAssignable).
    if (mlir::go::isa<InterfaceType>(namedT))
    {
      return methodMap;
    }

    for (Attribute attr : namedT.getMethods())
    {
      auto symRef = dyn_cast<FlatSymbolRefAttr>(attr);
      if (!symRef)
      {
        continue;
      }
      FuncOp funcOp = resolveMethodFunc(symRef.getValue(), namedT);
      if (!funcOp)
      {
        continue;
      }

      FunctionType logicalFnT = getLogicalFuncType(funcOp);
      FunctionType actualFnT = funcOp.getFunctionType();
      if (!logicalFnT || !actualFnT)
      {
        continue;
      }

      const bool logicalPtrRecv =
        logicalFnT.hasReceiver() && mlir::go::isa<PointerType>(logicalFnT.getReceiver());
      // Value type T only has value-receiver methods in its method set;
      // pointer type *T has both value-receiver and pointer-receiver methods.
      if (!isPtr && logicalPtrRecv)
      {
        continue;
      }

      const bool actualPtrRecv =
        actualFnT.hasReceiver() && mlir::go::isa<PointerType>(actualFnT.getReceiver());

      const StringRef methodName = getMethodName(funcOp, symRef.getValue());
      const auto methodHash = static_cast<uint32_t>(
        computeMethodHash(methodName, logicalFnT.getInputs(), logicalFnT.getResults()));

      MethodCandidate cand;
      cand.concreteType = concreteT;
      cand.calleeFunc = funcOp;
      cand.concreteIsPtr = isPtr;
      cand.logicalPtrRecv = logicalPtrRecv;
      cand.actualPtrRecv = actualPtrRecv;
      methodMap.try_emplace(methodHash, cand);
    }

    return methodMap;
  }

  /// Returns true iff `concreteT` implements every method of `ifaceT`.
  bool typeImplementsInterface(mlir::Type concreteT, InterfaceType ifaceT)
  {
    const auto ifaceMethods = ifaceT.getMethods();
    if (ifaceMethods.empty())
    {
      return true;
    }

    const auto& concreteMethods = getMethodsForType(concreteT);
    if (concreteMethods.size() < ifaceMethods.size())
    {
      return false;
    }

    for (const auto& [name, sigType] : ifaceMethods)
    {
      auto sigFn = dyn_cast<FunctionType>(sigType);
      if (!sigFn)
      {
        return false;
      }
      const auto hash =
        static_cast<uint32_t>(computeMethodHash(name, sigFn.getInputs(), sigFn.getResults()));
      if (!concreteMethods.contains(hash))
      {
        return false;
      }
    }
    return true;
  }

  /// Resolves a single concrete type's implementation of `methodName` on `ifaceT`.
  std::optional<MethodCandidate>
  resolveConcreteMethod(mlir::Type concreteT, InterfaceType ifaceT, StringRef methodName)
  {
    const auto ifaceMethods = ifaceT.getMethods();
    const auto it = ifaceMethods.find(methodName.str());
    if (it == ifaceMethods.end())
    {
      return std::nullopt;
    }
    auto sigFn = dyn_cast<FunctionType>(it->second);
    if (!sigFn)
    {
      return std::nullopt;
    }
    const auto hash =
      static_cast<uint32_t>(computeMethodHash(methodName, sigFn.getInputs(), sigFn.getResults()));
    const auto& concreteMethods = getMethodsForType(concreteT);
    auto mIt = concreteMethods.find(hash);
    if (mIt == concreteMethods.end())
    {
      return std::nullopt;
    }
    return mIt->second;
  }

  /// Computes all instantiated concrete candidates implementing the FULL static
  /// interface `ifaceT` and returns their implementation of `methodName`.
  SmallVector<MethodCandidate, 4>
  collectRTACandidates(InterfaceType ifaceT, StringRef methodName)
  {
    SmallVector<MethodCandidate, 4> out;
    const auto ifaceMethods = ifaceT.getMethods();
    const auto it = ifaceMethods.find(methodName.str());
    if (it == ifaceMethods.end())
    {
      return out;
    }
    auto sigFn = dyn_cast<FunctionType>(it->second);
    if (!sigFn)
    {
      return out;
    }
    const auto targetHash =
      static_cast<uint32_t>(computeMethodHash(methodName, sigFn.getInputs(), sigFn.getResults()));

    for (mlir::Type concreteT : m_instantiatedTypes)
    {
      if (!typeImplementsInterface(concreteT, ifaceT))
      {
        continue;
      }
      const auto& concreteMethods = getMethodsForType(concreteT);
      if (auto mIt = concreteMethods.find(targetHash); mIt != concreteMethods.end())
      {
        out.push_back(mIt->second);
      }
    }
    return out;
  }

  /// Gets or creates the private GoIR helper thunk for deferring/spawning a
  /// value-receiver (or value-promoted) method called on a pointer `*U`.
  /// The thunk performs the deferred nil check on `*U` (and value load when
  /// `!actualPtrRecv`) at goroutine/defer execution time rather than registration.
  FuncOp getOrCreatePtrValThunk(const MethodCandidate& cand)
  {
    FuncOp callee = cand.calleeFunc;
    const std::string thunkName = "__devirt_ptr_val_thunk." + callee.getSymName().str();
    if (auto it = m_funcs.find(thunkName); it != m_funcs.end())
    {
      return it->second;
    }

    MLIRContext* ctx = m_module.getContext();
    OpBuilder builder(ctx);
    builder.setInsertionPointToEnd(m_module.getBody());

    // Synthetic helper functions MUST use UnknownLoc so they never steal a
    // caller op's DIScopeAttr during LLVM debug info verification.
    const Location thunkLoc = builder.getUnknownLoc();

    FunctionType actualFnT = callee.getFunctionType();
    mlir::Type ptrArgType;
    if (cand.actualPtrRecv)
    {
      ptrArgType = actualFnT.getReceiver();
    }
    else
    {
      ptrArgType = PointerType::get(ctx, actualFnT.getReceiver());
    }

    SmallVector<mlir::Type> thunkInputs;
    thunkInputs.reserve(1 + actualFnT.getNumInputs());
    thunkInputs.push_back(ptrArgType);
    thunkInputs.append(actualFnT.getInputs().begin(), actualFnT.getInputs().end());

    // GoOp/DeferOp discard return values, so the thunk returns void.
    const auto thunkFnT = FunctionType::get(ctx, thunkInputs, mlir::TypeRange{});

    auto thunkOp = FuncOp::create(builder, thunkLoc, thunkName, thunkFnT);
    thunkOp.setPrivate();

    Block* entry = thunkOp.addEntryBlock();
    builder.setInsertionPointToStart(entry);

    Value recvPtr = entry->getArgument(0);
    // Deferred nil check matching runtime.interfaceLookUp for (*U)(nil) on
    // a value-receiver method.
    NilPointerCheckOp::create(builder, thunkLoc, recvPtr);

    Value recvArg = recvPtr;
    if (!cand.actualPtrRecv)
    {
      recvArg =
        LoadOp::create(builder, thunkLoc, actualFnT.getReceiver(), recvPtr, UnitAttr{}, UnitAttr{});
    }

    SmallVector<Value> callArgs;
    callArgs.reserve(entry->getNumArguments());
    callArgs.push_back(recvArg);
    for (unsigned i = 1; i < entry->getNumArguments(); ++i)
    {
      callArgs.push_back(entry->getArgument(i));
    }

    CallOp::create(builder, thunkLoc, actualFnT.getResults(), callee.getSymName(), callArgs);
    ReturnOp::create(builder, thunkLoc, ValueRange{});

    m_funcs[thunkName] = thunkOp;
    return thunkOp;
  }

  bool calleeHasDirectRecover(FuncOp funcOp)
  {
    auto [it, inserted] = m_hasRecoverCache.try_emplace(funcOp.getOperation(), false);
    if (inserted)
    {
      it->second = hasDirectRecover(funcOp);
    }
    return it->second;
  }

private:
  FuncOp resolveMethodFunc(StringRef symName, NamedType namedT) const
  {
    if (auto it = m_funcs.find(symName); it != m_funcs.end())
    {
      return it->second;
    }

    // Generic type instantiation lookup (matches TypeInfo.cxx).
    if (auto gIt = m_genericInstances.find(symName); gIt != m_genericInstances.end())
    {
      for (FuncOp candidate : gIt->second)
      {
        FunctionType logicalFnT = getLogicalFuncType(candidate);
        if (!logicalFnT || !logicalFnT.hasReceiver())
        {
          continue;
        }
        mlir::Type recvType = logicalFnT.getReceiver();
        if (auto ptrT = ::mlir::dyn_cast<PointerType>(recvType))
        {
          if (ptrT.getElementType().has_value())
          {
            recvType = *ptrT.getElementType();
          }
        }
        if (recvType == namedT)
        {
          return candidate;
        }
      }
    }
    return nullptr;
  }

  ModuleOp m_module;
  llvm::StringMap<FuncOp> m_funcs;
  llvm::StringMap<SmallVector<FuncOp, 2>> m_genericInstances;
  SmallVector<mlir::Type> m_instantiatedTypes;
  DenseSet<mlir::Type> m_instantiatedSet;
  DenseMap<mlir::Type, DenseMap<uint32_t, MethodCandidate>> m_methodsByType;
  DenseMap<Operation*, bool> m_hasRecoverCache;
  bool m_hasReflectPacking = false;
};

/// Local intraprocedural concrete-type analyzer for a single `go.func`.
class LocalConcreteAnalyzer
{
public:
  explicit LocalConcreteAnalyzer(FuncOp funcOp) : m_dom(funcOp)
  {
    funcOp.walk([&](AllocaOp alloca) { recordSingleStore(alloca); });
  }

  std::optional<KnownConcrete> resolve(Value iface) const
  {
    SmallPtrSet<BlockArgument, 8> visiting;
    return resolveImpl(iface, visiting, /*depth=*/0);
  }

private:
  void recordSingleStore(AllocaOp alloca)
  {
    StoreOp store;
    for (Operation* user : alloca->getUsers())
    {
      if (auto s = dyn_cast<StoreOp>(user))
      {
        if (
          s.getAddr() != alloca.getResult() || s.getValue() == alloca.getResult() || store ||
          s.getIsVolatile() || s.getIsAtomic())
        {
          return;
        }
        store = s;
        continue;
      }
      if (isa<LoadOp, NilPointerCheckOp>(user))
      {
        continue;
      }
      return;
    }
    if (store)
    {
      m_singleStore[alloca.getOperation()] = store;
    }
  }

  std::optional<KnownConcrete>
  resolveImpl(Value v, SmallPtrSetImpl<BlockArgument>& visiting, unsigned depth) const
  {
    if (depth > 16 || !v)
    {
      return std::nullopt;
    }

    if (auto makeOp = v.getDefiningOp<MakeInterfaceOp>())
    {
      return KnownConcrete{
        makeOp.getDynamicType(),
        makeOp.getValue(),
        makeOp->hasAttr(kDirectIfaceAttr),
      };
    }

    if (auto changeOp = v.getDefiningOp<ChangeInterfaceOp>())
    {
      return resolveImpl(changeOp.getValue(), visiting, depth + 1);
    }

    if (auto loadOp = v.getDefiningOp<LoadOp>())
    {
      if (loadOp.getIsVolatile() || loadOp.getIsAtomic())
      {
        return std::nullopt;
      }
      auto alloca = loadOp.getOperand().getDefiningOp<AllocaOp>();
      if (!alloca)
      {
        return std::nullopt;
      }
      auto it = m_singleStore.find(alloca.getOperation());
      if (it == m_singleStore.end())
      {
        return std::nullopt;
      }
      StoreOp store = it->second;
      if (!m_dom.properlyDominates(store.getOperation(), loadOp.getOperation()))
      {
        return std::nullopt;
      }
      auto res = resolveImpl(store.getValue(), visiting, depth + 1);
      if (res && res->directDataPtr)
      {
        // Only keep directDataPtr if it dominates the load site.
        if (!m_dom.dominates(res->directDataPtr, loadOp.getOperation()))
        {
          res->directDataPtr = Value();
        }
      }
      return res;
    }

    if (auto blockArg = dyn_cast<BlockArgument>(v))
    {
      Block* owner = blockArg.getOwner();
      if (!owner || owner->isEntryBlock() || owner->hasNoPredecessors())
      {
        return std::nullopt;
      }
      if (!visiting.insert(blockArg).second)
      {
        // Cycle back-edge handled by caller.
        return std::nullopt;
      }

      mlir::Type commonDynType;
      bool sawAnyNonCycle = false;
      const unsigned argIdx = blockArg.getArgNumber();

      auto inspectIncoming = [&](Value incoming) -> bool
      {
        if (auto inArg = dyn_cast<BlockArgument>(incoming); inArg && visiting.contains(inArg))
        {
          return true;
        }
        auto sub = resolveImpl(incoming, visiting, depth + 1);
        if (!sub)
        {
          return false;
        }
        if (!sawAnyNonCycle)
        {
          commonDynType = sub->dynamicType;
          sawAnyNonCycle = true;
        }
        else if (commonDynType != sub->dynamicType)
        {
          return false;
        }
        return true;
      };

      bool allMatch = true;
      for (Block* pred : owner->getPredecessors())
      {
        Operation* term = pred->getTerminator();
        if (auto br = dyn_cast<BranchOp>(term))
        {
          if (br.getDest() == owner)
          {
            if (argIdx >= br.getDestOperands().size() ||
                !inspectIncoming(br.getDestOperands()[argIdx]))
            {
              allMatch = false;
              break;
            }
          }
        }
        else if (auto condBr = dyn_cast<CondBranchOp>(term))
        {
          if (condBr.getTrueDest() == owner)
          {
            if (argIdx >= condBr.getTrueDestOperands().size() ||
                !inspectIncoming(condBr.getTrueDestOperands()[argIdx]))
            {
              allMatch = false;
              break;
            }
          }
          if (condBr.getFalseDest() == owner)
          {
            if (argIdx >= condBr.getFalseDestOperands().size() ||
                !inspectIncoming(condBr.getFalseDestOperands()[argIdx]))
            {
              allMatch = false;
              break;
            }
          }
        }
        else
        {
          allMatch = false;
          break;
        }
      }

      visiting.erase(blockArg);
      if (allMatch && sawAnyNonCycle)
      {
        return KnownConcrete{ commonDynType, Value() };
      }
    }

    return std::nullopt;
  }

  DominanceInfo m_dom;
  DenseMap<Operation*, StoreOp> m_singleStore;
};

/// Validates that `cand.calleeFunc` matches the operand & result types of `callOp`.
bool isSignatureCompatible(
  const MethodCandidate& cand,
  ValueRange callArgs,
  bool checkResults,
  TypeRange expectedResults = {})
{
  FuncOp callee = cand.calleeFunc;
  FunctionType actualFnT = callee.getFunctionType();
  if (!actualFnT || !actualFnT.hasReceiver())
  {
    return false;
  }
  if (actualFnT.getNumInputs() != callArgs.size())
  {
    return false;
  }
  for (size_t i = 0; i < callArgs.size(); ++i)
  {
    if (actualFnT.getInput(i) != callArgs[i].getType())
    {
      return false;
    }
  }
  if (checkResults)
  {
    const auto actualResults = actualFnT.getResults();
    if (actualResults.size() != expectedResults.size())
    {
      return false;
    }
    for (size_t i = 0; i < actualResults.size(); ++i)
    {
      if (actualResults[i] != expectedResults[i])
      {
        return false;
      }
    }
  }
  return true;
}

/// Emits a direct `go.call` to `cand.calleeFunc` using `dataPtr` as the receiver
/// data word, inserting any required nil-pointer check and value load/unpack.
SmallVector<Value, 2> emitDirectCall(
  OpBuilder& builder,
  Location loc,
  const MethodCandidate& cand,
  Value dataPtr,
  bool dataIsDirectWord,
  unsigned ptrBits,
  ValueRange callArgs)
{
  FuncOp callee = cand.calleeFunc;
  FunctionType actualFnT = callee.getFunctionType();
  const mlir::Type actualRecvT = actualFnT.getReceiver();

  // If concrete type is *U and the logical method is a value-receiver method
  // (including value-promoted trampolines), nil *U must panic before calling
  // (matching runtime.interfaceLookUp).
  if (cand.concreteIsPtr && !cand.logicalPtrRecv)
  {
    NilPointerCheckOp::create(builder, loc, dataPtr);
  }

  Value recvArg;
  if (cand.actualPtrRecv)
  {
    recvArg = dataPtr;
    if (recvArg.getType() != actualRecvT)
    {
      recvArg = BitcastOp::create(builder, loc, actualRecvT, recvArg);
    }
  }
  else if (dataIsDirectWord && isDirectIfaceScalar(actualRecvT, ptrBits))
  {
    recvArg = unpackDirectIfaceScalar(builder, loc, dataPtr, actualRecvT, ptrBits);
  }
  else
  {
    auto typedPtrT = PointerType::get(builder.getContext(), actualRecvT);
    Value typedPtr = dataPtr;
    if (typedPtr.getType() != typedPtrT)
    {
      typedPtr = BitcastOp::create(builder, loc, typedPtrT, typedPtr);
    }
    recvArg = LoadOp::create(builder, loc, actualRecvT, typedPtr, UnitAttr{}, UnitAttr{});
  }

  SmallVector<Value> allArgs;
  allArgs.reserve(1 + callArgs.size());
  allArgs.push_back(recvArg);
  allArgs.append(callArgs.begin(), callArgs.end());

  auto directCall =
    CallOp::create(builder, loc, actualFnT.getResults(), callee.getSymName(), allArgs);
  return SmallVector<Value, 2>(directCall->getResults().begin(), directCall->getResults().end());
}

/// Emits a direct `go.call_go` or `go.call_defer` for `cand`, using the deferred
/// pointer-to-value helper thunk when `concreteIsPtr && !logicalPtrRecv`.
template<typename SpecialCallOpT>
void emitDirectSpecialCall(
  OpBuilder& builder,
  Location loc,
  ModuleMethodIndex& index,
  const MethodCandidate& cand,
  Value dataPtr,
  bool dataIsDirectWord,
  unsigned ptrBits,
  ValueRange callArgs)
{
  FuncOp callee = cand.calleeFunc;
  FunctionType actualFnT = callee.getFunctionType();
  const mlir::Type actualRecvT = actualFnT.getReceiver();

  if (cand.concreteIsPtr && !cand.logicalPtrRecv)
  {
    // Defer the nil check on *U and (for non-promoted value receivers) the *U
    // dereference until the goroutine/defer actually executes.
    FuncOp thunkOp = index.getOrCreatePtrValThunk(cand);
    const mlir::Type expectedPtrT = thunkOp.getFunctionType().getInput(0);
    Value ptrArg = dataPtr;
    if (ptrArg.getType() != expectedPtrT)
    {
      ptrArg = BitcastOp::create(builder, loc, expectedPtrT, ptrArg);
    }

    SmallVector<Value> allArgs;
    allArgs.reserve(1 + callArgs.size());
    allArgs.push_back(ptrArg);
    allArgs.append(callArgs.begin(), callArgs.end());
    SpecialCallOpT::create(builder, loc, thunkOp.getSymName(), allArgs);
    return;
  }

  Value recvArg;
  if (cand.actualPtrRecv)
  {
    recvArg = dataPtr;
    if (recvArg.getType() != actualRecvT)
    {
      recvArg = BitcastOp::create(builder, loc, actualRecvT, recvArg);
    }
  }
  else if (dataIsDirectWord && isDirectIfaceScalar(actualRecvT, ptrBits))
  {
    recvArg = unpackDirectIfaceScalar(builder, loc, dataPtr, actualRecvT, ptrBits);
  }
  else
  {
    // Concrete type is a boxed value U (immutable copy inside the interface).
    auto typedPtrT = PointerType::get(builder.getContext(), actualRecvT);
    Value typedPtr = dataPtr;
    if (typedPtr.getType() != typedPtrT)
    {
      typedPtr = BitcastOp::create(builder, loc, typedPtrT, typedPtr);
    }
    recvArg = LoadOp::create(builder, loc, actualRecvT, typedPtr, UnitAttr{}, UnitAttr{});
  }

  SmallVector<Value> allArgs;
  allArgs.reserve(1 + callArgs.size());
  allArgs.push_back(recvArg);
  allArgs.append(callArgs.begin(), callArgs.end());
  SpecialCallOpT::create(builder, loc, callee.getSymName(), allArgs);
}

struct DevirtualizePass final : public impl::DevirtualizePassBase<DevirtualizePass>
{
  using DevirtualizePassBase<DevirtualizePass>::DevirtualizePassBase;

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

    const DevirtOptConfig optCfg = parseOptConfig(effectiveOptStr, this->maxPolymorphicTargets);
    if (!optCfg.enabled)
    {
      return;
    }

    ModuleMethodIndex index(module);
    const bool closedWorld = index.isClosedWorld();
    const unsigned ptrBits = getPointerBitWidth(module);

    // Collect existing functions up front so newly appended synthetic thunks
    // are not re-walked.
    SmallVector<FuncOp> funcs;
    for (Operation& op : module.getBody()->getOperations())
    {
      if (auto funcOp = dyn_cast<FuncOp>(&op))
      {
        if (!funcOp.getBody().empty())
        {
          funcs.push_back(funcOp);
        }
      }
    }

    for (FuncOp funcOp : funcs)
    {
      processFunction(funcOp, index, optCfg, closedWorld, ptrBits);
    }
  }

private:
  void processFunction(
    FuncOp funcOp,
    ModuleMethodIndex& index,
    const DevirtOptConfig& optCfg,
    bool closedWorld,
    unsigned ptrBits)
  {
    // Phase A.1: Fold TypeAssertOp when the source interface's dynamic concrete
    // type is locally known (including non-empty interface assertions such as
    // `sw, ok := w.(io.StringWriter)` inside inlined `io.WriteString`).
    {
      LocalConcreteAnalyzer local(funcOp);
      SmallVector<TypeAssertOp> asserts;
      funcOp.walk([&](TypeAssertOp op) { asserts.push_back(op); });
      for (TypeAssertOp op : asserts)
      {
        tryFoldTypeAssert(op, local, index, ptrBits);
      }
    }

    // Collect interface call / go / defer ops up front.
    SmallVector<Operation*> worklist;
    funcOp.walk(
      [&](Operation* op)
      {
        if (isa<InterfaceCallOp>(op))
        {
          worklist.push_back(op);
        }
        else if (auto goOp = dyn_cast<GoOp>(op); goOp && goOp.getIfaceValue())
        {
          worklist.push_back(op);
        }
        else if (auto deferOp = dyn_cast<DeferOp>(op); deferOp && deferOp.getIfaceValue())
        {
          worklist.push_back(op);
        }
      });

    // Phase A.2: Run all local devirtualizations before any CFG block splitting
    // so LocalConcreteAnalyzer's DominanceInfo stays valid for every lookup.
    SmallVector<Operation*> rtaWorklist;
    {
      LocalConcreteAnalyzer local(funcOp);
      for (Operation* op : worklist)
      {
        bool handled = false;
        if (auto icall = dyn_cast<InterfaceCallOp>(op))
        {
          handled = tryLocalInterfaceCall(icall, local, index, ptrBits);
        }
        else if (auto goOp = dyn_cast<GoOp>(op))
        {
          handled = tryLocalSpecialCall<GoOp>(goOp, /*isDefer=*/false, local, index, ptrBits);
        }
        else if (auto deferOp = dyn_cast<DeferOp>(op))
        {
          handled = tryLocalSpecialCall<DeferOp>(deferOp, /*isDefer=*/true, local, index, ptrBits);
        }
        if (!handled)
        {
          rtaWorklist.push_back(op);
        }
      }
    }

    if (!this->enableRTA)
    {
      return;
    }

    // Phase B: Whole-program RTA devirtualization (monomorphic & polymorphic).
    for (Operation* op : rtaWorklist)
    {
      if (auto icall = dyn_cast<InterfaceCallOp>(op))
      {
        processRTAInterfaceCall(icall, index, optCfg, closedWorld, ptrBits);
      }
      else if (auto goOp = dyn_cast<GoOp>(op))
      {
        processRTASpecialCall<GoOp>(goOp, /*isDefer=*/false, index, optCfg, closedWorld, ptrBits);
      }
      else if (auto deferOp = dyn_cast<DeferOp>(op))
      {
        processRTASpecialCall<DeferOp>(deferOp, /*isDefer=*/true, index, optCfg, closedWorld, ptrBits);
      }
    }
  }

  void tryFoldTypeAssert(
    TypeAssertOp op,
    const LocalConcreteAnalyzer& local,
    ModuleMethodIndex& index,
    unsigned ptrBits)
  {
    auto known = local.resolve(op.getValue());
    if (!known)
    {
      return;
    }

    const Location loc = op.getLoc();
    const bool hasOk = static_cast<bool>(op.getOk());
    const mlir::Type dynType = known->dynamicType;
    const mlir::Type resultType = op.getResult().getType();
    mlir::Type assertedType = resultType;
    if (auto attr = op->getAttrOfType<TypeAttr>("assertedType"))
    {
      assertedType = attr.getValue();
    }

    OpBuilder builder(op);
    const auto ptrType = PointerType::get(builder.getContext(), std::nullopt);
    const bool dataIsDirectWord = known->directDataPtr ? known->directDataIsPacked : true;

    auto getDataPtr = [&]() -> Value
    {
      if (known->directDataPtr)
      {
        return known->directDataPtr;
      }
      return InterfaceDataOp::create(builder, loc, ptrType, op.getValue());
    };

    // Case 1: Interface assertion (both empty and non-empty interfaces).
    if (auto targetIface = mlir::go::dyn_cast<InterfaceType>(assertedType))
    {
      if (!mlir::go::isa<InterfaceType>(resultType))
      {
        return;
      }
      if (index.typeImplementsInterface(dynType, targetIface))
      {
        Value newIface;
        if (known->directDataPtr)
        {
          auto newMake = MakeInterfaceOp::create(
            builder, loc, resultType, TypeAttr::get(dynType), known->directDataPtr);
          if (known->directDataIsPacked)
          {
            newMake->setAttr(kDirectIfaceAttr, builder.getUnitAttr());
          }
          newIface = newMake;
        }
        else
        {
          newIface = ChangeInterfaceOp::create(builder, loc, resultType, op.getValue());
        }
        if (hasOk)
        {
          Value trueVal =
            LiteralOp::create(builder, loc, op.getOk().getType(), builder.getBoolAttr(true));
          op.replaceAllUsesWith(ValueRange{ newIface, trueVal });
        }
        else
        {
          op.replaceAllUsesWith(ValueRange{ newIface });
        }
        op.erase();
      }
      else if (hasOk)
      {
        Value zeroVal = ZeroOp::create(builder, loc, resultType);
        Value falseVal =
          LiteralOp::create(builder, loc, op.getOk().getType(), builder.getBoolAttr(false));
        op.replaceAllUsesWith(ValueRange{ zeroVal, falseVal });
        op.erase();
      }
      return;
    }

    // Case 2: Concrete type assertion match.
    if (dynType == assertedType && resultType == dynType)
    {
      Value dataPtr = getDataPtr();
      Value extracted;
      if (mlir::go::isa<PointerType>(dynType))
      {
        extracted = dataPtr;
        if (extracted.getType() != resultType)
        {
          extracted = BitcastOp::create(builder, loc, resultType, extracted);
        }
      }
      else if (dataIsDirectWord && isDirectIfaceScalar(resultType, ptrBits))
      {
        extracted = unpackDirectIfaceScalar(builder, loc, dataPtr, resultType, ptrBits);
      }
      else
      {
        auto typedPtr = PointerType::get(builder.getContext(), resultType);
        Value ptr = dataPtr;
        if (ptr.getType() != typedPtr)
        {
          ptr = BitcastOp::create(builder, loc, typedPtr, ptr);
        }
        extracted = LoadOp::create(builder, loc, resultType, ptr, UnitAttr{}, UnitAttr{});
      }

      if (hasOk)
      {
        Value trueVal =
          LiteralOp::create(builder, loc, op.getOk().getType(), builder.getBoolAttr(true));
        op.replaceAllUsesWith(ValueRange{ extracted, trueVal });
      }
      else
      {
        op.replaceAllUsesWith(ValueRange{ extracted });
      }
      op.erase();
      return;
    }

    // Case 3: Concrete type assertion mismatch with `ok`.
    if (dynType != assertedType && hasOk)
    {
      Value zeroVal = ZeroOp::create(builder, loc, resultType);
      Value falseVal =
        LiteralOp::create(builder, loc, op.getOk().getType(), builder.getBoolAttr(false));
      op.replaceAllUsesWith(ValueRange{ zeroVal, falseVal });
      op.erase();
    }
  }

  bool tryLocalInterfaceCall(
    InterfaceCallOp op,
    const LocalConcreteAnalyzer& local,
    ModuleMethodIndex& index,
    unsigned ptrBits)
  {
    const Value iface = op.getIface();
    auto ifaceT = mlir::go::dyn_cast<InterfaceType>(iface.getType());
    if (!ifaceT)
    {
      return false;
    }

    auto known = local.resolve(iface);
    if (!known)
    {
      return false;
    }

    const Location loc = op.getLoc();
    const StringRef methodName = op.getCallee();
    const ValueRange callArgs = op.getCalleeOperands();
    const TypeRange resultTypes = op.getResultTypes();

    auto cand = index.resolveConcreteMethod(known->dynamicType, ifaceT, methodName);
    if (!cand || !isSignatureCompatible(*cand, callArgs, /*checkResults=*/true, resultTypes))
    {
      return false;
    }

    OpBuilder builder(op);
    const auto ptrType = PointerType::get(builder.getContext(), std::nullopt);
    const bool dataIsDirectWord = known->directDataPtr ? known->directDataIsPacked : true;
    Value dataPtr = known->directDataPtr
      ? known->directDataPtr
      : InterfaceDataOp::create(builder, loc, ptrType, iface).getResult();
    auto results = emitDirectCall(builder, loc, *cand, dataPtr, dataIsDirectWord, ptrBits, callArgs);
    op.replaceAllUsesWith(results);
    op.erase();
    return true;
  }

  void processRTAInterfaceCall(
    InterfaceCallOp op,
    ModuleMethodIndex& index,
    const DevirtOptConfig& optCfg,
    bool closedWorld,
    unsigned ptrBits)
  {
    const Value iface = op.getIface();
    auto ifaceT = mlir::go::dyn_cast<InterfaceType>(iface.getType());
    if (!ifaceT || isStaticallyNilInterface(iface))
    {
      return;
    }

    const Location loc = op.getLoc();
    const StringRef methodName = op.getCallee();
    const ValueRange callArgs = op.getCalleeOperands();
    const TypeRange resultTypes = op.getResultTypes();
    OpBuilder builder(op);
    const auto ptrType = PointerType::get(builder.getContext(), std::nullopt);

    auto candidates = index.collectRTACandidates(ifaceT, methodName);
    if (candidates.empty())
    {
      return;
    }

    for (const auto& cand : candidates)
    {
      if (!isSignatureCompatible(cand, callArgs, /*checkResults=*/true, resultTypes))
      {
        return;
      }
    }

    // Closed-world monomorphic: single direct call + nil-interface check.
    if (closedWorld && candidates.size() == 1)
    {
      NilPointerCheckOp::create(builder, loc, iface);
      Value dataPtr = InterfaceDataOp::create(builder, loc, ptrType, iface);
      auto results =
        emitDirectCall(builder, loc, candidates[0], dataPtr, /*dataIsDirectWord=*/true, ptrBits, callArgs);
      op.replaceAllUsesWith(results);
      op.erase();
      return;
    }

    // Polymorphic (or open-world speculative guarded) inline dispatch.
    if (!closedWorld && !optCfg.enableOpenWorldSpeculative)
    {
      return;
    }
    if (candidates.size() >= 2 && !optCfg.enablePolymorphic)
    {
      return;
    }
    if (candidates.size() > optCfg.maxPolymorphicTargets)
    {
      return;
    }

    emitPolymorphicDispatch(
      op.getOperation(),
      iface,
      candidates,
      closedWorld,
      [&](OpBuilder& b, const MethodCandidate& cand, Value dataPtr) -> SmallVector<Value, 2>
      { return emitDirectCall(b, loc, cand, dataPtr, /*dataIsDirectWord=*/true, ptrBits, callArgs); });
  }

  static bool canDevirtSpecialCandidate(
    ModuleMethodIndex& index,
    const MethodCandidate& cand,
    ValueRange callArgs,
    bool isDefer)
  {
    if (!isSignatureCompatible(cand, callArgs, /*checkResults=*/false))
    {
      return false;
    }
    // Preserve Go's direct-defer recover() frame check when a deferred
    // (*U) value-receiver call would require a wrapper thunk.
    if (
      isDefer && cand.concreteIsPtr && !cand.logicalPtrRecv &&
      index.calleeHasDirectRecover(cand.calleeFunc))
    {
      return false;
    }
    return true;
  }

  template<typename SpecialCallOpT>
  bool tryLocalSpecialCall(
    SpecialCallOpT op,
    bool isDefer,
    const LocalConcreteAnalyzer& local,
    ModuleMethodIndex& index,
    unsigned ptrBits)
  {
    const Value iface = op.getIfaceValue();
    auto ifaceT = mlir::go::dyn_cast<InterfaceType>(iface.getType());
    if (!ifaceT || !op.getMethodName())
    {
      return false;
    }

    auto known = local.resolve(iface);
    if (!known)
    {
      return false;
    }

    const Location loc = op.getLoc();
    const StringRef methodName = *op.getMethodName();
    const ValueRange callArgs = op.getCalleeOperands();

    auto cand = index.resolveConcreteMethod(known->dynamicType, ifaceT, methodName);
    if (!cand || !canDevirtSpecialCandidate(index, *cand, callArgs, isDefer))
    {
      return false;
    }

    OpBuilder builder(op);
    const auto ptrType = PointerType::get(builder.getContext(), std::nullopt);
    const bool dataIsDirectWord = known->directDataPtr ? known->directDataIsPacked : true;
    Value dataPtr = known->directDataPtr
      ? known->directDataPtr
      : InterfaceDataOp::create(builder, loc, ptrType, iface).getResult();
    emitDirectSpecialCall<SpecialCallOpT>(
      builder, loc, index, *cand, dataPtr, dataIsDirectWord, ptrBits, callArgs);
    op.erase();
    return true;
  }

  template<typename SpecialCallOpT>
  void processRTASpecialCall(
    SpecialCallOpT op,
    bool isDefer,
    ModuleMethodIndex& index,
    const DevirtOptConfig& optCfg,
    bool closedWorld,
    unsigned ptrBits)
  {
    const Value iface = op.getIfaceValue();
    auto ifaceT = mlir::go::dyn_cast<InterfaceType>(iface.getType());
    if (!ifaceT || !op.getMethodName() || isStaticallyNilInterface(iface))
    {
      return;
    }

    const Location loc = op.getLoc();
    const StringRef methodName = *op.getMethodName();
    const ValueRange callArgs = op.getCalleeOperands();
    OpBuilder builder(op);
    const auto ptrType = PointerType::get(builder.getContext(), std::nullopt);

    auto candidates = index.collectRTACandidates(ifaceT, methodName);
    if (candidates.empty())
    {
      return;
    }
    for (const auto& cand : candidates)
    {
      if (!canDevirtSpecialCandidate(index, cand, callArgs, isDefer))
      {
        return;
      }
    }

    // Closed-world monomorphic: synchronous nil-interface check + direct symbol go/defer.
    if (closedWorld && candidates.size() == 1)
    {
      NilPointerCheckOp::create(builder, loc, iface);
      Value dataPtr = InterfaceDataOp::create(builder, loc, ptrType, iface);
      emitDirectSpecialCall<SpecialCallOpT>(
        builder, loc, index, candidates[0], dataPtr, /*dataIsDirectWord=*/true, ptrBits, callArgs);
      op.erase();
      return;
    }

    // Small-polymorphic dispatch for go/defer only under closed-world at -O2/-O3
    // with at most 2 targets to keep wrapper count and code size small.
    if (!closedWorld || !optCfg.enablePolymorphicSpecialCalls || candidates.size() > 2)
    {
      return;
    }

    emitPolymorphicDispatch(
      op.getOperation(),
      iface,
      candidates,
      closedWorld,
      [&](OpBuilder& b, const MethodCandidate& cand, Value dataPtr) -> SmallVector<Value, 2>
      {
        emitDirectSpecialCall<SpecialCallOpT>(
          b, loc, index, cand, dataPtr, /*dataIsDirectWord=*/true, ptrBits, callArgs);
        return {};
      });
  }

  /// Splits the block around `op` and builds a chain of type-descriptor pointer
  /// checks dispatching to `emitCase` for each candidate, merging results in a
  /// continuation block.
  template<typename EmitCaseFn>
  void emitPolymorphicDispatch(
    Operation* op,
    Value iface,
    ArrayRef<MethodCandidate> candidates,
    bool closedWorld,
    EmitCaseFn&& emitCase)
  {
    MLIRContext* ctx = op->getContext();
    const Location loc = op->getLoc();
    const auto ptrType = PointerType::get(ctx, std::nullopt);
    const auto uintPtrType = IntegerType::get(ctx, IntegerType::Uintptr);
    const auto boolType = BooleanType::get(ctx);

    Block* curBlock = op->getBlock();
    Region* parentRegion = curBlock->getParent();

    // Split right after `op` so `mergeBlock` receives all following ops.
    Block* mergeBlock = curBlock->splitBlock(std::next(op->getIterator()));
    SmallVector<Location> argLocs(op->getNumResults(), loc);
    mergeBlock->addArguments(op->getResultTypes(), argLocs);

    // Redirect all existing uses of `op`'s results to `mergeBlock`'s arguments
    // BEFORE moving `op` (for open-world fallback) so the fallback's branch to
    // `mergeBlock` can cleanly pass `op->getResults()`.
    if (op->getNumResults() > 0)
    {
      op->replaceAllUsesWith(mergeBlock->getArguments());
    }

    OpBuilder builder(op);
    if (closedWorld)
    {
      NilPointerCheckOp::create(builder, loc, iface);
    }

    Value typePtr = InterfaceTypeOp::create(builder, loc, ptrType, iface);
    Value typeInt = PtrToIntOp::create(builder, loc, uintPtrType, typePtr);
    Value dataPtr = InterfaceDataOp::create(builder, loc, ptrType, iface);

    const size_t numChecks = closedWorld ? (candidates.size() - 1) : candidates.size();
    Block* dispatchBlock = curBlock;

    for (size_t i = 0; i < numChecks; ++i)
    {
      Block* hitBlock = new Block();
      Block* missBlock = new Block();
      parentRegion->getBlocks().insert(mergeBlock->getIterator(), hitBlock);
      parentRegion->getBlocks().insert(mergeBlock->getIterator(), missBlock);

      builder.setInsertionPointToEnd(dispatchBlock);
      // For `curBlock`, `op` is currently at the end of `curBlock`; insert before `op`.
      if (dispatchBlock == curBlock)
      {
        builder.setInsertionPoint(op);
      }

      Value candTypePtr = TypeDescriptorAddrOp::create(
        builder, loc, ptrType, TypeAttr::get(candidates[i].concreteType));
      Value candTypeInt = PtrToIntOp::create(builder, loc, uintPtrType, candTypePtr);
      Value isMatch =
        CmpIOp::create(builder, loc, boolType, CmpIPredicate::eq, typeInt, candTypeInt);
      CondBranchOp::create(builder, loc, isMatch, ValueRange{}, ValueRange{}, hitBlock, missBlock);

      builder.setInsertionPointToStart(hitBlock);
      SmallVector<Value, 2> results = emitCase(builder, candidates[i], dataPtr);
      BranchOp::create(builder, loc, results, mergeBlock);

      dispatchBlock = missBlock;
    }

    builder.setInsertionPointToStart(dispatchBlock);
    if (closedWorld)
    {
      SmallVector<Value, 2> results = emitCase(builder, candidates.back(), dataPtr);
      BranchOp::create(builder, loc, results, mergeBlock);
      op->erase();
    }
    else
    {
      op->moveBefore(dispatchBlock, dispatchBlock->end());
      builder.setInsertionPointToEnd(dispatchBlock);
      BranchOp::create(builder, loc, op->getResults(), mergeBlock);
    }
  }
};

} // namespace
} // namespace mlir::go
