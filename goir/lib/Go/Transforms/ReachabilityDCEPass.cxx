#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/ADT/StringSwitch.h>
#include <llvm/ADT/TypeSwitch.h>

#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Pass/Pass.h>

#include "Go/IR/GoOps.h"
#include "Go/IR/GoTypes.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_REACHABILITYDCEPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

// Conservative side-effect-free global initializer check matching
// GlobalInitializerPass so unused pure package globals (e.g. unicode tables)
// can be pruned before inlining, devirtualization, and LLVM lowering.
bool isPureInitializerOpName(llvm::StringRef name)
{
  return llvm::StringSwitch<bool>(name)
    .Cases({ "go.constant", "go.literal", "go.zero", "go.yield" }, true)
    .Cases(
      { "go.insert",
        "go.extract",
        "go.bitcast",
        "go.inttoptr",
        "go.ptrtoint",
        "go.zext",
        "go.itrunc" },
      true)
    .Cases({ "go.addressOf", "go.load", "go.store", "go.check.nilPtr" }, true)
    .Cases({ "go.alloca", "go.make.slice", "go.make.map", "go.make.interface" }, true)
    .Cases({ "go.slice.addr", "go.map.addr" }, true)
    .Default(false);
}

bool isDefinedBy(Value value, llvm::StringRef opName, Block* block)
{
  Operation* def = value.getDefiningOp();
  return def && def->getBlock() == block && def->getName().getStringRef() == opName;
}

bool isConstantIn(Value value, Block* block)
{
  return isDefinedBy(value, "go.constant", block) || isDefinedBy(value, "go.literal", block);
}

bool isInitializerLocalAddress(Value addr, Block* block, bool forWrite)
{
  Operation* def = addr.getDefiningOp();
  if (!def)
    return false;
  llvm::StringRef name = def->getName().getStringRef();
  if (name == "go.addressOf")
    return !forWrite;
  if (def->getBlock() != block)
    return false;
  if (name == "go.alloca")
    return true;
  if (name == "go.slice.addr")
  {
    return def->getNumOperands() == 2 &&
      isDefinedBy(def->getOperand(0), "go.make.slice", block) &&
      isConstantIn(def->getOperand(1), block);
  }
  if (name == "go.map.addr")
  {
    return def->getNumOperands() >= 1 && isDefinedBy(def->getOperand(0), "go.make.map", block);
  }
  return false;
}

bool hasSideEffectFreeInitializer(GlobalOp globalOp)
{
  Block* block = globalOp.getInitializerBlock();
  if (!block)
    return true;
  if (!globalOp.getInitializerRegion().hasOneBlock())
    return false;

  for (Operation& op : *block)
  {
    llvm::StringRef name = op.getName().getStringRef();
    if (!isPureInitializerOpName(name))
      return false;
    if (op.getNumRegions() != 0 && name != "go.constant")
      return false;

    if (name == "go.store")
    {
      if (
        op.getNumOperands() != 2 ||
        !isInitializerLocalAddress(op.getOperand(1), block, /*forWrite=*/true))
        return false;
    }
    else if (name == "go.load" || name == "go.check.nilPtr")
    {
      if (
        op.getNumOperands() != 1 ||
        !isInitializerLocalAddress(op.getOperand(0), block, /*forWrite=*/false))
        return false;
    }
    else if (name == "go.make.map")
    {
      auto mapType = dyn_cast<MapType>(baseType(op.getResult(0).getType()));
      if (!mapType || isa<InterfaceType>(baseType(mapType.getKeyType())))
        return false;
    }
    else if (name == "go.make.slice")
    {
      for (Value operand : op.getOperands())
        if (!isConstantIn(operand, block))
          return false;
    }
  }
  return true;
}

bool isRuntimeSymbol(StringRef name)
{
  return name.starts_with("runtime.") || name.starts_with("runtime/");
}

bool isUnscopedClosureSymbol(StringRef name)
{
  return name.starts_with("anon_func_") || name.starts_with("builtin_closure_");
}

StringRef getMethodInterfaceName(FuncOp fn, StringRef rawMethodSym)
{
  if (auto promoted = fn->getAttrOfType<StringAttr>("promotedFrom"))
    return promoted.getValue();
  if (auto methodId = fn->getAttrOfType<StringAttr>("methodId"))
    return methodId.getValue();
  const size_t dotPos = rawMethodSym.find_last_of('.');
  if (dotPos != StringRef::npos)
    return rawMethodSym.substr(dotPos + 1);
  return rawMethodSym;
}

struct ReachabilityDCEPass : impl::ReachabilityDCEPassBase<ReachabilityDCEPass>
{
  using ReachabilityDCEPassBase::ReachabilityDCEPassBase;

  void runOnOperation() final
  {
    ModuleOp module = getOperation();
    const bool freestanding = isFreestanding(module);
    const bool wholeProgram = module->hasAttr("go.whole_program");
    if (!wholeProgram && !freestanding)
      return;

    StringRef safetyMode = "off";
    if (auto modeAttr = module->getAttrOfType<StringAttr>(kSafetyAttr))
      safetyMode = modeAttr.getValue();

    llvm::StringMap<FuncOp> funcsByName;
    llvm::StringMap<SmallVector<FuncOp>> genericInstances;
    llvm::StringMap<GlobalOp> globalsByName;
    llvm::StringMap<GlobalConstantOp> globalConstsByName;
    SmallVector<Operation*> cirOps;

    for (Operation& op : module.getBody()->getOperations())
    {
      if (auto fn = dyn_cast<FuncOp>(op))
      {
        StringRef sym = fn.getSymName();
        funcsByName[sym] = fn;
        const size_t instPos = sym.find("$instance_");
        if (instPos != StringRef::npos)
        {
          genericInstances[sym.substr(0, instPos)].push_back(fn);
        }
      }
      else if (auto g = dyn_cast<GlobalOp>(op))
      {
        globalsByName[g.getSymName()] = g;
      }
      else if (auto gc = dyn_cast<GlobalConstantOp>(op))
      {
        globalConstsByName[gc.getSymName()] = gc;
      }
      else if (isa<LLVM::LLVMFuncOp, LLVM::GlobalOp, LLVM::GlobalCtorsOp, GlobalCtorsOp>(op))
      {
        cirOps.push_back(&op);
      }
    }

    llvm::DenseSet<Operation*> liveFuncs;
    llvm::DenseSet<Operation*> liveGlobals;
    llvm::DenseSet<Operation*> liveGlobalConsts;
    SmallVector<Operation*> opWorklist;

    llvm::DenseSet<Type> visitedGeneralTypes;
    llvm::SetVector<NamedType> boxedNamedTypes;
    llvm::DenseSet<Type> visitedBoxedTypes;
    llvm::StringSet<> liveInterfaceMethodNames;
    bool allMethodsLiveOnBoxedTypes = false;

    std::function<void(FuncOp)> markFuncLive;
    std::function<void(NamedType)> considerNamedTypeMethods;
    std::function<void(Type)> inspectGeneralType;
    std::function<void(Type)> markBoxedTypeTree;

    auto markGlobalLive = [&](GlobalOp g)
    {
      if (!g)
        return;
      if (liveGlobals.insert(g.getOperation()).second)
        opWorklist.push_back(g.getOperation());
    };

    auto markGlobalConstLive = [&](GlobalConstantOp gc)
    {
      if (!gc)
        return;
      if (liveGlobalConsts.insert(gc.getOperation()).second)
        opWorklist.push_back(gc.getOperation());
    };

    markFuncLive = [&](FuncOp fn)
    {
      if (!fn)
        return;
      if (!liveFuncs.insert(fn.getOperation()).second)
        return;
      opWorklist.push_back(fn.getOperation());

      if (!allMethodsLiveOnBoxedTypes && fn.getSymName().starts_with("reflect."))
      {
        allMethodsLiveOnBoxedTypes = true;
        for (NamedType namedT : boxedNamedTypes)
          considerNamedTypeMethods(namedT);
      }
    };

    auto markSymbolLive = [&](StringRef sym)
    {
      if (auto it = funcsByName.find(sym); it != funcsByName.end())
        markFuncLive(it->second);
      if (auto it = globalsByName.find(sym); it != globalsByName.end())
        markGlobalLive(it->second);
      if (auto it = globalConstsByName.find(sym); it != globalConstsByName.end())
        markGlobalConstLive(it->second);
    };

    considerNamedTypeMethods = [&](NamedType namedT)
    {
      for (Attribute attr : namedT.getMethods())
      {
        auto symAttr = dyn_cast<FlatSymbolRefAttr>(attr);
        if (!symAttr)
          continue;
        StringRef rawSym = symAttr.getValue();
        if (auto it = funcsByName.find(rawSym); it != funcsByName.end())
        {
          FuncOp fn = it->second;
          if (
            allMethodsLiveOnBoxedTypes ||
            liveInterfaceMethodNames.contains(getMethodInterfaceName(fn, rawSym)))
          {
            markFuncLive(fn);
          }
        }
        if (auto it = genericInstances.find(rawSym); it != genericInstances.end())
        {
          for (FuncOp fn : it->second)
          {
            if (
              allMethodsLiveOnBoxedTypes ||
              liveInterfaceMethodNames.contains(getMethodInterfaceName(fn, rawSym)))
            {
              markFuncLive(fn);
            }
          }
        }
      }
    };

    auto recordInterfaceType = [&](InterfaceType ifaceT)
    {
      bool addedAny = false;
      for (const auto& entry : ifaceT.getMethods())
      {
        if (liveInterfaceMethodNames.insert(entry.first).second)
          addedAny = true;
      }
      if (addedAny && !allMethodsLiveOnBoxedTypes)
      {
        for (NamedType namedT : boxedNamedTypes)
          considerNamedTypeMethods(namedT);
      }
    };

    inspectGeneralType = [&](Type ty)
    {
      if (!ty || !visitedGeneralTypes.insert(ty).second)
        return;

      llvm::TypeSwitch<Type>(ty)
        .Case([&](InterfaceType ifaceT) { recordInterfaceType(ifaceT); })
        .Case([&](NamedType namedT) { inspectGeneralType(namedT.getUnderlying()); })
        .Case(
          [&](PointerType ptrT)
          {
            if (auto elem = ptrT.getElementType())
              inspectGeneralType(*elem);
          })
        .Case([&](ArrayType arrT) { inspectGeneralType(arrT.getElementType()); })
        .Case([&](SliceType sliceT) { inspectGeneralType(sliceT.getElementType()); })
        .Case(
          [&](MapType mapT)
          {
            inspectGeneralType(mapT.getKeyType());
            inspectGeneralType(mapT.getValueType());
          })
        .Case([&](ChanType chanT) { inspectGeneralType(chanT.getElementType()); })
        .Case(
          [&](GoStructType structT)
          {
            const size_t n = structT.getNumFields();
            for (size_t i = 0; i < n; ++i)
              inspectGeneralType(structT.getFieldType(i));
          })
        .Case(
          [&](FunctionType fnT)
          {
            if (fnT.hasReceiver())
              inspectGeneralType(fnT.getReceiver());
            for (Type inT : fnT.getInputs())
              inspectGeneralType(inT);
            for (Type resT : fnT.getResults())
              inspectGeneralType(resT);
          });
    };

    markBoxedTypeTree = [&](Type ty)
    {
      if (!ty || !visitedBoxedTypes.insert(ty).second)
        return;

      llvm::TypeSwitch<Type>(ty)
        .Case(
          [&](NamedType namedT)
          {
            if (boxedNamedTypes.insert(namedT))
              considerNamedTypeMethods(namedT);
            markBoxedTypeTree(namedT.getUnderlying());
          })
        .Case(
          [&](PointerType ptrT)
          {
            if (auto elem = ptrT.getElementType())
              markBoxedTypeTree(*elem);
          })
        .Case([&](ArrayType arrT) { markBoxedTypeTree(arrT.getElementType()); })
        .Case([&](SliceType sliceT) { markBoxedTypeTree(sliceT.getElementType()); })
        .Case(
          [&](MapType mapT)
          {
            markBoxedTypeTree(mapT.getKeyType());
            markBoxedTypeTree(mapT.getValueType());
          })
        .Case([&](ChanType chanT) { markBoxedTypeTree(chanT.getElementType()); })
        .Case(
          [&](GoStructType structT)
          {
            const size_t n = structT.getNumFields();
            for (size_t i = 0; i < n; ++i)
              markBoxedTypeTree(structT.getFieldType(i));
          })
        .Case(
          [&](FunctionType fnT)
          {
            if (fnT.hasReceiver())
              markBoxedTypeTree(fnT.getReceiver());
            for (Type inT : fnT.getInputs())
              markBoxedTypeTree(inT);
            for (Type resT : fnT.getResults())
              markBoxedTypeTree(resT);
          })
        .Case([&](InterfaceType ifaceT) { recordInterfaceType(ifaceT); });
    };

    // Seed roots.
    for (Operation* cirOp : cirOps)
      opWorklist.push_back(cirOp);

    if (freestanding)
    {
      if (auto roots = getFreestandingRoots(module))
      {
        for (Attribute attr : roots)
        {
          if (auto strAttr = dyn_cast<StringAttr>(attr))
            markSymbolLive(strAttr.getValue());
        }
      }
      for (const auto& kv : funcsByName)
      {
        FuncOp fn = kv.second;
        StringRef sym = fn.getSymName();
        if (sym.starts_with("runtime.reflect_") || sym.starts_with("runtime.mem_"))
          continue;
        if (
          isRuntimeSymbol(sym) || fn->hasAttr("go.exported") || fn->hasAttr("go.section") ||
          (!sym.contains('.') && !isUnscopedClosureSymbol(sym)))
        {
          markFuncLive(fn);
        }
      }
      for (const auto& kv : globalsByName)
      {
        GlobalOp g = kv.second;
        StringRef sym = g.getSymName();
        if (
          isRuntimeSymbol(sym) || g->hasAttr("go.exported") || g->hasAttr("go.section") ||
          g.getSection().has_value() || !sym.contains('.'))
        {
          markGlobalLive(g);
        }
      }
    }
    else
    {
      markSymbolLive("main.main");
      markSymbolLive("main");

      for (const auto& kv : funcsByName)
      {
        FuncOp fn = kv.second;
        StringRef sym = fn.getSymName();
        if (sym.starts_with("runtime.reflect_") || sym.starts_with("runtime.mem_"))
          continue;
        if (
          isRuntimeSymbol(sym) || fn->hasAttr("package_initializer") ||
          fn->hasAttr("go.exported") || fn->hasAttr("go.section") ||
          (!sym.contains('.') && !isUnscopedClosureSymbol(sym)) ||
          sym.starts_with("_") || sym.starts_with("sigo_") ||
          (safetyMode == "strict" && sym.starts_with("main.")))
        {
          markFuncLive(fn);
        }
      }

      for (const auto& kv : globalsByName)
      {
        GlobalOp g = kv.second;
        StringRef sym = g.getSymName();
        if (
          isRuntimeSymbol(sym) || g->hasAttr("go.exported") || g->hasAttr("go.section") ||
          g.getSection().has_value() || !sym.contains('.') || sym.starts_with("_") ||
          sym.starts_with("sigo_") || !hasSideEffectFreeInitializer(g))
        {
          markGlobalLive(g);
        }
      }
    }

    // Inspect an attribute for direct symbol references and type references
    // without descending into NamedType's method symbol list (which is handled
    // selectively via boxedNamedTypes + liveInterfaceMethodNames).
    std::function<void(Attribute)> inspectAttribute;
    inspectAttribute = [&](Attribute attr)
    {
      if (!attr)
        return;
      if (auto symRef = dyn_cast<SymbolRefAttr>(attr))
      {
        markSymbolLive(symRef.getRootReference().getValue());
        for (FlatSymbolRefAttr nested : symRef.getNestedReferences())
          markSymbolLive(nested.getValue());
      }
      else if (auto typeAttr = dyn_cast<TypeAttr>(attr))
      {
        inspectGeneralType(typeAttr.getValue());
      }
      else if (auto arrAttr = dyn_cast<ArrayAttr>(attr))
      {
        for (Attribute elem : arrAttr)
          inspectAttribute(elem);
      }
      else if (auto dictAttr = dyn_cast<DictionaryAttr>(attr))
      {
        for (NamedAttribute na : dictAttr)
          inspectAttribute(na.getValue());
      }
    };

    // Transitive worklist propagation.
    while (!opWorklist.empty())
    {
      Operation* container = opWorklist.pop_back_val();

      container->walk(
        [&](Operation* op)
        {
          for (Value res : op->getResults())
            inspectGeneralType(res.getType());

          for (Region& region : op->getRegions())
            for (Block& block : region)
              for (BlockArgument arg : block.getArguments())
                inspectGeneralType(arg.getType());

          for (NamedAttribute attr : op->getAttrs())
          {
            if (op == container && attr.getName() == SymbolTable::getSymbolAttrName())
              continue;
            inspectAttribute(attr.getValue());
          }

          if (auto cstOp = dyn_cast<ConstantOp>(op))
          {
            if (auto symRef = cstOp.getSymRef())
              markSymbolLive(*symRef);
          }
          else if (auto mkIface = dyn_cast<MakeInterfaceOp>(op))
          {
            markBoxedTypeTree(mkIface.getDynamicType());
            inspectGeneralType(mkIface.getType());
          }
          else if (auto tdAddr = dyn_cast<TypeDescriptorAddrOp>(op))
          {
            markBoxedTypeTree(tdAddr.getDynamicType());
          }
          else if (auto panicOp = dyn_cast<PanicOp>(op))
          {
            auto activateMethodName = [&](StringRef name)
            {
              if (liveInterfaceMethodNames.insert(name).second && !allMethodsLiveOnBoxedTypes)
              {
                for (NamedType namedT : boxedNamedTypes)
                  considerNamedTypeMethods(namedT);
              }
            };
            bool mayBeError = true;
            bool mayBeString = true;
            if (auto mk = panicOp.getValue().getDefiningOp<MakeInterfaceOp>())
            {
              Type dt = mk.getDynamicType();
              if (auto ptrT = dyn_cast<PointerType>(dt))
              {
                if (auto elem = ptrT.getElementType())
                  dt = *elem;
              }
              if (auto nt = dyn_cast<NamedType>(dt))
              {
                mayBeError = false;
                mayBeString = false;
                for (Attribute attr : nt.getMethods())
                {
                  auto symAttr = dyn_cast<FlatSymbolRefAttr>(attr);
                  if (!symAttr)
                    continue;
                  StringRef rawSym = symAttr.getValue();
                  StringRef mname;
                  if (auto it = funcsByName.find(rawSym); it != funcsByName.end())
                    mname = getMethodInterfaceName(it->second, rawSym);
                  else
                  {
                    const size_t dotPos = rawSym.find_last_of('.');
                    mname = (dotPos != StringRef::npos) ? rawSym.substr(dotPos + 1) : rawSym;
                  }
                  if (mname == "Error")
                    mayBeError = true;
                  else if (mname == "String")
                    mayBeString = true;
                }
              }
              else if (!isa<InterfaceType>(dt))
              {
                mayBeError = false;
                mayBeString = false;
              }
            }
            if (mayBeError)
              activateMethodName("Error");
            if (mayBeString)
              activateMethodName("String");
          }
        });
    }

    // Sweep unreachable symbols.
    SmallVector<Operation*> toErase;
    for (Operation& op : module.getBody()->getOperations())
    {
      if (isa<FuncOp>(op))
      {
        if (!liveFuncs.contains(&op))
          toErase.push_back(&op);
      }
      else if (isa<GlobalOp>(op))
      {
        if (!liveGlobals.contains(&op))
          toErase.push_back(&op);
      }
      else if (isa<GlobalConstantOp>(op))
      {
        if (!liveGlobalConsts.contains(&op))
          toErase.push_back(&op);
      }
    }

    for (Operation* op : toErase)
      op->erase();
  }
};

} // namespace
} // namespace mlir::go
