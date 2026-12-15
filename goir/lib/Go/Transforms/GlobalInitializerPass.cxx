#include <algorithm>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/Pass/Pass.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringSwitch.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_GLOBALINITIALIZERPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

// ---------------------------------------------------------------------------
// Unused global elimination
//
// Every Go package-level variable with an initializer becomes a `_ctor`
// function that __go_pkg_init calls unconditionally, so the linker can never
// drop it, or anything it references, even when no code reads the variable.
// Package unicode is the extreme case: ~530 RangeTable constructors (over
// 200 KB of code on Cortex-M) kept alive by the Categories/Scripts/... maps,
// in programs that only call IsUpper.
//
// Go itself drops such initializers. Here a global is removed before its
// constructor is created when
//   1. nothing that is kept refers to it (functions are always kept, since
//      their reachability is only known after lowering), and
//   2. its initializer has no side effects: it only builds a value from
//      constants, other globals and memory it allocates itself.
// Removing one global can leave the globals its initializer referenced
// unused too, so liveness is computed as reachability from the kept
// operations.
// ---------------------------------------------------------------------------

// Operations an initializer may contain and still be free of side effects.
// go.store, go.load and go.check.nilPtr are further restricted by
// isInitializerLocalAddress, and go.make.slice by its constant operands.
bool isPureInitializerOpName(llvm::StringRef name)
{
  return llvm::StringSwitch<bool>(name)
    .Cases({ "go.constant", "go.literal", "go.zero", "go.yield" }, true)
    .Cases({ "go.insert", "go.extract", "go.bitcast", "go.inttoptr" }, true)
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

// Constants are go.constant when emitted and go.literal after GlobalConstantsPass.
bool isConstantIn(Value value, Block* block)
{
  return isDefinedBy(value, "go.constant", block) || isDefinedBy(value, "go.literal", block);
}

// Reports whether addr is the address of memory the initializer itself
// allocated, or, when reading, of a global (never nil). Accessing it can then
// neither fault nor change state outside the value being built.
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
    // Element of a slice made here, at a constant index (slice literal).
    return def->getNumOperands() == 2 && isDefinedBy(def->getOperand(0), "go.make.slice", block) &&
      isConstantIn(def->getOperand(1), block);
  }
  if (name == "go.map.addr")
  {
    // Element of a map made here (map literal).
    return def->getNumOperands() >= 1 && isDefinedBy(def->getOperand(0), "go.make.map", block);
  }
  return false;
}

bool hasSideEffectFreeInitializer(GlobalOp globalOp)
{
  Block* block = globalOp.getInitializerBlock();
  if (!block || !globalOp.getInitializerRegion().hasOneBlock())
    return false;

  for (Operation& op : *block)
  {
    llvm::StringRef name = op.getName().getStringRef();
    if (!isPureInitializerOpName(name))
      return false;
    // go.constant keeps composite values in a region; nothing else may nest.
    if (op.getNumRegions() != 0 && name != "go.constant")
      return false;

    if (name == "go.store")
    {
      // go.store %value into %addr
      if (op.getNumOperands() != 2 || !isInitializerLocalAddress(op.getOperand(1), block, /*forWrite=*/true))
        return false;
    }
    else if (name == "go.load" || name == "go.check.nilPtr")
    {
      if (op.getNumOperands() != 1 || !isInitializerLocalAddress(op.getOperand(0), block, /*forWrite=*/false))
        return false;
    }
    else if (name == "go.make.map")
    {
      // Inserting an interface key hashes its dynamic value, which panics
      // for an uncomparable one ([]T, map, func), so keep such literals.
      auto mapType = dyn_cast<MapType>(baseType(op.getResult(0).getType()));
      if (!mapType || isa<InterfaceType>(baseType(mapType.getKeyType())))
        return false;
    }
    else if (name == "go.make.slice")
    {
      // Constant length and capacity cannot panic (slice literal).
      for (Value operand : op.getOperands())
        if (!isConstantIn(operand, block))
          return false;
    }
  }
  return true;
}

// Globals that must stay even when no Go code refers to them.
bool isRootGlobal(GlobalOp globalOp)
{
  llvm::StringRef name = globalOp.getSymName();
  return globalOp->hasAttr("go.exported")  // //sigo:export
    || globalOp.getSection().has_value()   // //sigo:section
    || !name.contains('.')                 // linkname to a C/assembly-visible name
    || name.starts_with("runtime.");       // lowering may refer to runtime state
}

} // namespace

// Erases unused globals with side-effect-free initializers. Returns how many.
static unsigned eraseUnusedGlobals(ModuleOp module)
{
  llvm::StringMap<GlobalOp> candidates;
  SmallVector<Operation*> worklist;
  llvm::DenseSet<Operation*> live;

  for (Operation& op : module.getBody()->getOperations())
  {
    if (auto globalOp = dyn_cast<GlobalOp>(op))
    {
      if (globalOp.getInitializerBlock() && !isRootGlobal(globalOp) &&
          hasSideEffectFreeInitializer(globalOp))
      {
        candidates[globalOp.getSymName()] = globalOp;
        continue;
      }
    }
    live.insert(&op);
    worklist.push_back(&op);
  }
  if (candidates.empty())
    return 0;

  auto markReferenced = [&](SymbolRefAttr ref)
  {
    auto it = candidates.find(ref.getRootReference().getValue());
    if (it == candidates.end())
      return;
    Operation* globalOp = it->second.getOperation();
    if (live.insert(globalOp).second)
      worklist.push_back(globalOp);
  };

  while (!worklist.empty())
  {
    Operation* root = worklist.pop_back_val();
    root->walk([&](Operation* op) { op->getAttrDictionary().walk(markReferenced); });
  }

  unsigned erased = 0;
  for (auto& entry : candidates)
  {
    if (!live.contains(entry.second.getOperation()))
    {
      entry.second.erase();
      ++erased;
    }
  }
  return erased;
}

struct GlobalInitializerPass : impl::GlobalInitializerPassBase<GlobalInitializerPass>
{
  using GlobalInitializerPassBase<GlobalInitializerPass>::GlobalInitializerPassBase;

  SmallVector<Operation*> opsToRemove;

  void getDependentDialects(DialectRegistry& registry) const override
  {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() final
  {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    // Drop unused globals before they get constructors (see above).
    eraseUnusedGlobals(module);

    OpBuilder builder(context);
    builder.setInsertionPointToStart(module.getBody());

    struct InitEntry
    {
      int32_t priority;
      size_t seq;
      std::string symbol;
    };
    SmallVector<InitEntry> entries;

    const bool freestanding = isFreestanding(module);

    // Walk all global operations in the module.
    module->walk(
      [&](GlobalOp globalOp)
      {
        if (
          !globalOp.getInitializerBlock() || succeeded(globalOp.hasValidInitializer())
          //|| globalOp->hasAttr("go.immutable")
        )
        {
          // Do not create a ctor function for this global.
          return;
        }

        if (canMaterializeAsGlobalInitializer(globalOp))
        {
          // Do not create ctor.
          // Let the global-lowering path emit llvm.mlir.global constant
          // with either an attribute initializer or initializer region.
          globalOp->setAttr("go.global.preserveBody", mlir::UnitAttr::get(context));
          return;
        }

        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPoint(globalOp);

        if (freestanding)
        {
          // Initialization never runs in a freestanding build: the global
          // starts zeroed, and the freestanding check rejects any use of it.
          Region& region = globalOp.getInitializerRegion();
          region.dropAllReferences();
          region.getBlocks().clear();
          builder.createBlock(&region);
          Value zero = ZeroOp::create(builder, globalOp.getLoc(), globalOp.getGlobalType());
          YieldOp::create(builder, globalOp.getLoc(), zero);
          globalOp->setAttr(kNeedsInitAttr, mlir::UnitAttr::get(context));
          return;
        }

        auto ctorSymbol = globalOp.getSymName().str() + "_ctor";
        auto fnT = mlir::go::FunctionType::get(builder.getContext(), {}, {});

        // Create a constructor function from this global.
        auto ctorFn = mlir::go::FuncOp::create(builder, globalOp.getLoc(), ctorSymbol.c_str(), fnT);
        int32_t priority = 0;
        if (auto priorityAttr = globalOp->getAttrOfType<IntegerAttr>("go.ctor.priority"))
        {
          priority = static_cast<int32_t>(priorityAttr.getInt());
          ctorFn->setAttr("go.ctor.priority", priorityAttr);
        }

        // Guarantee that initializers do not have any write-barriers inserted.
        ctorFn->setAttr("nowritebarrier", mlir::UnitAttr::get(context));

        // Insert into the ordered initializer list.
        entries.push_back(InitEntry{ priority, entries.size(), ctorSymbol });

        // Copy blocks from the global over to the new function.
        IRMapping mapping;
        globalOp.getInitializerRegion().cloneInto(&ctorFn.getBody(), mapping);

        // Find and replace the yield operation.
        auto yieldOps = ctorFn.getBody().getOps<YieldOp>();
        if (!yieldOps.empty())
        {
          YieldOp yieldOp = *yieldOps.begin();
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(yieldOp);
          auto addrType =
            PointerType::get(&this->getContext(), yieldOp.getInitializerValue().getType());

          // Get the address of the global where the yielded value should be stored.
          Value addr =
            AddressOfOp::create(builder, globalOp.getLoc(), addrType, globalOp.getSymName());

          // Store the yielded value at the global address.
          StoreOp::create(
            builder,
            globalOp.getLoc(),
            yieldOp.getInitializerValue(),
            addr,
            UnitAttr(),
            UnitAttr());

          // Insert a void return.
          mlir::go::ReturnOp::create(builder, globalOp->getLoc());

          // Remove the yield operation.
          yieldOp.erase();
        }

        // Clone the global operation without its original regions.
        auto newGlobal = globalOp.cloneWithoutRegions();
        builder.insert(newGlobal);

        // Zero initialize this global.
        {
          mlir::OpBuilder::InsertionGuard guard(builder);
          builder.createBlock(&newGlobal.getInitializerRegion());
          Value zero = ZeroOp::create(builder, newGlobal.getLoc(), newGlobal.getGlobalType());
          YieldOp::create(builder, newGlobal.getLoc(), zero);
        }

        // Erase the original global.
        globalOp.erase();
      });

    // Add all package initializers to the unified ordered initializer list.
    module.walk(
      [&](mlir::go::FuncOp funcOp)
      {
        if (funcOp->hasAttr("package_initializer"))
        {
          int32_t priority = 0;
          if (const auto priorityAttr = funcOp->getAttrOfType<IntegerAttr>("priority"))
          {
            priority = static_cast<int32_t>(priorityAttr.getInt());
          }
          entries.push_back(InitEntry{ priority, entries.size(), funcOp.getSymName().str() });
        }
      });

    // A freestanding build has no constructor list: nothing would run it.
    if (freestanding)
      return;

    if (entries.empty())
    {
      GlobalCtorsOp::create(
        builder,
        builder.getUnknownLoc(),
        builder.getArrayAttr({}),
        builder.getI32ArrayAttr({}));
      return;
    }

    // Sort strictly by (priority, seq) so every package's global var
    // initializers and func init() functions run in exact Go spec order
    // without exceeding ELF 16-bit .init_array priority limits.
    std::stable_sort(
      entries.begin(),
      entries.end(),
      [](const InitEntry& a, const InitEntry& b)
      {
        if (a.priority != b.priority)
        {
          return a.priority < b.priority;
        }
        return a.seq < b.seq;
      });

    auto loc = builder.getUnknownLoc();
    auto fnT = mlir::go::FunctionType::get(context, {}, {});
    auto masterFn = mlir::go::FuncOp::create(builder, loc, "__go_pkg_init", fnT);
    auto* entryBlock = masterFn.addEntryBlock();
    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(entryBlock);
      for (const auto& entry : entries)
      {
        mlir::go::CallOp::create(builder, loc, TypeRange{}, entry.symbol, ValueRange{});
      }
      mlir::go::ReturnOp::create(builder, loc);
    }

    SmallVector<Attribute> symbols = { FlatSymbolRefAttr::get(context, "__go_pkg_init") };
    SmallVector<int32_t> priorities = { 65535 };

    // Register the single master initializer in LLVM global_ctors.
    GlobalCtorsOp::create(
      builder,
      loc,
      builder.getArrayAttr(symbols),
      builder.getI32ArrayAttr(priorities));
  }
}; // namespace mlir::go

} // namespace mlir::go
