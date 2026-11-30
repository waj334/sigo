#include <algorithm>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/Pass/Pass.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_GLOBALINITIALIZERPASS
#include "Go/Transforms/Passes.h.inc"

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

    OpBuilder builder(context);
    builder.setInsertionPointToStart(module.getBody());

    struct InitEntry
    {
      int32_t priority;
      size_t seq;
      std::string symbol;
    };
    SmallVector<InitEntry> entries;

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
