#include <memory>
#include <mutex>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/StringMap.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/Iterators.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/TypeConverter.h"
#include "Go/Util.h"
#include <Go/IR/GoTypes.h>

namespace mlir::go
{
#define GEN_PASS_DEF_VALUENORMALIZATIONFUNCPASS
#define GEN_PASS_DEF_VALUENORMALIZATIONGLOBALPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{
struct ModuleSymbolIndex
{
  std::once_flag once;
  llvm::StringMap<mlir::go::GlobalConstantOp> globalConstants;
  llvm::StringMap<mlir::go::FuncOp> funcs;

  void init(mlir::ModuleOp module)
  {
    std::call_once(
      once,
      [&]()
      {
        for (mlir::Operation& op : *module.getBody())
        {
          if (auto gc = mlir::dyn_cast<mlir::go::GlobalConstantOp>(&op))
          {
            globalConstants[gc.getSymName()] = gc;
          }
          else if (auto fn = mlir::dyn_cast<mlir::go::FuncOp>(&op))
          {
            funcs[fn.getSymName()] = fn;
          }
        }
      });
  }
};
} // namespace

template <typename OpT, typename BaseT>
struct ValueNormalizationPass : public BaseT
{
  using BaseT::BaseT;

  std::shared_ptr<ModuleSymbolIndex> symIndex = std::make_shared<ModuleSymbolIndex>();

  mlir::SmallVector<mlir::Type>
  resolveOperandTypesFast(mlir::Operation* op, mlir::go::UntypedTypeResolverInterface resolver)
  {
    if (auto callOp = mlir::dyn_cast<mlir::go::CallOp>(op))
    {
      if (const auto symbolName = callOp.getCallee())
      {
        auto it = symIndex->funcs.find(*symbolName);
        if (it == symIndex->funcs.end())
        {
          return {};
        }
        const auto fnT = it->second.getFunctionType();
        mlir::SmallVector<mlir::Type> result;
        if (const auto recvT = fnT.getReceiver())
        {
          result.push_back(recvT);
        }
        llvm::append_range(result, fnT.getInputs());
        return result;
      }
    }
    return resolver.resolveOperandTypes();
  }

  void runOnOperation() override
  {
    const auto parentOp = this->getOperation();
    auto module = this->getOperation()->template getParentOfType<mlir::ModuleOp>();
    symIndex->init(module);

    // Set up the rewriter so the operations can be replaced.
    mlir::IRRewriter rewriter(&this->getContext());

    // Inline global constant references (including transitive chains) before inferring untyped types.
    for (unsigned depth = 0; depth < 64; ++depth)
    {
      mlir::SmallVector<mlir::go::ConstantOp> refOps;
      parentOp->walk(
        [&](mlir::go::ConstantOp constantRefOp)
        {
          if (constantRefOp.getSymRef())
          {
            refOps.push_back(constantRefOp);
          }
        });
      if (refOps.empty())
      {
        break;
      }

      for (mlir::go::ConstantOp constantRefOp : refOps)
      {
        const auto loc = constantRefOp->getLoc();
        auto gcIt = symIndex->globalConstants.find(*constantRefOp.getSymRef());
        auto globalConstantOp =
          gcIt != symIndex->globalConstants.end() ? gcIt->second : mlir::go::GlobalConstantOp();
        if (!globalConstantOp)
        {
          constantRefOp->emitOpError()
            << "no global constant found with symbol \"" << *constantRefOp.getSymRef() << "\"";
          this->signalPassFailure();
          return;
        }

        mlir::Value replacementValue;

        if (globalConstantOp.getValue())
        {
          rewriter.setInsertionPoint(constantRefOp);
          auto newConstOp = mlir::go::ConstantOp::create(
            rewriter, loc, constantRefOp.getType(), *globalConstantOp.getValue(), mlir::StringAttr());
          replacementValue = newConstOp.getResult();
        }
        else
        {
          auto& constantRegion = globalConstantOp.getBody();
          mlir::IRMapping mapping;

          rewriter.setInsertionPoint(constantRefOp);
          for (auto& op : constantRegion.front())
          {
            if (auto yieldOp = dyn_cast<mlir::go::YieldOp>(op))
            {
              replacementValue = mapping.lookup(yieldOp.getOperand());
              continue;
            }

            const auto newOp = rewriter.clone(op, mapping);
            newOp->setLoc(loc);
          }
          if (replacementValue && replacementValue.getType() != constantRefOp.getType())
          {
            replacementValue =
              mlir::go::BitcastOp::create(rewriter, loc, constantRefOp.getType(), replacementValue)
                .getResult();
          }
        }

        if (!replacementValue)
        {
          globalConstantOp->emitOpError() << "global does not yield a value";
          this->signalPassFailure();
          return;
        }

        rewriter.replaceOp(constantRefOp, replacementValue);
      }
    }

    // Visit all operations in the function in reverse order.
    mlir::DenseSet<mlir::Operation*> erasureSet;
    mlir::SmallVector<mlir::Operation*> erasures;
    parentOp->template walk<mlir::WalkOrder::PostOrder, ::mlir::ReverseIterator>(
      [&](mlir::Operation* op)
      {
        if (erasureSet.contains(op))
        {
          // Skip any operation that is marked for erasure.
          return;
        }

        const bool hasUntypedOperand = llvm::any_of(
          op->getOperandTypes(),
          [](mlir::Type t) { return mlir::isa<mlir::go::UntypedType>(t); });
        if (!hasUntypedOperand)
        {
          return;
        }

        auto resolver = mlir::dyn_cast<mlir::go::UntypedTypeResolverInterface>(op);
        if (!resolver)
        {
          return;
        }

        const auto resolvedOperandsTypes = this->resolveOperandTypesFast(op, resolver);

#if 0
        static std::mutex mutex;
        mutex.lock();
        op->dump();
        assert(op->getNumOperands() == resolvedOperandsTypes.size());
        mutex.unlock();
#else
        assert(op->getNumOperands() == resolvedOperandsTypes.size());
#endif

        for (const auto [operand, expectedType] :
             llvm::zip(op->getOperands(), resolvedOperandsTypes))
        {
          const auto actualType = operand.getType();

          if (!mlir::isa<mlir::go::UntypedType>(actualType) || actualType == expectedType)
          {
            continue;
          }

          if (!expectedType)
          {
            op->dump();
            op->getLoc().dump();
          }

          const auto definingOp = operand.getDefiningOp();
          if (!definingOp)
          {
            op->emitOpError("untyped operand is a block argument, cannot resolve it");
            this->signalPassFailure();
            return;
          }

          // Determine the index of the result that must be replaced.
          const unsigned resultIndex = llvm::cast<OpResult>(operand).getResultNumber();
          const auto result =
            this->rewriteOp(rewriter, definingOp, resultIndex, expectedType, erasureSet, erasures);
          if (failed(result))
          {
            definingOp->emitOpError("failed to rewrite the operation");
            this->signalPassFailure();
            return;
          }
        }
      });

    // Finally, clean up operations marked for erasure (in reverse order so
    // that uses are erased before their definitions).
    for (mlir::Operation* op : llvm::reverse(erasures))
    {
      if (op->use_empty())
      {
        op->erase();
      }
      else
      {
        op->emitOpError("still has uses after attempted rewrite, cannot erase");
        this->signalPassFailure();
        return;
      }
    }
  }

  mlir::FailureOr<mlir::Operation*> rewriteOp(
    mlir::IRRewriter& rewriter,
    mlir::Operation* originalOp,
    const size_t resultIndex,
    const mlir::Type resolvedType,
    mlir::DenseSet<mlir::Operation*>& erasureSet,
    mlir::SmallVector<mlir::Operation*>& erasures)
  {
    // Rewrite the original operation.
    OperationState state(originalOp->getLoc(), originalOp->getName());

    // Copy all existing operands and attributes.
    state.addOperands(originalOp->getOperands());
    state.addAttributes(originalOp->getAttrs());

    for (auto& region : originalOp->getRegions())
    {
      auto newRegion = state.addRegion();

      mlir::IRMapping mapping;
      region.cloneInto(newRegion, mapping);
    }

    // Copy all result types but replace the one at resultIndex.
    SmallVector<Type> newResultTypes(originalOp->getResultTypes());
    newResultTypes[resultIndex] = resolvedType;
    state.addTypes(newResultTypes);

    // Recreate the operation.
    rewriter.setInsertionPoint(originalOp);
    Operation* newOp = rewriter.create(state);

    // Replace all results.
    for (auto [oldRes, newRes] : llvm::zip(originalOp->getResults(), newOp->getResults()))
    {
      oldRes.replaceAllUsesWith(newRes);
    }

    auto resolver = mlir::dyn_cast<mlir::go::UntypedTypeResolverInterface>(newOp);
    if (!resolver)
    {
      // Drop the old operation.
      erasureSet.insert(originalOp);
      erasures.push_back(originalOp);
      return newOp;
    }

    const bool newOpHasUntypedOperand = llvm::any_of(
      newOp->getOperandTypes(),
      [](mlir::Type t) { return mlir::isa<mlir::go::UntypedType>(t); });
    if (!newOpHasUntypedOperand)
    {
      erasureSet.insert(originalOp);
      erasures.push_back(originalOp);
      return newOp;
    }

    const auto resolvedOperandsTypes = this->resolveOperandTypesFast(newOp, resolver);

    for (auto [operand, resolvedType] : llvm::zip(newOp->getOperands(), resolvedOperandsTypes))
    {
      if (!mlir::isa<mlir::go::UntypedType>(operand.getType()) || operand.getType() == resolvedType)
      {
        continue;
      }

      auto definingOp = operand.getDefiningOp();
      if (!definingOp)
      {
        originalOp->emitOpError("untyped operand is a block argument, cannot resolve it");
        this->signalPassFailure();
        return mlir::failure();
      }

      const unsigned definingOpResultIndex = llvm::cast<OpResult>(operand).getResultNumber();
      const auto result =
        this->rewriteOp(rewriter, definingOp, definingOpResultIndex, resolvedType, erasureSet, erasures);
      if (failed(result))
      {
        definingOp->emitOpError("failed to rewrite the operation");
        this->signalPassFailure();
        return result;
      }
    }

    // Drop the old operation.
    erasureSet.insert(originalOp);
    erasures.push_back(originalOp);
    return newOp;
  }
};

struct ValueNormalizationFuncPass
  : public ValueNormalizationPass<
      mlir::go::FuncOp,
      impl::ValueNormalizationFuncPassBase<ValueNormalizationFuncPass>>
{
  using ValueNormalizationPass::ValueNormalizationPass;
};

struct ValueNormalizationGlobalPass
  : public ValueNormalizationPass<
      mlir::go::GlobalOp,
      impl::ValueNormalizationGlobalPassBase<ValueNormalizationGlobalPass>>
{
  using ValueNormalizationPass::ValueNormalizationPass;
};

} // namespace mlir::go
