#include <llvm/ADT/DynamicAPInt.h>
#include <llvm/ADT/TypeSwitch.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/ModuleSymbols.h"
#include "Go/Transforms/Passes.h"

namespace mlir::go
{
#define GEN_PASS_DEF_FUNCPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{
struct FuncPass : ::mlir::go::impl::FuncPassBase<FuncPass>
{
  using FuncPassBase<FuncPass>::FuncPassBase;

  void runOnOperation() override
  {
    const auto context = &this->getContext();

    OpBuilder builder(context);
    const auto i32Type = IntegerType::get(context, IntegerType::Signed, 32);
    const auto boolType = BooleanType::get(context);

    auto funcOp = getOperation();
    if (funcOp.getBody().empty())
    {
      return;
    }

    const auto loc = funcOp->getLoc();
    auto* entryBlock = &*funcOp.getBody().begin();
    auto continueFromBlock = entryBlock;

    // Split the existing entry block so that stack allocations can be moved into it. This will also
    // be the block where defers will be initialized.
    auto entrySuccessor = entryBlock->splitBlock(entryBlock->begin());

    // Only relocate the defer stack alloca into the entry block; regular stack
    // allocas are hoisted by AllocaOpLowering while keeping zero-initialization
    // at their original block (e.g. inside loops).
    mlir::SmallVector<AllocaOp> namedReturnAllocas;
    funcOp.walk(
      [&](AllocaOp allocaOp)
      {
        if (allocaOp->hasAttr("go.named_return_index"))
        {
          namedReturnAllocas.push_back(allocaOp);
        }
      });

    bool hasDefer = false;
    funcOp.walk(
      [&](DeferOp)
      {
        hasDefer = true;
        return mlir::WalkResult::interrupt();
      });

    if (hasDefer)
    {
      builder.setInsertionPointToEnd(entryBlock);

      // Create the defer stack. Its type is what runtime.deferStackCreate
      // returns; the function is another top-level op, which this pass must
      // not look at, so its signature comes from the module's ModuleSymbols.
      const auto* symbols = requireModuleSymbols(
        getCachedParentAnalysis<ModuleSymbols>(funcOp->getParentOfType<mlir::ModuleOp>()), funcOp);
      if (!symbols)
      {
        return signalPassFailure();
      }
      const auto deferStackCreateFnType = symbols->lookupFunctionType("runtime.deferStackCreate");
      if (!deferStackCreateFnType)
      {
        funcOp->emitOpError() << "defers need runtime.deferStackCreate, which the module lacks";
        return signalPassFailure();
      }

      const auto deferStackType = deferStackCreateFnType.getResult(0);
      const auto jmpBufType = go::dyn_cast<GoStructType>(deferStackType).getFieldType(2);

      // Allocate memory for the defer stack.
      mlir::Value deferStackPtrValue = AllocaOp::create(builder, 
        loc,
        PointerType::get(context, deferStackType),
        deferStackType,
        1,
        mlir::UnitAttr(),
        mlir::StringAttr());

      // Designate this allocation as being the defer stack for this function. Defer call lowering
      // will look this allocation up later.
      deferStackPtrValue.getDefiningOp()->setAttr("deferStack", mlir::UnitAttr::get(context));

      // Create the defer stack via the respective runtime call.
      mlir::Value deferStackValue = CallOp::create(builder,
                                        loc,
                                        SmallVector<mlir::Type>{ deferStackType },
                                        "runtime.deferStackCreate",
                                        mlir::ValueRange{})
                                      .getResult(0);

      // Store the defer stack value on the stack.
      StoreOp::create(builder, 
        loc, deferStackValue, deferStackPtrValue, mlir::UnitAttr(), mlir::UnitAttr());

      // The jmp environment from the defer stack.
      mlir::Value jmpEnvValue = GetElementPointerOp::create(builder, 
        loc,
        PointerType::get(context, jmpBufType),
        deferStackPtrValue,
        deferStackType,
        ValueRange{},
        mlir::SmallVector<int32_t>{ 0, 2 },
        mlir::SmallVector<bool>{false, false});

      // Set the jump point for defer stack unwinding.
      mlir::Value setJmpResult =
        CallOp::create(
            builder, loc, SmallVector<mlir::Type>{ i32Type }, "setjmp", mlir::ValueRange{ jmpEnvValue })
          .getResult(0);

      // Initialize the defer stack, passing in the jump type value returned from setjmp.
      mlir::Value recoverResult =
        CallOp::create(
            builder, loc,
            SmallVector<mlir::Type>{ boolType },
            "runtime.deferInit",
            mlir::ValueRange{ setJmpResult, deferStackPtrValue })
          .getResult(0);

      // Create the recover block at the end of this function. If the function
      // has named return variables, return their current values (which a
      // deferred recover closure may have modified); otherwise return zeros.
      auto recoveryBlock = new mlir::Block();
      recoveryBlock->insertAfter(&*funcOp.getBody().rbegin());
      {
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(recoveryBlock);

        const auto fnType = funcOp.getFunctionType();
        const auto resultTypes = fnType.getResults();

        if (resultTypes.empty())
        {
          ReturnOp::create(builder, loc);
        }
        else
        {
          mlir::SmallVector<AllocaOp> namedByIdx(resultTypes.size(), nullptr);
          for (auto allocaOp : namedReturnAllocas)
          {
            // Move named return allocas into the entry block BEFORE defer setup
            // so they dominate recoveryBlock even if they escaped to the heap.
            allocaOp->moveBefore(entryBlock, entryBlock->begin());
            if (auto idxAttr = allocaOp->getAttrOfType<IntegerAttr>("go.named_return_index"))
            {
              const int64_t idx = idxAttr.getInt();
              if (idx >= 0 && static_cast<size_t>(idx) < namedByIdx.size())
              {
                namedByIdx[idx] = allocaOp;
              }
            }
          }

          mlir::SmallVector<Value> values;
          for (size_t i = 0; i < resultTypes.size(); ++i)
          {
            if (namedByIdx[i])
            {
              values.push_back(
                LoadOp::create(builder, loc, resultTypes[i], namedByIdx[i].getResult(), UnitAttr(), UnitAttr()));
            }
            else
            {
              values.push_back(ZeroOp::create(builder, loc, resultTypes[i]));
            }
          }
          ReturnOp::create(builder, loc, values);
        }
      }

      auto currentBlock = continueFromBlock;
      continueFromBlock = continueFromBlock->splitBlock(continueFromBlock->end());

      // Insert a conditional branch based on the recover result value. If it is true, then this
      // function should immediately return. Otherwise, this function executes normally.
      builder.setInsertionPointToEnd(currentBlock);
      CondBranchOp::create(builder, 
        loc, recoverResult, ValueRange{}, ValueRange{}, recoveryBlock, continueFromBlock);
    }

    // Finally, branch to the successor block.
    builder.setInsertionPointToEnd(continueFromBlock);
    BranchOp::create(builder, loc, SmallVector<Value>{}, entrySuccessor);
  }
};

} // namespace
} // namespace mlir::go
