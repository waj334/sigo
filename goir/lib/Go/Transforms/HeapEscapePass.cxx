#include <memory>
#include <mutex>

#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/TypeSwitch.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Interfaces/DataLayoutInterfaces.h>

#include "Go/IR/GoOps.h"
#include "Go/Transforms/Passes.h"
#include "Go/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_HEAPESCAPEPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{
struct ModuleFuncIndex
{
  std::once_flag once;
  llvm::StringMap<mlir::go::FuncOp> funcs;

  void init(mlir::ModuleOp module)
  {
    std::call_once(
      once,
      [&]()
      {
        for (mlir::Operation& op : *module.getBody())
        {
          if (auto fn = mlir::dyn_cast<mlir::go::FuncOp>(&op))
          {
            funcs[fn.getSymName()] = fn;
          }
        }
      });
  }
};
} // namespace

struct HeapEscapePass : public impl::HeapEscapePassBase<HeapEscapePass>
{
  using HeapEscapePassBase<HeapEscapePass>::HeapEscapePassBase;

  enum class Result
  {
    DoesNotEscape = 0,
    EscapesToHeap = 1
  };

  mlir::DenseMap<Operation*, Result> results;
  mlir::DenseSet<Operation*> visited;

  // The block and function of the alloca being analyzed.
  mlir::Block* rootBlock = nullptr;
  mlir::Operation* rootFunc = nullptr;

  /// Reports whether control can leave `from` and come back to it without
  /// passing through `avoid`. A variable declared in `from` is then declared
  /// again on that path while a container declared in `avoid` keeps its old
  /// address, so each declaration needs its own storage. (Allocas are hoisted
  /// into one stack slot per function during lowering.)
  static bool cyclesAvoiding(mlir::Block* from, mlir::Block* avoid)
  {
    if (from == avoid)
      return false;
    mlir::SmallVector<mlir::Block*, 16> worklist(from->getSuccessors().begin(), from->getSuccessors().end());
    mlir::DenseSet<mlir::Block*> seen;
    while (!worklist.empty())
    {
      mlir::Block* block = worklist.pop_back_val();
      if (block == from)
        return true;
      if (block == avoid || !seen.insert(block).second)
        continue;
      worklist.append(block->getSuccessors().begin(), block->getSuccessors().end());
    }
    return false;
  }
  std::shared_ptr<ModuleFuncIndex> funcIndex = std::make_shared<ModuleFuncIndex>();

  static constexpr uint64_t kMaxStackSliceBytes = 256;
  static constexpr uint64_t kMaxFuncStackSliceBytes = 512;

  static std::optional<int64_t> extractConstInt(mlir::Value value)
  {
    if (!value)
      return std::nullopt;
    if (auto lit = value.getDefiningOp<LiteralOp>())
    {
      if (auto attr = mlir::dyn_cast<IntegerAttr>(lit.getValue()))
        return attr.getValue().getSExtValue();
    }
    else if (auto cst = value.getDefiningOp<ConstantOp>())
    {
      if (auto attr = mlir::dyn_cast_or_null<IntegerAttr>(cst.getValueAttr()))
        return attr.getValue().getSExtValue();
    }
    return std::nullopt;
  }

  // A module pass, not a go.func one: the analysis steps into callees, which
  // a pass running on another function in parallel may be changing.
  void runOnOperation() override
  {
    mlir::ModuleOp module = getOperation();
    funcIndex->init(module);
    mlir::DataLayout dataLayout(module);
    for (auto funcOp : module.getOps<FuncOp>())
    {
      runOnFunc(funcOp, dataLayout);
    }
  }

  void runOnFunc(FuncOp funcOp, const mlir::DataLayout& dataLayout)
  {

    // Lower "new" built-in calls to alloca operations.
    OpBuilder builder(&this->getContext());
    SmallVector<Operation*> opsToRemove;
    opsToRemove.reserve(64);

    funcOp->walk(
      [&](BuiltInCallOp op)
      {
        if (op.getCallee() == "new")
        {
          const auto loc = op.getLoc();
          const auto ptrType = mlir::go::cast<mlir::go::PointerType>(op.getResult(0).getType());
          const auto elementType = *ptrType.getElementType();

          // Create the replacement alloca operation.
          builder.setInsertionPoint(op);
          auto allocaOp = AllocaOp::create(builder, 
            loc, ptrType, elementType, 1, mlir::UnitAttr(), mlir::StringAttr());
          op.replaceAllUsesWith(allocaOp);

          // Remove the built-in call later.
          opsToRemove.push_back(op);
        }
      });

    // Now actually remove any operations.
    for (auto op : opsToRemove)
    {
      op->erase();
    }

    // Stack-promote non-escaping constant-capacity slices (both `make([]T, len[, cap])`
    // and `go.make.slice` slice literals) bounded by kMaxStackSliceBytes per slice
    // and kMaxFuncStackSliceBytes per function so MCU goroutine stacks stay small.
    uint64_t funcStackSliceBytes = 0;
    SmallVector<Operation*> sliceCandidates;
    funcOp.walk(
      [&](Operation* op)
      {
        if (mlir::isa<MakeSliceOp>(op))
        {
          sliceCandidates.push_back(op);
        }
        else if (auto builtIn = mlir::dyn_cast<BuiltInCallOp>(op))
        {
          if (builtIn.getCallee() == "make" && builtIn.getNumResults() == 1 &&
              go::isa<SliceType>(baseType(builtIn.getResult(0).getType())))
          {
            sliceCandidates.push_back(op);
          }
        }
      });

    SmallPtrSet<Operation*, 8> promotedSliceAllocas;
    for (Operation* candidate : sliceCandidates)
    {
      std::optional<int64_t> lenOpt;
      std::optional<int64_t> capOpt;
      if (auto makeSlice = mlir::dyn_cast<MakeSliceOp>(candidate))
      {
        lenOpt = extractConstInt(makeSlice.getLength());
        capOpt = extractConstInt(makeSlice.getCapacity());
      }
      else if (auto builtIn = mlir::dyn_cast<BuiltInCallOp>(candidate))
      {
        if (builtIn.getNumOperands() == 1)
        {
          lenOpt = extractConstInt(builtIn.getOperand(0));
          capOpt = lenOpt;
        }
        else if (builtIn.getNumOperands() == 2)
        {
          lenOpt = extractConstInt(builtIn.getOperand(0));
          capOpt = extractConstInt(builtIn.getOperand(1));
        }
      }

      if (!lenOpt || !capOpt || *lenOpt < 0 || *capOpt <= 0 || *lenOpt > *capOpt)
      {
        continue;
      }

      const Type resType = candidate->getResult(0).getType();
      const auto sliceType = go::dyn_cast<SliceType>(baseType(resType));
      if (!sliceType)
      {
        continue;
      }
      const Type elemType = sliceType.getElementType();
      const auto elemSz = dataLayout.getTypeSize(elemType);
      if (elemSz.isScalable())
      {
        continue;
      }
      const uint64_t elemBytes = elemSz.getFixedValue();
      if (elemBytes == 0)
      {
        // Zero-sized elements already use &zerobase with zero heap allocation.
        continue;
      }
      const uint64_t cap = static_cast<uint64_t>(*capOpt);
      if (cap > kMaxStackSliceBytes / elemBytes)
      {
        continue;
      }
      const uint64_t totalBytes = cap * elemBytes;
      if (funcStackSliceBytes + totalBytes > kMaxFuncStackSliceBytes)
      {
        continue;
      }

      DenseSet<std::pair<mlir::Value, unsigned>> visited;
      rootBlock = candidate->getBlock();
      rootFunc = funcOp;
      if (analyzeValue(candidate->getResult(0), visited, 0) != Result::DoesNotEscape)
      {
        continue;
      }

      const Location loc = candidate->getLoc();
      auto arrayType = ArrayType::get(&this->getContext(), elemType, static_cast<int64_t>(cap));
      auto arrayPtrType = PointerType::get(&this->getContext(), arrayType);
      builder.setInsertionPoint(candidate);
      auto allocaOp = AllocaOp::create(
        builder, loc, arrayPtrType, arrayType, 1, mlir::UnitAttr(), mlir::StringAttr());
      auto lenAttr = (*lenOpt != *capOpt) ? builder.getI64IntegerAttr(*lenOpt) : IntegerAttr();
      auto sliceVal = SliceOfArrayOp::create(builder, loc, resType, allocaOp, lenAttr);

      candidate->getResult(0).replaceAllUsesWith(sliceVal);
      candidate->erase();
      promotedSliceAllocas.insert(allocaOp);
      funcStackSliceBytes += totalBytes;
    }

    // Analyze all top level allocations.
    funcOp.walk(
      [&](AllocaOp allocaOp)
      {
        if (allocaOp.getHeapAttr() || promotedSliceAllocas.contains(allocaOp))
        {
          return;
        }

        DenseSet<std::pair<mlir::Value, unsigned>> visited;
        rootBlock = allocaOp->getBlock();
        rootFunc = allocaOp->getParentOfType<FuncOp>();
        if (analyzeValue(allocaOp.getResult(), visited, 0) == Result::EscapesToHeap)
        {
          // This stack allocation has been determined to escape to the heap.
          allocaOp.setHeap(true);
        }
      });
  }

  Result analyzeValue(
    mlir::Value val,
    DenseSet<std::pair<mlir::Value, unsigned>>& visited,
    unsigned indirectionDepth = 0)
  {
    // Cap tracked pointer indirection depth to guarantee termination across
    // recursive call graphs.
    if (indirectionDepth > 8)
    {
      return Result::EscapesToHeap;
    }

    const std::pair<mlir::Value, unsigned> key{ val, indirectionDepth };
    if (!val || visited.contains(key))
    {
      return Result::DoesNotEscape;
    }

    visited.insert(key);

    // Analyze this value's users.
    for (auto user : val.getUsers())
    {
      const Result result =
        mlir::TypeSwitch<Operation*, Result>(user)
          .Case(
            [&](AllocaOp allocaOp)
            {
              if (allocaOp->hasAttr("isArgument"))
              {
                // This alloca represents a function parameter, handle accordingly.
                return Result::EscapesToHeap;
              }
              return Result::DoesNotEscape;
            })
          .Case(
            [&](AddressOfOp addressOfOp)
            {
              if (const auto users = addressOfOp->getUsers();
                  std::distance(users.begin(), users.end()) == 1)
              {
                if (mlir::isa<mlir::go::InlineAsmOp>(*users.begin()))
                {
                  // Allow inline assembly to be nefarious if it is the only user.
                  return Result::DoesNotEscape;
                }
              }
              return Result::EscapesToHeap;
            })
          .Case(
            [&](CallOp callOp)
            {
              const auto symbol = callOp.getCallee();
              if (!symbol)
              {
                // Cannot analyze the callee function, so assume it escapes to the heap.
                return Result::EscapesToHeap;
              }

              const auto calleeIt = funcIndex->funcs.find(*symbol);
              auto calleeFuncOp =
                calleeIt != funcIndex->funcs.end() ? calleeIt->second : mlir::go::FuncOp();
              if (!calleeFuncOp || calleeFuncOp.getBody().empty())
              {
                return Result::EscapesToHeap;
              }

              // Check if our value is passed as the receiver.
              size_t argStart = 0;
              if (
                calleeFuncOp.getFunctionType().getReceiver() &&
                callOp.getNumOperands() > 0 &&
                callOp.getOperand(0) == val)
              {
                // Step into the callee and analyze how the receiver argument is
                // used (both direct uses like nil checks / field accesses and
                // stores into the callee's local receiver slot).
                const auto entryBlock = &calleeFuncOp.front();
                const auto receiverArg = entryBlock->getArgument(0);

                // The next section shouldn't consider the receiver argument value.
                argStart = 1;

                if (
                  this->analyzeValue(receiverArg, visited, indirectionDepth) ==
                  Result::EscapesToHeap)
                {
                  return Result::EscapesToHeap;
                }
              }

              // Check if the value is passed as a non-receiver argument.
              // For borrow handles (`go.own.borrow` / `go.own.reborrow` or
              // `mem.Ref`/`Mut`/`RefSlice`/`MutSlice`), step into the callee's
              // parameter to avoid spurious heap escapes for stack borrows.
              // Plain Go pointer arguments preserve conservative escape rules.
              auto isBorrowArg = [](mlir::Value v) -> bool
              {
                if (mlir::isa_and_nonnull<OwnBorrowOp, OwnReborrowOp>(v.getDefiningOp()))
                {
                  return true;
                }
                if (auto namedT = mlir::dyn_cast<NamedType>(v.getType()))
                {
                  const StringRef name = namedT.getName();
                  return name.starts_with("mem.Ref[") || name.starts_with("mem.Mut[") ||
                         name.starts_with("mem.RefSlice[") || name.starts_with("mem.MutSlice[");
                }
                return false;
              };
              const auto entryBlock = &calleeFuncOp.front();
              for (size_t index = argStart; index < callOp.getNumOperands(); ++index)
              {
                if (callOp.getOperand(index) == val)
                {
                  if (!isBorrowArg(val) || index >= entryBlock->getNumArguments())
                  {
                    return Result::EscapesToHeap;
                  }
                  const auto paramArg = entryBlock->getArgument(index);
                  if (
                    this->analyzeValue(paramArg, visited, indirectionDepth) ==
                    Result::EscapesToHeap)
                  {
                    return Result::EscapesToHeap;
                  }
                }
              }
              return Result::DoesNotEscape;
            })
          .Case([&](BuiltInCallOp builtInOp)
                {
                  const auto callee = builtInOp.getCallee();
                  if (callee == "len" || callee == "cap" || callee == "close" || callee == "delete" ||
                      callee == "clear" || callee == "copy")
                  {
                    return Result::DoesNotEscape;
                  }
                  if (callee == "unsafe.SliceData")
                  {
                    return this->analyzeValue(builtInOp.getResult(0), visited, indirectionDepth);
                  }
                  if (callee == "append")
                  {
                    // Non-base operands (elements copied from) never alias the
                    // returned slice. The base operand (index 0) may alias the
                    // result if capacity suffices, so trace the append result.
                    if (builtInOp.getNumOperands() > 0 &&
                        builtInOp.getOperand(0) == val)
                    {
                      return this->analyzeValue(builtInOp.getResult(0), visited, indirectionDepth);
                    }
                    return Result::DoesNotEscape;
                  }
                  return Result::EscapesToHeap;
                })
          .Case([&](NoEscapeOp) { return Result::DoesNotEscape; })
          .Case(
            [&](OwnMoveOp ownOp)
            {
              if (ownOp.getValue() == val)
              {
                return this->analyzeValue(ownOp.getResult(), visited, indirectionDepth);
              }
              return Result::DoesNotEscape;
            })
          .Case(
            [&](OwnBorrowOp ownOp)
            {
              if (ownOp.getValue() == val)
              {
                return this->analyzeValue(ownOp.getResult(), visited, indirectionDepth);
              }
              return Result::DoesNotEscape;
            })
          .Case(
            [&](OwnReborrowOp ownOp)
            {
              if (ownOp.getValue() == val)
              {
                return this->analyzeValue(ownOp.getResult(), visited, indirectionDepth);
              }
              return Result::DoesNotEscape;
            })
          .Case([&](OwnDropOp) { return Result::DoesNotEscape; })
          .Case([&](OwnRegionResetOp) { return Result::DoesNotEscape; })
          .Case([&](OwnCheckAccessOp) { return Result::DoesNotEscape; })
          .Case([&](CallIndirectOp) { return Result::EscapesToHeap; })
          .Case([&](InterfaceCallOp) { return Result::EscapesToHeap; })
          .Case([&](DeferOp) { return Result::EscapesToHeap; })
          .Case([&](GoOp) { return Result::EscapesToHeap; })
          .Case([&](ChanSendOp) { return Result::EscapesToHeap; })
          .Case([&](MapAddrOp) { return Result::EscapesToHeap; })
          .Case(
            [&](PtrToIntOp ptrToIntOp)
            {
              // Pointer equality/nil checks (p == nil, p != nil, p == q) lower
              // to ptrtoint fed directly into cmpi. Comparing addresses does
              // not leak the pointer; any other use conservatively escapes.
              for (Operation* intUser : ptrToIntOp.getResult().getUsers())
              {
                if (!mlir::isa<CmpIOp>(intUser))
                {
                  return Result::EscapesToHeap;
                }
              }
              return Result::DoesNotEscape;
            })
          .Case([&](YieldOp) { return Result::EscapesToHeap; })
          .Case([&](GetElementPointerOp gepOp)
                { return this->analyzeValue(gepOp.getResult(), visited, indirectionDepth); })
          .Case([&](SliceOp sliceOp)
                { return this->analyzeValue(sliceOp.getResult(), visited, indirectionDepth); })
          .Case([&](SliceAddrOp sliceAddrOp)
                { return this->analyzeValue(sliceAddrOp.getResult(), visited, indirectionDepth); })
          .Case([&](SliceToArrayOp staOp)
                { return this->analyzeValue(staOp.getResult(), visited, indirectionDepth); })
          .Case([&](BitcastOp bitcastOp)
                { return this->analyzeValue(bitcastOp.getResult(), visited, indirectionDepth); })
          .Case([&](ExtractOp extractOp)
                { return this->analyzeValue(extractOp.getResult(), visited, indirectionDepth); })
          .Case([&](InsertOp insertOp)
                { return this->analyzeValue(insertOp.getResult(), visited, indirectionDepth); })
          .Case(
            [&](LoadOp loadOp)
            {
              if (indirectionDepth > 0)
              {
                return this->analyzeValue(loadOp.getResult(), visited, indirectionDepth - 1);
              }
              return Result::DoesNotEscape;
            })
          .Case([&](MakeInterfaceOp makeOp)
                { return this->analyzeValue(makeOp.getResult(), visited, indirectionDepth); })
          .Case([&](InterfaceDataOp dataOp)
                { return this->analyzeValue(dataOp.getResult(), visited, indirectionDepth); })
          .Case([&](InterfaceTypeOp) { return Result::DoesNotEscape; })
          .Case([&](ChangeInterfaceOp changeOp)
                { return this->analyzeValue(changeOp.getResult(), visited, indirectionDepth); })
          .Case([&](TypeAssertOp taOp)
                { return this->analyzeValue(taOp.getResult(), visited, indirectionDepth); })
          .Case([&](PanicOp) { return Result::EscapesToHeap; })
          .Case([&](BranchOp) { return Result::EscapesToHeap; })
          .Case([&](CondBranchOp) { return Result::EscapesToHeap; })
          .Case([&](ReturnOp) { return Result::EscapesToHeap; })
          .Case(
            [&](StoreOp storeOp)
            {
              // Only storing `val` as the VALUE into an address can cause `val` to escape.
              // Storing something INTO `val` (when `val` is the destination address) does not
              // itself make `val` escape.
              if (storeOp.getValue() != val)
              {
                return Result::DoesNotEscape;
              }

              // Storing a callee's receiver/parameter BlockArgument into its own
              // local stack parameter slot adds one level of indirection; trace
              // all uses of that slot rather than rejecting `isArgument` upfront.
              if (mlir::isa<mlir::BlockArgument>(val))
              {
                if (auto alloca = dyn_cast_or_null<AllocaOp>(storeOp.getAddr().getDefiningOp());
                    alloca && !alloca.getHeapAttr() &&
                    alloca->getParentOfType<FuncOp>() ==
                      val.getParentRegion()->getParentOfType<FuncOp>())
                {
                  return this->analyzeValue(alloca.getResult(), visited, indirectionDepth + 1);
                }
              }

              // Evaluate whether the address being stored to will cause the value to escape the
              // current function.
              auto [escapes, baseAddrOp] = this->isEscapingAddress(storeOp.getAddr());
              if (escapes)
              {
                // The address is known to cause an escape.
                return Result::EscapesToHeap;
              }

              if (baseAddrOp)
              {
                // A container in this function that outlives a loop iteration
                // in which the analyzed variable is declared again (e.g. &x
                // for a loop-body x stored into an array declared before the
                // loop) must see a distinct variable per iteration.
                if (
                  rootBlock && baseAddrOp->getParentOfType<FuncOp>() == rootFunc &&
                  cyclesAvoiding(rootBlock, baseAddrOp->getBlock()))
                {
                  return Result::EscapesToHeap;
                }

                // Storing `val` into another local allocation adds one level of pointer
                // indirection: loading from `baseAddrOp` recovers `val` at its current
                // indirectionDepth.
                return this->analyzeValue(baseAddrOp->getResult(0), visited, indirectionDepth + 1);
              }

              return Result::DoesNotEscape;
            })
          .Default([&](auto) { return Result::DoesNotEscape; });
      if (result == Result::EscapesToHeap)
      {
        return result;
      }
    }
    return Result::DoesNotEscape;
  }

  std::pair<bool, Operation*> isEscapingAddress(const mlir::Value addr) const
  {
    Operation* defOp = addr.getDefiningOp();
    if (!defOp)
    {
      // Block argument (e.g. function parameter pointer): storing into it escapes.
      return { true, nullptr };
    }
    return mlir::TypeSwitch<Operation*, std::pair<bool, Operation*>>(defOp)
      .Case(
        [&](GetElementPointerOp gepOp) -> std::pair<bool, Operation*>
        {
          // Analyze the base address.
          return this->isEscapingAddress(gepOp.getValue());
        })
      .Case(
        [&](BitcastOp bitcastOp) -> std::pair<bool, Operation*>
        { return this->isEscapingAddress(bitcastOp.getValue()); })
      .Case(
        [&](AddressOfOp addressOp) -> std::pair<bool, Operation*>
        {
          // This is a global.
          return { true, nullptr };
        })
      .Case(
        [&](SliceOfArrayOp soaOp) -> std::pair<bool, Operation*>
        { return this->isEscapingAddress(soaOp.getArray()); })
      .Case(
        [&](SliceAddrOp sliceAddrOp) -> std::pair<bool, Operation*>
        { return this->isEscapingAddress(sliceAddrOp.getSlice()); })
      .Case(
        [&](SliceOp sliceOp) -> std::pair<bool, Operation*>
        { return this->isEscapingAddress(sliceOp.getInput()); })
      .Case(
        [&](SliceToArrayOp staOp) -> std::pair<bool, Operation*>
        { return this->isEscapingAddress(staOp.getValue()); })
      .Case(
        [&](MapAddrOp) -> std::pair<bool, Operation*>
        { return { true, nullptr }; })
      .Case(
        [&](CallOp) -> std::pair<bool, Operation*>
        { return { true, nullptr }; })
      .Case(
        [&](CallIndirectOp) -> std::pair<bool, Operation*>
        { return { true, nullptr }; })
      .Case(
        [&](InterfaceCallOp) -> std::pair<bool, Operation*>
        { return { true, nullptr }; })
      .Case(
        [&](BuiltInCallOp builtInOp) -> std::pair<bool, Operation*>
        {
          if (builtInOp.getCallee() == "unsafe.SliceData" && builtInOp.getNumOperands() == 1)
          {
            return this->isEscapingAddress(builtInOp.getOperand(0));
          }
          return { true, nullptr };
        })
      .Case(
        [&](LoadOp loadOp) -> std::pair<bool, Operation*>
        {
          // Loading a pointer from a local/heap/param and storing through it:
          // conservatively assume the dereferenced pointer may escape unless it
          // comes from a non-escaping local alloca whose own users don't escape.
          auto [esc, base] = this->isEscapingAddress(loadOp.getOperand());
          if (esc)
          {
            return { true, nullptr };
          }
          if (auto alloca = dyn_cast_or_null<AllocaOp>(base))
          {
            if (alloca.getHeapAttr() || alloca->hasAttr("isArgument"))
            {
              return { true, nullptr };
            }
            // A pointer loaded from a local variable might point to heap/caller memory.
            return { true, nullptr };
          }
          return { true, nullptr };
        })
      .Case(
        [&](AllocaOp allocaOp) -> std::pair<bool, Operation*>
        {
          if (allocaOp.getHeapAttr() || allocaOp->hasAttr("isArgument"))
          {
            // The address is on the heap or derived from a function argument.
            return { true, nullptr };
          }
          return { false, allocaOp };
        })
      .Default([&](auto op) -> std::pair<bool, Operation*> { return { true, nullptr }; });
  }

  void getDependentDialects(DialectRegistry& registry) const override
  {
    registry.insert<GoDialect>();
    registry.insert<func::FuncDialect>();
  }
};

} // namespace mlir::go
