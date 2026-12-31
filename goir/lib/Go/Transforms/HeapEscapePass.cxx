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

  struct AddrInfo
  {
    bool escapes = true;
    Operation* baseAddrOp = nullptr;
    int64_t storedField = -1;
  };

  using VisitedKey = std::tuple<mlir::Value, unsigned, uint64_t>;

  static uint64_t packFieldStack(ArrayRef<int64_t> fieldStack)
  {
    uint64_t packed = 0;
    const size_t n = std::min<size_t>(fieldStack.size(), 9);
    for (size_t i = 0; i < n; ++i)
    {
      const int64_t f = fieldStack[i];
      const uint64_t enc = (f >= 0 && f < 127) ? static_cast<uint64_t>(f + 1) : 0ULL;
      packed |= (enc << (7 * i));
    }
    return packed;
  }

  /// Classifies a GEP with respect to the outermost struct field of its base
  /// pointer:
  /// - returns -2 if the GEP is an identity offset `[0]` (preserves field info);
  /// - returns `k >= 0` if the base type is a struct and the GEP accesses
  ///   constant field `k` via `[0, k, ...]`;
  /// - returns -1 otherwise (dynamic, non-zero base offset, or non-struct).
  static int64_t classifyStructGep(GetElementPointerOp gepOp)
  {
    const auto flags = gepOp.getIndexFlags();
    const auto consts = gepOp.getConstIndices();
    if (flags.empty())
    {
      return -2;
    }
    if (flags.size() == 1)
    {
      if (!flags[0] && !consts.empty() && consts[0] == 0)
      {
        return -2;
      }
      return -1;
    }
    if (!go::isa<GoStructType>(baseType(gepOp.getBaseType())))
    {
      return -1;
    }
    if (!flags[0] && !flags[1] && consts.size() >= 2 && consts[0] == 0 && consts[1] >= 0)
    {
      return static_cast<int64_t>(consts[1]);
    }
    return -1;
  }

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

      DenseSet<VisitedKey> visited;
      rootBlock = candidate->getBlock();
      rootFunc = funcOp;
      SmallVector<CallOp, 8> callStack;
      SmallVector<int64_t, 9> fieldStack = { -1 };
      if (
        analyzeValue(candidate->getResult(0), visited, 0, callStack, fieldStack) !=
        Result::DoesNotEscape)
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

        DenseSet<VisitedKey> visited;
        SmallVector<CallOp, 8> callStack;
        SmallVector<int64_t, 9> fieldStack = { -1 };
        rootBlock = allocaOp->getBlock();
        rootFunc = allocaOp->getParentOfType<FuncOp>();
        if (
          analyzeValue(allocaOp.getResult(), visited, 0, callStack, fieldStack) ==
          Result::EscapesToHeap)
        {
          // This stack allocation has been determined to escape to the heap.
          allocaOp.setHeap(true);
        }
      });
  }

  Result analyzeValue(
    mlir::Value val,
    DenseSet<VisitedKey>& visited,
    unsigned indirectionDepth,
    SmallVectorImpl<CallOp>& callStack,
    ArrayRef<int64_t> fieldStack)
  {
    // Cap tracked pointer indirection depth and interprocedural call depth to
    // guarantee termination across recursive call graphs.
    if (indirectionDepth > 8 || callStack.size() > 8)
    {
      return Result::EscapesToHeap;
    }

    const VisitedKey key{ val, indirectionDepth, packFieldStack(fieldStack) };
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

                callStack.push_back(callOp);
                const Result recvRes = this->analyzeValue(
                  receiverArg, visited, indirectionDepth, callStack, fieldStack);
                callStack.pop_back();
                if (recvRes == Result::EscapesToHeap)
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
              const StringRef calleeSym = calleeFuncOp.getSymName();
              const bool calleeIsSafe = calleeFuncOp->hasAttr("go.safe") ||
                                        calleeSym == "arena.New" ||
                                        calleeSym == "arena.FromBuffer";
              for (size_t index = argStart; index < callOp.getNumOperands(); ++index)
              {
                if (callOp.getOperand(index) == val)
                {
                  if ((!isBorrowArg(val) && !calleeIsSafe) || index >= entryBlock->getNumArguments())
                  {
                    return Result::EscapesToHeap;
                  }
                  const auto paramArg = entryBlock->getArgument(index);
                  callStack.push_back(callOp);
                  const Result paramRes = this->analyzeValue(
                    paramArg, visited, indirectionDepth, callStack, fieldStack);
                  callStack.pop_back();
                  if (paramRes == Result::EscapesToHeap)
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
                    return this->analyzeValue(
                      builtInOp.getResult(0), visited, indirectionDepth, callStack, fieldStack);
                  }
                  if (callee == "append")
                  {
                    // Non-base operands (elements copied from) never alias the
                    // returned slice. The base operand (index 0) may alias the
                    // result if capacity suffices, so trace the append result.
                    if (builtInOp.getNumOperands() > 0 &&
                        builtInOp.getOperand(0) == val)
                    {
                      return this->analyzeValue(
                        builtInOp.getResult(0), visited, indirectionDepth, callStack, fieldStack);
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
                return this->analyzeValue(
                  ownOp.getResult(), visited, indirectionDepth, callStack, fieldStack);
              }
              return Result::DoesNotEscape;
            })
          .Case(
            [&](OwnBorrowOp ownOp)
            {
              if (ownOp.getValue() == val)
              {
                return this->analyzeValue(
                  ownOp.getResult(), visited, indirectionDepth, callStack, fieldStack);
              }
              return Result::DoesNotEscape;
            })
          .Case(
            [&](OwnReborrowOp ownOp)
            {
              if (ownOp.getValue() == val)
              {
                return this->analyzeValue(
                  ownOp.getResult(), visited, indirectionDepth, callStack, fieldStack);
              }
              return Result::DoesNotEscape;
            })
          .Case([&](OwnDropOp) { return Result::DoesNotEscape; })
          .Case([&](OwnRegionResetOp) { return Result::DoesNotEscape; })
          .Case([&](OwnCheckAccessOp) { return Result::DoesNotEscape; })
          .Case([&](CallIndirectOp) { return Result::EscapesToHeap; })
          .Case(
            [&](CCallOp ccallOp)
            {
              const uint64_t noescapeMask = static_cast<uint64_t>(ccallOp.getNoescapeMask());
              const auto operands = ccallOp.getCallOperands();
              for (size_t i = 0; i < operands.size(); ++i)
              {
                if (operands[i] == val)
                {
                  if (i >= 64 || (noescapeMask & (uint64_t(1) << i)) == 0)
                  {
                    return Result::EscapesToHeap;
                  }
                }
              }
              return Result::DoesNotEscape;
            })
          .Case(
            [&](CByteGEPOp gepOp)
            {
              if (gepOp.getPtr() != val)
              {
                return Result::DoesNotEscape;
              }
              SmallVector<int64_t, 9> nextFields(fieldStack.begin(), fieldStack.end());
              nextFields.back() = -1;
              return this->analyzeValue(
                gepOp.getResult(), visited, indirectionDepth, callStack, nextFields);
            })
          .Case([&](CBitfieldLoadOp) { return Result::DoesNotEscape; })
          .Case([&](CBitfieldStoreOp) { return Result::DoesNotEscape; })
          .Case([&](CVaStartOp) { return Result::DoesNotEscape; })
          .Case([&](CVaEndOp) { return Result::DoesNotEscape; })
          .Case([&](CVaCopyOp) { return Result::DoesNotEscape; })
          .Case([&](CVaArgOp) { return Result::DoesNotEscape; })
          .Case([&](InterfaceCallOp) { return Result::EscapesToHeap; })
          .Case([&](DeferOp) { return Result::EscapesToHeap; })
          .Case([&](GoOp) { return Result::EscapesToHeap; })
          .Case([&](ChanSendOp) { return Result::EscapesToHeap; })
          .Case(
            [&](ChanSelectOp selectOp)
            {
              // Sending a value via select copies the pointee of a send case's
              // elem pointer into the channel. The stack slot itself does not
              // escape (indirectionDepth == 0), but any pointer stored inside
              // that slot (indirectionDepth > 0) escapes through the channel.
              if (indirectionDepth > 0)
              {
                const auto sendFlags = selectOp.getSend();
                const auto elems = selectOp.getElem();
                for (size_t i = 0; i < elems.size(); ++i)
                {
                  if (sendFlags[i] && elems[i] == val)
                  {
                    return Result::EscapesToHeap;
                  }
                }
              }
              return Result::DoesNotEscape;
            })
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
          .Case(
            [&](GetElementPointerOp gepOp)
            {
              if (gepOp.getValue() != val)
              {
                return Result::DoesNotEscape;
              }
              SmallVector<int64_t, 9> nextFields(fieldStack.begin(), fieldStack.end());
              if (indirectionDepth > 0)
              {
                const int64_t gepKind = classifyStructGep(gepOp);
                if (gepKind >= 0)
                {
                  const int64_t pointeeField = nextFields[indirectionDepth - 1];
                  if (pointeeField >= 0 && pointeeField != gepKind)
                  {
                    // Disjoint struct field cannot hold the tracked value.
                    return Result::DoesNotEscape;
                  }
                  nextFields[indirectionDepth - 1] = -1;
                  nextFields[indirectionDepth] = -1;
                }
                else if (gepKind == -1)
                {
                  nextFields[indirectionDepth - 1] = -1;
                  nextFields[indirectionDepth] = -1;
                }
                // gepKind == -2 (identity [0]) preserves field constraints.
              }
              return this->analyzeValue(
                gepOp.getResult(), visited, indirectionDepth, callStack, nextFields);
            })
          .Case(
            [&](SliceOp sliceOp)
            {
              if (sliceOp.getInput() != val)
              {
                return Result::DoesNotEscape;
              }
              return this->analyzeValue(
                sliceOp.getResult(), visited, indirectionDepth, callStack, fieldStack);
            })
          .Case(
            [&](SliceAddrOp sliceAddrOp)
            {
              if (sliceAddrOp.getSlice() != val)
              {
                return Result::DoesNotEscape;
              }
              SmallVector<int64_t, 9> nextFields(fieldStack.begin(), fieldStack.end());
              nextFields.back() = -1;
              if (indirectionDepth > 0)
              {
                nextFields[indirectionDepth - 1] = -1;
              }
              return this->analyzeValue(
                sliceAddrOp.getResult(), visited, indirectionDepth, callStack, nextFields);
            })
          .Case(
            [&](SliceToArrayOp staOp)
            {
              return this->analyzeValue(
                staOp.getResult(), visited, indirectionDepth, callStack, fieldStack);
            })
          .Case(
            [&](BitcastOp bitcastOp)
            {
              SmallVector<int64_t, 9> nextFields(fieldStack.begin(), fieldStack.end());
              nextFields.back() = -1;
              if (indirectionDepth > 0)
              {
                nextFields[indirectionDepth - 1] = -1;
              }
              return this->analyzeValue(
                bitcastOp.getResult(), visited, indirectionDepth, callStack, nextFields);
            })
          .Case(
            [&](ExtractOp extractOp)
            {
              if (!typeHasPointers(extractOp.getResult().getType()))
              {
                return Result::DoesNotEscape;
              }
              SmallVector<int64_t, 9> nextFields(fieldStack.begin(), fieldStack.end());
              if (go::isa<GoStructType>(baseType(extractOp.getAggregate().getType())))
              {
                const int64_t activeField = nextFields.back();
                const int64_t idx = static_cast<int64_t>(extractOp.getIndex());
                if (activeField >= 0 && activeField != idx)
                {
                  return Result::DoesNotEscape;
                }
              }
              nextFields.back() = -1;
              return this->analyzeValue(
                extractOp.getResult(), visited, indirectionDepth, callStack, nextFields);
            })
          .Case(
            [&](InsertOp insertOp)
            {
              SmallVector<int64_t, 9> nextFields(fieldStack.begin(), fieldStack.end());
              if (go::isa<GoStructType>(baseType(insertOp.getResult().getType())))
              {
                const bool isVal = insertOp.getValue() == val;
                const bool isAgg = insertOp.getAggregate() == val;
                if (isVal && !isAgg)
                {
                  const int64_t idx = static_cast<int64_t>(insertOp.getIndex());
                  nextFields.back() = (idx >= 0 && idx < 127) ? idx : -1;
                }
                else if (isVal && isAgg)
                {
                  nextFields.back() = -1;
                }
                // If only isAgg, keep nextFields.back() unchanged.
              }
              else
              {
                nextFields.back() = -1;
              }
              return this->analyzeValue(
                insertOp.getResult(), visited, indirectionDepth, callStack, nextFields);
            })
          .Case(
            [&](LoadOp loadOp)
            {
              if (!typeHasPointers(loadOp.getResult().getType()))
              {
                return Result::DoesNotEscape;
              }
              if (indirectionDepth > 0)
              {
                SmallVector<int64_t, 9> nextFields(fieldStack.begin(), fieldStack.end());
                nextFields.pop_back();
                return this->analyzeValue(
                  loadOp.getResult(), visited, indirectionDepth - 1, callStack, nextFields);
              }
              return Result::DoesNotEscape;
            })
          .Case(
            [&](MakeInterfaceOp makeOp)
            {
              return this->analyzeValue(
                makeOp.getResult(), visited, indirectionDepth, callStack, fieldStack);
            })
          .Case(
            [&](InterfaceDataOp dataOp)
            {
              return this->analyzeValue(
                dataOp.getResult(), visited, indirectionDepth, callStack, fieldStack);
            })
          .Case([&](InterfaceTypeOp) { return Result::DoesNotEscape; })
          .Case(
            [&](ChangeInterfaceOp changeOp)
            {
              return this->analyzeValue(
                changeOp.getResult(), visited, indirectionDepth, callStack, fieldStack);
            })
          .Case(
            [&](TypeAssertOp taOp)
            {
              return this->analyzeValue(
                taOp.getResult(), visited, indirectionDepth, callStack, fieldStack);
            })
          .Case([&](PanicOp) { return Result::EscapesToHeap; })
          .Case(
            [&](BranchOp brOp)
            {
              Block* dest = brOp.getDest();
              const auto operands = brOp.getDestOperands();
              for (size_t i = 0; i < operands.size(); ++i)
              {
                if (operands[i] == val)
                {
                  if (
                    i >= dest->getNumArguments() ||
                    this->analyzeValue(
                      dest->getArgument(i), visited, indirectionDepth, callStack, fieldStack) ==
                      Result::EscapesToHeap)
                  {
                    return Result::EscapesToHeap;
                  }
                }
              }
              return Result::DoesNotEscape;
            })
          .Case(
            [&](CondBranchOp cbrOp)
            {
              Block* trueDest = cbrOp.getTrueDest();
              const auto trueOps = cbrOp.getTrueDestOperands();
              for (size_t i = 0; i < trueOps.size(); ++i)
              {
                if (trueOps[i] == val)
                {
                  if (
                    i >= trueDest->getNumArguments() ||
                    this->analyzeValue(
                      trueDest->getArgument(i),
                      visited,
                      indirectionDepth,
                      callStack,
                      fieldStack) == Result::EscapesToHeap)
                  {
                    return Result::EscapesToHeap;
                  }
                }
              }
              Block* falseDest = cbrOp.getFalseDest();
              const auto falseOps = cbrOp.getFalseDestOperands();
              for (size_t i = 0; i < falseOps.size(); ++i)
              {
                if (falseOps[i] == val)
                {
                  if (
                    i >= falseDest->getNumArguments() ||
                    this->analyzeValue(
                      falseDest->getArgument(i),
                      visited,
                      indirectionDepth,
                      callStack,
                      fieldStack) == Result::EscapesToHeap)
                  {
                    return Result::EscapesToHeap;
                  }
                }
              }
              return Result::DoesNotEscape;
            })
          .Case(
            [&](ReturnOp retOp)
            {
              // Returning from the analyzed root function escapes to the caller.
              if (callStack.empty())
              {
                return Result::EscapesToHeap;
              }
              // Returning from a stepped-into callee flows into the caller's
              // CallOp result(s) instead of immediately escaping to the heap.
              CallOp callerCall = callStack.pop_back_val();
              Result retRes = Result::DoesNotEscape;
              for (unsigned rIdx = 0; rIdx < retOp.getNumOperands(); ++rIdx)
              {
                if (retOp.getOperand(rIdx) != val)
                  continue;
                if (rIdx >= callerCall.getNumResults())
                {
                  retRes = Result::EscapesToHeap;
                  break;
                }
                if (
                  this->analyzeValue(
                    callerCall.getResult(rIdx),
                    visited,
                    indirectionDepth,
                    callStack,
                    fieldStack) == Result::EscapesToHeap)
                {
                  retRes = Result::EscapesToHeap;
                  break;
                }
              }
              callStack.push_back(callerCall);
              return retRes;
            })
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
                  SmallVector<int64_t, 9> nextFields(fieldStack.begin(), fieldStack.end());
                  nextFields.push_back(-1);
                  return this->analyzeValue(
                    alloca.getResult(), visited, indirectionDepth + 1, callStack, nextFields);
                }
              }

              // Evaluate whether the address being stored to will cause the value to escape the
              // current function.
              const AddrInfo addrInfo = this->isEscapingAddress(storeOp.getAddr());
              if (addrInfo.escapes)
              {
                // The address is known to cause an escape.
                return Result::EscapesToHeap;
              }

              if (addrInfo.baseAddrOp)
              {
                // A container in this function that outlives a loop iteration
                // in which the analyzed variable is declared again (e.g. &x
                // for a loop-body x stored into an array declared before the
                // loop) must see a distinct variable per iteration.
                if (
                  rootBlock && addrInfo.baseAddrOp->getParentOfType<FuncOp>() == rootFunc &&
                  cyclesAvoiding(rootBlock, addrInfo.baseAddrOp->getBlock()))
                {
                  return Result::EscapesToHeap;
                }

                // Storing `val` into another local allocation adds one level of pointer
                // indirection: loading from `baseAddrOp` recovers `val` at its current
                // indirectionDepth.
                SmallVector<int64_t, 9> nextFields(fieldStack.begin(), fieldStack.end());
                if (addrInfo.storedField >= 0 && addrInfo.storedField < 127)
                {
                  nextFields.back() = addrInfo.storedField;
                }
                nextFields.push_back(-1);
                return this->analyzeValue(
                  addrInfo.baseAddrOp->getResult(0),
                  visited,
                  indirectionDepth + 1,
                  callStack,
                  nextFields);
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

  AddrInfo isEscapingAddress(const mlir::Value addr) const
  {
    Operation* defOp = addr.getDefiningOp();
    if (!defOp)
    {
      // Block argument (e.g. function parameter pointer): storing into it escapes.
      return { true, nullptr, -1 };
    }
    return mlir::TypeSwitch<Operation*, AddrInfo>(defOp)
      .Case(
        [&](GetElementPointerOp gepOp) -> AddrInfo
        {
          // Analyze the base address and preserve the outermost struct field
          // index directly on the root AllocaOp when statically known.
          AddrInfo inner = this->isEscapingAddress(gepOp.getValue());
          if (inner.escapes || !inner.baseAddrOp)
          {
            return inner;
          }
          if (gepOp.getValue().getDefiningOp() == inner.baseAddrOp)
          {
            const int64_t gepKind = classifyStructGep(gepOp);
            if (gepKind >= 0)
            {
              inner.storedField = gepKind;
            }
            else if (gepKind == -1)
            {
              inner.storedField = -1;
            }
          }
          return inner;
        })
      .Case(
        [&](BitcastOp bitcastOp) -> AddrInfo
        {
          AddrInfo inner = this->isEscapingAddress(bitcastOp.getValue());
          inner.storedField = -1;
          return inner;
        })
      .Case(
        [&](AddressOfOp) -> AddrInfo
        {
          // This is a global.
          return { true, nullptr, -1 };
        })
      .Case(
        [&](SliceOfArrayOp soaOp) -> AddrInfo
        {
          AddrInfo inner = this->isEscapingAddress(soaOp.getArray());
          inner.storedField = -1;
          return inner;
        })
      .Case(
        [&](SliceAddrOp sliceAddrOp) -> AddrInfo
        {
          AddrInfo inner = this->isEscapingAddress(sliceAddrOp.getSlice());
          inner.storedField = -1;
          return inner;
        })
      .Case(
        [&](SliceOp sliceOp) -> AddrInfo
        {
          AddrInfo inner = this->isEscapingAddress(sliceOp.getInput());
          inner.storedField = -1;
          return inner;
        })
      .Case(
        [&](SliceToArrayOp staOp) -> AddrInfo
        {
          AddrInfo inner = this->isEscapingAddress(staOp.getValue());
          inner.storedField = -1;
          return inner;
        })
      .Case(
        [&](CByteGEPOp gepOp) -> AddrInfo
        {
          AddrInfo inner = this->isEscapingAddress(gepOp.getPtr());
          inner.storedField = -1;
          return inner;
        })
      .Case([&](CGlobalOp) -> AddrInfo { return { true, nullptr, -1 }; })
      .Case([&](CCallOp) -> AddrInfo { return { true, nullptr, -1 }; })
      .Case([&](CTrampolineOp) -> AddrInfo { return { true, nullptr, -1 }; })
      .Case([&](CCStringOp) -> AddrInfo { return { true, nullptr, -1 }; })
      .Case([&](MapAddrOp) -> AddrInfo { return { true, nullptr, -1 }; })
      .Case([&](CallOp) -> AddrInfo { return { true, nullptr, -1 }; })
      .Case([&](CallIndirectOp) -> AddrInfo { return { true, nullptr, -1 }; })
      .Case([&](InterfaceCallOp) -> AddrInfo { return { true, nullptr, -1 }; })
      .Case(
        [&](BuiltInCallOp builtInOp) -> AddrInfo
        {
          if (builtInOp.getCallee() == "unsafe.SliceData" && builtInOp.getNumOperands() == 1)
          {
            AddrInfo inner = this->isEscapingAddress(builtInOp.getOperand(0));
            inner.storedField = -1;
            return inner;
          }
          return { true, nullptr, -1 };
        })
      .Case(
        [&](LoadOp) -> AddrInfo
        {
          // A pointer loaded from memory may point to heap/caller storage.
          return { true, nullptr, -1 };
        })
      .Case(
        [&](AllocaOp allocaOp) -> AddrInfo
        {
          if (allocaOp.getHeapAttr() || allocaOp->hasAttr("isArgument"))
          {
            // The address is on the heap or derived from a function argument.
            return { true, nullptr, -1 };
          }
          return { false, allocaOp, -1 };
        })
      .Default([&](auto) -> AddrInfo { return { true, nullptr, -1 }; });
  }

  void getDependentDialects(DialectRegistry& registry) const override
  {
    registry.insert<GoDialect>();
    registry.insert<func::FuncDialect>();
  }
};

} // namespace mlir::go
