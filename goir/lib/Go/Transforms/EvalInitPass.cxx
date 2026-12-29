#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/APInt.h>
#include <llvm/ADT/APSInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/IR/DataLayout.h>

#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Pass/Pass.h>

#include "Go/IR/GoOps.h"
#include "Go/IR/GoTypes.h"
#include "Go/Transforms/Passes.h"
#include "Go/Transforms/Util.h"

namespace mlir::go
{
#define GEN_PASS_DEF_EVALINITPASS
#include "Go/Transforms/Passes.h.inc"

namespace
{

constexpr uint64_t kMaxEvalOps = 250000;
constexpr unsigned kMaxCallDepth = 16;
constexpr int64_t kMaxArrayElements = 16384;
constexpr size_t kMaxTotalScalarLeaves = 32768;

struct EvalVal
{
  enum class Kind
  {
    Invalid,
    Bool,
    Int,
    Float,
    Array,
    Struct,
    Ptr,
  };

  Kind kind = Kind::Invalid;
  mlir::Type goType;
  bool boolVal = false;
  llvm::APInt intVal;
  llvm::APFloat floatVal{ 0.0 };
  std::vector<EvalVal> elems;

  // For Kind::Ptr: points to either a global symbol or a stack-allocated local slot
  // in an active call frame (localFrameId >= 0), plus a sequence of aggregate indices.
  bool isGlobalPtr = false;
  std::string globalSym;
  int32_t localFrameId = -1;
  int32_t localSlotId = -1;
  llvm::SmallVector<int64_t, 4> gepPath;

  bool isValid() const { return kind != Kind::Invalid; }

  bool isZero() const
  {
    switch (kind)
    {
      case Kind::Bool:
        return !boolVal;
      case Kind::Int:
        return intVal.isZero();
      case Kind::Float:
        return floatVal.isPosZero();
      case Kind::Array:
      case Kind::Struct:
        for (const auto& e : elems)
          if (!e.isZero())
            return false;
        return true;
      default:
        return false;
    }
  }
};

unsigned getGoIntBitWidth(mlir::Type ty, unsigned ptrWidth)
{
  mlir::Type base = go::baseType(ty);
  if (auto intTy = mlir::dyn_cast<go::IntegerType>(base))
  {
    if (auto w = intTy.getWidth())
      return *w;
    return ptrWidth;
  }
  if (auto mlirIntTy = mlir::dyn_cast<mlir::IntegerType>(base))
    return mlirIntTy.getWidth();
  return 0;
}

bool isPureValueType(mlir::Type ty, size_t& leafBudget)
{
  mlir::Type base = go::baseType(ty);
  if (mlir::isa<go::BooleanType, go::IntegerType, mlir::Float32Type, mlir::Float64Type>(base))
  {
    if (leafBudget == 0)
      return false;
    --leafBudget;
    return true;
  }
  if (auto arrTy = mlir::dyn_cast<go::ArrayType>(base))
  {
    int64_t len = arrTy.getLength();
    if (len < 0 || len > kMaxArrayElements)
      return false;
    if (len == 0)
      return true;
    size_t elemBudget = leafBudget;
    if (!isPureValueType(arrTy.getElementType(), elemBudget))
      return false;
    size_t perElem = leafBudget - elemBudget;
    if (perElem > 0 && static_cast<size_t>(len) > leafBudget / perElem)
      return false;
    leafBudget -= perElem * static_cast<size_t>(len);
    return true;
  }
  if (auto structTy = mlir::dyn_cast<go::GoStructType>(base))
  {
    for (size_t i = 0; i < structTy.getNumFields(); ++i)
    {
      if (!isPureValueType(structTy.getFieldType(i), leafBudget))
        return false;
    }
    return true;
  }
  return false;
}

bool isPureValueType(mlir::Type ty)
{
  size_t budget = kMaxTotalScalarLeaves;
  return isPureValueType(ty, budget);
}

EvalVal makeZeroEvalVal(mlir::Type ty, unsigned ptrWidth)
{
  EvalVal v;
  v.goType = ty;
  mlir::Type base = go::baseType(ty);
  if (mlir::isa<go::BooleanType>(base))
  {
    v.kind = EvalVal::Kind::Bool;
    v.boolVal = false;
  }
  else if (mlir::isa<go::IntegerType>(base))
  {
    v.kind = EvalVal::Kind::Int;
    v.intVal = llvm::APInt::getZero(getGoIntBitWidth(base, ptrWidth));
  }
  else if (mlir::isa<mlir::Float32Type>(base))
  {
    v.kind = EvalVal::Kind::Float;
    v.floatVal = llvm::APFloat::getZero(llvm::APFloat::IEEEsingle());
  }
  else if (mlir::isa<mlir::Float64Type>(base))
  {
    v.kind = EvalVal::Kind::Float;
    v.floatVal = llvm::APFloat::getZero(llvm::APFloat::IEEEdouble());
  }
  else if (auto arrTy = mlir::dyn_cast<go::ArrayType>(base))
  {
    v.kind = EvalVal::Kind::Array;
    int64_t len = arrTy.getLength();
    v.elems.reserve(static_cast<size_t>(len));
    EvalVal elemZero = makeZeroEvalVal(arrTy.getElementType(), ptrWidth);
    for (int64_t i = 0; i < len; ++i)
      v.elems.push_back(elemZero);
  }
  else if (auto structTy = mlir::dyn_cast<go::GoStructType>(base))
  {
    v.kind = EvalVal::Kind::Struct;
    const size_t n = structTy.getNumFields();
    v.elems.reserve(n);
    for (size_t i = 0; i < n; ++i)
      v.elems.push_back(makeZeroEvalVal(structTy.getFieldType(i), ptrWidth));
  }
  return v;
}

EvalVal* resolveSubElement(EvalVal& root, llvm::ArrayRef<int64_t> path)
{
  EvalVal* cur = &root;
  for (int64_t idx : path)
  {
    if (cur->kind != EvalVal::Kind::Array && cur->kind != EvalVal::Kind::Struct)
      return nullptr;
    if (idx < 0 || static_cast<size_t>(idx) >= cur->elems.size())
      return nullptr;
    cur = &cur->elems[static_cast<size_t>(idx)];
  }
  return cur;
}

const EvalVal* resolveSubElement(const EvalVal& root, llvm::ArrayRef<int64_t> path)
{
  const EvalVal* cur = &root;
  for (int64_t idx : path)
  {
    if (cur->kind != EvalVal::Kind::Array && cur->kind != EvalVal::Kind::Struct)
      return nullptr;
    if (idx < 0 || static_cast<size_t>(idx) >= cur->elems.size())
      return nullptr;
    cur = &cur->elems[static_cast<size_t>(idx)];
  }
  return cur;
}

// Materializes a pure-value EvalVal into a go.global initializer block using
// only go.zero, go.literal, and go.insert (all recognized by
// GlobalInitializerPass::isStaticValue).
mlir::Value materializeEvalVal(const EvalVal& v, mlir::Type targetType, OpBuilder& builder, Location loc)
{
  if (v.isZero())
    return go::ZeroOp::create(builder, loc, targetType);

  mlir::Type base = go::baseType(targetType);
  switch (v.kind)
  {
    case EvalVal::Kind::Bool:
      return go::LiteralOp::create(builder, loc, targetType, builder.getBoolAttr(v.boolVal));
    case EvalVal::Kind::Int:
    {
      auto signlessTy = mlir::IntegerType::get(builder.getContext(), v.intVal.getBitWidth());
      return go::LiteralOp::create(
        builder, loc, targetType, mlir::IntegerAttr::get(signlessTy, v.intVal));
    }
    case EvalVal::Kind::Float:
    {
      auto floatTy = mlir::cast<mlir::FloatType>(base);
      return go::LiteralOp::create(
        builder, loc, targetType, mlir::FloatAttr::get(floatTy, v.floatVal));
    }
    case EvalVal::Kind::Array:
    {
      auto arrTy = mlir::cast<go::ArrayType>(base);
      mlir::Value agg = go::ZeroOp::create(builder, loc, targetType);
      mlir::Type elemTy = arrTy.getElementType();
      for (size_t i = 0; i < v.elems.size(); ++i)
      {
        if (v.elems[i].isZero())
          continue;
        mlir::Value elemVal = materializeEvalVal(v.elems[i], elemTy, builder, loc);
        agg = go::InsertOp::create(
          builder, loc, targetType, elemVal, builder.getI64IntegerAttr(static_cast<int64_t>(i)), agg);
      }
      return agg;
    }
    case EvalVal::Kind::Struct:
    {
      auto structTy = mlir::cast<go::GoStructType>(base);
      mlir::Value agg = go::ZeroOp::create(builder, loc, targetType);
      for (size_t i = 0; i < v.elems.size(); ++i)
      {
        if (v.elems[i].isZero())
          continue;
        mlir::Value fieldVal = materializeEvalVal(v.elems[i], structTy.getFieldType(i), builder, loc);
        agg = go::InsertOp::create(
          builder, loc, targetType, fieldVal, builder.getI64IntegerAttr(static_cast<int64_t>(i)), agg);
      }
      return agg;
    }
    default:
      return nullptr;
  }
}

void writeGlobalInitializer(go::GlobalOp globalOp, const EvalVal& val)
{
  Region& region = globalOp.getInitializerRegion();
  region.dropAllReferences();
  region.getBlocks().clear();
  OpBuilder builder(globalOp.getContext());
  Block* block = builder.createBlock(&region);
  builder.setInsertionPointToStart(block);
  mlir::Value initVal = materializeEvalVal(val, globalOp.getGlobalType(), builder, globalOp.getLoc());
  go::YieldOp::create(builder, globalOp.getLoc(), initVal);
}

bool isZeroGlobalInit(go::GlobalOp globalOp)
{
  Region& region = globalOp.getInitializerRegion();
  if (!region.hasOneBlock())
    return false;
  Block& block = region.front();
  auto it = block.begin();
  if (it == block.end())
    return false;
  auto zeroOp = dyn_cast<go::ZeroOp>(&*it);
  if (!zeroOp)
    return false;
  ++it;
  if (it == block.end())
    return false;
  auto yieldOp = dyn_cast<go::YieldOp>(&*it);
  if (!yieldOp || yieldOp.getOperand() != zeroOp.getResult())
    return false;
  ++it;
  return it == block.end();
}

bool isSyntacticallyPureGlobalInit(go::GlobalOp globalOp)
{
  Region& region = globalOp.getInitializerRegion();
  if (!region.hasOneBlock())
    return false;
  Block& block = region.front();
  for (Operation& op : block)
  {
    if (isa<
          go::ZeroOp,
          go::LiteralOp,
          go::ConstantOp,
          go::InsertOp,
          go::ExtractOp,
          go::BitcastOp,
          go::IntToPtrOp,
          go::PtrToIntOp,
          go::ZeroExtendOp,
          go::SignedExtendOp,
          go::IntTruncateOp,
          go::FloatExtendOp,
          go::FloatTruncateOp,
          go::SignedIntToFloatOp,
          go::UnsignedIntToFloatOp,
          go::FloatToSignedIntOp,
          go::FloatToUnsignedIntOp,
          go::AddIOp,
          go::AddFOp,
          go::SubIOp,
          go::SubFOp,
          go::MulIOp,
          go::MulFOp,
          go::DivSIOp,
          go::DivUIOp,
          go::DivFOp,
          go::RemSIOp,
          go::RemUIOp,
          go::AndOp,
          go::OrOp,
          go::XorOp,
          go::ShlOp,
          go::ShrSIOp,
          go::ShrUIOp,
          go::AndNotOp,
          go::NegIOp,
          go::NegFOp,
          go::NotOp,
          go::ComplementOp,
          go::CmpIOp,
          go::CmpFOp,
          go::CmpNilOp,
          go::YieldOp,
          go::DebugValueOp,
          go::ConstantDeclOp>(op))
    {
      continue;
    }
    if (auto addrOf = dyn_cast<go::AddressOfOp>(op))
    {
      // Pure only if its address is never stored to or escaped to unknown ops.
      for (Operation* user : addrOf.getResult().getUsers())
      {
        if (!isa<go::LoadOp, go::NilPointerCheckOp>(user))
          return false;
      }
      continue;
    }
    if (auto allocaOp = dyn_cast<go::AllocaOp>(op))
    {
      if (allocaOp.getHeap())
        return false;
      continue;
    }
    if (isa<go::GetElementPointerOp, go::LoadOp, go::NilPointerCheckOp>(op))
    {
      continue;
    }
    if (auto storeOp = dyn_cast<go::StoreOp>(op))
    {
      // Only local stack allocas (or GEPs rooted in local allocas) may be written.
      Value addr = storeOp.getAddr();
      while (auto gep = addr.getDefiningOp<go::GetElementPointerOp>())
        addr = gep.getValue();
      auto localAlloca = addr.getDefiningOp<go::AllocaOp>();
      if (!localAlloca || localAlloca.getHeap() || localAlloca->getBlock() != &block)
        return false;
      continue;
    }
    return false;
  }
  return true;
}

bool isEligibleGlobal(go::GlobalOp globalOp)
{
  StringRef name = globalOp.getSymName();
  if (!globalOp.getInitializerBlock())
    return false;
  if (globalOp.getSection().has_value())
    return false;
  if (globalOp->hasAttr("go.exported"))
    return false;
  if (!name.contains('.') || name.starts_with("runtime."))
    return false;
  return isPureValueType(globalOp.getGlobalType());
}

struct InitInterpreter
{
  struct GlobalInfo
  {
    go::GlobalOp op;
    size_t orderIdx = 0;
    bool isZeroInit = false;
    bool isSyntacticallyPure = false;
    bool storeInitialized = false;
  };

  ModuleOp module;
  SymbolTable symTable;
  unsigned ptrWidth;

  llvm::StringMap<GlobalInfo> globalsByName;
  llvm::StringMap<EvalVal> globalStore;
  llvm::StringMap<EvalVal> preInitZeroStore;
  llvm::StringSet<> dirtyGlobals;
  llvm::StringSet<> taintedGlobals;
  llvm::StringSet<> evaluatingGlobals;
  bool allGlobalsTainted = false;
  size_t currentOrderIdx = 0;

  // Active transaction state.
  llvm::StringMap<EvalVal> txWrites;
  uint64_t stepsUsed = 0;

  struct Frame
  {
    int32_t frameId = 0;
    llvm::DenseMap<mlir::Value, EvalVal> values;
    std::vector<EvalVal> locals;
  };
  std::vector<std::unique_ptr<Frame>> frames;
  int32_t nextFrameId = 0;

  InitInterpreter(ModuleOp mod, unsigned pw) : module(mod), symTable(mod), ptrWidth(pw) {}

  bool isTainted(StringRef sym) const
  {
    return allGlobalsTainted || taintedGlobals.contains(sym);
  }

  void materializeAndTaint(StringRef sym)
  {
    if (dirtyGlobals.contains(sym))
    {
      auto gIt = globalsByName.find(sym);
      auto vIt = globalStore.find(sym);
      if (gIt != globalsByName.end() && vIt != globalStore.end())
      {
        writeGlobalInitializer(gIt->second.op, vIt->second);
      }
      dirtyGlobals.erase(sym);
    }
    taintedGlobals.insert(sym);
  }

  void taintAllGlobals()
  {
    SmallVector<std::string> syms;
    syms.reserve(dirtyGlobals.size());
    for (const auto& kv : dirtyGlobals)
      syms.push_back(kv.getKey().str());
    for (const auto& s : syms)
      materializeAndTaint(s);
    allGlobalsTainted = true;
  }

  // Conservatively taints every global that could be modified by `rootOp` or
  // any transitively reachable callee.
  void taintReachableFrom(Operation* rootOp)
  {
    if (allGlobalsTainted)
      return;

    llvm::DenseSet<Operation*> visited;
    SmallVector<Operation*> worklist{ rootOp };
    while (!worklist.empty())
    {
      Operation* cur = worklist.pop_back_val();
      if (!visited.insert(cur).second)
        continue;

      bool hasUnknownCall = false;
      cur->walk(
        [&](Operation* op)
        {
          if (auto addrOp = dyn_cast<go::AddressOfOp>(op))
          {
            // Conservative: taint any global whose address is taken in an
            // un-evaluable initializer unless every use is strictly a LoadOp.
            bool onlyLoads = true;
            for (Operation* user : addrOp.getResult().getUsers())
            {
              if (!isa<go::LoadOp, go::NilPointerCheckOp>(user))
              {
                onlyLoads = false;
                break;
              }
            }
            if (!onlyLoads)
              materializeAndTaint(addrOp.getSymbol());
          }
          else if (auto callOp = dyn_cast<go::CallOp>(op))
          {
            if (auto callee = symTable.lookup<go::FuncOp>(callOp.getCalleeAttr().getAttr()))
            {
              if (!callee.isDeclaration())
                worklist.push_back(callee);
              else
                hasUnknownCall = true;
            }
            else
            {
              hasUnknownCall = true;
            }
          }
          else if (isa<go::CallIndirectOp, go::InterfaceCallOp, go::GoOp, go::DeferOp, go::InlineAsmOp>(op))
          {
            hasUnknownCall = true;
          }
        });

      if (hasUnknownCall)
      {
        taintAllGlobals();
        return;
      }
    }
  }

  // Lazily populates globalStore[sym] on first access from an active
  // package_initializer while strictly respecting (priority, seq) ordering.
  bool ensureGlobalReady(StringRef sym, bool forWrite, bool& usePreInitZero)
  {
    usePreInitZero = false;
    if (isTainted(sym))
      return false;
    auto gIt = globalsByName.find(sym);
    if (gIt == globalsByName.end())
      return false;
    GlobalInfo& info = gIt->second;

    if (!info.isZeroInit && info.orderIdx > currentOrderIdx)
    {
      // Non-zero global initializer scheduled after the current initializer.
      if (forWrite)
        return false;
      usePreInitZero = true;
      if (!preInitZeroStore.contains(sym))
        preInitZeroStore[sym] = makeZeroEvalVal(info.op.getGlobalType(), ptrWidth);
      return true;
    }

    if (info.storeInitialized)
      return true;

    if (info.isZeroInit)
    {
      globalStore[sym] = makeZeroEvalVal(info.op.getGlobalType(), ptrWidth);
      info.storeInitialized = true;
      return true;
    }

    // Lazily evaluate this global's pure initializer region in an isolated
    // transaction at its own schedule position.
    if (!evaluatingGlobals.insert(sym).second)
      return false;

    llvm::StringMap<EvalVal> savedTxWrites = std::move(txWrites);
    txWrites.clear();
    uint64_t savedSteps = stepsUsed;
    stepsUsed = 0;
    size_t savedOrderIdx = currentOrderIdx;
    currentOrderIdx = info.orderIdx;

    std::optional<EvalVal> val = evalRegionYield(info.op.getInitializerRegion());
    const bool hadWrites = !txWrites.empty();

    txWrites = std::move(savedTxWrites);
    stepsUsed = savedSteps;
    currentOrderIdx = savedOrderIdx;
    evaluatingGlobals.erase(sym);

    if (val && !hadWrites)
    {
      globalStore[sym] = std::move(*val);
      info.storeInitialized = true;
      return true;
    }

    taintedGlobals.insert(sym);
    return false;
  }

  const EvalVal* readGlobal(StringRef sym)
  {
    if (isTainted(sym))
      return nullptr;
    if (auto it = txWrites.find(sym); it != txWrites.end())
      return &it->second;
    bool usePreInitZero = false;
    if (!ensureGlobalReady(sym, /*forWrite=*/false, usePreInitZero))
      return nullptr;
    if (usePreInitZero)
    {
      auto it = preInitZeroStore.find(sym);
      return it != preInitZeroStore.end() ? &it->second : nullptr;
    }
    auto it = globalStore.find(sym);
    return it != globalStore.end() ? &it->second : nullptr;
  }

  EvalVal* getWritableGlobal(StringRef sym)
  {
    if (isTainted(sym))
      return nullptr;
    if (auto it = txWrites.find(sym); it != txWrites.end())
      return &it->second;
    bool usePreInitZero = false;
    if (!ensureGlobalReady(sym, /*forWrite=*/true, usePreInitZero))
      return nullptr;
    auto it = globalStore.find(sym);
    if (it == globalStore.end())
      return nullptr;
    auto [insIt, _] = txWrites.try_emplace(sym, it->second);
    return &insIt->second;
  }

  Frame* findFrame(int32_t frameId)
  {
    for (auto it = frames.rbegin(); it != frames.rend(); ++it)
      if ((*it)->frameId == frameId)
        return it->get();
    return nullptr;
  }

  const EvalVal* derefPtrConst(const EvalVal& ptr)
  {
    if (ptr.kind != EvalVal::Kind::Ptr)
      return nullptr;
    if (ptr.isGlobalPtr)
    {
      const EvalVal* root = readGlobal(ptr.globalSym);
      if (!root)
        return nullptr;
      return resolveSubElement(*root, ptr.gepPath);
    }
    Frame* f = findFrame(ptr.localFrameId);
    if (!f || ptr.localSlotId < 0 || static_cast<size_t>(ptr.localSlotId) >= f->locals.size())
      return nullptr;
    return resolveSubElement(f->locals[static_cast<size_t>(ptr.localSlotId)], ptr.gepPath);
  }

  EvalVal* derefPtrMut(const EvalVal& ptr)
  {
    if (ptr.kind != EvalVal::Kind::Ptr)
      return nullptr;
    if (ptr.isGlobalPtr)
    {
      EvalVal* root = getWritableGlobal(ptr.globalSym);
      if (!root)
        return nullptr;
      return resolveSubElement(*root, ptr.gepPath);
    }
    Frame* f = findFrame(ptr.localFrameId);
    if (!f || ptr.localSlotId < 0 || static_cast<size_t>(ptr.localSlotId) >= f->locals.size())
      return nullptr;
    return resolveSubElement(f->locals[static_cast<size_t>(ptr.localSlotId)], ptr.gepPath);
  }

  static std::optional<EvalVal> evalScalarAttr(Attribute attr, mlir::Type ty, unsigned ptrWidth)
  {
    mlir::Type base = go::baseType(ty);
    EvalVal v;
    v.goType = ty;
    if (mlir::isa<go::BooleanType>(base))
    {
      if (auto b = dyn_cast<BoolAttr>(attr))
      {
        v.kind = EvalVal::Kind::Bool;
        v.boolVal = b.getValue();
        return v;
      }
      if (auto i = dyn_cast<IntegerAttr>(attr))
      {
        v.kind = EvalVal::Kind::Bool;
        v.boolVal = !i.getValue().isZero();
        return v;
      }
      return std::nullopt;
    }
    if (mlir::isa<go::IntegerType>(base))
    {
      if (auto i = dyn_cast<IntegerAttr>(attr))
      {
        unsigned bw = getGoIntBitWidth(base, ptrWidth);
        v.kind = EvalVal::Kind::Int;
        v.intVal = go::isUnsigned(base) ? i.getValue().zextOrTrunc(bw) : i.getValue().sextOrTrunc(bw);
        return v;
      }
      return std::nullopt;
    }
    if (mlir::isa<mlir::Float32Type, mlir::Float64Type>(base))
    {
      if (auto f = dyn_cast<FloatAttr>(attr))
      {
        v.kind = EvalVal::Kind::Float;
        const llvm::fltSemantics& sem =
          mlir::isa<mlir::Float32Type>(base) ? llvm::APFloat::IEEEsingle() : llvm::APFloat::IEEEdouble();
        llvm::APFloat val = f.getValue();
        bool losesInfo = false;
        val.convert(sem, llvm::APFloat::rmNearestTiesToEven, &losesInfo);
        v.floatVal = val;
        return v;
      }
      return std::nullopt;
    }
    return std::nullopt;
  }

  std::optional<EvalVal> evalRegionYield(Region& region)
  {
    if (!region.hasOneBlock())
      return std::nullopt;
    auto frame = std::make_unique<Frame>();
    frame->frameId = nextFrameId++;
    Frame* framePtr = frame.get();
    frames.push_back(std::move(frame));

    std::optional<EvalVal> yielded;
    for (Operation& op : region.front())
    {
      if (++stepsUsed > kMaxEvalOps)
      {
        frames.pop_back();
        return std::nullopt;
      }
      if (auto y = dyn_cast<go::YieldOp>(op))
      {
        auto it = framePtr->values.find(y.getInitializerValue());
        if (it != framePtr->values.end() && it->second.isValid() && it->second.kind != EvalVal::Kind::Ptr)
          yielded = it->second;
        break;
      }
      if (!stepNonTerminator(op, *framePtr, /*depth=*/0))
      {
        frames.pop_back();
        return std::nullopt;
      }
    }
    frames.pop_back();
    return yielded;
  }

  bool evalFunction(
    go::FuncOp funcOp,
    ArrayRef<EvalVal> args,
    SmallVectorImpl<EvalVal>& results,
    unsigned depth)
  {
    if (depth > kMaxCallDepth || funcOp.isDeclaration() || funcOp.getBody().empty())
      return false;

    auto frame = std::make_unique<Frame>();
    frame->frameId = nextFrameId++;
    Frame* framePtr = frame.get();
    frames.push_back(std::move(frame));

    Block* curBlock = &funcOp.getBody().front();
    if (curBlock->getNumArguments() != args.size())
    {
      frames.pop_back();
      return false;
    }
    for (size_t i = 0; i < args.size(); ++i)
      framePtr->values[curBlock->getArgument(i)] = args[i];

    while (curBlock)
    {
      Block* nextBlock = nullptr;
      SmallVector<EvalVal> nextBlockArgs;

      for (Operation& op : *curBlock)
      {
        if (++stepsUsed > kMaxEvalOps)
        {
          frames.pop_back();
          return false;
        }

        if (auto retOp = dyn_cast<go::ReturnOp>(op))
        {
          results.clear();
          for (Value rv : retOp.getOperands())
          {
            auto it = framePtr->values.find(rv);
            if (it == framePtr->values.end() || !it->second.isValid())
            {
              frames.pop_back();
              return false;
            }
            results.push_back(it->second);
          }
          frames.pop_back();
          return true;
        }

        if (auto brOp = dyn_cast<go::BranchOp>(op))
        {
          nextBlock = brOp.getDest();
          for (Value arg : brOp.getDestOperands())
          {
            auto it = framePtr->values.find(arg);
            if (it == framePtr->values.end() || !it->second.isValid())
            {
              frames.pop_back();
              return false;
            }
            nextBlockArgs.push_back(it->second);
          }
          break;
        }

        if (auto condBr = dyn_cast<go::CondBranchOp>(op))
        {
          auto cIt = framePtr->values.find(condBr.getCondition());
          if (cIt == framePtr->values.end() || cIt->second.kind != EvalVal::Kind::Bool)
          {
            frames.pop_back();
            return false;
          }
          bool takeTrue = cIt->second.boolVal;
          nextBlock = takeTrue ? condBr.getTrueDest() : condBr.getFalseDest();
          OperandRange destOps = takeTrue ? condBr.getTrueDestOperands() : condBr.getFalseDestOperands();
          for (Value arg : destOps)
          {
            auto it = framePtr->values.find(arg);
            if (it == framePtr->values.end() || !it->second.isValid())
            {
              frames.pop_back();
              return false;
            }
            nextBlockArgs.push_back(it->second);
          }
          break;
        }

        if (!stepNonTerminator(op, *framePtr, depth))
        {
          frames.pop_back();
          return false;
        }
      }

      if (!nextBlock || nextBlock->getNumArguments() != nextBlockArgs.size())
      {
        frames.pop_back();
        return false;
      }
      for (size_t i = 0; i < nextBlockArgs.size(); ++i)
        framePtr->values[nextBlock->getArgument(i)] = nextBlockArgs[i];
      curBlock = nextBlock;
    }

    frames.pop_back();
    return false;
  }

  bool stepNonTerminator(Operation& op, Frame& frame, unsigned depth)
  {
    auto lookup = [&](Value v) -> const EvalVal*
    {
      auto it = frame.values.find(v);
      if (it == frame.values.end() || !it->second.isValid())
        return nullptr;
      return &it->second;
    };

    // Debug metadata ops are no-ops.
    if (isa<go::DebugValueOp, go::ConstantDeclOp>(op))
      return true;

    if (auto lit = dyn_cast<go::LiteralOp>(op))
    {
      auto val = evalScalarAttr(lit.getValue(), lit.getType(), ptrWidth);
      if (!val)
        return false;
      frame.values[lit.getResult()] = *val;
      return true;
    }

    if (auto cst = dyn_cast<go::ConstantOp>(op))
    {
      if (auto attr = cst.getValueAttr())
      {
        auto val = evalScalarAttr(attr, cst.getType(), ptrWidth);
        if (!val)
          return false;
        frame.values[cst.getResult()] = *val;
        return true;
      }
      if (!cst.getBody().empty())
      {
        auto val = evalRegionYield(cst.getBody());
        if (!val)
          return false;
        frame.values[cst.getResult()] = *val;
        return true;
      }
      return false;
    }

    if (auto zero = dyn_cast<go::ZeroOp>(op))
    {
      if (!isPureValueType(zero.getType()))
        return false;
      frame.values[zero.getResult()] = makeZeroEvalVal(zero.getType(), ptrWidth);
      return true;
    }

    if (auto addrOf = dyn_cast<go::AddressOfOp>(op))
    {
      StringRef sym = addrOf.getSymbol();
      if (!globalsByName.contains(sym) || isTainted(sym))
        return false;
      EvalVal ptr;
      ptr.kind = EvalVal::Kind::Ptr;
      ptr.goType = addrOf.getType();
      ptr.isGlobalPtr = true;
      ptr.globalSym = sym.str();
      frame.values[addrOf.getResult()] = std::move(ptr);
      return true;
    }

    if (auto allocaOp = dyn_cast<go::AllocaOp>(op))
    {
      if (allocaOp.getHeap() || allocaOp.getNumElements() != 1)
        return false;
      mlir::Type elemTy = allocaOp.getElement();
      if (!isPureValueType(elemTy))
        return false;
      int32_t slotId = static_cast<int32_t>(frame.locals.size());
      frame.locals.push_back(makeZeroEvalVal(elemTy, ptrWidth));
      EvalVal ptr;
      ptr.kind = EvalVal::Kind::Ptr;
      ptr.goType = allocaOp.getType();
      ptr.isGlobalPtr = false;
      ptr.localFrameId = frame.frameId;
      ptr.localSlotId = slotId;
      frame.values[allocaOp.getResult()] = std::move(ptr);
      return true;
    }

    if (auto gep = dyn_cast<go::GetElementPointerOp>(op))
    {
      const EvalVal* basePtr = lookup(gep.getValue());
      if (!basePtr || basePtr->kind != EvalVal::Kind::Ptr)
        return false;

      EvalVal outPtr = *basePtr;
      outPtr.goType = gep.getType();

      size_t constIdx = 0;
      size_t dynIdx = 0;
      auto flags = gep.getIndexFlags();
      auto consts = gep.getConstIndices();
      auto dyns = gep.getDynamicIndices();
      bool first = true;
      for (bool isDynamic : flags)
      {
        int64_t idxVal = 0;
        if (isDynamic)
        {
          const EvalVal* iv = lookup(dyns[dynIdx]);
          if (!iv || iv->kind != EvalVal::Kind::Int)
            return false;
          mlir::Type origTy = go::baseType(dyns[dynIdx].getType());
          idxVal = go::isUnsigned(origTy) ? static_cast<int64_t>(iv->intVal.getZExtValue())
                                          : iv->intVal.getSExtValue();
          ++dynIdx;
        }
        else
        {
          idxVal = consts[constIdx++];
        }

        if (first)
        {
          // Leading GEP index must be 0 (no pointer arithmetic past object base).
          if (idxVal != 0)
            return false;
          first = false;
        }
        else
        {
          outPtr.gepPath.push_back(idxVal);
        }
      }
      frame.values[gep.getResult()] = std::move(outPtr);
      return true;
    }

    if (auto load = dyn_cast<go::LoadOp>(op))
    {
      if (load.getIsVolatile() || load.getIsAtomic())
        return false;
      const EvalVal* ptr = lookup(load.getOperand());
      if (!ptr)
        return false;
      const EvalVal* target = derefPtrConst(*ptr);
      if (!target || !target->isValid() || target->kind == EvalVal::Kind::Ptr)
        return false;
      frame.values[load.getResult()] = *target;
      return true;
    }

    if (auto store = dyn_cast<go::StoreOp>(op))
    {
      if (store.getIsVolatile() || store.getIsAtomic())
        return false;
      const EvalVal* val = lookup(store.getValue());
      const EvalVal* ptr = lookup(store.getAddr());
      if (!val || !ptr || val->kind == EvalVal::Kind::Ptr)
        return false;
      EvalVal* target = derefPtrMut(*ptr);
      if (!target)
        return false;
      *target = *val;
      return true;
    }

    if (auto ext = dyn_cast<go::ExtractOp>(op))
    {
      const EvalVal* agg = lookup(ext.getAggregate());
      if (!agg)
        return false;
      int64_t idx = ext.getIndex();
      const EvalVal* elem = resolveSubElement(*agg, { idx });
      if (!elem)
        return false;
      frame.values[ext.getResult()] = *elem;
      return true;
    }

    if (auto ins = dyn_cast<go::InsertOp>(op))
    {
      const EvalVal* agg = lookup(ins.getAggregate());
      const EvalVal* val = lookup(ins.getValue());
      if (!agg || !val || val->kind == EvalVal::Kind::Ptr)
        return false;
      EvalVal copy = *agg;
      int64_t idx = ins.getIndex();
      EvalVal* elem = resolveSubElement(copy, { idx });
      if (!elem)
        return false;
      *elem = *val;
      frame.values[ins.getResult()] = std::move(copy);
      return true;
    }

    if (auto nilChk = dyn_cast<go::NilPointerCheckOp>(op))
    {
      const EvalVal* ptr = lookup(nilChk.getAddr());
      return ptr && ptr->kind == EvalVal::Kind::Ptr;
    }

    if (auto bndChk = dyn_cast<go::BoundsCheckOp>(op))
    {
      const EvalVal* iv = lookup(bndChk.getIndex());
      const EvalVal* lv = lookup(bndChk.getLength());
      if (!iv || !lv || iv->kind != EvalVal::Kind::Int || lv->kind != EvalVal::Kind::Int)
        return false;
      mlir::Type idxTy = go::baseType(bndChk.getIndex().getType());
      mlir::Type lenTy = go::baseType(bndChk.getLength().getType());
      int64_t len = go::isUnsigned(lenTy) ? static_cast<int64_t>(lv->intVal.getZExtValue())
                                          : lv->intVal.getSExtValue();
      if (len < 0)
        return false;
      if (go::isUnsigned(idxTy))
      {
        uint64_t idx = iv->intVal.getZExtValue();
        return idx < static_cast<uint64_t>(len);
      }
      int64_t idx = iv->intVal.getSExtValue();
      return idx >= 0 && idx < len;
    }

    if (auto divChk = dyn_cast<go::DivCheckOp>(op))
    {
      const EvalVal* dv = lookup(divChk.getDivisor());
      return dv && dv->kind == EvalVal::Kind::Int && !dv->intVal.isZero();
    }

    if (auto shfChk = dyn_cast<go::ShiftCheckOp>(op))
    {
      const EvalVal* sv = lookup(shfChk.getCount());
      if (!sv || sv->kind != EvalVal::Kind::Int)
        return false;
      mlir::Type sTy = go::baseType(shfChk.getCount().getType());
      if (!go::isUnsigned(sTy) && sv->intVal.isNegative())
        return false;
      return true;
    }

    // Integer binary ops
    if (auto add = dyn_cast<go::AddIOp>(op))
    {
      const EvalVal* a = lookup(add.getLhs());
      const EvalVal* b = lookup(add.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int)
        return false;
      EvalVal r = *a;
      r.goType = add.getType();
      r.intVal = a->intVal + b->intVal;
      frame.values[add.getResult()] = std::move(r);
      return true;
    }
    if (auto sub = dyn_cast<go::SubIOp>(op))
    {
      const EvalVal* a = lookup(sub.getLhs());
      const EvalVal* b = lookup(sub.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int)
        return false;
      EvalVal r = *a;
      r.goType = sub.getType();
      r.intVal = a->intVal - b->intVal;
      frame.values[sub.getResult()] = std::move(r);
      return true;
    }
    if (auto mul = dyn_cast<go::MulIOp>(op))
    {
      const EvalVal* a = lookup(mul.getLhs());
      const EvalVal* b = lookup(mul.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int)
        return false;
      EvalVal r = *a;
      r.goType = mul.getType();
      r.intVal = a->intVal * b->intVal;
      frame.values[mul.getResult()] = std::move(r);
      return true;
    }
    if (auto divu = dyn_cast<go::DivUIOp>(op))
    {
      const EvalVal* a = lookup(divu.getLhs());
      const EvalVal* b = lookup(divu.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int || b->intVal.isZero())
        return false;
      EvalVal r = *a;
      r.goType = divu.getType();
      r.intVal = a->intVal.udiv(b->intVal);
      frame.values[divu.getResult()] = std::move(r);
      return true;
    }
    if (auto divs = dyn_cast<go::DivSIOp>(op))
    {
      const EvalVal* a = lookup(divs.getLhs());
      const EvalVal* b = lookup(divs.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int || b->intVal.isZero())
        return false;
      EvalVal r = *a;
      r.goType = divs.getType();
      if (a->intVal.isMinSignedValue() && b->intVal.isAllOnes())
        r.intVal = a->intVal; // Go spec: minInt / -1 == minInt
      else
        r.intVal = a->intVal.sdiv(b->intVal);
      frame.values[divs.getResult()] = std::move(r);
      return true;
    }
    if (auto remu = dyn_cast<go::RemUIOp>(op))
    {
      const EvalVal* a = lookup(remu.getLhs());
      const EvalVal* b = lookup(remu.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int || b->intVal.isZero())
        return false;
      EvalVal r = *a;
      r.goType = remu.getType();
      r.intVal = a->intVal.urem(b->intVal);
      frame.values[remu.getResult()] = std::move(r);
      return true;
    }
    if (auto rems = dyn_cast<go::RemSIOp>(op))
    {
      const EvalVal* a = lookup(rems.getLhs());
      const EvalVal* b = lookup(rems.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int || b->intVal.isZero())
        return false;
      EvalVal r = *a;
      r.goType = rems.getType();
      if (a->intVal.isMinSignedValue() && b->intVal.isAllOnes())
        r.intVal = llvm::APInt::getZero(a->intVal.getBitWidth());
      else
        r.intVal = a->intVal.srem(b->intVal);
      frame.values[rems.getResult()] = std::move(r);
      return true;
    }
    if (auto band = dyn_cast<go::AndOp>(op))
    {
      const EvalVal* a = lookup(band.getLhs());
      const EvalVal* b = lookup(band.getRhs());
      if (!a || !b)
        return false;
      if (a->kind == EvalVal::Kind::Int && b->kind == EvalVal::Kind::Int)
      {
        EvalVal r = *a;
        r.goType = band.getType();
        r.intVal = a->intVal & b->intVal;
        frame.values[band.getResult()] = std::move(r);
        return true;
      }
      if (a->kind == EvalVal::Kind::Bool && b->kind == EvalVal::Kind::Bool)
      {
        EvalVal r = *a;
        r.goType = band.getType();
        r.boolVal = a->boolVal && b->boolVal;
        frame.values[band.getResult()] = std::move(r);
        return true;
      }
      return false;
    }
    if (auto bor = dyn_cast<go::OrOp>(op))
    {
      const EvalVal* a = lookup(bor.getLhs());
      const EvalVal* b = lookup(bor.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int)
        return false;
      EvalVal r = *a;
      r.goType = bor.getType();
      r.intVal = a->intVal | b->intVal;
      frame.values[bor.getResult()] = std::move(r);
      return true;
    }
    if (auto bxor = dyn_cast<go::XorOp>(op))
    {
      const EvalVal* a = lookup(bxor.getLhs());
      const EvalVal* b = lookup(bxor.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int)
        return false;
      EvalVal r = *a;
      r.goType = bxor.getType();
      r.intVal = a->intVal ^ b->intVal;
      frame.values[bxor.getResult()] = std::move(r);
      return true;
    }
    if (auto andnot = dyn_cast<go::AndNotOp>(op))
    {
      const EvalVal* a = lookup(andnot.getLhs());
      const EvalVal* b = lookup(andnot.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int)
        return false;
      EvalVal r = *a;
      r.goType = andnot.getType();
      r.intVal = a->intVal & ~b->intVal;
      frame.values[andnot.getResult()] = std::move(r);
      return true;
    }
    if (auto shl = dyn_cast<go::ShlOp>(op))
    {
      const EvalVal* a = lookup(shl.getLhs());
      const EvalVal* b = lookup(shl.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int)
        return false;
      unsigned bw = a->intVal.getBitWidth();
      uint64_t amt = b->intVal.getZExtValue();
      EvalVal r = *a;
      r.goType = shl.getType();
      r.intVal = (amt >= bw) ? llvm::APInt::getZero(bw) : a->intVal.shl(amt);
      frame.values[shl.getResult()] = std::move(r);
      return true;
    }
    if (auto shru = dyn_cast<go::ShrUIOp>(op))
    {
      const EvalVal* a = lookup(shru.getLhs());
      const EvalVal* b = lookup(shru.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int)
        return false;
      unsigned bw = a->intVal.getBitWidth();
      uint64_t amt = b->intVal.getZExtValue();
      EvalVal r = *a;
      r.goType = shru.getType();
      r.intVal = (amt >= bw) ? llvm::APInt::getZero(bw) : a->intVal.lshr(amt);
      frame.values[shru.getResult()] = std::move(r);
      return true;
    }
    if (auto shrs = dyn_cast<go::ShrSIOp>(op))
    {
      const EvalVal* a = lookup(shrs.getLhs());
      const EvalVal* b = lookup(shrs.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Int || b->kind != EvalVal::Kind::Int)
        return false;
      unsigned bw = a->intVal.getBitWidth();
      uint64_t amt = b->intVal.getZExtValue();
      EvalVal r = *a;
      r.goType = shrs.getType();
      r.intVal = (amt >= bw) ? (a->intVal.isNegative() ? llvm::APInt::getAllOnes(bw) : llvm::APInt::getZero(bw))
                             : a->intVal.ashr(amt);
      frame.values[shrs.getResult()] = std::move(r);
      return true;
    }

    // Float binary ops
    if (auto addf = dyn_cast<go::AddFOp>(op))
    {
      const EvalVal* a = lookup(addf.getLhs());
      const EvalVal* b = lookup(addf.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Float || b->kind != EvalVal::Kind::Float)
        return false;
      EvalVal r = *a;
      r.goType = addf.getType();
      r.floatVal.add(b->floatVal, llvm::APFloat::rmNearestTiesToEven);
      frame.values[addf.getResult()] = std::move(r);
      return true;
    }
    if (auto subf = dyn_cast<go::SubFOp>(op))
    {
      const EvalVal* a = lookup(subf.getLhs());
      const EvalVal* b = lookup(subf.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Float || b->kind != EvalVal::Kind::Float)
        return false;
      EvalVal r = *a;
      r.goType = subf.getType();
      r.floatVal.subtract(b->floatVal, llvm::APFloat::rmNearestTiesToEven);
      frame.values[subf.getResult()] = std::move(r);
      return true;
    }
    if (auto mulf = dyn_cast<go::MulFOp>(op))
    {
      const EvalVal* a = lookup(mulf.getLhs());
      const EvalVal* b = lookup(mulf.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Float || b->kind != EvalVal::Kind::Float)
        return false;
      EvalVal r = *a;
      r.goType = mulf.getType();
      r.floatVal.multiply(b->floatVal, llvm::APFloat::rmNearestTiesToEven);
      frame.values[mulf.getResult()] = std::move(r);
      return true;
    }
    if (auto divf = dyn_cast<go::DivFOp>(op))
    {
      const EvalVal* a = lookup(divf.getLhs());
      const EvalVal* b = lookup(divf.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Float || b->kind != EvalVal::Kind::Float)
        return false;
      EvalVal r = *a;
      r.goType = divf.getType();
      r.floatVal.divide(b->floatVal, llvm::APFloat::rmNearestTiesToEven);
      frame.values[divf.getResult()] = std::move(r);
      return true;
    }

    // Unary ops
    if (auto comp = dyn_cast<go::ComplementOp>(op))
    {
      const EvalVal* a = lookup(comp.getOperand());
      if (!a || a->kind != EvalVal::Kind::Int)
        return false;
      EvalVal r = *a;
      r.goType = comp.getType();
      r.intVal = ~a->intVal;
      frame.values[comp.getResult()] = std::move(r);
      return true;
    }
    if (auto negi = dyn_cast<go::NegIOp>(op))
    {
      const EvalVal* a = lookup(negi.getOperand());
      if (!a || a->kind != EvalVal::Kind::Int)
        return false;
      EvalVal r = *a;
      r.goType = negi.getType();
      r.intVal = -a->intVal;
      frame.values[negi.getResult()] = std::move(r);
      return true;
    }
    if (auto negf = dyn_cast<go::NegFOp>(op))
    {
      const EvalVal* a = lookup(negf.getOperand());
      if (!a || a->kind != EvalVal::Kind::Float)
        return false;
      EvalVal r = *a;
      r.goType = negf.getType();
      r.floatVal.changeSign();
      frame.values[negf.getResult()] = std::move(r);
      return true;
    }
    if (auto notOp = dyn_cast<go::NotOp>(op))
    {
      const EvalVal* a = lookup(notOp.getOperand());
      if (!a || a->kind != EvalVal::Kind::Bool)
        return false;
      EvalVal r = *a;
      r.goType = notOp.getType();
      r.boolVal = !a->boolVal;
      frame.values[notOp.getResult()] = std::move(r);
      return true;
    }

    // Comparisons
    if (auto cmpi = dyn_cast<go::CmpIOp>(op))
    {
      const EvalVal* a = lookup(cmpi.getLhs());
      const EvalVal* b = lookup(cmpi.getRhs());
      if (!a || !b)
        return false;
      bool res = false;
      if (a->kind == EvalVal::Kind::Bool && b->kind == EvalVal::Kind::Bool)
      {
        switch (cmpi.getPredicate())
        {
          case go::CmpIPredicate::eq: res = (a->boolVal == b->boolVal); break;
          case go::CmpIPredicate::ne: res = (a->boolVal != b->boolVal); break;
          default: return false;
        }
      }
      else if (a->kind == EvalVal::Kind::Int && b->kind == EvalVal::Kind::Int)
      {
        switch (cmpi.getPredicate())
        {
          case go::CmpIPredicate::eq:  res = a->intVal.eq(b->intVal); break;
          case go::CmpIPredicate::ne:  res = a->intVal.ne(b->intVal); break;
          case go::CmpIPredicate::slt: res = a->intVal.slt(b->intVal); break;
          case go::CmpIPredicate::sle: res = a->intVal.sle(b->intVal); break;
          case go::CmpIPredicate::sgt: res = a->intVal.sgt(b->intVal); break;
          case go::CmpIPredicate::sge: res = a->intVal.sge(b->intVal); break;
          case go::CmpIPredicate::ult: res = a->intVal.ult(b->intVal); break;
          case go::CmpIPredicate::ule: res = a->intVal.ule(b->intVal); break;
          case go::CmpIPredicate::ugt: res = a->intVal.ugt(b->intVal); break;
          case go::CmpIPredicate::uge: res = a->intVal.uge(b->intVal); break;
        }
      }
      else
      {
        return false;
      }
      EvalVal r;
      r.kind = EvalVal::Kind::Bool;
      r.goType = cmpi.getType();
      r.boolVal = res;
      frame.values[cmpi.getResult()] = std::move(r);
      return true;
    }

    if (auto cmpf = dyn_cast<go::CmpFOp>(op))
    {
      const EvalVal* a = lookup(cmpf.getLhs());
      const EvalVal* b = lookup(cmpf.getRhs());
      if (!a || !b || a->kind != EvalVal::Kind::Float || b->kind != EvalVal::Kind::Float)
        return false;
      auto ord = a->floatVal.compare(b->floatVal);
      bool res = false;
      switch (cmpf.getPredicate())
      {
        case go::CmpFPredicate::eq: res = (ord == llvm::APFloat::cmpEqual); break;
        case go::CmpFPredicate::ne: res = (ord != llvm::APFloat::cmpEqual); break;
        case go::CmpFPredicate::lt: res = (ord == llvm::APFloat::cmpLessThan); break;
        case go::CmpFPredicate::le: res = (ord == llvm::APFloat::cmpLessThan || ord == llvm::APFloat::cmpEqual); break;
        case go::CmpFPredicate::gt: res = (ord == llvm::APFloat::cmpGreaterThan); break;
        case go::CmpFPredicate::ge: res = (ord == llvm::APFloat::cmpGreaterThan || ord == llvm::APFloat::cmpEqual); break;
      }
      EvalVal r;
      r.kind = EvalVal::Kind::Bool;
      r.goType = cmpf.getType();
      r.boolVal = res;
      frame.values[cmpf.getResult()] = std::move(r);
      return true;
    }

    // Casts
    if (auto bc = dyn_cast<go::BitcastOp>(op))
    {
      const EvalVal* a = lookup(bc.getValue());
      if (!a)
        return false;
      mlir::Type dstBase = go::baseType(bc.getType());
      if (a->kind == EvalVal::Kind::Ptr && mlir::isa<go::PointerType>(dstBase))
      {
        EvalVal r = *a;
        r.goType = bc.getType();
        frame.values[bc.getResult()] = std::move(r);
        return true;
      }
      if (a->kind == EvalVal::Kind::Int && mlir::isa<go::IntegerType>(dstBase))
      {
        unsigned bw = getGoIntBitWidth(dstBase, ptrWidth);
        if (bw != a->intVal.getBitWidth())
          return false;
        EvalVal r = *a;
        r.goType = bc.getType();
        frame.values[bc.getResult()] = std::move(r);
        return true;
      }
      if (a->kind == EvalVal::Kind::Bool && mlir::isa<go::BooleanType>(dstBase))
      {
        EvalVal r = *a;
        r.goType = bc.getType();
        frame.values[bc.getResult()] = std::move(r);
        return true;
      }
      if (a->kind == EvalVal::Kind::Float && mlir::isa<mlir::Float32Type, mlir::Float64Type>(dstBase))
      {
        EvalVal r = *a;
        r.goType = bc.getType();
        frame.values[bc.getResult()] = std::move(r);
        return true;
      }
      if ((a->kind == EvalVal::Kind::Array && mlir::isa<go::ArrayType>(dstBase)) ||
          (a->kind == EvalVal::Kind::Struct && mlir::isa<go::GoStructType>(dstBase)))
      {
        EvalVal r = *a;
        r.goType = bc.getType();
        frame.values[bc.getResult()] = std::move(r);
        return true;
      }
      return false;
    }

    if (auto zext = dyn_cast<go::ZeroExtendOp>(op))
    {
      const EvalVal* a = lookup(zext.getValue());
      if (!a || a->kind != EvalVal::Kind::Int)
        return false;
      unsigned bw = getGoIntBitWidth(zext.getType(), ptrWidth);
      EvalVal r;
      r.kind = EvalVal::Kind::Int;
      r.goType = zext.getType();
      r.intVal = a->intVal.zextOrTrunc(bw);
      frame.values[zext.getResult()] = std::move(r);
      return true;
    }
    if (auto sext = dyn_cast<go::SignedExtendOp>(op))
    {
      const EvalVal* a = lookup(sext.getValue());
      if (!a || a->kind != EvalVal::Kind::Int)
        return false;
      unsigned bw = getGoIntBitWidth(sext.getType(), ptrWidth);
      EvalVal r;
      r.kind = EvalVal::Kind::Int;
      r.goType = sext.getType();
      r.intVal = a->intVal.sextOrTrunc(bw);
      frame.values[sext.getResult()] = std::move(r);
      return true;
    }
    if (auto itrunc = dyn_cast<go::IntTruncateOp>(op))
    {
      const EvalVal* a = lookup(itrunc.getValue());
      if (!a || a->kind != EvalVal::Kind::Int)
        return false;
      unsigned bw = getGoIntBitWidth(itrunc.getType(), ptrWidth);
      EvalVal r;
      r.kind = EvalVal::Kind::Int;
      r.goType = itrunc.getType();
      r.intVal = a->intVal.trunc(bw);
      frame.values[itrunc.getResult()] = std::move(r);
      return true;
    }
    if (auto fext = dyn_cast<go::FloatExtendOp>(op))
    {
      const EvalVal* a = lookup(fext.getValue());
      if (!a || a->kind != EvalVal::Kind::Float)
        return false;
      EvalVal r = *a;
      r.goType = fext.getType();
      bool loses = false;
      r.floatVal.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &loses);
      frame.values[fext.getResult()] = std::move(r);
      return true;
    }
    if (auto ftrunc = dyn_cast<go::FloatTruncateOp>(op))
    {
      const EvalVal* a = lookup(ftrunc.getValue());
      if (!a || a->kind != EvalVal::Kind::Float)
        return false;
      EvalVal r = *a;
      r.goType = ftrunc.getType();
      bool loses = false;
      r.floatVal.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven, &loses);
      frame.values[ftrunc.getResult()] = std::move(r);
      return true;
    }
    if (auto sitof = dyn_cast<go::SignedIntToFloatOp>(op))
    {
      const EvalVal* a = lookup(sitof.getValue());
      if (!a || a->kind != EvalVal::Kind::Int)
        return false;
      mlir::Type dstBase = go::baseType(sitof.getType());
      const llvm::fltSemantics& sem =
        mlir::isa<mlir::Float32Type>(dstBase) ? llvm::APFloat::IEEEsingle() : llvm::APFloat::IEEEdouble();
      EvalVal r;
      r.kind = EvalVal::Kind::Float;
      r.goType = sitof.getType();
      r.floatVal = llvm::APFloat(sem);
      r.floatVal.convertFromAPInt(a->intVal, /*IsSigned=*/true, llvm::APFloat::rmNearestTiesToEven);
      frame.values[sitof.getResult()] = std::move(r);
      return true;
    }
    if (auto uitof = dyn_cast<go::UnsignedIntToFloatOp>(op))
    {
      const EvalVal* a = lookup(uitof.getValue());
      if (!a || a->kind != EvalVal::Kind::Int)
        return false;
      mlir::Type dstBase = go::baseType(uitof.getType());
      const llvm::fltSemantics& sem =
        mlir::isa<mlir::Float32Type>(dstBase) ? llvm::APFloat::IEEEsingle() : llvm::APFloat::IEEEdouble();
      EvalVal r;
      r.kind = EvalVal::Kind::Float;
      r.goType = uitof.getType();
      r.floatVal = llvm::APFloat(sem);
      r.floatVal.convertFromAPInt(a->intVal, /*IsSigned=*/false, llvm::APFloat::rmNearestTiesToEven);
      frame.values[uitof.getResult()] = std::move(r);
      return true;
    }
    if (auto ftosi = dyn_cast<go::FloatToSignedIntOp>(op))
    {
      const EvalVal* a = lookup(ftosi.getValue());
      if (!a || a->kind != EvalVal::Kind::Float || !a->floatVal.isFinite())
        return false;
      unsigned bw = getGoIntBitWidth(ftosi.getType(), ptrWidth);
      llvm::APSInt out(bw, /*isUnsigned=*/false);
      bool isExact = false;
      a->floatVal.convertToInteger(out, llvm::APFloat::rmTowardZero, &isExact);
      EvalVal r;
      r.kind = EvalVal::Kind::Int;
      r.goType = ftosi.getType();
      r.intVal = out;
      frame.values[ftosi.getResult()] = std::move(r);
      return true;
    }
    if (auto ftoui = dyn_cast<go::FloatToUnsignedIntOp>(op))
    {
      const EvalVal* a = lookup(ftoui.getValue());
      if (!a || a->kind != EvalVal::Kind::Float || !a->floatVal.isFinite() || a->floatVal.isNegative())
        return false;
      unsigned bw = getGoIntBitWidth(ftoui.getType(), ptrWidth);
      llvm::APSInt out(bw, /*isUnsigned=*/true);
      bool isExact = false;
      a->floatVal.convertToInteger(out, llvm::APFloat::rmTowardZero, &isExact);
      EvalVal r;
      r.kind = EvalVal::Kind::Int;
      r.goType = ftoui.getType();
      r.intVal = out;
      frame.values[ftoui.getResult()] = std::move(r);
      return true;
    }

    // Direct calls to pure internal functions
    if (auto callOp = dyn_cast<go::CallOp>(op))
    {
      auto callee = symTable.lookup<go::FuncOp>(callOp.getCalleeAttr().getAttr());
      if (!callee || callee.isDeclaration())
        return false;
      SmallVector<EvalVal> callArgs;
      callArgs.reserve(callOp.getNumOperands());
      for (Value arg : callOp.getOperands())
      {
        const EvalVal* av = lookup(arg);
        if (!av)
          return false;
        callArgs.push_back(*av);
      }
      SmallVector<EvalVal> callResults;
      if (!evalFunction(callee, callArgs, callResults, depth + 1))
        return false;
      if (callResults.size() != callOp.getNumResults())
        return false;
      for (size_t i = 0; i < callResults.size(); ++i)
        frame.values[callOp.getResult(i)] = std::move(callResults[i]);
      return true;
    }

    return false;
  }

  void run()
  {
    struct ScheduleItem
    {
      int32_t priority;
      size_t seq;
      bool isFunc;
      go::GlobalOp globalOp;
      go::FuncOp funcOp;
    };
    SmallVector<ScheduleItem> schedule;
    llvm::StringSet<> initFuncNames;

    for (auto globalOp : module.getOps<go::GlobalOp>())
    {
      StringRef sym = globalOp.getSymName();
      const bool eligible = isEligibleGlobal(globalOp);
      if (eligible)
      {
        GlobalInfo info;
        info.op = globalOp;
        info.isZeroInit = isZeroGlobalInit(globalOp);
        info.isSyntacticallyPure = info.isZeroInit || isSyntacticallyPureGlobalInit(globalOp);
        globalsByName[sym] = info;
      }
      else
      {
        taintedGlobals.insert(sym);
      }

      if (globalOp.getInitializerBlock())
      {
        int32_t prio = 0;
        if (auto pAttr = globalOp->getAttrOfType<IntegerAttr>("go.ctor.priority"))
          prio = static_cast<int32_t>(pAttr.getInt());
        schedule.push_back(ScheduleItem{ prio, schedule.size(), false, globalOp, nullptr });
      }
    }

    for (auto funcOp : module.getOps<go::FuncOp>())
    {
      if (!funcOp->hasAttr("package_initializer"))
        continue;
      initFuncNames.insert(funcOp.getSymName());
      int32_t prio = 0;
      if (auto pAttr = funcOp->getAttrOfType<IntegerAttr>("priority"))
        prio = static_cast<int32_t>(pAttr.getInt());
      schedule.push_back(ScheduleItem{ prio, schedule.size(), true, nullptr, funcOp });
    }

    if (initFuncNames.empty())
      return;

    // Single-pass scan for any direct symbol references to package_initializer
    // functions, avoiding O(K * N) SymbolTable::getSymbolUses scans.
    llvm::StringSet<> referencedInitFuncs;
    module.walk(
      [&](Operation* op)
      {
        for (NamedAttribute attr : op->getAttrs())
        {
          if (attr.getName() == SymbolTable::getSymbolAttrName())
            continue;
          attr.getValue().walk(
            [&](SymbolRefAttr ref)
            {
              StringRef root = ref.getRootReference().getValue();
              if (initFuncNames.contains(root))
                referencedInitFuncs.insert(root);
            });
        }
      });

    std::stable_sort(
      schedule.begin(),
      schedule.end(),
      [](const ScheduleItem& a, const ScheduleItem& b)
      {
        if (a.priority != b.priority)
          return a.priority < b.priority;
        return a.seq < b.seq;
      });

    for (size_t idx = 0; idx < schedule.size(); ++idx)
    {
      if (!schedule[idx].isFunc)
      {
        auto it = globalsByName.find(schedule[idx].globalOp.getSymName());
        if (it != globalsByName.end())
          it->second.orderIdx = idx;
      }
    }

    SmallVector<go::FuncOp> funcsToErase;

    for (size_t idx = 0; idx < schedule.size(); ++idx)
    {
      const auto& item = schedule[idx];
      currentOrderIdx = idx;

      if (!item.isFunc)
      {
        go::GlobalOp g = item.globalOp;
        StringRef sym = g.getSymName();
        auto gIt = globalsByName.find(sym);
        if (gIt != globalsByName.end() && gIt->second.isSyntacticallyPure)
        {
          // Pure global initializers have no side effects on other globals and
          // are evaluated lazily on first access by an active package_initializer.
          continue;
        }
        if (gIt == globalsByName.end() && isSyntacticallyPureGlobalInit(g))
        {
          // Even if the global's own type isn't eligible (e.g. slice/string
          // literal table), a syntactically pure initializer cannot mutate any
          // other global.
          continue;
        }

        txWrites.clear();
        stepsUsed = 0;
        if (!isTainted(sym) && gIt != globalsByName.end())
        {
          if (auto val = evalRegionYield(g.getInitializerRegion()))
          {
            if (txWrites.empty())
            {
              globalStore[sym] = std::move(*val);
              gIt->second.storeInitialized = true;
              continue;
            }
          }
        }
        // Failed to statically evaluate this non-pure global's initializer:
        // taint it and any globals it may mutate.
        txWrites.clear();
        materializeAndTaint(sym);
        taintReachableFrom(g);
      }
      else
      {
        go::FuncOp fn = item.funcOp;
        // Never erase a package_initializer that is directly referenced elsewhere.
        if (referencedInitFuncs.contains(fn.getSymName()))
        {
          taintReachableFrom(fn);
          continue;
        }

        txWrites.clear();
        stepsUsed = 0;
        SmallVector<EvalVal> results;
        if (evalFunction(fn, {}, results, /*depth=*/0) && results.empty())
        {
          // Commit transactional writes and mark modified globals dirty.
          for (auto& kv : txWrites)
          {
            StringRef sym = kv.first();
            globalStore[sym] = std::move(kv.second);
            if (auto gIt = globalsByName.find(sym); gIt != globalsByName.end())
              gIt->second.storeInitialized = true;
            dirtyGlobals.insert(sym);
          }
          txWrites.clear();
          funcsToErase.push_back(fn);
        }
        else
        {
          txWrites.clear();
          taintReachableFrom(fn);
        }
      }
    }

    // Materialize all remaining dirty globals into static go.global initializers.
    for (const auto& entry : dirtyGlobals)
    {
      StringRef sym = entry.getKey();
      auto gIt = globalsByName.find(sym);
      auto vIt = globalStore.find(sym);
      if (gIt != globalsByName.end() && vIt != globalStore.end())
      {
        writeGlobalInitializer(gIt->second.op, vIt->second);
      }
    }

    for (go::FuncOp fn : funcsToErase)
      fn.erase();
  }
};

struct EvalInitPass : impl::EvalInitPassBase<EvalInitPass>
{
  using EvalInitPassBase::EvalInitPassBase;

  void runOnOperation() final
  {
    ModuleOp module = getOperation();
    if (module->hasAttr("go.freestanding"))
      return;
    if (auto opt = module->getAttrOfType<StringAttr>("go.opt_level"))
    {
      StringRef lvl = opt.getValue();
      if (lvl == "0" || lvl == "d")
        return;
    }

    // Fast-exit when the module has zero package_initializer functions before
    // constructing SymbolTable or DataLayout.
    bool hasPkgInit = false;
    for (auto funcOp : module.getOps<go::FuncOp>())
    {
      if (funcOp->hasAttr("package_initializer"))
      {
        hasPkgInit = true;
        break;
      }
    }
    if (!hasPkgInit)
      return;

    unsigned ptrWidth = 32;
    if (auto dlStr = module->getAttrOfType<StringAttr>("llvm.data_layout"))
    {
      llvm::DataLayout dl(dlStr.getValue());
      ptrWidth = dl.getPointerSizeInBits(0);
    }

    InitInterpreter interp(module, ptrWidth);
    interp.run();
  }
};

} // namespace
} // namespace mlir::go
