#include "Go/Transforms/Util.h"

#include <llvm/IR/DataLayout.h>

namespace mlir::go
{

unsigned getPointerBitWidth(mlir::Operation* op)
{
  if (op)
  {
    auto module = mlir::isa<mlir::ModuleOp>(op) ? mlir::cast<mlir::ModuleOp>(op)
                                                : op->getParentOfType<mlir::ModuleOp>();
    if (module)
    {
      if (auto dlStr = mlir::dyn_cast_or_null<mlir::StringAttr>(module->getAttr("llvm.data_layout")))
      {
        llvm::DataLayout llvmDL(dlStr.getValue());
        return llvmDL.getPointerSizeInBits(0);
      }
      mlir::DataLayout dl(module);
      return static_cast<unsigned>(
        dl.getTypeSizeInBits(mlir::IndexType::get(module.getContext())).getFixedValue());
    }
    mlir::DataLayout dl = mlir::DataLayout::closest(op);
    return static_cast<unsigned>(
      dl.getTypeSizeInBits(mlir::IndexType::get(op->getContext())).getFixedValue());
  }
  return 32;
}

bool isDirectIfaceScalar(mlir::Type type, unsigned ptrBitWidth)
{
  if (!type)
    return false;
  mlir::Type base = mlir::go::baseType(type);
  if (mlir::isa<go::BooleanType>(base))
    return true;
  if (auto intT = mlir::dyn_cast<go::IntegerType>(base))
  {
    const unsigned width = intT.getWidth().value_or(ptrBitWidth);
    return width <= ptrBitWidth;
  }
  if (auto floatT = mlir::dyn_cast<mlir::FloatType>(base))
  {
    return floatT.getWidth() <= ptrBitWidth;
  }
  return false;
}

bool isDirectIface(mlir::Type type, unsigned ptrBitWidth)
{
  if (!type)
    return false;
  if (mlir::go::isa<go::PointerType>(type))
    return true;
  return isDirectIfaceScalar(type, ptrBitWidth);
}

mlir::Value packDirectIfaceScalar(
  mlir::OpBuilder& builder,
  mlir::Location loc,
  mlir::Value val,
  unsigned ptrBitWidth)
{
  MLIRContext* ctx = builder.getContext();
  const mlir::Type base = mlir::go::baseType(val.getType());
  const auto uiptrT = go::IntegerType::get(ctx, go::IntegerType::Uintptr);
  const auto ptrT = go::PointerType::get(ctx, std::nullopt);

  if (mlir::isa<go::BooleanType>(base))
  {
    mlir::Value ext = go::ZeroExtendOp::create(builder, loc, uiptrT, val);
    return go::IntToPtrOp::create(builder, loc, ptrT, ext);
  }

  if (auto intT = mlir::dyn_cast<go::IntegerType>(base))
  {
    const unsigned width = intT.getWidth().value_or(ptrBitWidth);
    mlir::Value wordVal = val;
    if (width < ptrBitWidth)
    {
      wordVal = go::ZeroExtendOp::create(builder, loc, uiptrT, val);
    }
    return go::IntToPtrOp::create(builder, loc, ptrT, wordVal);
  }

  if (auto floatT = mlir::dyn_cast<mlir::FloatType>(base))
  {
    const unsigned width = floatT.getWidth();
    const auto uSameT = go::IntegerType::get(ctx, go::IntegerType::Unsigned, width);
    mlir::Value bits = go::BitcastOp::create(builder, loc, uSameT, val);
    if (width < ptrBitWidth)
    {
      bits = go::ZeroExtendOp::create(builder, loc, uiptrT, bits);
    }
    return go::IntToPtrOp::create(builder, loc, ptrT, bits);
  }

  llvm_unreachable("packDirectIfaceScalar called with non-direct-scalar type");
}

mlir::Value unpackDirectIfaceScalar(
  mlir::OpBuilder& builder,
  mlir::Location loc,
  mlir::Value ptrVal,
  mlir::Type targetType,
  unsigned ptrBitWidth)
{
  MLIRContext* ctx = builder.getContext();
  const mlir::Type base = mlir::go::baseType(targetType);
  const auto uiptrT = go::IntegerType::get(ctx, go::IntegerType::Uintptr);

  if (mlir::isa<go::BooleanType>(base))
  {
    mlir::Value asInt = go::PtrToIntOp::create(builder, loc, uiptrT, ptrVal);
    return go::IntTruncateOp::create(builder, loc, targetType, asInt);
  }

  if (auto intT = mlir::dyn_cast<go::IntegerType>(base))
  {
    const unsigned width = intT.getWidth().value_or(ptrBitWidth);
    if (width < ptrBitWidth)
    {
      mlir::Value asInt = go::PtrToIntOp::create(builder, loc, uiptrT, ptrVal);
      return go::IntTruncateOp::create(builder, loc, targetType, asInt);
    }
    return go::PtrToIntOp::create(builder, loc, targetType, ptrVal);
  }

  if (auto floatT = mlir::dyn_cast<mlir::FloatType>(base))
  {
    const unsigned width = floatT.getWidth();
    const auto uSameT = go::IntegerType::get(ctx, go::IntegerType::Unsigned, width);
    mlir::Value bits;
    if (width < ptrBitWidth)
    {
      mlir::Value asInt = go::PtrToIntOp::create(builder, loc, uiptrT, ptrVal);
      bits = go::IntTruncateOp::create(builder, loc, uSameT, asInt);
    }
    else
    {
      bits = go::PtrToIntOp::create(builder, loc, uSameT, ptrVal);
    }
    return go::BitcastOp::create(builder, loc, targetType, bits);
  }

  llvm_unreachable("unpackDirectIfaceScalar called with non-direct-scalar type");
}

bool isImmutableGlobal(go::GlobalOp globalOp)
{
  return globalOp->hasAttr("go.immutable");
}

bool canMaterializeAsGlobalInitializer(go::GlobalOp globalOp)
{
  if (!isImmutableGlobal(globalOp))
    return false;

  auto* block = globalOp.getInitializerBlock();
  if (!block)
    return false;

  auto yieldOp = mlir::dyn_cast<go::YieldOp>(block->getTerminator());
  if (!yieldOp)
    return false;

  llvm::DenseMap<mlir::Value, bool> memo;
  llvm::DenseSet<go::GlobalOp> activeGlobals;

  activeGlobals.insert(globalOp);
  return isConstantInitializerValue(yieldOp.getOperand(), memo, activeGlobals);
}

bool isConstantInitializerValue(
  mlir::Value value,
  llvm::DenseMap<mlir::Value, bool>& memo,
  llvm::DenseSet<go::GlobalOp>& activeGlobals)
{
  if (auto it = memo.find(value); it != memo.end())
    return it->second;

  auto* op = value.getDefiningOp();
  if (!op)
    return memo[value] = false;

  if (mlir::isa<go::ConstantOp>(op))
    return memo[value] = true;

  if (mlir::isa<go::LiteralOp>(op))
    return memo[value] = true;

  if (mlir::isa<go::ZeroOp>(op))
    return memo[value] = true;

  if (auto intToPtr = mlir::dyn_cast<go::IntToPtrOp>(op))
  {
    return memo[value] = isConstantInitializerValue(intToPtr.getOperand(), memo, activeGlobals);
  }

  if (auto bitcast = mlir::dyn_cast<go::BitcastOp>(op))
  {
    return memo[value] = isConstantInitializerValue(bitcast.getOperand(), memo, activeGlobals);
  }

  if (auto sliceOfArr = mlir::dyn_cast<go::SliceOfArrayOp>(op))
  {
    return memo[value] = isConstantInitializerValue(sliceOfArr.getArray(), memo, activeGlobals);
  }

  if (auto chanOfState = mlir::dyn_cast<go::ChanOfStateOp>(op))
  {
    return memo[value] = isConstantInitializerValue(chanOfState.getState(), memo, activeGlobals);
  }

  if (mlir::isa<go::AddressOfOp>(op))
    return memo[value] = true;

  if (auto insert = mlir::dyn_cast<go::InsertOp>(op))
  {
    return memo[value] = isConstantInitializerValue(insert.getAggregate(), memo, activeGlobals) &&
      isConstantInitializerValue(insert.getValue(), memo, activeGlobals);
  }

  if (auto load = mlir::dyn_cast<go::LoadOp>(op))
  {
    auto addressOf = load.getOperand().template getDefiningOp<go::AddressOfOp>();
    if (!addressOf)
      return memo[value] = false;

    auto referenced =
      mlir::SymbolTable::lookupNearestSymbolFrom<go::GlobalOp>(op, addressOf.getSymbolAttr());

    if (!referenced)
      return memo[value] = false;

    if (!isImmutableGlobal(referenced))
      return memo[value] = false;

    if (!activeGlobals.insert(referenced).second)
      return memo[value] = false;

    bool ok = canMaterializeImmutableGlobalInitializer(referenced, memo, activeGlobals);

    activeGlobals.erase(referenced);
    return memo[value] = ok;
  }

  return memo[value] = false;
}

bool canMaterializeImmutableGlobalInitializer(
  go::GlobalOp globalOp,
  llvm::DenseMap<mlir::Value, bool>& memo,
  llvm::DenseSet<go::GlobalOp>& activeGlobals)
{
  if (!isImmutableGlobal(globalOp))
    return false;

  auto* block = globalOp.getInitializerBlock();
  if (!block)
    return false;

  auto yieldOp = mlir::dyn_cast<go::YieldOp>(block->getTerminator());
  if (!yieldOp)
    return false;

  return isConstantInitializerValue(yieldOp.getOperand(), memo, activeGlobals);
}

mlir::Value createGlobalString(
  mlir::Location loc,
  mlir::OpBuilder& builder,
  mlir::StringRef name,
  mlir::StringRef value,
  mlir::StringRef section,
  mlir::LLVM::Linkage linkage,
  uint64_t alignment)
{
  assert(
    builder.getInsertionBlock() && builder.getInsertionBlock()->getParentOp() &&
    "expected builder to point to a block constrained in an op");
  auto module = builder.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
  assert(module && "builder points to an op outside of a module");

  // Create the global at the entry of the module.
  OpBuilder moduleBuilder(module.getBodyRegion(), builder.getListener());
  MLIRContext* ctx = builder.getContext();
  const auto type = LLVM::LLVMArrayType::get(mlir::IntegerType::get(ctx, 8), value.size());
  auto global = LLVM::GlobalOp::create(
    moduleBuilder,
    loc,
    type,
    /*isConstant=*/true,
    linkage,
    name,
    builder.getStringAttr(value),
    alignment);

  if (!section.empty())
  {
    global.setSection(section);
  }

  const auto ptrType = LLVM::LLVMPointerType::get(ctx);
  // Get the pointer to the first character in the global string.
  Value globalPtr = LLVM::AddressOfOp::create(builder, loc, ptrType, global.getSymNameAttr());
  return LLVM::GEPOp::create(
    builder, loc, ptrType, type, globalPtr, ArrayRef<mlir::LLVM::GEPArg>{ 0, 0 });
}

bool isFreestanding(mlir::Operation* op)
{
  return static_cast<bool>(getFreestandingRoots(op));
}

mlir::ArrayAttr getFreestandingRoots(mlir::Operation* op)
{
  auto module = mlir::isa<mlir::ModuleOp>(op) ? mlir::cast<mlir::ModuleOp>(op)
                                                : op->getParentOfType<mlir::ModuleOp>();
  if (!module)
    return {};
  return module->getAttrOfType<mlir::ArrayAttr>(kFreestandingAttr);
}

} // namespace mlir::go
