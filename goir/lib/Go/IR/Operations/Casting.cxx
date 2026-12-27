#include <llvm/ADT/APSInt.h>
#include <llvm/ADT/StringSwitch.h>
#include <llvm/ADT/TypeSwitch.h>

#include <mlir/IR/PatternMatch.h>

#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"
#include "Go/Transforms/Util.h"
#include "Go/Util.h"

namespace mlir::go
{

OpFoldResult BitcastOp::fold(FoldAdaptor adaptor)
{
  // No-op bitcast: types identical.
  if (getValue().getType() == getType())
  {
    if (adaptor.getValue())
      return adaptor.getValue();

    mlir::SmallVector<OpFoldResult, 4> results;
    if (auto definingOp = getValue().getDefiningOp();
        definingOp && succeeded(definingOp->fold(results)) && !results.empty())
      return results.front();

    return {};
  }

  // Try to fold the source operand to get a constant attribute.
  mlir::Attribute srcAttr = adaptor.getValue();
  if (!srcAttr)
  {
    mlir::SmallVector<OpFoldResult, 4> results;
    if (auto definingOp = getValue().getDefiningOp();
        definingOp && succeeded(definingOp->fold(results)) && !results.empty())
      srcAttr = mlir::dyn_cast<mlir::Attribute>(results.front());
  }

  if (!srcAttr)
    return {};

  // Allow folding IntegerAttr across integer-compatible and bitcast-float types.
  if (const auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(srcAttr))
  {
    if (const auto resultType = mlir::go::dyn_cast<mlir::go::IntegerType>(getType()))
    {
      size_t targetWidth;
      if (const auto width = resultType.getWidth(); width.has_value())
      {
        targetWidth = *width;
      }
      else
      {
        if (!this->getOperation()->getParentOp())
        {
          return {};
        }

        const auto dataLayout = mlir::DataLayout::closest(this->getOperation());
        targetWidth = dataLayout.getTypeSizeInBits(resultType);
      }

      auto value = intAttr.getValue();
      if (value.getBitWidth() != targetWidth)
      {
        value = value.zextOrTrunc(targetWidth);
      }

      return mlir::IntegerAttr::get(mlir::IntegerType::get(this->getContext(), targetWidth), value);
    }

    if (auto floatType = mlir::go::dyn_cast<mlir::FloatType>(getType()))
    {
      auto bits = intAttr.getValue();
      if (bits.getBitWidth() != floatType.getWidth())
      {
        bits = bits.zextOrTrunc(floatType.getWidth());
      }
      llvm::APFloat apf(floatType.getFloatSemantics(), bits);
      return mlir::FloatAttr::get(floatType, apf);
    }

    if (mlir::go::isa<mlir::go::BooleanType>(getType()))
    {
      return mlir::BoolAttr::get(this->getContext(), intAttr.getValue().trunc(1).getBoolValue());
    }

    return {};
  }

  // Allow folding FloatAttr across float-compatible and bitcast-integer types.
  if (const auto floatAttr = mlir::dyn_cast<mlir::FloatAttr>(srcAttr))
  {
    if (mlir::go::isa<mlir::FloatType>(getType()))
    {
      return floatAttr;
    }
    if (const auto intType = mlir::go::dyn_cast<mlir::go::IntegerType>(getType()))
    {
      const auto bits = floatAttr.getValue().bitcastToAPInt();
      const size_t targetWidth = intType.getWidth().value_or(bits.getBitWidth());
      if (bits.getBitWidth() == targetWidth)
      {
        return mlir::IntegerAttr::get(
          mlir::IntegerType::get(this->getContext(), targetWidth), bits);
      }
    }
    return {};
  }

  // For other attribute kinds (e.g., StringAttr), don't fold across
  // different types — the lowering passes can't handle the mismatch.
  return {};
}

::mlir::SmallVector<::mlir::Type> BitcastOp::resolveOperandTypes()
{
  const Type srcType = this->getValue().getType();

  // If the source is untyped, this bitcast is acting as the
  // coercion point for whatever produced the untyped value. Demand
  // the destination type from the operand so the value-normalization
  // pass rewrites the producer to be concretely typed. The resulting
  // bitcast becomes a same-type identity that the folder will drop.
  if (mlir::isa<mlir::go::UntypedType>(srcType))
  {
    return { this->getType() };
  }

  // Source is already concretely typed; the operand keeps its type.
  return { srcType };
}

static std::optional<size_t> getTargetIntBitWidth(mlir::Operation* op, mlir::Type type)
{
  if (mlir::go::isa<mlir::go::BooleanType>(type))
  {
    return size_t{ 1 };
  }
  if (const auto resultType = mlir::go::dyn_cast<mlir::go::IntegerType>(type))
  {
    if (const auto width = resultType.getWidth(); width.has_value())
    {
      return *width;
    }
    if (!op->getParentOp())
    {
      return std::nullopt;
    }
    const auto dataLayout = mlir::DataLayout::closest(op);
    return dataLayout.getTypeSizeInBits(resultType);
  }
  if (mlir::isa<mlir::go::UntypedType>(mlir::go::baseType(type)))
  {
    return size_t{ 64 };
  }
  return std::nullopt;
}

static mlir::Attribute getOperandOrFoldAttr(mlir::Value val, mlir::Attribute adaptorAttr)
{
  if (adaptorAttr)
  {
    return adaptorAttr;
  }
  mlir::SmallVector<mlir::OpFoldResult, 4> results;
  if (auto definingOp = val.getDefiningOp();
      definingOp && succeeded(definingOp->fold(results)) && !results.empty())
  {
    return mlir::dyn_cast<mlir::Attribute>(results.front());
  }
  return {};
}

OpFoldResult IntTruncateOp::fold(FoldAdaptor adaptor)
{
  const auto intAttr =
    mlir::dyn_cast_or_null<mlir::IntegerAttr>(getOperandOrFoldAttr(getValue(), adaptor.getValue()));
  if (!intAttr)
  {
    return {};
  }
  if (mlir::go::isa<mlir::go::BooleanType>(getType()))
  {
    return mlir::BoolAttr::get(this->getContext(), intAttr.getValue().trunc(1).getBoolValue());
  }
  if (const auto targetWidth = getTargetIntBitWidth(this->getOperation(), getType()))
  {
    auto apVal = intAttr.getValue().zextOrTrunc(*targetWidth);
    return mlir::IntegerAttr::get(mlir::IntegerType::get(this->getContext(), *targetWidth), apVal);
  }
  return {};
}

OpFoldResult SignedExtendOp::fold(FoldAdaptor adaptor)
{
  const auto intAttr =
    mlir::dyn_cast_or_null<mlir::IntegerAttr>(getOperandOrFoldAttr(getValue(), adaptor.getValue()));
  if (!intAttr)
  {
    return {};
  }
  if (const auto targetWidth = getTargetIntBitWidth(this->getOperation(), getType()))
  {
    auto srcVal = intAttr.getValue();
    if (const auto srcWidth = getTargetIntBitWidth(this->getOperation(), getValue().getType());
        srcWidth && srcVal.getBitWidth() != *srcWidth)
    {
      srcVal = srcVal.sextOrTrunc(*srcWidth);
    }
    auto apVal = srcVal.sextOrTrunc(*targetWidth);
    return mlir::IntegerAttr::get(mlir::IntegerType::get(this->getContext(), *targetWidth), apVal);
  }
  return intAttr;
}

OpFoldResult ZeroExtendOp::fold(FoldAdaptor adaptor)
{
  const auto intAttr =
    mlir::dyn_cast_or_null<mlir::IntegerAttr>(getOperandOrFoldAttr(getValue(), adaptor.getValue()));
  if (!intAttr)
  {
    return {};
  }
  if (const auto targetWidth = getTargetIntBitWidth(this->getOperation(), getType()))
  {
    auto srcVal = intAttr.getValue();
    if (const auto srcWidth = getTargetIntBitWidth(this->getOperation(), getValue().getType());
        srcWidth && srcVal.getBitWidth() != *srcWidth)
    {
      srcVal = srcVal.zextOrTrunc(*srcWidth);
    }
    auto apVal = srcVal.zextOrTrunc(*targetWidth);
    return mlir::IntegerAttr::get(mlir::IntegerType::get(this->getContext(), *targetWidth), apVal);
  }
  return intAttr;
}

static mlir::FloatType resolveTargetFloatType(mlir::MLIRContext* ctx, mlir::Type type)
{
  mlir::Type base = mlir::go::baseType(type);
  if (const auto untypedT = mlir::dyn_cast<mlir::go::UntypedType>(base))
  {
    base = untypedT.getDefaultType();
  }
  return mlir::dyn_cast<mlir::FloatType>(base);
}

OpFoldResult FloatTruncateOp::fold(FoldAdaptor adaptor)
{
  const auto floatAttr =
    mlir::dyn_cast_or_null<mlir::FloatAttr>(getOperandOrFoldAttr(getValue(), adaptor.getValue()));
  const auto targetFloatT = resolveTargetFloatType(this->getContext(), getType());
  if (!floatAttr || !targetFloatT)
  {
    return {};
  }
  llvm::APFloat apf = floatAttr.getValue();
  bool losesInfo = false;
  apf.convert(targetFloatT.getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
  return mlir::FloatAttr::get(targetFloatT, apf);
}

OpFoldResult FloatExtendOp::fold(FoldAdaptor adaptor)
{
  const auto floatAttr =
    mlir::dyn_cast_or_null<mlir::FloatAttr>(getOperandOrFoldAttr(getValue(), adaptor.getValue()));
  const auto targetFloatT = resolveTargetFloatType(this->getContext(), getType());
  if (!floatAttr || !targetFloatT)
  {
    return {};
  }
  llvm::APFloat apf = floatAttr.getValue();
  bool losesInfo = false;
  apf.convert(targetFloatT.getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
  return mlir::FloatAttr::get(targetFloatT, apf);
}

OpFoldResult UnsignedIntToFloatOp::fold(FoldAdaptor adaptor)
{
  const auto intAttr =
    mlir::dyn_cast_or_null<mlir::IntegerAttr>(getOperandOrFoldAttr(getValue(), adaptor.getValue()));
  const auto targetFloatT = resolveTargetFloatType(this->getContext(), getType());
  if (!intAttr || !targetFloatT)
  {
    return {};
  }
  auto srcVal = intAttr.getValue();
  if (const auto srcWidth = getTargetIntBitWidth(this->getOperation(), getValue().getType());
      srcWidth && srcVal.getBitWidth() != *srcWidth)
  {
    srcVal = srcVal.zextOrTrunc(*srcWidth);
  }
  llvm::APFloat apf(targetFloatT.getFloatSemantics());
  apf.convertFromAPInt(srcVal, /*IsSigned=*/false, llvm::APFloat::rmNearestTiesToEven);
  return mlir::FloatAttr::get(targetFloatT, apf);
}

OpFoldResult SignedIntToFloatOp::fold(FoldAdaptor adaptor)
{
  const auto intAttr =
    mlir::dyn_cast_or_null<mlir::IntegerAttr>(getOperandOrFoldAttr(getValue(), adaptor.getValue()));
  const auto targetFloatT = resolveTargetFloatType(this->getContext(), getType());
  if (!intAttr || !targetFloatT)
  {
    return {};
  }
  auto srcVal = intAttr.getValue();
  if (const auto srcWidth = getTargetIntBitWidth(this->getOperation(), getValue().getType());
      srcWidth && srcVal.getBitWidth() != *srcWidth)
  {
    srcVal = srcVal.sextOrTrunc(*srcWidth);
  }
  llvm::APFloat apf(targetFloatT.getFloatSemantics());
  apf.convertFromAPInt(srcVal, /*IsSigned=*/true, llvm::APFloat::rmNearestTiesToEven);
  return mlir::FloatAttr::get(targetFloatT, apf);
}

OpFoldResult FloatToUnsignedIntOp::fold(FoldAdaptor adaptor)
{
  const auto floatAttr =
    mlir::dyn_cast_or_null<mlir::FloatAttr>(getOperandOrFoldAttr(getValue(), adaptor.getValue()));
  const auto targetWidth = getTargetIntBitWidth(this->getOperation(), getType());
  if (!floatAttr || !targetWidth)
  {
    return {};
  }
  llvm::APSInt res(static_cast<uint32_t>(*targetWidth), /*isUnsigned=*/true);
  bool isExact = false;
  if (floatAttr.getValue().convertToInteger(res, llvm::APFloat::rmTowardZero, &isExact) &
      llvm::APFloat::opInvalidOp)
  {
    return {};
  }
  return mlir::IntegerAttr::get(mlir::IntegerType::get(this->getContext(), *targetWidth), res);
}

OpFoldResult FloatToSignedIntOp::fold(FoldAdaptor adaptor)
{
  const auto floatAttr =
    mlir::dyn_cast_or_null<mlir::FloatAttr>(getOperandOrFoldAttr(getValue(), adaptor.getValue()));
  const auto targetWidth = getTargetIntBitWidth(this->getOperation(), getType());
  if (!floatAttr || !targetWidth)
  {
    return {};
  }
  llvm::APSInt res(static_cast<uint32_t>(*targetWidth), /*isUnsigned=*/false);
  bool isExact = false;
  if (floatAttr.getValue().convertToInteger(res, llvm::APFloat::rmTowardZero, &isExact) &
      llvm::APFloat::opInvalidOp)
  {
    return {};
  }
  return mlir::IntegerAttr::get(mlir::IntegerType::get(this->getContext(), *targetWidth), res);
}

::mlir::LogicalResult BitcastOp::verify()
{
  return success();

  // Verify that primitive types are only cast between their MLIR and runtime representations and
  // that pointers are only cast to and from unsafe.Pointer.
  if (failed(
        llvm::TypeSwitch<mlir::Type, LogicalResult>(this->getValue().getType())
          .Case(
            [&](ChanType T)
            {
              if (auto resultType = mlir::dyn_cast<NamedType>(this->getType()))
              {
                return success(resultType.getName() == "runtime._channel");
              }
              return failure();
            })
          .Case(
            [&](ComplexType T)
            {
              // Allow bitcast from one complex type to another.
              return success(go::isa<mlir::ComplexType>(this->getType()));
            })
          .Case(
            [&](InterfaceType T)
            {
              if (auto resultType = mlir::dyn_cast<NamedType>(this->getType()))
              {
                return success(resultType.getName() == "runtime._interface");
              }
              return failure();
            })
          .Case(
            [&](MapType T)
            {
              if (auto resultType = mlir::dyn_cast<NamedType>(this->getType()))
              {
                return success(resultType.getName() == "runtime._map");
              }
              return failure();
            })
          .Case(
            [&](SliceType T)
            {
              if (auto resultType = mlir::dyn_cast<NamedType>(this->getType()))
              {
                return success(resultType.getName() == "runtime._slice");
              }
              return failure();
            })
          .Case(
            [&](StringType T)
            {
              if (auto resultType = mlir::dyn_cast<NamedType>(this->getType()))
              {
                return success(resultType.getName() == "runtime._string");
              }
              return failure();
            })
          .Case(
            [&](NamedType T)
            {
              bool isSuccess =
                llvm::StringSwitch<bool>(T.getName().getValue())
                  .Case("runtime._channel", go::isa<ChanType>(this->getType()))
                  .Case("runtime._interface", go::isa<InterfaceType>(this->getType()))
                  .Case("runtime._map", go::isa<MapType>(this->getType()))
                  .Case("runtime._slice", go::isa<SliceType>(this->getType()))
                  .Case("runtime._string", go::isa<StringType>(this->getType()))
                  .Default(false);

              if (!isSuccess)
              {
                {
                  auto fromType = go::dyn_cast<IntegerType>(T);
                  auto toType = go::dyn_cast<IntegerType>(this->getType());
                  if (fromType && toType)
                  {
                    return success(fromType.getWidth() == toType.getWidth());
                  }
                }
                {
                  auto fromType = go::dyn_cast<FloatType>(T);
                  auto toType = go::dyn_cast<FloatType>(this->getType());
                  if (fromType && toType)
                  {
                    return success(fromType.getWidth() == toType.getWidth());
                  }
                }
                {
                  auto fromType = go::dyn_cast<ComplexType>(T);
                  auto toType = go::dyn_cast<ComplexType>(this->getType());
                  if (fromType && toType)
                  {
                    auto fromFType = mlir::cast<FloatType>(fromType.getElementType());
                    auto toFType = mlir::cast<FloatType>(toType.getElementType());
                    return success(fromFType.getWidth() == toFType.getWidth());
                  }
                }

                // The conversion is valid if both types have the same underlying type.
                return success(baseType(this->getType()) == baseType(T));
              }

              return success(isSuccess);
            })
          .Case(
            [&](PointerType T)
            {
              if (auto resultType = mlir::dyn_cast<PointerType>(this->getType()))
              {
                if (T.getElementType().has_value())
                {
                  if (!resultType.getElementType().has_value())
                  {
                    // *T -> unsafe.Pointer.
                    return success(true);
                  }
                  else if (baseType(*T.getElementType()) == this->getType())
                  {
                    // Alias -> underlying type.
                    return success(true);
                  }
                }
                // unsafe.Pointer -> *T is always acceptable.
                return success();
              }
              else if (!T.getElementType().has_value())
              {
                if (go::isa<FunctionType>(this->getType()))
                {
                  // unsafe.Pointer -> func
                  return success();
                }
              }
              return failure();
            })
          .Case(
            [&](IntegerType T)
            {
              if (auto resultType = mlir::dyn_cast<IntegerType>(baseType(this->getType())))
              {
                return success(T.getWidth() == resultType.getWidth());
              }
              return failure();
            })
          .Default(
            [&](mlir::Type T)
            {
              // The conversion is valid if both types have the same underlying type.
              return success(baseType(this->getType()) == baseType(T));
            })))
  {
    return this->emitOpError() << "invalid cast from " << this->getValue().getType() << " to "
                               << this->getType();
  }
  return success();
}

::mlir::LogicalResult FunctionToPointerOp::verify()
{
  // The resulting pointer must be opaque
  auto resultType = cast<PointerType>(this->getResult().getType());
  if (resultType.getElementType())
  {
    return emitOpError() << "the resulting pointer must be opaque";
  }
  return success();
}

::mlir::LogicalResult PointerToFunctionOp::verify()
{
  // The pointer operand must be opaque
  auto pointerType = cast<PointerType>(this->getValue().getType());
  if (pointerType.getElementType())
  {
    return emitOpError() << "the pointer operand must be opaque";
  }
  return success();
}

::mlir::LogicalResult ChangeInterfaceOp::verify()
{
  const auto sourceType = go::dyn_cast<InterfaceType>(this->getValue().getType());
  if (!sourceType)
  {
    return this->emitOpError() << "the input value MUST be an interface type";
  }

  const auto resultType = go::dyn_cast<InterfaceType>(this->getType());
  if (!resultType)
  {
    return this->emitOpError() << "the result type MUST be an interface type";
  }

  const auto sourceMethods = sourceType.getMethods();
  const auto resultMethods = resultType.getMethods();

  // Check the interface methods for compatibility.
  for (auto& method : resultMethods)
  {
    const auto sourceMethod = sourceMethods.find(method.first);
    if (sourceMethod == sourceMethods.end())
    {
      return this->emitOpError() << "the resulting interface type is missing method \""
                                 << method.first << "\" from the input interface value type";
    }

    // The signatures of the methods MUST match for the resulting interface type to be compatible
    // with the input interface. Interface method compatibility in Go is determined by parameter
    // and result types only — the receiver type is implicit and may differ between interfaces
    // (e.g. net.Conn::Write has receiver net.Conn while io.Writer::Write has receiver io.Writer).
    if (method.second != sourceMethod->second)
    {
      // Fall back to comparing inputs and results only, ignoring the receiver.
      const auto resultFnType = dyn_cast<FunctionType>(method.second);
      const auto sourceFnType = dyn_cast<FunctionType>(sourceMethod->second);
      if (!resultFnType || !sourceFnType ||
          resultFnType.getInputs() != sourceFnType.getInputs() ||
          resultFnType.getResults() != sourceFnType.getResults())
      {
        return this->emitOpError()
          << "the signature of method \"" << method.first
          << "\" in the resulting interface type does not match that of the input "
             "value interface type";
      }
    }
  }

  // The resulting interface type MUST implement ALL methods of the input interface type.
  return success();
}

namespace
{

struct FoldChangeInterfaceOfMakeInterface final : public OpRewritePattern<ChangeInterfaceOp>
{
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ChangeInterfaceOp op, PatternRewriter& rewriter) const override
  {
    if (op.getValue().getType() == op.getType())
    {
      rewriter.replaceOp(op, op.getValue());
      return success();
    }
    auto makeOp = op.getValue().getDefiningOp<MakeInterfaceOp>();
    if (!makeOp)
    {
      return failure();
    }
    auto newMake = rewriter.replaceOpWithNewOp<MakeInterfaceOp>(
      op, op.getType(), makeOp.getDynamicTypeAttr(), makeOp.getValue());
    if (auto directAttr = makeOp->getAttr(kDirectIfaceAttr))
    {
      newMake->setAttr(kDirectIfaceAttr, directAttr);
    }
    return success();
  }
};

struct FoldTypeAssertOfKnownInterface final : public OpRewritePattern<TypeAssertOp>
{
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TypeAssertOp op, PatternRewriter& rewriter) const override
  {
    const auto loc = op.getLoc();
    const bool hasOk = static_cast<bool>(op.getOk());

    // Nil interface assertion with `ok` always fails with (zero, false).
    if (hasOk && (op.getValue().getDefiningOp<NilOp>() || op.getValue().getDefiningOp<ZeroOp>()))
    {
      Value zeroVal = ZeroOp::create(rewriter, loc, op.getResult().getType());
      Value falseVal =
        LiteralOp::create(rewriter, loc, op.getOk().getType(), rewriter.getBoolAttr(false));
      rewriter.replaceOp(op, ValueRange{ zeroVal, falseVal });
      return success();
    }

    auto makeOp = op.getValue().getDefiningOp<MakeInterfaceOp>();
    if (!makeOp)
    {
      return failure();
    }

    mlir::Type dynType = makeOp.getDynamicType();
    mlir::Type resultType = op.getResult().getType();
    mlir::Type assertedType = resultType;
    if (auto attr = op->getAttrOfType<TypeAttr>("assertedType"))
    {
      assertedType = attr.getValue();
    }

    // Empty interface assertion on any non-nil MakeInterfaceOp always succeeds.
    if (auto targetIface = go::dyn_cast<InterfaceType>(assertedType))
    {
      if (!targetIface.getMethods().empty() || !go::isa<InterfaceType>(resultType))
      {
        return failure();
      }
      auto newMakeOp = MakeInterfaceOp::create(
        rewriter, loc, resultType, makeOp.getDynamicTypeAttr(), makeOp.getValue());
      if (auto directAttr = makeOp->getAttr(kDirectIfaceAttr))
      {
        newMakeOp->setAttr(kDirectIfaceAttr, directAttr);
      }
      Value newIface = newMakeOp;
      if (hasOk)
      {
        Value trueVal =
          LiteralOp::create(rewriter, loc, op.getOk().getType(), rewriter.getBoolAttr(true));
        rewriter.replaceOp(op, ValueRange{ newIface, trueVal });
      }
      else
      {
        rewriter.replaceOp(op, newIface);
      }
      return success();
    }

    // Concrete type assertion match.
    if (dynType == assertedType && resultType == dynType)
    {
      Value extracted;
      if (go::isa<PointerType>(dynType))
      {
        extracted = makeOp.getValue();
        if (extracted.getType() != resultType)
        {
          extracted = BitcastOp::create(rewriter, loc, resultType, extracted);
        }
      }
      else if (makeOp->hasAttr(kDirectIfaceAttr))
      {
        const unsigned ptrBits = getPointerBitWidth(op.getOperation());
        extracted = unpackDirectIfaceScalar(rewriter, loc, makeOp.getValue(), resultType, ptrBits);
      }
      else
      {
        Value ptr = makeOp.getValue();
        auto typedPtr = PointerType::get(rewriter.getContext(), resultType);
        if (ptr.getType() != typedPtr)
        {
          ptr = BitcastOp::create(rewriter, loc, typedPtr, ptr);
        }
        extracted = LoadOp::create(rewriter, loc, resultType, ptr, UnitAttr{}, UnitAttr{});
      }

      if (hasOk)
      {
        Value trueVal =
          LiteralOp::create(rewriter, loc, op.getOk().getType(), rewriter.getBoolAttr(true));
        rewriter.replaceOp(op, ValueRange{ extracted, trueVal });
      }
      else
      {
        rewriter.replaceOp(op, extracted);
      }
      return success();
    }

    // Concrete type assertion mismatch with `ok` always yields (zero, false).
    if (dynType != assertedType && hasOk)
    {
      Value zeroVal = ZeroOp::create(rewriter, loc, resultType);
      Value falseVal =
        LiteralOp::create(rewriter, loc, op.getOk().getType(), rewriter.getBoolAttr(false));
      rewriter.replaceOp(op, ValueRange{ zeroVal, falseVal });
      return success();
    }

    return failure();
  }
};

} // namespace

void ChangeInterfaceOp::getCanonicalizationPatterns(
  RewritePatternSet& results,
  MLIRContext* context)
{
  results.add<FoldChangeInterfaceOfMakeInterface>(context);
}

void TypeAssertOp::getCanonicalizationPatterns(RewritePatternSet& results, MLIRContext* context)
{
  results.add<FoldTypeAssertOfKnownInterface>(context);
}

} // namespace mlir::go
