#include <mlir/IR/PatternMatch.h>

#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"
#include "Go/Util.h"

namespace mlir::go
{

namespace
{

static std::optional<int64_t> getConstIntValue(Value v)
{
  if (auto constOp = v.getDefiningOp<ConstantOp>())
  {
    if (auto intAttr = dyn_cast_or_null<IntegerAttr>(constOp.getValueAttr()))
    {
      return intAttr.getValue().getSExtValue();
    }
  }
  return std::nullopt;
}

// Erase go.check.bounds(%index, %length) when %length is a positive constant L
// and %index is provably in [0, L) from its unsigned integer bitwidth or a
// constant bitmask (e.g. uint8 index into [256]T, or x & 0xff).
struct FoldProvablyInBoundsCheck : OpRewritePattern<BoundsCheckOp>
{
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(BoundsCheckOp op, PatternRewriter& rewriter) const override
  {
    const auto lenOpt = getConstIntValue(op.getLength());
    if (!lenOpt || *lenOpt <= 0)
    {
      return failure();
    }
    const uint64_t len = static_cast<uint64_t>(*lenOpt);

    auto provablyInRange = [&](Value v) -> bool
    {
      for (unsigned depth = 0; depth < 8; ++depth)
      {
        const Type bt = baseType(v.getType());
        if (auto intTy = mlir::go::dyn_cast<IntegerType>(bt); intTy && intTy.isUnsigned())
        {
          if (const auto w = intTy.getWidth(); w && *w < 64 && (uint64_t(1) << *w) <= len)
          {
            return true;
          }
        }
        if (auto c = getConstIntValue(v))
        {
          if (*c >= 0 && static_cast<uint64_t>(*c) < len)
            return true;
          return false;
        }
        if (auto andOp = v.getDefiningOp<AndOp>())
        {
          for (Value operand : { andOp.getLhs(), andOp.getRhs() })
          {
            if (auto mask = getConstIntValue(operand);
                mask && *mask >= 0 && static_cast<uint64_t>(*mask) < len)
            {
              return true;
            }
          }
          return false;
        }
        if (auto zext = v.getDefiningOp<ZeroExtendOp>())
        {
          v = zext.getValue();
          continue;
        }
        if (auto cast = v.getDefiningOp<BitcastOp>())
        {
          v = cast.getValue();
          continue;
        }
        break;
      }
      return false;
    };

    if (provablyInRange(op.getIndex()))
    {
      rewriter.eraseOp(op);
      return success();
    }
    return failure();
  }
};

} // namespace

void BoundsCheckOp::getCanonicalizationPatterns(
  RewritePatternSet& results,
  MLIRContext* context)
{
  results.add<FoldProvablyInBoundsCheck>(context);
}

auto ShiftCheckOp::verify() -> mlir::LogicalResult
{
  const auto countType = mlir::go::dyn_cast<IntegerType>(baseType(this->getCount().getType()));
  if (!countType || !countType.isSigned())
  {
    return this->emitOpError() << "shift count must be a signed integer, but got "
                               << this->getCount().getType();
  }
  return mlir::success();
}

} // namespace mlir::go
