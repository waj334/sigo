#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"
#include "Go/Util.h"

namespace mlir::go
{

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
