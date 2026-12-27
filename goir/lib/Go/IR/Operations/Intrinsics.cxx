#include "Go/IR/GoDialect.h"
#include "Go/IR/GoOps.h"
#include "Go/Util.h"

namespace mlir::go {

OpFoldResult TypeHasPointersOp::fold(FoldAdaptor adaptor)
{
  return mlir::BoolAttr::get(this->getContext(), typeHasPointers(this->getTargetType()));
}

}
