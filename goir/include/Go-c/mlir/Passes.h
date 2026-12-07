#ifndef GO_DIALECT_PASSES_H
#define GO_DIALECT_PASSES_H

#include "Go/Transforms/Passes.capi.h.inc"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_CAPI_EXPORTED void mlirGoEnableTargetSectionGC(void *targetMachine);

#ifdef __cplusplus
}
#endif

#endif // GO_DIALECT_PASSES_H
