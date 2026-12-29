#ifndef GO_DIALECT_PASSES_H
#define GO_DIALECT_PASSES_H

#include <stddef.h>
#include "Go/Transforms/Passes.capi.h.inc"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MlirGoLLVMPartition {
  int partIndex;
  char hashHex[65];
  void *bcData;
  size_t bcLen;
} MlirGoLLVMPartition;

MLIR_CAPI_EXPORTED void mlirGoEnableTargetSectionGC(void *targetMachine);

MLIR_CAPI_EXPORTED int mlirGoSplitLLVMModuleToPartitions(
    void *llvmModuleRef, const char *cfgKey, MlirGoLLVMPartition *outParts,
    int maxParts);

MLIR_CAPI_EXPORTED void mlirGoFreeLLVMPartitions(MlirGoLLVMPartition *parts,
                                                 int count);

MLIR_CAPI_EXPORTED void *mlirGoParseLLVMBitcodeInContext(void *llvmCtxRef,
                                                         const void *data,
                                                         size_t len);

MLIR_CAPI_EXPORTED void *mlirGoCloneTargetMachine(void *targetMachine);

MLIR_CAPI_EXPORTED void mlirGoDisposeTargetMachine(void *targetMachine);

#ifdef __cplusplus
}
#endif

#endif // GO_DIALECT_PASSES_H
