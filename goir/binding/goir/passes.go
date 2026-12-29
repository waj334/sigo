package goir

/*
#include <stdlib.h>
#include <Go-c/mlir/Passes.h>
*/
import "C"
import (
	"fmt"
	"unsafe"

	"pkg.si-go.dev/go-mlir/mlir"
)

func RegisterGoPasses() {
	C.mlirRegisterGoPasses()
}

func EnableTargetSectionGC(tm mlir.LLVMTargetMachineRef) {
	C.mlirGoEnableTargetSectionGC(unsafe.Pointer(tm.C))
}

type LLVMPartition struct {
	PartIndex int
	HashHex   string
	Bitcode   []byte
}

func SplitLLVMModuleToPartitions(mod mlir.LLVMModuleRef, cfgKey string) ([]LLVMPartition, error) {
	cCfg := C.CString(cfgKey)
	defer C.free(unsafe.Pointer(cCfg))

	const maxParts = 4
	var cParts [maxParts]C.MlirGoLLVMPartition
	n := int(C.mlirGoSplitLLVMModuleToPartitions(unsafe.Pointer(mod.C), cCfg, &cParts[0], maxParts))
	if n < 0 {
		return nil, fmt.Errorf("failed to split LLVM module into partitions")
	}
	defer C.mlirGoFreeLLVMPartitions(&cParts[0], C.int(n))

	out := make([]LLVMPartition, n)
	for i := 0; i < n; i++ {
		var bc []byte
		if cParts[i].bcData != nil && cParts[i].bcLen > 0 {
			bc = C.GoBytes(cParts[i].bcData, C.int(cParts[i].bcLen))
		}
		out[i] = LLVMPartition{
			PartIndex: int(cParts[i].partIndex),
			HashHex:   C.GoString(&cParts[i].hashHex[0]),
			Bitcode:   bc,
		}
	}
	return out, nil
}

func ParseLLVMBitcodeModule(ctx mlir.LLVMContextRef, bc []byte) (mlir.LLVMModuleRef, error) {
	if len(bc) == 0 {
		return mlir.LLVMModuleRef{}, fmt.Errorf("empty LLVM bitcode buffer")
	}
	ptr := C.mlirGoParseLLVMBitcodeInContext(unsafe.Pointer(ctx.C), unsafe.Pointer(&bc[0]), C.size_t(len(bc)))
	if ptr == nil {
		return mlir.LLVMModuleRef{}, fmt.Errorf("failed to parse LLVM bitcode partition")
	}
	return mlir.WrapExternalLLVMModuleRef(ptr), nil
}

func NewAttachDebugInfoToAllocaPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoAttachDebugInfoToAllocaPass().ptr))
}

func NewAttachDebugInfoToConstantPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoAttachDebugInfoToConstantPass().ptr))
}

func NewAttachDebugInfoToLocalConstantPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoAttachDebugInfoToLocalConstantPass().ptr))
}

func NewAttachDebugInfoToFuncPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoAttachDebugInfoToFuncPass().ptr))
}

func NewAttachDebugInfoToGlobalPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoAttachDebugInfoToGlobalPass().ptr))
}

func NewAttachDebugInfoToLLVMFuncPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoAttachDebugInfoToLLVMFuncPass().ptr))
}

func NewCallPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoCallPass().ptr))
}

func NewDevirtualizePass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoDevirtualizePass().ptr))
}

func NewEliminateRedundantNilChecksPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoEliminateRedundantNilChecksPass().ptr))
}

func NewEvalInitPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoEvalInitPass().ptr))
}

func NewFreestandingCheckPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoFreestandingCheckPass().ptr))
}

func NewFreestandingPreparePass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoFreestandingPreparePass().ptr))
}

func NewFuncPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoFuncPass().ptr))
}

func NewGlobalConstantsPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoGlobalConstantsPass().ptr))
}

func NewGlobalInitializerPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoGlobalInitializerPass().ptr))
}

func NewGoInlinePass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoGoInlinePass().ptr))
}

func NewImmutableGlobalsPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoImmutableGlobalsPass().ptr))
}

func NewHeapEscapePass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoHeapEscapePass().ptr))
}

func NewInsertGCWriteBarrierPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoInsertGCWriteBarrierPass().ptr))
}

func NewLowerToCorePass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoLowerToCorePass().ptr))
}

func NewLowerToLLVMPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoLowerToLLVMPass().ptr))
}

// NewIndexSymbolsPass computes the ModuleSymbols analysis that GoIR passes
// nested under the module read instead of the module's other operations. Add
// it immediately before such a nest: any module pass in between invalidates it.
func NewIndexSymbolsPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoIndexSymbolsPass().ptr))
}

func NewPreprocessingPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoPreprocessingPass().ptr))
}

func NewReachabilityDCEPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoReachabilityDCEPass().ptr))
}

func NewValueNormalizationFuncPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoValueNormalizationFuncPass().ptr))
}

func NewValueNormalizationGlobalPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoValueNormalizationGlobalPass().ptr))
}

func NewBorrowCheckPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoBorrowCheckPass().ptr))
}

func NewAutoDropPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoAutoDropPass().ptr))
}

func NewStrictSafetyPass() mlir.Pass {
	return mlir.WrapExternalPass(unsafe.Pointer(C.mlirCreateGoStrictSafetyPass().ptr))
}
