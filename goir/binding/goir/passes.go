package goir

/*
#include <Go-c/mlir/Passes.h>
*/
import "C"
import (
	"unsafe"

	"pkg.si-go.dev/go-mlir/mlir"
)

func RegisterGoPasses() {
	C.mlirRegisterGoPasses()
}

func EnableTargetSectionGC(tm mlir.LLVMTargetMachineRef) {
	C.mlirGoEnableTargetSectionGC(unsafe.Pointer(tm.C))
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
