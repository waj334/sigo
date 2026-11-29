package pipeline

/*
#include <llvm-c/Core.h>
*/
import "C"

import (
	"errors"

	"pkg.si-go.dev/go-mlir/mlir"
)

// TranslateAndVerifyLLVM translates a fully lowered (LLVM dialect) MLIR module
// to LLVM IR in a private LLVM context, runs the LLVM module verifier, and
// releases the LLVM module and context before returning.
func TranslateAndVerifyLLVM(module mlir.Module) error {
	llvmCtx := mlir.NewLLVMContext()
	defer disposeLLVMContext(llvmCtx)

	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.Ptr() == nil {
		return errors.New("translation of MLIR module to LLVM IR failed")
	}
	defer disposeLLVMModule(llvmModule)

	return llvmModule.Verify(mlir.LLVMReturnStatusAction)
}

func disposeLLVMModule(m mlir.LLVMModuleRef) {
	if p := m.Ptr(); p != nil {
		C.LLVMDisposeModule(C.LLVMModuleRef(p))
	}
}

func disposeLLVMContext(ctx mlir.LLVMContextRef) {
	if p := ctx.Ptr(); p != nil {
		C.LLVMContextDispose(C.LLVMContextRef(p))
	}
}
