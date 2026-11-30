package pipeline

import (
	"errors"

	"pkg.si-go.dev/go-mlir/mlir"
)

// TranslateAndVerifyLLVM translates a fully lowered (LLVM dialect) MLIR module
// to LLVM IR in a private LLVM context, runs the LLVM module verifier, and
// releases the LLVM module and context before returning.
func TranslateAndVerifyLLVM(module mlir.Module) error {
	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()

	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.IsNil() {
		return errors.New("translation of MLIR module to LLVM IR failed")
	}
	defer llvmModule.Dispose()

	return llvmModule.Verify(mlir.LLVMReturnStatusAction)
}
