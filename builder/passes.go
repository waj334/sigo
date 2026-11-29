package builder

import (
	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
)

func runOptimizerPass(module mlir.Module, debug bool) mlir.LogicalResult {
	return pipeline.RunGoIR(module, debug)
}
