package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"strings"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// TestNoDebugInfoSkipsDWARFButKeepsDiagnostics verifies Phase 2B: when
// NoDebugInfo is enabled on Builder and pipeline.SetNoDebugInfo is set on the
// module, lowered LLVM IR contains zero DWARF metadata nodes (!DICompileUnit,
// !DISubprogram, !DILocalVariable), while BorrowCheckPass still reports exact
// file:line:col diagnostics via FileLineColLoc.
func TestNoDebugInfoSkipsDWARFButKeepsDiagnostics(t *testing.T) {
	const okSrc = `package main

const Magic = 42

var globalCounter int = 1

//go:noinline
func add(a, b int) int {
	x := a + b + Magic
	return x + globalCounter
}

func main() {
	globalCounter = add(3, 4)
}
`

	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}
	parsed, err := parser.ParseFile(env.fset, "main.go", okSrc, parser.ParseComments)
	if err != nil {
		t.Fatalf("ParseFile: %v", err)
	}
	pkg, err := env.checkPackageFiles("main", []*ast.File{parsed}, nil, nil)
	if err != nil {
		t.Fatalf("checkPackageFiles: %v", err)
	}
	program, err := env.buildProgram(pkg)
	if err != nil {
		t.Fatalf("buildProgram: %v", err)
	}
	program.MainFunc = "main.main"

	mlirCtx := mlir.NewContext()
	goir.InitModuleTranslation(mlirCtx)
	goir.DialectHandle().RegisterDialect(mlirCtx)
	mlirCtx.LoadAllAvailableDialects()
	mlirCtx.EnableMultithreading(false)
	defer mlirCtx.Destroy()

	module := env.NewMLIRModule(mlirCtx)
	pipeline.SetNoDebugInfo(module)
	b := NewBuilder(Config{
		NumWorkers:        1,
		Fset:              env.fset,
		Ctx:               mlirCtx,
		Sizes:             env.sizes,
		Module:            module,
		Program:           program,
		ForceEmitPackages: map[string]bool{"main": true},
		NoDebugInfo:       true,
	})
	if err := b.GeneratePackages(context.Background(), program.OrderedPackages); err != nil {
		t.Fatalf("GeneratePackages: %v", err)
	}
	if !module.Operation().Verify() {
		t.Fatalf("MLIR verification failed")
	}
	if pipeline.RunGoIR(module, false).IsFailure() {
		t.Fatalf("RunGoIR with SetNoDebugInfo failed")
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()
	llvmMod := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmMod.IsNil() {
		t.Fatalf("TranslateModuleToLLVMIR failed")
	}
	defer llvmMod.Dispose()
	if err := llvmMod.Verify(mlir.LLVMReturnStatusAction); err != nil {
		t.Fatalf("LLVM IR verify failed: %v", err)
	}

	ir := llvmMod.String()
	for _, forbidden := range []string{"!DICompileUnit", "!DISubprogram", "!DILocalVariable", "!DIGlobalVariable"} {
		if strings.Contains(ir, forbidden) {
			t.Errorf("expected no %s in LLVM IR when SetNoDebugInfo is set", forbidden)
		}
	}

	// Verify BorrowCheckPass still reports exact file:line:col locations without DWARF.
	const badBorrowSrc = `package main

//sigo:affine
type Handle struct{ fd int }

//sigo:safe
func bad(h Handle) int {
	a := h
	b := h
	return a.fd + b.fd
}

func main() {
	_ = bad(Handle{fd: 1})
}
`
	parsedBad, err := parser.ParseFile(env.fset, "borrow_nodi.go", badBorrowSrc, parser.ParseComments)
	if err != nil {
		t.Fatalf("ParseFile badBorrowSrc: %v", err)
	}
	pkgBad, err := env.checkPackageFiles("main", []*ast.File{parsedBad}, nil, nil)
	if err != nil {
		t.Fatalf("checkPackageFiles badBorrowSrc: %v", err)
	}
	progBad, err := env.buildProgram(pkgBad)
	if err != nil {
		t.Fatalf("buildProgram badBorrowSrc: %v", err)
	}
	progBad.MainFunc = "main.main"

	mlirCtx2 := mlir.NewContext()
	goir.InitModuleTranslation(mlirCtx2)
	goir.DialectHandle().RegisterDialect(mlirCtx2)
	mlirCtx2.LoadAllAvailableDialects()
	mlirCtx2.EnableMultithreading(false)
	defer mlirCtx2.Destroy()

	modBad := env.NewMLIRModule(mlirCtx2)
	pipeline.SetNoDebugInfo(modBad)
	pipeline.SetSafetyMode(modBad, "check")
	bBad := NewBuilder(Config{
		NumWorkers:        1,
		Fset:              env.fset,
		Ctx:               mlirCtx2,
		Sizes:             env.sizes,
		Module:            modBad,
		Program:           progBad,
		ForceEmitPackages: map[string]bool{"main": true},
		SafetyMode:        "check",
		NoDebugInfo:       true,
	})
	if err := bBad.GeneratePackages(context.Background(), progBad.OrderedPackages); err != nil {
		t.Fatalf("GeneratePackages badBorrowSrc: %v", err)
	}

	cap := goir.BeginDiagnosticCapture(mlirCtx2)
	failed := pipeline.RunGoIR(modBad, false).IsFailure()
	diags := cap.End()
	if !failed {
		t.Fatalf("expected BorrowCheckPass to reject use-after-move with NoDebugInfo")
	}
	foundLoc := false
	for _, d := range diags {
		if strings.Contains(d.File, "borrow_nodi.go") && d.Line > 0 {
			foundLoc = true
			break
		}
	}
	if !foundLoc {
		t.Fatalf("expected FileLineColLoc diagnostic for borrow_nodi.go, got: %+v", diags)
	}
}
