package ssa

import (
	"context"
	"go/ast"
	"go/parser"
	"regexp"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// TestInterfaceConstantsShared verifies that every conversion of the same
// constant to an interface shares one read-only global, aligned for its
// type and unnamed_addr so LLVM may merge it with equal constants.
func TestInterfaceConstantsShared(t *testing.T) {
	const src = `package main

var sink func(any)

func A() {
	sink(uint8(3))
	sink(int64(7))
	sink("shared")
}

func B() {
	sink(uint8(3))
	sink(int64(7))
	sink("shared")
	sink(uint8(4))
}

func main() {
	A()
	B()
}
`
	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}
	parsed, err := parser.ParseFile(env.fset, "iface_const.go", src, parser.ParseComments)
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
	builder := NewBuilder(Config{
		NumWorkers:        1,
		Fset:              env.fset,
		Ctx:               mlirCtx,
		Sizes:             env.sizes,
		Module:            module,
		Program:           program,
		ForceEmitPackages: map[string]bool{"main": true},
	})
	if err := builder.GeneratePackages(context.Background(), program.OrderedPackages); err != nil {
		t.Fatalf("GeneratePackages: %v", err)
	}
	if !module.Operation().Verify() {
		t.Fatalf("MLIR verification failed")
	}
	if pipeline.RunGoIR(module, false).IsFailure() {
		t.Fatalf("GoIR lowering failed")
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()
	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.IsNil() {
		t.Fatalf("translation of MLIR module to LLVM IR failed")
	}
	defer llvmModule.Dispose()
	if err := llvmModule.Verify(mlir.LLVMReturnStatusAction); err != nil {
		t.Fatalf("LLVM IR verification failed: %v", err)
	}
	ir := llvmModule.String()

	for _, c := range []struct {
		what    string
		pattern string
	}{
		{"uint8(3)", `(?m)^@__go_iface_const_\d+ = internal unnamed_addr constant i8 3, align 1$`},
		{"uint8(4)", `(?m)^@__go_iface_const_\d+ = internal unnamed_addr constant i8 4, align 1$`},
		{"int64(7)", `(?m)^@__go_iface_const_\d+ = internal unnamed_addr constant i64 7, align 8$`},
		{`"shared"`, `(?m)^@__go_iface_const_\d+ = internal unnamed_addr constant %llvm_struct_runtime\._string \{ ptr @[^,]+, i32 6 \}, align 4$`},
	} {
		if n := len(regexp.MustCompile(c.pattern).FindAllString(ir, -1)); n != 1 {
			t.Errorf("%s: %d globals match %s, want 1", c.what, n, c.pattern)
		}
	}
	if t.Failed() {
		for _, l := range regexp.MustCompile(`(?m)^@__go_iface_const_.*$`).FindAllString(ir, -1) {
			t.Log(l)
		}
	}
}
