package ssa

import (
	"context"
	"os"
	"path/filepath"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"regexp"
	"strings"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// TestLargeAggregateArgumentsAndResultsGoThroughMemory verifies that large
// arrays and structs are passed to and returned from functions through
// memory, not as first-class LLVM aggregates. LLVM's instruction selector
// splits a first-class aggregate argument or result into one value per
// scalar element; a closure returning a [64 << 10]uint32 made sigoc crash
// with SIGSEGV in code generation.
func TestLargeAggregateArgumentsAndResultsGoThroughMemory(t *testing.T) {
	const src = `package main

type Table [64 << 10]uint32

type Big struct {
	n int
	t Table
}

// The original crash: a package variable set from a closure that returns
// the whole array.
var table = func() (t Table) {
	for i := range t {
		t[i] = uint32(i) * 3
	}
	return
}()

var sink uint32

//sigo:export
func fill(seed uint32) Table {
	var t Table
	for i := range t {
		t[i] = seed + uint32(i)
	}
	return t
}

//sigo:export
func sum(t Table) (s uint32) {
	for _, v := range t {
		s += v
	}
	return s
}

// A large result together with a small one: the caller extracts both.
//
//sigo:export
func pair(seed uint32) (Table, int) {
	return fill(seed), int(seed)
}

//sigo:export
func (b Big) total() uint32 {
	return sum(b.t) + uint32(b.n)
}

//sigo:export
func indirect(f func(uint32) Table, g func(Table) uint32) uint32 {
	return g(f(7))
}

func main() {
	t, n := pair(1)
	sink = sum(t) + uint32(n) + table[3]
	sink += indirect(fill, sum)
	sink += Big{n: 2, t: table}.total()
	println(sink)
}
`

	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}
	parsed, err := parser.ParseFile(env.fset, "main.go", src, parser.ParseComments)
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

	ir := module.Operation().String()

	// No function signature, defined or called, may carry the table by value.
	signature := regexp.MustCompile(`llvm\.func @\S+\(([^\n]*)\)`)
	for _, m := range signature.FindAllStringSubmatch(ir, -1) {
		if strings.Contains(m[0], "65536 x i32") && !strings.Contains(m[0], "llvm.sret") {
			t.Errorf("function signature still passes the table by value: %s", m[0])
		}
	}
	for _, name := range []string{"main.fill", "main.pair"} {
		head := llvmFuncBody(t, ir, name)
		head = head[:strings.IndexByte(head, '\n')]
		if !strings.Contains(head, "llvm.sret") {
			t.Errorf("%s: expected its result through an sret pointer:\n%s", name, head)
		}
	}
	for _, line := range strings.Split(ir, "\n") {
		if strings.Contains(line, "llvm.call") && regexp.MustCompile(`-> !llvm\.(array<65536 x i32>|struct<[^>]*65536 x i32)`).MatchString(line) {
			t.Errorf("call still returns the table by value: %s", strings.TrimSpace(line))
		}
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()
	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.IsNil() {
		t.Fatalf("TranslateModuleToLLVMIR returned nil")
	}
	defer llvmModule.Dispose()
	if err := llvmModule.Verify(mlir.LLVMReturnStatusAction); err != nil {
		t.Fatalf("LLVM IR verification failed: %v", err)
	}

	// Code generation is where the first-class aggregates crashed.
	objPath := filepath.Join(t.TempDir(), "aggregate_abi.o")
	if err := env.machine.EmitToFile(llvmModule, objPath, mlir.LLVMObjectFile); err != nil {
		t.Fatalf("EmitToFile(LLVMObjectFile) failed: %v", err)
	}
	if info, err := os.Stat(objPath); err != nil || info.Size() == 0 {
		t.Fatalf("expected a non-empty object file at %s (err=%v)", objPath, err)
	}
}
