package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"regexp"
	"strings"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func compileWholeProgramToLLVMIR(t *testing.T, filename, src string) string {
	t.Helper()
	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}
	parsed, err := parser.ParseFile(env.fset, filename, src, parser.ParseComments)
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
	pipeline.SetWholeProgram(module)
	pipeline.SetOptimizationLevel(module, "z")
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
		t.Fatalf("initial MLIR verification failed")
	}
	if pipeline.RunGoIR(module, false).IsFailure() {
		t.Fatalf("GoIR pipeline failed")
	}

	llvmCtx := mlir.NewLLVMContext()
	defer llvmCtx.Dispose()
	llvmModule := mlir.TranslateModuleToLLVMIR(module.Operation(), llvmCtx)
	if llvmModule.IsNil() {
		t.Fatalf("translation of MLIR module to LLVM IR failed")
	}
	defer llvmModule.Dispose()
	return llvmModule.String()
}

// TestRTTIPruneMinimalWholeProgram verifies that a minimal whole-program build
// without dynamic interface assertions or reflection strips itabLookupSlow,
// interfaceAssertIface, runtimeTypesEqual, __sigo_static_itabs, and cold RTTI
// method/field/interface metadata arrays while setting panicStringMethodID to 0.
func TestRTTIPruneMinimalWholeProgram(t *testing.T) {
	const src = `package main

var sink uint32

//go:noinline
func work(x uint32) uint32 { return x*3 + 1 }

func main() {
	sink = work(41)
}
`

	ir := compileWholeProgramToLLVMIR(t, "rtti_minimal.go", src)

	for _, bad := range []string{
		"@runtime.itabLookupSlow(",
		"@runtime.interfaceAssertIface(",
		"@runtime.runtimeTypesEqual(",
		"@__sigo_static_itabs",
		"_meta_",
		"_fields_",
	} {
		if strings.Contains(ir, bad) {
			t.Errorf("expected minimal whole-program IR to omit %q", bad)
		}
	}

	if !regexp.MustCompile(`@runtime\.panicStringMethodID = .*constant i16 0`).MatchString(ir) {
		t.Errorf("expected @runtime.panicStringMethodID to be constant i16 0 in minimal build")
	}
}

// TestRTTIPruneUserPanicStringer verifies that user `panic(MyStringer{})` keeps
// MyStringer.String alive and populates @runtime.panicStringMethodID != 0
// without pulling in @runtime.itabLookupSlow.
func TestRTTIPruneUserPanicStringer(t *testing.T) {
	const src = `package main

type MyStringer struct{ code int }

//go:noinline
func (m MyStringer) String() string { return "custom-stringer" }

func main() {
	if false {
		panic(MyStringer{code: 7})
	}
	panic(MyStringer{code: 9})
}
`

	ir := compileWholeProgramToLLVMIR(t, "rtti_panic_stringer.go", src)

	if !strings.Contains(ir, "@main.MyStringer.String(") {
		t.Errorf("expected @main.MyStringer.String to survive panic(MyStringer{})")
	}
	if strings.Contains(ir, "@runtime.itabLookupSlow(") {
		t.Errorf("expected panic(MyStringer{}) not to pull in @runtime.itabLookupSlow")
	}
	if !regexp.MustCompile(`@runtime\.panicStringMethodID = .*constant i16 [1-9]\d*`).MatchString(ir) {
		t.Errorf("expected @runtime.panicStringMethodID to be a non-zero constant i16")
	}
}

// TestRTTIPruneDynamicAssertKeepsStaticItabTable verifies that an explicit
// dynamic interface assertion in a whole-program build keeps runtime.itabLookupSlow
// and emits @__sigo_static_itabs.
func TestRTTIPruneDynamicAssertKeepsStaticItabTable(t *testing.T) {
	const src = `package main

type Greeter interface {
	Greet() string
}

type Dog struct{ name string }

//go:noinline
func (d *Dog) Greet() string { return d.name }

//go:noinline
//sigo:export
func assertGreeter(a any) string {
	g, ok := a.(Greeter)
	if !ok {
		return ""
	}
	return g.Greet()
}

func main() {
	d := &Dog{name: "rex"}
	var g Greeter = d
	_ = g.Greet()
	_ = assertGreeter(d)
}
`

	ir := compileWholeProgramToLLVMIR(t, "rtti_dynamic_assert.go", src)

	if !strings.Contains(ir, "@runtime.itabLookupSlow(") {
		t.Errorf("expected dynamic assertion to keep @runtime.itabLookupSlow")
	}
	if !strings.Contains(ir, "@__sigo_static_itabs = internal constant [") {
		t.Errorf("expected dynamic assertion to emit @__sigo_static_itabs")
	}
}
