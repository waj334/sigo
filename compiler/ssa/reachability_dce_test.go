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

func runReachabilityDCEForTest(t *testing.T, src string) string {
	t.Helper()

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
	t.Cleanup(mlirCtx.Destroy)

	module := env.NewMLIRModule(mlirCtx)
	pipeline.SetWholeProgram(module)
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
		t.Fatalf("MLIR verification failed before DCE")
	}

	pm := mlir.NewPassManagerOnOperation(mlirCtx, module.Operation().Name().String()).
		EnableVerifier(true)
	defer pm.Destroy()
	pm.AddOwnedPass(goir.NewPreprocessingPass()).
		AddOwnedPass(goir.NewReachabilityDCEPass())
	if pm.Run(module.Operation()).IsFailure() {
		t.Fatalf("ReachabilityDCEPass failed")
	}
	return module.Operation().String()
}

// TestReachabilityDCEPrunesUnreachableFunctionsAndGlobals verifies that
// ReachabilityDCEPass eliminates unreachable functions, uncalled non-interface
// methods on boxed types, and unused pure globals early while keeping live
// functions, interface-dispatched methods on boxed types, package initializers,
// and side-effecting global initializers.
func TestReachabilityDCEPrunesUnreachableFunctionsAndGlobals(t *testing.T) {
	const src = `package main

type Speaker interface {
	Speak() int
}

type Dog struct{ x int }

//go:noinline
func (d *Dog) Speak() int { return d.x + 1 }

//go:noinline
func (d *Dog) UnusedMethod() int { return d.x + 99 }

type Unboxed struct{ y int }

//go:noinline
func (u *Unboxed) Speak() int { return u.y + 2 }

//go:noinline
func DeadExportedHelper(v int) int { return v * 3 }

//go:noinline
func liveHelper(s Speaker) int { return s.Speak() }

var (
	DeadPureGlobal = [4]int{1, 2, 3, 4}
	LiveGlobal     = 7
	SideEffectVar  = sideEffectInit()
)

func sideEffectInit() int {
	LiveGlobal++
	return LiveGlobal
}

var initCount int

func init() {
	initCount = 42
}

func main() {
	d := &Dog{x: LiveGlobal + initCount}
	_ = liveHelper(d)
}
`

	ir := runReachabilityDCEForTest(t, src)

	for _, want := range []string{
		"@main.main(",
		"@main.liveHelper(",
		"@main.Dog.Speak(",
		"@main.sideEffectInit(",
		"@main.init",
		`"main.LiveGlobal"`,
		`"main.SideEffectVar"`,
	} {
		if !strings.Contains(ir, want) {
			t.Errorf("expected GoIR after ReachabilityDCEPass to contain %q", want)
		}
	}

	for _, bad := range []string{
		"@main.DeadExportedHelper(",
		"@main.Dog.UnusedMethod(",
		"@main.Unboxed.Speak(",
		`"main.DeadPureGlobal"`,
	} {
		if strings.Contains(ir, bad) {
			t.Errorf("expected GoIR after ReachabilityDCEPass NOT to contain %q", bad)
		}
	}
}
