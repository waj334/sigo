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

// TestUnusedGlobalInitializersDropped verifies that GlobalInitializerPass
// removes package-level variables that nothing reads and whose initializers
// have no side effects, instead of emitting constructors for them, and that
// it keeps every variable that is read or whose initializer could panic or
// write other state. Package unicode depends on this: without it, all of its
// ~530 RangeTable constructors are linked into every program that imports it.
func TestUnusedGlobalInitializersDropped(t *testing.T) {
	const src = `package main

type Range struct{ Lo, Hi uint16 }

type Table struct{ R []Range }

var (
	// Read by main, through a pointer to a table built from a slice literal.
	_usedTable = &Table{R: []Range{{1, 2}, {3, 4}}}
	UsedTable  = _usedTable

	// Unread: a chain of tables, and a map literal holding them.
	_unusedTable = &Table{R: []Range{{5, 6}}}
	UnusedTable  = _unusedTable
	UnusedMap    = map[string]*Table{"a": UnusedTable, "b": UsedTable}

	// Unread, but these initializers have side effects.
	n              = 3
	UnusedDynamic  = make([]Range, n)             // runtime length: can panic
	UnusedIfaceMap = map[any]int{"k": 1}          // hashing an interface key can panic
	UnusedCall     = sideEffect()                 // calls a function
)

var counter int

func sideEffect() int {
	counter++
	return counter
}

func main() {
	if counter > 0 {
		n = 4
	}
	println(len(UsedTable.R))
}
`

	ir := lowerProgramForTest(t, src)

	// The used tables are built as static data, so they have no
	// constructors: the variables themselves are kept.
	for _, want := range []string{
		"@main._usedTable(",
		"@main.UsedTable(",
		"main.UnusedDynamic_ctor",
		"main.UnusedIfaceMap_ctor",
		"main.UnusedCall_ctor",
	} {
		if !strings.Contains(ir, want) {
			t.Errorf("expected lowered module to contain %q", want)
		}
	}
	for _, bad := range []string{
		"main._unusedTable",
		"main.UnusedTable",
		"main.UnusedMap",
	} {
		if strings.Contains(ir, bad) {
			t.Errorf("expected lowered module NOT to contain %q", bad)
		}
	}
}

// lowerProgramForTest builds a single-file main package through the GoIR
// pipeline and returns the lowered module as text.
func lowerProgramForTest(t *testing.T, src string) string {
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
	return module.Operation().String()
}
