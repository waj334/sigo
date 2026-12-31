package ssa

import (
	"context"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"testing"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/pipeline"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// TestDebugInfoRecursiveArrayTypes verifies that GoIR debug-info attachment and
// LLVM IR translation produce valid DWARF metadata (non-null DW_TAG_array_type
// baseType and properly scoped recursive struct references) for:
//  1. Mutually recursive generic structs connected via a fixed-size array field
//     and pointer back-reference (entered from either struct or from an outer
//     wrapper struct).
//  2. Non-struct recursive pointer-to-array types (`type RecArr *[8]RecArr`).
func TestDebugInfoRecursiveArrayTypes(t *testing.T) {
	const src = `package main

type Pin interface {
	Set(bool)
}

type mockPin struct {
	on bool
}

func (p *mockPin) Set(v bool) { p.on = v }

type Group[P Pin] struct {
	count    uint32
	channels [8]Channel[P]
}

type Channel[P Pin] struct {
	group *Group[P]
	pin   P
	state uint32
}

func (g *Group[P]) Add(p P) *Channel[P] {
	ch := &g.channels[g.count]
	ch.group = g
	ch.pin = p
	g.count++
	return ch
}

func (c *Channel[P]) Set(v uint32) {
	if c == nil || c.group == nil {
		return
	}
	c.state = v
	c.pin.Set(v > 0)
}

type OuterHolder struct {
	ch  *Channel[*mockPin]
	grp *Group[*mockPin]
}

type RecArr *[8]RecArr

var (
	globalHolder OuterHolder
	globalGroup  Group[*mockPin]
	globalRecPtr RecArr
	globalRecArr [8]RecArr
)

func main() {
	var p mockPin
	ch := globalGroup.Add(&p)
	globalHolder.ch = ch
	globalHolder.grp = &globalGroup
	ch.Set(1)

	var localPtr RecArr
	var localArr [8]RecArr
	localArr[0] = localPtr
	globalRecPtr = localArr[0]
	globalRecArr = localArr
}
`

	env, err := getStdlibEnv()
	if err != nil {
		t.Fatalf("getStdlibEnv: %v", err)
	}

	parsed, err := parser.ParseFile(env.fset, "recursive_array_debuginfo.go", src, parser.ParseComments)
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
		t.Fatalf("GoIR lowering with debug info failed")
	}
	if err := pipeline.TranslateAndVerifyLLVM(module); err != nil {
		t.Fatalf("LLVM IR translation/verification failed: %v", err)
	}
}
