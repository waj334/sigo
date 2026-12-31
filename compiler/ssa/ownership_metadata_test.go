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

func TestOwnershipMetadataAndStructuredDiagnosticCapture(t *testing.T) {
	t.Run("InferredAndExplicitMetadata", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

type Counter struct {
	n uint32
}

// No explicit //sigo:ro — should be inferred as ro.
func (c *Counter) ReadInferred() uint32 {
	return c.n
}

// Explicit //sigo:ro.
//sigo:ro
func (c *Counter) ReadExplicit() uint32 {
	return c.n
}

// No explicit //sigo:mut — writes c.n, should be inferred as mut.
func (c *Counter) IncInferred() {
	c.n++
}

// No explicit //sigo:lifetime — returns primary, should be inferred as result 0 <- param 0.
func pickFirstInferred(primary, fallback mem.RefSlice[byte]) mem.RefSlice[byte] {
	if primary.Len() > 0 {
		return primary.Sub(0, 1)
	}
	return primary
}

// Explicit //sigo:lifetime.
//sigo:lifetime primary|fallback
func pickEitherExplicit(primary, fallback mem.RefSlice[byte]) mem.RefSlice[byte] {
	if primary.Len() > 0 {
		return primary
	}
	return fallback
}

func main() {
	var c Counter
	_ = c.ReadInferred()
	_ = c.ReadExplicit()
	c.IncInferred()
	var a [4]byte
	var b [4]byte
	_ = pickFirstInferred(mem.BorrowSlice(a[:]), mem.BorrowSlice(b[:]))
	_ = pickEitherExplicit(mem.BorrowSlice(a[:]), mem.BorrowSlice(b[:]))
}
`
		env, err := getStdlibEnv()
		if err != nil {
			t.Fatalf("getStdlibEnv: %v", err)
		}
		parsed, err := parser.ParseFile(env.fset, "meta_test.go", src, parser.ParseComments)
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
		b := NewBuilder(Config{
			NumWorkers:        1,
			Fset:              env.fset,
			Ctx:               mlirCtx,
			Sizes:             env.sizes,
			Module:            module,
			Program:           program,
			ForceEmitPackages: map[string]bool{"main": true},
			SafetyMode:        "check",
		})
		if err := b.GeneratePackages(context.Background(), program.OrderedPackages); err != nil {
			t.Fatalf("GeneratePackages: %v", err)
		}
		pipeline.SetSafetyMode(module, "check")

		cap := goir.BeginDiagnosticCapture(mlirCtx)
		res := pipeline.RunOwnershipAnalysis(module)
		diags := cap.End()
		if res.IsFailure() || len(diags) > 0 {
			t.Fatalf("RunOwnershipAnalysis failed: diags=%+v", diags)
		}

		meta, err := goir.ExtractOwnershipMetadata(module)
		if err != nil {
			t.Fatalf("ExtractOwnershipMetadata: %v", err)
		}
		bySym := map[string]goir.FuncOwnershipMetadata{}
		for _, m := range meta {
			bySym[m.Symbol] = m
		}

		checkRecv := func(sym, wantMode string, wantExplicit bool) {
			t.Helper()
			m, ok := bySym[sym]
			if !ok || m.Receiver == nil {
				t.Fatalf("missing receiver metadata for %s (entry=%+v)", sym, m)
			}
			if m.Receiver.Mode != wantMode || m.Receiver.Explicit != wantExplicit {
				t.Errorf("%s receiver = %+v, want {Mode:%q Explicit:%v}", sym, *m.Receiver, wantMode, wantExplicit)
			}
		}
		checkRecv("main.Counter.ReadInferred", "ro", false)
		checkRecv("main.Counter.ReadExplicit", "ro", true)
		checkRecv("main.Counter.IncInferred", "mut", false)

		inf := bySym["main.pickFirstInferred"]
		if inf.Lifetime == nil || inf.Lifetime.Explicit || len(inf.Lifetime.Pairs) != 1 || inf.Lifetime.Pairs[0] != (goir.LifetimePair{Result: 0, Param: 0}) {
			t.Errorf("pickFirstInferred lifetime = %+v, want inferred [{0,0}]", inf.Lifetime)
		}

		exp := bySym["main.pickEitherExplicit"]
		if exp.Lifetime == nil || !exp.Lifetime.Explicit || len(exp.Lifetime.Pairs) != 2 {
			t.Errorf("pickEitherExplicit lifetime = %+v, want explicit with 2 pairs", exp.Lifetime)
		}
	})

	t.Run("StructuredDiagnosticWithNotes", func(t *testing.T) {
		const src = `//sigo:safe
package main

import "mem"

func bad() byte {
	buf := mem.MakeSlice[byte](0, 8)
	buf.Append(1)
	hdr := buf.Ref()
	buf.Append(2)
	v := hdr.At(0)
	buf.Free()
	return v
}

func main() { _ = bad() }
`
		env, err := getStdlibEnv()
		if err != nil {
			t.Fatalf("getStdlibEnv: %v", err)
		}
		parsed, err := parser.ParseFile(env.fset, "diag_notes.go", src, parser.ParseComments)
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
		b := NewBuilder(Config{
			NumWorkers:        1,
			Fset:              env.fset,
			Ctx:               mlirCtx,
			Sizes:             env.sizes,
			Module:            module,
			Program:           program,
			ForceEmitPackages: map[string]bool{"main": true},
			SafetyMode:        "check",
		})
		if err := b.GeneratePackages(context.Background(), program.OrderedPackages); err != nil {
			t.Fatalf("GeneratePackages: %v", err)
		}
		pipeline.SetSafetyMode(module, "check")

		cap := goir.BeginDiagnosticCapture(mlirCtx)
		res := pipeline.RunOwnershipAnalysis(module)
		diags := cap.End()
		if !res.IsFailure() {
			t.Fatal("expected RunOwnershipAnalysis to fail on borrow violation")
		}
		if len(diags) == 0 {
			t.Fatal("expected captured structured diagnostics, got none")
		}
		d := diags[0]
		if d.Severity != "error" || d.File != "diag_notes.go" || d.Line != 10 {
			t.Errorf("unexpected primary diagnostic: %+v", d)
		}
		if !strings.Contains(d.Message, "cannot mutate `buf` while it has an active shared borrow") {
			t.Errorf("unexpected message: %q", d.Message)
		}
		if len(d.Notes) < 2 {
			t.Fatalf("expected 2 attached notes (borrow start + later use), got %+v", d.Notes)
		}
		if !strings.Contains(d.Notes[0].Message, "starts here") || !strings.Contains(d.Notes[1].Message, "later used here") {
			t.Errorf("unexpected notes: %+v", d.Notes)
		}
	})
}
