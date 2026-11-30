package ssa

import (
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"slices"
	"testing"

	"golang.org/x/tools/go/packages"
)

type syntheticPkgSpec struct {
	path    string
	name    string
	src     string
	imports []string
}

func buildSyntheticProgramForOrder(t *testing.T, specs []syntheticPkgSpec) *Program {
	t.Helper()

	fset := token.NewFileSet()
	prog := NewProgram(&ProgramConfig{})

	parsedFiles := make(map[string]*ast.File, len(specs))
	typesPkgs := make(map[string]*types.Package, len(specs))
	goPkgs := make(map[string]*packages.Package, len(specs))

	mapImporter := importerFunc(func(path string) (*types.Package, error) {
		if tp, ok := typesPkgs[path]; ok {
			return tp, nil
		}
		return importer.Default().Import(path)
	})

	for _, spec := range specs {
		f, err := parser.ParseFile(fset, spec.name+".go", spec.src, parser.ParseComments)
		if err != nil {
			t.Fatalf("parse %s: %v", spec.path, err)
		}
		parsedFiles[spec.path] = f

		info := &types.Info{
			Types:      make(map[ast.Expr]types.TypeAndValue),
			Defs:       make(map[*ast.Ident]types.Object),
			Uses:       make(map[*ast.Ident]types.Object),
			Implicits:  make(map[ast.Node]types.Object),
			Selections: make(map[*ast.SelectorExpr]*types.Selection),
			Scopes:     make(map[ast.Node]*types.Scope),
			Instances:  make(map[*ast.Ident]types.Instance),
		}
		conf := types.Config{Importer: mapImporter}
		tp, err := conf.Check(spec.path, fset, []*ast.File{f}, info)
		if err != nil {
			t.Fatalf("typecheck %s: %v", spec.path, err)
		}
		typesPkgs[spec.path] = tp

		if err := prog.parsePragmas(f, tp); err != nil {
			t.Fatalf("parsePragmas %s: %v", spec.path, err)
		}

		goPkgs[spec.path] = &packages.Package{
			ID:        spec.path,
			Name:      spec.name,
			PkgPath:   spec.path,
			Syntax:    []*ast.File{f},
			Types:     tp,
			TypesInfo: info,
			Fset:      fset,
			Imports:   make(map[string]*packages.Package),
		}
	}

	for _, spec := range specs {
		gp := goPkgs[spec.path]
		for _, imp := range spec.imports {
			gp.Imports[imp] = goPkgs[imp]
		}
		prog.Packages[spec.path] = gp
	}

	if err := prog.computePackageOrder(); err != nil {
		t.Fatalf("computePackageOrder: %v", err)
	}
	return prog
}

type importerFunc func(path string) (*types.Package, error)

func (f importerFunc) Import(path string) (*types.Package, error) {
	return f(path)
}

func TestComputePackageOrderRuntimeWeakOverrideAndExtern(t *testing.T) {
	specs := []syntheticPkgSpec{
		{
			path: "runtime",
			name: "runtime",
			src: `package runtime

//sigo:linkage rand weak
//sigo:export rand runtime.rand
func rand() uint64 { return 0 }

//sigo:linkage rand32 weak
//sigo:export rand32 runtime.rand32
func rand32() uint32 { return uint32(rand()) }
`,
		},
		{
			path: "time",
			name: "time",
			src: `package time

//sigo:extern runtime.nanotime
func nanotime() uint64

func Now() uint64 { return nanotime() }
`,
		},
		{
			path:    "net",
			name:    "net",
			imports: []string{"time"},
			src: `package net

import _ "time"

//sigo:extern rand32 runtime.rand32
func rand32() uint32

func init() { _ = rand32() }
`,
		},
		{
			path: "pkg.si-go.dev/chip/hal/rng",
			name: "rng",
			src: `package rng

func Init() {}
func Uint64() uint64 { return 42 }
`,
		},
		{
			path:    "pkg.si-go.dev/chip/hal",
			name:    "hal",
			imports: []string{"pkg.si-go.dev/chip/hal/rng"},
			src: `package hal

import "pkg.si-go.dev/chip/hal/rng"

func init() { rng.Init() }

//go:export rand runtime.rand
func rand() uint64 { return rng.Uint64() }
`,
		},
		{
			path:    "example.com/firmware",
			name:    "main",
			imports: []string{"net", "time", "pkg.si-go.dev/chip/hal"},
			src: `package main

import (
	_ "net"
	_ "time"
	_ "pkg.si-go.dev/chip/hal"
)

//sigo:export nanotime runtime.nanotime
func nanotime() uint64 { return 1 }

func main() {}
`,
		},
	}

	prog := buildSyntheticProgramForOrder(t, specs)

	got := make([]string, 0, len(prog.OrderedPackages))
	for _, pkg := range prog.OrderedPackages {
		got = append(got, pkg.PkgPath)
	}

	idx := func(pkgPath string) int {
		i := slices.Index(got, pkgPath)
		if i < 0 {
			t.Fatalf("package %q missing from OrderedPackages %v", pkgPath, got)
		}
		return i
	}

	if idx("runtime") != 0 {
		t.Errorf("expected runtime first, got order %v", got)
	}
	if idx("pkg.si-go.dev/chip/hal/rng") >= idx("pkg.si-go.dev/chip/hal") {
		t.Errorf("expected hal/rng before hal, got order %v", got)
	}
	if idx("pkg.si-go.dev/chip/hal") >= idx("net") {
		t.Errorf("expected hal (providing runtime.rand) before net, got order %v", got)
	}
	if idx("time") >= idx("net") {
		t.Errorf("expected time before net, got order %v", got)
	}
	if idx("net") >= idx("example.com/firmware") {
		t.Errorf("expected net before main, got order %v", got)
	}
	if idx("time") >= idx("example.com/firmware") {
		t.Errorf("expected time before main (even when main exports runtime.nanotime), got order %v", got)
	}
}
