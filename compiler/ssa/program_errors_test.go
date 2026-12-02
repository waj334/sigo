package ssa

import (
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/tools/go/packages"
)

func TestAddPackageReportsLeafDependencyErrorFirst(t *testing.T) {
	prog := NewProgram(&ProgramConfig{})

	leaf := &packages.Package{
		ID:      "golang.org/x/exp/constraints",
		PkgPath: "golang.org/x/exp/constraints",
		Errors: []packages.Error{
			{
				Pos: "constraints.go:3:8",
				Msg: "pkg.si-go.dev/drivers@v0.0.0-00010101000000-000000000000: invalid version: unknown revision 000000000000",
			},
		},
	}

	midA := &packages.Package{
		ID:      "pkg.si-go.dev/drivers/core/primitives",
		PkgPath: "pkg.si-go.dev/drivers/core/primitives",
		Imports: map[string]*packages.Package{
			leaf.PkgPath: leaf,
		},
		Errors: []packages.Error{
			{
				Pos: "constraints.go:6:2",
				Msg: "undeclared name: constraints",
			},
		},
	}

	// Second diamond importer of the same broken leaf package: its cascading
	// errors must also be suppressed even though leaf was already visited.
	midB := &packages.Package{
		ID:      "pkg.si-go.dev/drivers/core/primitives/color",
		PkgPath: "pkg.si-go.dev/drivers/core/primitives/color",
		Imports: map[string]*packages.Package{
			leaf.PkgPath: leaf,
		},
		Errors: []packages.Error{
			{
				Pos: "color.go:10:8",
				Msg: "could not import golang.org/x/exp/constraints (invalid package name: \"\")",
			},
		},
	}

	root := &packages.Package{
		ID:      "example.com/app",
		PkgPath: "example.com/app",
		Imports: map[string]*packages.Package{
			midA.PkgPath: midA,
			midB.PkgPath: midB,
		},
		Errors: []packages.Error{
			{
				Pos: "main.go:121:29",
				Msg: "cannot satisfy primitives.UnitType (empty type set)",
			},
		},
	}

	err := prog.AddPackage(root)
	if err == nil {
		t.Fatal("expected AddPackage to return an error, got nil")
	}

	got := err.Error()
	if !strings.Contains(got, "unknown revision 000000000000") {
		t.Fatalf("expected root dependency error in %q", got)
	}
	if strings.Count(got, "unknown revision 000000000000") != 1 {
		t.Fatalf("expected leaf error to be reported once, got %q", got)
	}
	for _, cascading := range []string{"empty type set", "undeclared name: constraints", "could not import golang.org/x/exp/constraints"} {
		if strings.Contains(got, cascading) {
			t.Fatalf("expected cascading importer error %q to be suppressed, got %q", cascading, got)
		}
	}
}

func TestAddPackageHandlesImportCycleWithErrors(t *testing.T) {
	prog := NewProgram(&ProgramConfig{})

	pkgA := &packages.Package{
		ID:      "example.com/a",
		PkgPath: "example.com/a",
		Imports: map[string]*packages.Package{},
		Errors: []packages.Error{
			{
				Pos: "a.go:3:8",
				Msg: "import cycle not allowed",
			},
		},
	}
	pkgB := &packages.Package{
		ID:      "example.com/b",
		PkgPath: "example.com/b",
		Imports: map[string]*packages.Package{
			pkgA.PkgPath: pkgA,
		},
	}
	pkgA.Imports[pkgB.PkgPath] = pkgB

	err := prog.AddPackage(pkgA)
	if err == nil {
		t.Fatal("expected AddPackage to return cycle error, got nil")
	}
	if !strings.Contains(err.Error(), "import cycle not allowed") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestResolveTargetArtifactsAndMainUnderGoWork(t *testing.T) {
	tmp := t.TempDir()
	chipDir := filepath.Join(tmp, "chip")
	driversDir := filepath.Join(tmp, "drivers")
	appDir := filepath.Join(tmp, "app")

	fset := token.NewFileSet()
	appSyntax, err := parser.ParseFile(fset, filepath.Join(appDir, "main.go"), "package main\nfunc main() {}\n", 0)
	if err != nil {
		t.Fatal(err)
	}
	drvSyntax, err := parser.ParseFile(fset, filepath.Join(driversDir, "drv.go"), "package drv\nfunc main() {}\n", 0)
	if err != nil {
		t.Fatal(err)
	}

	chipPkg := &packages.Package{
		ID:      "pkg.si-go.dev/chip/stm32",
		Name:    "stm32",
		PkgPath: "pkg.si-go.dev/chip/stm32",
		Dir:     filepath.Join(chipDir, "stm32"),
		Module: &packages.Module{
			Path: "pkg.si-go.dev/chip",
			Main: true,
			Dir:  chipDir,
		},
	}
	drvPkg := &packages.Package{
		ID:      "pkg.si-go.dev/drivers/drv",
		Name:    "drv",
		PkgPath: "pkg.si-go.dev/drivers/drv",
		Dir:     driversDir,
		Syntax:  []*ast.File{drvSyntax},
		Types:   types.NewPackage("pkg.si-go.dev/drivers/drv", "drv"),
		Module: &packages.Module{
			Path: "pkg.si-go.dev/drivers",
			Main: true,
			Dir:  driversDir,
		},
	}
	appPkg := &packages.Package{
		ID:      "example.com/app",
		Name:    "main",
		PkgPath: "example.com/app",
		Dir:     appDir,
		Syntax:  []*ast.File{appSyntax},
		Types:   types.NewPackage("example.com/app", "main"),
		Module: &packages.Module{
			Path: "example.com/app",
			Main: true,
			Dir:  appDir,
		},
	}

	appLinker := filepath.Join(appDir, "target.ld")
	chipLinker := filepath.Join(chipDir, "stm32", "linker_stm32h747xi.ld")
	appTargetCfg := filepath.Join(appDir, "target.yaml")
	chipTargetCfg := filepath.Join(chipDir, "stm32", "target_stm32h747xi.yaml")

	// Repeat across multiple iterations to ensure Go map iteration order over
	// p.Packages never selects chip/drivers instead of app.
	for i := range 25 {
		prog := NewProgram(&ProgramConfig{
			CpuName:    "stm32h747xi",
			ModuleRoot: appDir,
		})
		prog.Packages[chipPkg.PkgPath] = chipPkg
		prog.Packages[drvPkg.PkgPath] = drvPkg
		prog.Packages[appPkg.PkgPath] = appPkg
		prog.Files[".ld"] = []string{chipLinker, appLinker}
		prog.Files[".yaml"] = []string{chipTargetCfg, appTargetCfg}

		prog.resolveTargetArtifactsAndMain([]*packages.Package{appPkg})

		if prog.LinkerScript != appLinker {
			t.Fatalf("iter %d: LinkerScript = %q, want %q", i, prog.LinkerScript, appLinker)
		}
		if prog.TargetConfig != appTargetCfg {
			t.Fatalf("iter %d: TargetConfig = %q, want %q", i, prog.TargetConfig, appTargetCfg)
		}
		if prog.MainFunc != "example.com/app.main" {
			t.Fatalf("iter %d: MainFunc = %q, want %q", i, prog.MainFunc, "example.com/app.main")
		}
	}
}
