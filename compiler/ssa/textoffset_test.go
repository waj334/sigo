package ssa

import (
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
	"testing"
)

func parsePragmaTestPkg(t *testing.T, prog *Program, pkgPath, pkgName, src string) *Package {
	t.Helper()
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "board.go", src, parser.ParseComments)
	if err != nil {
		t.Fatalf("ParseFile(%s): %v", pkgPath, err)
	}
	tp := types.NewPackage(pkgPath, pkgName)
	if err := prog.parsePragmas(f, tp); err != nil {
		t.Fatalf("parsePragmas(%s): %v", pkgPath, err)
	}
	return &Package{
		ID:      pkgPath,
		Name:    pkgName,
		PkgPath: pkgPath,
		Syntax:  []*ast.File{f},
		Types:   tp,
	}
}

func TestTextOffsetPragmaAndNoBootloaderTag(t *testing.T) {
	const boardBaseSrc = `//sigo:textoffset 0x26000

package baseboard
`
	const boardDerivedSrc = `//sigo:textoffset 0x27000

package xiaonrf52840
`
	const mainNoPragmaSrc = `package main

func main() {}
`
	const mainOverrideSrc = `//sigo:textoffset 0x1000

package main

func main() {}
`

	// 1. Default build (without no_bootloader): board pragma applies, and topological dependent wins.
	prog := NewProgram(&ProgramConfig{Tags: []string{"nrf52840"}})
	pBase := parsePragmaTestPkg(t, prog, "example.com/board/base", "baseboard", boardBaseSrc)
	pDerived := parsePragmaTestPkg(t, prog, "example.com/board/xiao", "xiaonrf52840", boardDerivedSrc)
	pMain := parsePragmaTestPkg(t, prog, "example.com/app", "main", mainNoPragmaSrc)
	prog.OrderedPackages = []*Package{pBase, pDerived, pMain}

	off, ok := prog.TextOffset()
	if !ok || off != 0x27000 {
		t.Fatalf("default build TextOffset() = (0x%x, %v), want (0x27000, true)", off, ok)
	}

	// 2. Build with NoBootloader: true (--no-bootloader / bootloader: false): pragmas are ignored -> links at 0x0.
	progNoBLFlag := NewProgram(&ProgramConfig{Tags: []string{"nrf52840"}, NoBootloader: true})
	pBaseFlag := parsePragmaTestPkg(t, progNoBLFlag, "example.com/board/base", "baseboard", boardBaseSrc)
	pMainFlag := parsePragmaTestPkg(t, progNoBLFlag, "example.com/app", "main", mainOverrideSrc)
	progNoBLFlag.OrderedPackages = []*Package{pBaseFlag, pMainFlag}

	if offFlag, okFlag := progNoBLFlag.TextOffset(); okFlag || offFlag != 0 {
		t.Fatalf("NoBootloader=true TextOffset() = (0x%x, %v), want (0, false)", offFlag, okFlag)
	}

	// 3. Build with "no_bootloader" tag: pragmas are also ignored -> links at 0x0.
	progNoBL := NewProgram(&ProgramConfig{Tags: []string{"nrf52840", "no_bootloader"}})
	pBase2 := parsePragmaTestPkg(t, progNoBL, "example.com/board/base", "baseboard", boardBaseSrc)
	pDerived2 := parsePragmaTestPkg(t, progNoBL, "example.com/board/xiao", "xiaonrf52840", boardDerivedSrc)
	pMain2 := parsePragmaTestPkg(t, progNoBL, "example.com/app", "main", mainNoPragmaSrc)
	progNoBL.OrderedPackages = []*Package{pBase2, pDerived2, pMain2}

	if off2, ok2 := progNoBL.TextOffset(); ok2 || off2 != 0 {
		t.Fatalf("no_bootloader TextOffset() = (0x%x, %v), want (0, false)", off2, ok2)
	}

	// 4. Explicit //sigo:textoffset in package main overrides board pragma when bootloader is enabled.
	progMain := NewProgram(&ProgramConfig{Tags: []string{"nrf52840"}})
	pDerived3 := parsePragmaTestPkg(t, progMain, "example.com/board/xiao", "xiaonrf52840", boardDerivedSrc)
	pMain3 := parsePragmaTestPkg(t, progMain, "example.com/app", "main", mainOverrideSrc)
	progMain.OrderedPackages = []*Package{pDerived3, pMain3}

	if off3, ok3 := progMain.TextOffset(); !ok3 || off3 != 0x1000 {
		t.Fatalf("main override TextOffset() = (0x%x, %v), want (0x1000, true)", off3, ok3)
	}
}
