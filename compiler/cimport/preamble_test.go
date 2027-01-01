package cimport

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
)

func TestExtractPackagePreambleAndFormatCLineDirective(t *testing.T) {
	winPath := `C:\Users\15126\Downloads\sigo-dev\src\fmt\format.go`
	got := FormatCLineDirective(4, winPath)
	want := "#line 4 \"C:\\\\Users\\\\15126\\\\Downloads\\\\sigo-dev\\\\src\\\\fmt\\\\format.go\"\n"
	if got != want {
		t.Fatalf("FormatCLineDirective = %q, want %q", got, want)
	}

	dir := t.TempDir()
	fset := token.NewFileSet()
	src1 := `package demo

/*
#cgo CFLAGS: -I${SRCDIR}/inc -DENABLE_X=1
#cgo arm CFLAGS: -DARM_ONLY=1
#cgo riscv CFLAGS: -DRISCV_ONLY=1
#cgo LDFLAGS: -L${SRCDIR}/lib -lfoo
#include <stdint.h>
static int helper(int x) { return x + 1; }
*/
import "C"

func A() { _ = C.helper(1) }
`
	src2 := `package demo

import (
	// #cgo LDFLAGS: -lbar
	// extern int other(void);
	"C"
)

func B() { _ = C.other() }
`
	f1, err := parser.ParseFile(fset, filepath.Join(dir, "a.go"), src1, parser.ParseComments)
	if err != nil {
		t.Fatal(err)
	}
	f2, err := parser.ParseFile(fset, filepath.Join(dir, "b.go"), src2, parser.ParseComments)
	if err != nil {
		t.Fatal(err)
	}

	unit := ExtractPackagePreamble([]*ast.File{f1, f2}, fset, dir, []string{"baremetal", "arm"})
	if !unit.HasImportC {
		t.Fatal("expected HasImportC == true")
	}
	if !slices.Contains(unit.CFlags, "-I"+dir+"/inc") || !slices.Contains(unit.CFlags, "-DARM_ONLY=1") {
		t.Fatalf("unexpected CFlags: %v", unit.CFlags)
	}
	if slices.Contains(unit.CFlags, "-DRISCV_ONLY=1") {
		t.Fatalf("riscv-only flag should not match arm tags: %v", unit.CFlags)
	}
	if !slices.Contains(unit.LDFlags, "-lfoo") || !slices.Contains(unit.LDFlags, "-lbar") {
		t.Fatalf("unexpected LDFlags: %v", unit.LDFlags)
	}
	if strings.Contains(unit.CSource, "#cgo") {
		t.Fatalf("CSource still contains #cgo directive:\n%s", unit.CSource)
	}
	if !strings.Contains(unit.CSource, "static int helper(int x)") || !strings.Contains(unit.CSource, "extern int other(void);") {
		t.Fatalf("CSource missing expected preamble declarations:\n%s", unit.CSource)
	}
}

func TestImportPreambleFullCGoParity(t *testing.T) {
	clangBin := filepath.Join("..", "..", "bin", "clang")
	if _, err := os.Stat(clangBin); err != nil {
		var lookErr error
		clangBin, lookErr = exec.LookPath("clang")
		if lookErr != nil {
			t.Skip("clang not found")
		}
	}

	dir := t.TempDir()
	hdr := `#ifndef MYHDR_H
#define MYHDR_H
#include <stdint.h>
#define MY_MAGIC 0x2A
enum my_err { MY_OK = 0, MY_FAIL = -1 };
struct __attribute__((packed)) hdr_pkt {
	uint8_t type;
	uint8_t flags : 3;
	uint8_t prio  : 5;
	volatile uint32_t reg;
};
extern volatile uint32_t global_ticks;
int hdr_fn(struct hdr_pkt *p);
#endif
`
	if err := os.WriteFile(filepath.Join(dir, "myhdr.h"), []byte(hdr), 0o644); err != nil {
		t.Fatal(err)
	}

	preamble := FormatCLineDirective(10, filepath.Join(dir, "demo.go")) + `
#include "myhdr.h"
static int local_helper(int x) { return x * 3; }
`
	imp := NewImporter(Config{
		ClangPath:   clangBin,
		TargetFlags: []string{"--target=thumbv7em-none-eabihf", "-mthumb", "-mcpu=cortex-m7"},
		PointerSize: 4,
	})
	tp, ip, err := imp.ImportPreamble("example.com/demo$C", "C", preamble, dir, nil)
	if err != nil {
		t.Fatalf("ImportPreamble: %v", err)
	}
	if !tp.IsCPackage() || !ip.IsCGoPreamble {
		t.Fatalf("expected C package and IsCGoPreamble")
	}

	// 1. Header struct, macro, enum, and global variable exposed.
	for _, sym := range []string{"hdr_pkt", "struct_hdr_pkt", "MY_MAGIC", "MY_OK", "MY_FAIL", "global_ticks", "hdr_fn", "sizeof_hdr_pkt", "sizeof_struct_hdr_pkt"} {
		if obj := tp.Scope().Lookup(sym); obj == nil {
			t.Errorf("missing expected C symbol %q", sym)
		}
	}

	// 2. Preamble static function is exported with package-scoped __sigo_cinline_ LinkName.
	helperObj := tp.Scope().Lookup("local_helper")
	if helperObj == nil {
		t.Fatal("missing preamble static function local_helper")
	}
	if !helperObj.Exported() {
		t.Fatal("expected preamble static function local_helper to be exported")
	}
	helperMeta := types.GetCObjectMeta(helperObj)
	if helperMeta == nil || !helperMeta.IsInline || !strings.HasPrefix(helperMeta.LinkName, "__sigo_cinline_"+ip.PkgHash+"_local_helper") {
		t.Fatalf("unexpected local_helper meta: %+v", helperMeta)
	}

	// 3. Upstream CGo primitive aliases & conversion helpers present.
	for _, sym := range []string{"int", "uint", "char", "uchar", "ulonglong", "size_t", "void", "CString", "CBytes", "GoString", "GoStringN", "GoBytes"} {
		if obj := tp.Scope().Lookup(sym); obj == nil {
			t.Errorf("missing upstream CGo symbol C.%s", sym)
		}
	}
	if m := types.GetCObjectMeta(tp.Scope().Lookup("CString")); m == nil || m.CGoHelper != "CString" {
		t.Fatalf("unexpected CString CGoHelper meta: %+v", m)
	}
}
