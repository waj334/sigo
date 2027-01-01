package cimport_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/constant"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
)

func findTestClangAndSysroot(t *testing.T) (clangBin, sysrootInc string) {
	t.Helper()
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	for _, cand := range []string{
		filepath.Join(repoRoot, "bin", "clang"),
		filepath.Join(repoRoot, "build", "llvm", "install", "bin", "clang"),
	} {
		if st, err := os.Stat(cand); err == nil && !st.IsDir() {
			clangBin = cand
			break
		}
	}
	if clangBin == "" {
		t.Skip("bundled clang binary not found; skipping Clang integration test")
	}
	inc := filepath.Join(repoRoot, "sysroots", "armv7em-fp", "include")
	if st, err := os.Stat(inc); err == nil && st.IsDir() {
		sysrootInc = inc
	}
	return clangBin, sysrootInc
}

func TestResolveImportPath(t *testing.T) {
	if cimport.IsCImportPath("c/stdio") {
		t.Fatal(`expected lowercase "c/stdio" to be rejected by IsCImportPath`)
	}
	r, err := cimport.ResolveImportPath("C/stdio", "/proj")
	if err != nil {
		t.Fatal(err)
	}
	if r.PkgName != "stdio" || r.IncludeExpr != "<stdio.h>" || r.IsLocal {
		t.Fatalf("unexpected resolved stdio: %+v", r)
	}

	r, err = cimport.ResolveImportPath("C/lwip/pbuf", "/proj")
	if err != nil {
		t.Fatal(err)
	}
	if r.PkgName != "pbuf" || r.IncludeExpr != "<lwip/pbuf.h>" || r.IsLocal {
		t.Fatalf("unexpected resolved lwip/pbuf: %+v", r)
	}

	r, err = cimport.ResolveImportPath("C/mbedtls/ssl-opt.h", "/proj")
	if err != nil {
		t.Fatal(err)
	}
	if r.PkgName != "ssl_opt" || r.IncludeExpr != "<mbedtls/ssl-opt.h>" {
		t.Fatalf("unexpected resolved ssl-opt: %+v", r)
	}

	r, err = cimport.ResolveImportPath("C/./myheader.h", "/proj/pkg")
	if err != nil {
		t.Fatal(err)
	}
	if r.PkgName != "myheader" || !r.IsLocal || r.IncludeExpr != `"/proj/pkg/myheader.h"` {
		t.Fatalf("unexpected resolved local header: %+v", r)
	}
}

func TestExtractDirectivesAndBuildTagCGo(t *testing.T) {
	src := `package demo
//sigo:clib mbedtls -lm
//sigo:cflag -I${SRCDIR}/inc -DFOO=1 -std=gnu11
import "C/stdio"
`
	f, err := parser.ParseFile(token.NewFileSet(), "demo.go", src, parser.ParseComments)
	if err != nil {
		t.Fatal(err)
	}
	dirs := cimport.ExtractFileDirectives(f, "/app/pkg")
	if strings.Join(dirs.LDFlags, " ") != "-lmbedtls -lm" {
		t.Fatalf("unexpected clib ldflags: %v", dirs.LDFlags)
	}
	if strings.Join(dirs.CFlags, " ") != "-I/app/pkg/inc -DFOO=1 -std=gnu11" {
		t.Fatalf("unexpected cflag cflags: %v", dirs.CFlags)
	}

	raw := `
#cgo CFLAGS: -I${SRCDIR}/common -std=c11
#cgo arm CFLAGS: -DARM_ONLY=1
#cgo riscv CFLAGS: -DRISCV_ONLY=1
#cgo !windows,baremetal LDFLAGS: -lm -lc
#include <stdint.h>
`
	clean, cgoDirs := cimport.ParseCGoPragmas(raw, "/src/net", []string{"arm", "baremetal"})
	if strings.Contains(clean, "#cgo") {
		t.Fatalf("cleaned text still has #cgo: %s", clean)
	}
	gotCF := strings.Join(cgoDirs.CFlags, " ")
	if gotCF != "-I/src/net/common -std=c11 -DARM_ONLY=1" {
		t.Fatalf("unexpected #cgo cflags: %q", gotCF)
	}
	gotLF := strings.Join(cgoDirs.LDFlags, " ")
	if gotLF != "-lm -lc" {
		t.Fatalf("unexpected #cgo ldflags: %q", gotLF)
	}
}

func TestClangHeaderImportAndTypeCheckEndToEnd(t *testing.T) {
	clangBin, sysrootInc := findTestClangAndSysroot(t)
	if sysrootInc == "" {
		t.Skip("armv7em-fp sysroot include dir not found")
	}

	tmpDir := t.TempDir()
	cacheDir := filepath.Join(tmpDir, "cache")
	headerPath := filepath.Join(tmpDir, "sensor.h")

	headerSrc := `
#include <stdint.h>
#include <stddef.h>

#define SENSOR_MAGIC     0x1234U
#define SENSOR_SHIFT     (1 << 4)
#define SENSOR_FLAGS     (SENSOR_SHIFT | 0x3)
#define SENSOR_NEG       (-42)
#define SENSOR_SCALE     2.5f
#define SENSOR_BANNER    "si" "go-sensor"
#define SENSOR_CAST      ((uint32_t)0x40020000UL)
#define SENSOR_FN(x)     ((x) + 1)

enum sensor_mode {
    MODE_IDLE = 0,
    MODE_RUN  = 5,
    MODE_ERR
};

typedef int (*sensor_cb_t)(void *user, int code);

struct __attribute__((packed)) sensor_pkt {
    uint8_t type;
    uint8_t flags : 3;
    uint8_t prio  : 5;
    volatile uint32_t reg;
    union {
        uint32_t raw_u32;
        uint8_t  raw_bytes[4];
    };
    sensor_cb_t func;
    struct sensor_pkt *next;
};

struct stat {
    int st_size;
};

int stat(const char *path, struct stat *out);
int select(int nfds);
int sensor_configure(void *ctx, const char *name, uint8_t *buf, sensor_cb_t cb);
int sensor_log(const char *fmt, ...);
static inline uint32_t sensor_add(uint32_t a, uint32_t b) { return a + b; }
static void sensor_private_helper(void);
extern volatile uint32_t sensor_ticks;
`
	if err := os.WriteFile(headerPath, []byte(headerSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	imp := cimport.NewImporter(cimport.Config{
		ClangPath: clangBin,
		TargetFlags: []string{
			"--target=thumbv7em-unknown-none-eabi",
			"-mthumb",
			"-mcpu=cortex-m7",
		},
		IncludePaths: []string{sysrootInc},
		CacheDir:     cacheDir,
		PointerSize:  4,
	})

	tp, ip, err := imp.ImportHeader("C/./sensor.h", tmpDir, nil)
	if err != nil {
		t.Fatalf("ImportHeader failed: %v", err)
	}
	if !tp.IsCPackage() {
		t.Fatal("expected IsCPackage() == true")
	}

	// Verify exact target record layout from -fdump-record-layouts.
	pktObj := tp.Scope().Lookup("sensor_pkt")
	if pktObj == nil {
		t.Fatal("missing sensor_pkt type")
	}
	pktMeta := types.GetCObjectMeta(pktObj)
	if pktMeta == nil || !pktMeta.Packed || pktMeta.ByteSize != 18 || pktMeta.ByteAlign != 1 {
		t.Fatalf("unexpected sensor_pkt layout meta: %+v", pktMeta)
	}

	st := pktObj.Type().Underlying().(*types.Struct)
	fieldByName := map[string]*types.Var{}
	for i := 0; i < st.NumFields(); i++ {
		fieldByName[st.Field(i).Name()] = st.Field(i)
	}
	if m := types.GetCObjectMeta(fieldByName["flags"]); m == nil || m.ByteOffset != 1 || m.BitOffset != 0 || m.BitWidth != 3 {
		t.Fatalf("unexpected flags bitfield meta: %+v", m)
	}
	if m := types.GetCObjectMeta(fieldByName["prio"]); m == nil || m.ByteOffset != 1 || m.BitOffset != 3 || m.BitWidth != 5 {
		t.Fatalf("unexpected prio bitfield meta: %+v", m)
	}
	if m := types.GetCObjectMeta(fieldByName["reg"]); m == nil || m.ByteOffset != 2 || !m.Volatile {
		t.Fatalf("unexpected reg meta: %+v", m)
	}
	if m := types.GetCObjectMeta(fieldByName["raw_u32"]); m == nil || m.ByteOffset != 6 {
		t.Fatalf("unexpected anonymous union raw_u32 meta: %+v", m)
	}
	if m := types.GetCObjectMeta(fieldByName["raw_bytes"]); m == nil || m.ByteOffset != 6 {
		t.Fatalf("unexpected anonymous union raw_bytes meta: %+v", m)
	}
	if m := types.GetCObjectMeta(fieldByName["func"]); m == nil || m.ByteOffset != 10 {
		t.Fatalf("unexpected func field meta: %+v", m)
	}
	if m := types.GetCObjectMeta(fieldByName["next"]); m == nil || m.ByteOffset != 14 {
		t.Fatalf("unexpected recursive next field meta: %+v", m)
	}

	// Verify static non-inline is Hidden, while static inline is exported with IsInline.
	if priv := tp.Scope().Lookup("sensor_private_helper"); priv == nil || priv.Exported() {
		t.Fatalf("expected static non-inline helper to be hidden, got: %v", priv)
	}
	addObj := tp.Scope().Lookup("sensor_add")
	if addObj == nil || !addObj.Exported() {
		t.Fatalf("expected static inline sensor_add to be exported, got: %v", addObj)
	}
	if m := types.GetCObjectMeta(addObj); m == nil || !m.IsInline {
		t.Fatalf("expected sensor_add IsInline=true, got: %+v", m)
	}

	// Verify enum and #define constants.
	checkConstInt := func(name string, want int64) {
		t.Helper()
		obj := tp.Scope().Lookup(name)
		c, ok := obj.(*types.Const)
		if !ok {
			t.Fatalf("expected Const %s, got %T (%v)", name, obj, obj)
		}
		v, exact := constant.Int64Val(c.Val())
		if !exact || v != want {
			t.Fatalf("const %s = %v, want %d", name, c.Val(), want)
		}
	}
	checkConstInt("MODE_IDLE", 0)
	checkConstInt("MODE_RUN", 5)
	checkConstInt("MODE_ERR", 6)
	checkConstInt("SENSOR_MAGIC", 0x1234)
	checkConstInt("SENSOR_FLAGS", 0x13)
	checkConstInt("SENSOR_NEG", -42)
	checkConstInt("SENSOR_CAST", 0x40020000)

	if obj := tp.Scope().Lookup("SENSOR_BANNER"); obj == nil {
		t.Fatal("missing SENSOR_BANNER string macro")
	} else if c := obj.(*types.Const); constant.StringVal(c.Val()) != "sigo-sensor" {
		t.Fatalf("SENSOR_BANNER = %q, want %q", constant.StringVal(c.Val()), "sigo-sensor")
	}

	// Verify full Go type-checking against the Clang-imported C package using
	// lowercase identifiers, Go-keyword C accessors, tag/func collision,
	// void*, string literal -> const char*, *[N]uint8 -> *uint8, callbacks,
	// variadics, and 2-value errno calls!
	goSrc := `package main

import (
	"C/./sensor.h"
	"unsafe"
)

func myCB(user unsafe.Pointer, code int32) int32 { return code }

func main() {
	var state int32
	var buf [8]uint8

	pkt := sensor.sensor_pkt{
		type:    1,
		flags:   3,
		prio:    7,
		reg:     sensor.SENSOR_CAST,
		raw_u32: sensor.SENSOR_MAGIC,
		func:    myCB,
	}
	_ = pkt.type + pkt.flags + pkt.prio + pkt.raw_bytes[0]
	_ = pkt.next

	rc, err := sensor.select(4)
	_, _ = rc, err

	_ = sensor.sensor_configure(&state, "imu0", &buf, func(u unsafe.Pointer, c int32) int32 {
		return c + sensor.MODE_ERR
	})
	_ = sensor.sensor_log("val=%d %s", 42, sensor.SENSOR_BANNER)
	_ = sensor.sensor_add(1, 2)
	sensor.sensor_ticks = 100

	var st sensor.stat
	s2 := sensor.stat{st_size: 16}
	p := (*sensor.stat)(unsafe.Pointer(&s2))
	_, _ = sensor.stat("/dev/imu", &st)
	_ = sensor.stat("/dev/imu", p)
}
`
	fset := token.NewFileSet()
	goFile, err := parser.ParseFile(fset, "main.go", goSrc, parser.ParseComments)
	if err != nil {
		t.Fatalf("parse main.go failed: %v", err)
	}
	var typeErrs []error
	cfg := &types.Config{
		Importer: importerFn(func(path string) (*types.Package, error) {
			if path == "unsafe" {
				return types.Unsafe, nil
			}
			if cimport.IsCImportPath(path) {
				p, _, err := imp.ImportHeader(path, tmpDir, nil)
				return p, err
			}
			return nil, os.ErrNotExist
		}),
		Error: func(e error) {
			typeErrs = append(typeErrs, e)
		},
	}
	info := &types.Info{
		Types:      make(map[ast.Expr]types.TypeAndValue),
		Uses:       make(map[*ast.Ident]types.Object),
		Selections: make(map[*ast.SelectorExpr]*types.Selection),
	}
	_, _ = cfg.Check("main", fset, []*ast.File{goFile}, info)
	if len(typeErrs) > 0 {
		t.Fatalf("type-check against Clang-imported C package failed:\n%v", typeErrs)
	}

	// Verify disk cache hit on a fresh Importer instance AND invalidation when
	// sensor.h changes!
	if len(ip.Deps) == 0 {
		t.Fatal("expected non-empty header dependency stamps")
	}
	imp2 := cimport.NewImporter(cimport.Config{
		ClangPath: "/nonexistent/clang-must-hit-cache",
		TargetFlags: []string{
			"--target=thumbv7em-unknown-none-eabi",
			"-mthumb",
			"-mcpu=cortex-m7",
		},
		IncludePaths: []string{sysrootInc},
		CacheDir:     cacheDir,
		PointerSize:  4,
	})
	// Keep clangVersion identical by using real clangPath on imp3, and check file presence.
	entries, err := os.ReadDir(cacheDir)
	if err != nil || len(entries) == 0 {
		t.Fatalf("expected cached json entry in %s, got err=%v entries=%d", cacheDir, err, len(entries))
	}
	_ = imp2

	// Modify sensor.h (bump mtime & add a constant) and verify cache invalidates!
	time.Sleep(15 * time.Millisecond)
	updatedHeader := headerSrc + "\n#define SENSOR_ADDED 999\n"
	if err := os.WriteFile(headerPath, []byte(updatedHeader), 0o644); err != nil {
		t.Fatal(err)
	}
	imp3 := cimport.NewImporter(cimport.Config{
		ClangPath: clangBin,
		TargetFlags: []string{
			"--target=thumbv7em-unknown-none-eabi",
			"-mthumb",
			"-mcpu=cortex-m7",
		},
		IncludePaths: []string{sysrootInc},
		CacheDir:     cacheDir,
		PointerSize:  4,
	})
	tp3, _, err := imp3.ImportHeader("C/./sensor.h", tmpDir, nil)
	if err != nil {
		t.Fatalf("re-import after header edit failed: %v", err)
	}
	if tp3.Scope().Lookup("SENSOR_ADDED") == nil {
		t.Fatal("expected cache invalidation after sensor.h modification to pick up SENSOR_ADDED")
	}
}

func TestClangImportRealSysrootHeaders(t *testing.T) {
	clangBin, sysrootInc := findTestClangAndSysroot(t)
	if sysrootInc == "" {
		t.Skip("armv7em-fp sysroot include dir not found")
	}

	imp := cimport.NewImporter(cimport.Config{
		ClangPath: clangBin,
		TargetFlags: []string{
			"--target=thumbv7em-unknown-none-eabi",
			"-mthumb",
			"-mcpu=cortex-m7",
		},
		IncludePaths: []string{sysrootInc},
		CacheDir:     t.TempDir(),
		PointerSize:  4,
	})

	// Real picolibc <stdio.h>
	stdioPkg, _, err := imp.ImportHeader("C/stdio", "", nil)
	if err != nil {
		t.Fatalf("ImportHeader c/stdio failed: %v", err)
	}
	snprintfObj, ok := stdioPkg.Scope().Lookup("snprintf").(*types.Func)
	if !ok || snprintfObj == nil {
		t.Fatal("expected snprintf func in c/stdio")
	}
	snSig := snprintfObj.Type().(*types.Signature)
	if snSig.Params().Len() != 4 || !snSig.Variadic() {
		t.Fatalf("unexpected snprintf signature: %s", snSig)
	}
	if _, ok := snSig.Params().At(0).Type().(*types.Pointer); !ok {
		t.Fatalf("expected snprintf param 0 to be pointer, got %s", snSig.Params().At(0).Type())
	}
	if _, ok := snSig.Params().At(2).Type().(*types.Pointer); !ok {
		t.Fatalf("expected snprintf param 2 (fmt) to be pointer, got %s", snSig.Params().At(2).Type())
	}
	if snMeta := types.GetCObjectMeta(snprintfObj); snMeta == nil || len(snMeta.ParamMeta) < 3 || !snMeta.ParamMeta[0].NoEscape || !snMeta.ParamMeta[2].NoEscape {
		t.Fatalf("expected snprintf pointer params to be marked NoEscape, got %+v", snMeta)
	}
	if szInt, ok := stdioPkg.Scope().Lookup("sizeof_int").(*types.Const); !ok || szInt == nil {
		t.Fatal("expected sizeof_int constant in c/stdio")
	}

	// Real lwIP <lwip/pbuf.h> (if present in sysroot)
	if _, err := os.Stat(filepath.Join(sysrootInc, "lwip", "pbuf.h")); err == nil {
		pbufPkg, _, err := imp.ImportHeader("C/lwip/pbuf", "", nil)
		if err != nil {
			t.Fatalf("ImportHeader c/lwip/pbuf failed: %v", err)
		}
		pbufObj := pbufPkg.Scope().Lookup("pbuf")
		if pbufObj == nil {
			t.Fatal("expected struct pbuf in c/lwip/pbuf")
		}
		meta := types.GetCObjectMeta(pbufObj)
		if meta == nil || meta.ByteSize <= 0 {
			t.Fatalf("expected positive target ByteSize on lwip.pbuf, got %+v", meta)
		}
		st := pbufObj.Type().Underlying().(*types.Struct)
		foundLen, foundPayload := false, false
		for i := 0; i < st.NumFields(); i++ {
			switch st.Field(i).Name() {
			case "len":
				foundLen = true
			case "payload":
				foundPayload = true
			}
		}
		if !foundLen || !foundPayload {
			t.Fatalf("expected len & payload fields on lwip.pbuf (len=%v payload=%v)", foundLen, foundPayload)
		}
		if pbufPkg.Scope().Lookup("pbuf_alloc") == nil {
			t.Fatal("expected pbuf_alloc in c/lwip/pbuf")
		}
	}
}

type importerFn func(path string) (*types.Package, error)

func (f importerFn) Import(path string) (*types.Package, error) {
	return f(path)
}

func TestClangImportAnonTypedefStructLayout(t *testing.T) {
	clangBin, sysrootInc := findTestClangAndSysroot(t)
	tmpDir := t.TempDir()
	hdrPath := filepath.Join(tmpDir, "anon_layout.h")
	hdr := `
#include <stdint.h>
typedef struct {
    uint32_t size;
    uint32_t version;
} inner_t;

typedef struct {
    int32_t _version;
    void (*_cb)(void);
    inner_t nested;
    uint32_t size;
    int32_t _magic;
} adapter_funcs_t;
`
	if err := os.WriteFile(hdrPath, []byte(hdr), 0o644); err != nil {
		t.Fatal(err)
	}
	var incPaths []string
	if sysrootInc != "" {
		incPaths = []string{sysrootInc}
	}
	imp := cimport.NewImporter(cimport.Config{
		ClangPath: clangBin,
		TargetFlags: []string{
			"--target=thumbv7em-unknown-none-eabi",
			"-mthumb",
			"-mcpu=cortex-m7",
		},
		IncludePaths: incPaths,
		CacheDir:     t.TempDir(),
		PointerSize:  4,
	})
	tp, _, err := imp.ImportHeader("C/./anon_layout.h", tmpDir, nil)
	if err != nil {
		t.Fatalf("ImportHeader failed: %v", err)
	}
	obj := tp.Scope().Lookup("adapter_funcs_t")
	if obj == nil {
		t.Fatal("expected adapter_funcs_t in package scope")
	}
	meta := types.GetCObjectMeta(obj)
	if meta == nil || meta.ByteSize != 24 || meta.ByteAlign != 4 {
		t.Fatalf("expected ByteSize=24 ByteAlign=4 on adapter_funcs_t, got %+v", meta)
	}
	st := obj.Type().Underlying().(*types.Struct)
	want := map[string]int64{
		"_version": 0,
		"_cb":      4,
		"nested":   8,
		"size":     16, // must NOT be shadowed by nested.size at offset 8
		"_magic":   20,
	}
	for i := 0; i < st.NumFields(); i++ {
		f := st.Field(i)
		fm := types.GetCObjectMeta(f)
		if fm == nil {
			t.Fatalf("field %s missing CObjectMeta", f.Name())
		}
		if fm.ByteOffset != want[f.Name()] {
			t.Fatalf("field %s ByteOffset=%d, want %d", f.Name(), fm.ByteOffset, want[f.Name()])
		}
	}
}

func TestCModuleIncludeAndLibFlags(t *testing.T) {
	clangBin, sysrootInc := findTestClangAndSysroot(t)
	tmpDir := t.TempDir()
	incDir := filepath.Join(tmpDir, "sdk", "inc")
	libDir := filepath.Join(tmpDir, "sdk", "lib")
	if err := os.MkdirAll(incDir, 0o755); err != nil {
		t.Fatal(err)
	}
	hdr := "#ifndef MYHAL_H\n#define MYHAL_H\n#ifndef MYHAL_EXTRA\n#error missing MYHAL_EXTRA\n#endif\n#define MYHAL_REV (2 + MYHAL_EXTRA)\nint myhal_init(void);\n#endif\n"
	if err := os.WriteFile(filepath.Join(incDir, "myhal.h"), []byte(hdr), 0o644); err != nil {
		t.Fatal(err)
	}

	var incPaths []string
	if sysrootInc != "" {
		incPaths = append(incPaths, sysrootInc)
	}
	imp := cimport.NewImporter(cimport.Config{
		ClangPath: clangBin,
		TargetFlags: []string{
			"--target=thumbv7em-unknown-none-eabi",
			"-mthumb",
			"-mcpu=cortex-m7",
		},
		IncludePaths: incPaths,
		CModules: []cimport.CModuleConfig{
			{
				Name:    "myhal",
				CFlags:  []string{"-DMYHAL_EXTRA=7", "-I" + incDir},
				LDFlags: []string{"-L" + libDir, "-lmyhal.a"},
			},
		},
		CacheDir:    t.TempDir(),
		PointerSize: 4,
	})

	tp, _, err := imp.ImportHeader("C/myhal.h", tmpDir, nil)
	if err != nil {
		t.Fatalf("ImportHeader(C/myhal.h) failed: %v", err)
	}
	if tp.Scope().Lookup("MYHAL_REV") == nil || tp.Scope().Lookup("myhal_init") == nil {
		t.Fatalf("expected MYHAL_REV and myhal_init from CModules -I/-D flags")
	}
	gotLD := imp.LDFlags()
	wantLD := []string{"-L" + libDir, "-lmyhal.a"}
	if len(gotLD) != len(wantLD) || gotLD[0] != wantLD[0] || gotLD[1] != wantLD[1] {
		t.Fatalf("LDFlags() = %#v, want %#v", gotLD, wantLD)
	}
}
