package builder

import (
	"debug/elf"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestResolveSysrootLibDirWithLTO(t *testing.T) {
	sysroot := t.TempDir()
	for _, sub := range []string{"O0", "O2", "Oz", "bc", "bc-size"} {
		dir := filepath.Join(sysroot, "lib", sub)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "libc.a"), []byte("!<arch>\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	dir, isBC, err := resolveSysrootLibDirWithLTO(sysroot, "2", "thumbv7em-none-eabi")
	if err != nil || !isBC || filepath.Base(dir) != "bc" {
		t.Fatalf("ARM -O2: got (%q, %v, %v), want (bc, true, nil)", dir, isBC, err)
	}
	dir, isBC, err = resolveSysrootLibDirWithLTO(sysroot, "z", "thumbv7em-none-eabi")
	if err != nil || !isBC || filepath.Base(dir) != "bc-size" {
		t.Fatalf("ARM -Oz: got (%q, %v, %v), want (bc-size, true, nil)", dir, isBC, err)
	}
	dir, isBC, err = resolveSysrootLibDirWithLTO(sysroot, "0", "thumbv7em-none-eabi")
	if err != nil || isBC || filepath.Base(dir) != "O0" {
		t.Fatalf("ARM -O0: got (%q, %v, %v), want (O0, false, nil)", dir, isBC, err)
	}
	dir, isBC, err = resolveSysrootLibDirWithLTO(sysroot, "2", "xtensa-unknown-elf")
	if err != nil || isBC || filepath.Base(dir) != "O2" {
		t.Fatalf("Xtensa -O2: got (%q, %v, %v), want (O2, false, nil)", dir, isBC, err)
	}
	if lldLTOOptLevel("z") != "2" || lldLTOOptLevel("0") != "0" || lldLTOOptLevel("3") != "3" {
		t.Fatalf("unexpected lldLTOOptLevel mappings")
	}
}

func TestNativeCInteropEndToEndQEMU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping QEMU end-to-end C interop test in -short mode")
	}
	sigoRoot, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	sigoc := filepath.Join(sigoRoot, "bin", "sigoc")
	if _, err := os.Stat(sigoc); err != nil {
		t.Skipf("bin/sigoc not built (%v)", err)
	}
	if _, err := exec.LookPath("qemu-system-arm"); err != nil {
		t.Skip("qemu-system-arm not installed")
	}

	dir := t.TempDir()
	files := map[string]string{
		"go.mod": "module example.com/cinterope2e\n\ngo 1.24\n",
		"sensor.h": `#ifndef SENSOR_H
#define SENSOR_H
#include <stdint.h>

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
};

extern volatile uint32_t sensor_ticks;
int sensor_dispatch(struct sensor_pkt *pkt, void *user, int code);
int sensor_maybe_fail(int fail);

static inline uint32_t sensor_mix(uint32_t a, uint32_t b) {
    return (a << 4) ^ (b + 7);
}
#endif
`,
		"sensor.c": `#include "sensor.h"
#include <errno.h>

volatile uint32_t sensor_ticks = 100;

int sensor_dispatch(struct sensor_pkt *pkt, void *user, int code) {
    sensor_ticks++;
    if (!pkt || !pkt->func) return -1;
    int r = pkt->func(user, code + pkt->type + pkt->flags + (int)pkt->prio);
    return r + (int)(pkt->reg & 0xffu) + (int)(pkt->raw_u32 & 0xffu);
}

int sensor_maybe_fail(int fail) {
    if (fail) {
        errno = EINVAL;
        return -1;
    }
    errno = 0;
    return 42;
}
`,
		"cinterop_test.go": `package cinterope2e

import (
	"testing"
	"unsafe"

	"C/stdio"
	"C/./sensor.h"
)

func myCallback(user unsafe.Pointer, code int32) int32 {
	scale := *(*int32)(user)
	return code * scale
}

func TestNativeCInterop(t *testing.T) {
	var scale int32 = 3
	pkt := sensor.sensor_pkt{
		type:    2,
		flags:   5,
		prio:    11,
		reg:     0x12340010,
		raw_u32: 0x00000005,
		func:    myCallback,
	}
	if pkt.type != 2 || pkt.flags != 5 || pkt.prio != 11 {
		t.Fatalf("packed/bitfield mismatch: type=%d flags=%d prio=%d", pkt.type, pkt.flags, pkt.prio)
	}
	if pkt.raw_bytes[0] != 5 {
		t.Fatalf("anonymous union overlay mismatch: raw_bytes[0]=%d", pkt.raw_bytes[0])
	}
	if got := sensor.sensor_dispatch(&pkt, &scale, 10); got != 105 {
		t.Fatalf("sensor_dispatch = %d, want 105", got)
	}
	if sensor.sensor_ticks != 101 {
		t.Fatalf("sensor_ticks = %d, want 101", sensor.sensor_ticks)
	}

	pkt.func = func(u unsafe.Pointer, c int32) int32 { return c + 1000 }
	if got := sensor.sensor_dispatch(&pkt, nil, 1); got != 1040 {
		t.Fatalf("func lit callback = %d, want 1040", got)
	}

	if m := sensor.sensor_mix(3, 5); m != ((3<<4)^(5+7)) {
		t.Fatalf("sensor_mix(3, 5) = %d, want %d", m, (3<<4)^(5+7))
	}

	var buf [64]int8
	written := stdio.snprintf(&buf, 64, "v=%d %s", 42, "ok")
	if written != 7 {
		t.Fatalf("snprintf returned %d, want 7", written)
	}
	want := "v=42 ok"
	for i := 0; i < len(want); i++ {
		if byte(buf[i]) != want[i] {
			t.Fatalf("buf[%d] = %q, want %q", i, byte(buf[i]), want[i])
		}
	}

	v, err := sensor.sensor_maybe_fail(0)
	if err != nil || v != 42 {
		t.Fatalf("sensor_maybe_fail(0) = (%d, %v), want (42, nil)", v, err)
	}
	v2, err2 := sensor.sensor_maybe_fail(1)
	if err2 == nil || v2 != -1 {
		t.Fatalf("sensor_maybe_fail(1) = (%d, %v), want (-1, non-nil)", v2, err2)
	}
}
`,
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	env := slices.DeleteFunc(os.Environ(), func(kv string) bool {
		return strings.HasPrefix(kv, "CC=") || strings.HasPrefix(kv, "LD=") ||
			strings.HasPrefix(kv, "GOWORK=") || strings.HasPrefix(kv, "GOROOT=")
	})
	env = append(env, "GOWORK=off", "SIGOROOT="+sigoRoot)

	cmd := exec.Command(sigoc, "test", "--no-tui", "-v", "--cpu=mps2an500", "-O", "2", ".")
	cmd.Dir = dir
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("sigoc test failed: %v\n%s", err, out)
	}

	// Emit the test ELF with --compile-only so we can inspect its symbol table
	// and verify static inline C functions were bitcode-merged & completely
	// inlined into the Go caller with no leftover `__sigo_cinline_sensor_mix`.
	elfOut := filepath.Join(dir, "cinterop.elf")
	compileCmd := exec.Command(sigoc, "test", "--no-tui", "--compile-only", "--cpu=mps2an500", "-O", "2", "-o", elfOut, ".")
	compileCmd.Dir = dir
	compileCmd.Env = env
	if cout, cerr := compileCmd.CombinedOutput(); cerr != nil {
		t.Fatalf("sigoc test --compile-only failed: %v\n%s", cerr, cout)
	}

	f, err := elf.Open(elfOut)
	if err != nil {
		t.Fatalf("open test ELF: %v", err)
	}
	defer f.Close()
	syms, err := f.Symbols()
	if err != nil {
		t.Fatalf("read ELF symbols: %v", err)
	}
	for _, s := range syms {
		if s.Name == "__sigo_cinline_sensor_mix" {
			t.Fatalf("expected static inline C function sensor_mix to be inlined and eliminated at -O2")
		}
	}
}

func TestPhase4SafeCInteropAndCGoParityQEMU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping Phase 4 QEMU test in -short mode")
	}
	sigoRoot, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	sigoc := filepath.Join(sigoRoot, "bin", "sigoc")
	if _, err := os.Stat(sigoc); err != nil {
		t.Skipf("bin/sigoc not built (%v)", err)
	}
	if _, err := exec.LookPath("qemu-system-arm"); err != nil {
		t.Skip("qemu-system-arm not installed")
	}

	env := slices.DeleteFunc(os.Environ(), func(kv string) bool {
		return strings.HasPrefix(kv, "CC=") || strings.HasPrefix(kv, "LD=") ||
			strings.HasPrefix(kv, "GOWORK=") || strings.HasPrefix(kv, "GOROOT=")
	})
	env = append(env, "GOWORK=off", "SIGOROOT="+sigoRoot)

	// Subtest 1: //sigo:safe + --safety=strict with noescape C calls,
	// mem.Borrow / mem.BorrowMut, //export + _cgo_export.h, and legacy CGo helpers.
	t.Run("SafeNoEscapeExportAndCGoHelpers", func(t *testing.T) {
		dir := t.TempDir()
		files := map[string]string{
			"go.mod": "module example.com/phase4e2e\n\ngo 1.24\n",
			"bridge.h": `#ifndef BRIDGE_H
#define BRIDGE_H
#include <stdint.h>

struct vec2 {
    int32_t x;
    int32_t y;
};

int32_t vec2_sum(const struct vec2 *v __attribute__((noescape)));
void vec2_scale(struct vec2 *v __attribute__((noescape)), int32_t k);
int32_t call_exported_go_double(int32_t n);
void stash_ptr(void *p);
#endif
`,
			"bridge.c": `#include "bridge.h"
#include "_cgo_export.h"

static void *saved_ptr = 0;

int32_t vec2_sum(const struct vec2 *v) {
    return v->x + v->y;
}

void vec2_scale(struct vec2 *v, int32_t k) {
    v->x *= k;
    v->y *= k;
}

int32_t call_exported_go_double(int32_t n) {
    return GoDouble(n);
}

void stash_ptr(void *p) {
    saved_ptr = p;
}
`,
			"safe_part.go": `package phase4e2e

import (
	"mem"
	"C/./bridge.h"
)

//export GoDouble
func GoDouble(n int32) int32 {
	return n * 2
}

//sigo:safe
func safeScaleAndSum(x, y, k int32) int32 {
	v := bridge.vec2{x: x, y: y}
	m := mem.BorrowMut(&v)
	bridge.vec2_scale(m, k)
	r := mem.Borrow(&v)
	return bridge.vec2_sum(r)
}
`,
			"cgo_helpers_test.go": `package phase4e2e

/*
#include <stdlib.h>
typedef struct pair {
	int a;
	int b;
} pair;
*/
import "C"
import (
	"testing"
	"unsafe"
	"C/./bridge.h"
)

//sigo:trusted
func TestPhase4All(t *testing.T) {
	// 1. //sigo:safe + --safety=strict + mem.Borrow/BorrowMut + noescape C calls
	if got := safeScaleAndSum(3, 4, 5); got != 35 {
		t.Fatalf("safeScaleAndSum(3,4,5) = %d, want 35", got)
	}

	// 2. //export GoDouble called from bridge.c via auto-generated _cgo_export.h
	if got := bridge.call_exported_go_double(21); got != 42 {
		t.Fatalf("call_exported_go_double(21) = %d, want 42", got)
	}

	// 3. C.sizeof_* and C.struct_* aliases
	if C.sizeof_int != 4 {
		t.Fatalf("C.sizeof_int = %d, want 4", C.sizeof_int)
	}
	if C.sizeof_struct_pair != 8 {
		t.Fatalf("C.sizeof_struct_pair = %d, want 8", C.sizeof_struct_pair)
	}
	var p C.struct_pair
	p.a = 10
	p.b = 20
	if p.a+p.b != 30 {
		t.Fatalf("C.struct_pair mismatch")
	}

	// 4. Built-in C.CString / C.GoString / C.GoStringN / C.CBytes / C.GoBytes
	cs := C.CString("phase4-ok")
	defer C.free(unsafe.Pointer(cs))
	if got := C.GoString(cs); got != "phase4-ok" {
		t.Fatalf("C.GoString = %q, want phase4-ok", got)
	}
	if got := C.GoStringN(cs, 6); got != "phase4" {
		t.Fatalf("C.GoStringN = %q, want phase4", got)
	}
	cb := C.CBytes([]byte{9, 8, 7})
	defer C.free(cb)
	back := C.GoBytes(cb, 3)
	if len(back) != 3 || back[0] != 9 || back[1] != 8 || back[2] != 7 {
		t.Fatalf("C.GoBytes mismatch: %v", back)
	}
}
`,
		}
		for name, body := range files {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}

		cmd := exec.Command(sigoc, "test", "--no-tui", "-v", "--cpu=mps2an500", "--safety=strict", "-O", "2", ".")
		cmd.Dir = dir
		cmd.Env = env
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("sigoc test --safety=strict failed: %v\n%s", err, out)
		}
	})

	// Subtest 2: Verify //sigo:safe rejects passing a Go pointer to an escaping
	// C parameter (without noescape).
	t.Run("SafeRejectsEscapingCPointer", func(t *testing.T) {
		dir := t.TempDir()
		files := map[string]string{
			"go.mod": "module example.com/phase4neg1\n\ngo 1.24\n",
			"esc.h": `void stash_ptr(void *p);
`,
			"esc_test.go": `package phase4neg1

import (
	"testing"
	"C/./esc.h"
)

//sigo:safe
func badEscape() {
	x := int32(7)
	esc.stash_ptr(&x)
}

func TestBadEscape(t *testing.T) {
	badEscape()
}
`,
		}
		for name, body := range files {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		cmd := exec.Command(sigoc, "test", "--no-tui", "--compile-only", "--cpu=mps2an500", ".")
		cmd.Dir = dir
		cmd.Env = env
		out, err := cmd.CombinedOutput()
		if err == nil {
			t.Fatalf("expected //sigo:safe escaping C pointer to fail compilation, but it succeeded:\n%s", out)
		}
		if !strings.Contains(string(out), "escaping C parameter") {
			t.Fatalf("expected escaping C parameter diagnostic, got:\n%s", out)
		}
	})

	// Subtest 3: Verify passing read-only mem.Ref[T] to a mutable C `T *`
	// parameter is rejected at type-check time.
	t.Run("RejectsRefToMutableCParam", func(t *testing.T) {
		dir := t.TempDir()
		files := map[string]string{
			"go.mod": "module example.com/phase4neg2\n\ngo 1.24\n",
			"mut.h": `#include <stdint.h>
void mutate_i32(int32_t *p __attribute__((noescape)));
`,
			"mut_test.go": `package phase4neg2

import (
	"mem"
	"testing"
	"C/./mut.h"
)

//sigo:safe
func badMut() {
	x := int32(7)
	r := mem.Borrow(&x)
	mut.mutate_i32(r)
}

func TestBadMut(t *testing.T) {
	badMut()
}
`,
		}
		for name, body := range files {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		cmd := exec.Command(sigoc, "test", "--no-tui", "--compile-only", "--cpu=mps2an500", ".")
		cmd.Dir = dir
		cmd.Env = env
		out, err := cmd.CombinedOutput()
		if err == nil {
			t.Fatalf("expected mem.Ref -> mutable C param to fail compilation, but it succeeded:\n%s", out)
		}
		if !strings.Contains(string(out), "cannot pass read-only") {
			t.Fatalf("expected read-only mem.Ref diagnostic, got:\n%s", out)
		}
	})
}

// TestVarArgsAndOpaqueCFuncQEMU exercises:
//   - cgo.Func[Fn](rawPtr)(args...) direct calls and stored Go func values
//   - C function-pointer typedef casts `hdr.math_cb_t(rawPtr)` + round-trip to unsafe.Pointer
//   - cgo.VarArgs exported C variadic functions:
//   - cgo.NextArg[T](&args) with int32, int64 (8-byte aligned), and pointer args
//   - args.VAList() forwarded to stdio.vsnprintf and to Go helper taking cgo.VAList
//   - cgo.CopyVAList + cgo.NextVAListArg[T]
//
// Verified at runtime in QEMU on both ARM Cortex-M7 (mps2an500) and RISC-V (rv32virt),
// plus compile-verified on Xtensa (esp32s3).
func TestVarArgsAndOpaqueCFuncQEMU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping QEMU E2E test in short mode")
	}

	root, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	sigoc := filepath.Join(root, "bin", "sigoc")
	if _, err := os.Stat(sigoc); err != nil {
		t.Skipf("bin/sigoc not built: %v", err)
	}
	if _, err := exec.LookPath("qemu-system-arm"); err != nil {
		t.Skip("qemu-system-arm not on PATH")
	}

	dir := t.TempDir()
	files := map[string]string{
		"go.mod": "module example.com/cvarargse2e\n\ngo 1.24\n",
		"bridge.h": `#pragma once
#include <stdint.h>

typedef int32_t (*math_cb_t)(int32_t a, int32_t b);

void *get_add_fn(void);
void *get_mul_fn(void);
int32_t invoke_cb_from_c(math_cb_t cb, int32_t a, int32_t b);
int64_t call_go_variadic_sum(int32_t seed, int32_t a, int64_t b, int32_t *p);
int32_t call_go_variadic_fmt(char *out, uint32_t cap, int32_t x, const char *tag);
`,
		"bridge.c": `#include "bridge.h"

extern int64_t go_variadic_sum(int32_t seed, ...);
extern int32_t go_variadic_fmt(char *out, uint32_t cap, const char *fmt, ...);

static int32_t c_add(int32_t a, int32_t b) { return a + b; }
static int32_t c_mul(int32_t a, int32_t b) { return a * b; }

void *get_add_fn(void) { return (void *)c_add; }
void *get_mul_fn(void) { return (void *)c_mul; }

int32_t invoke_cb_from_c(math_cb_t cb, int32_t a, int32_t b) {
    return cb(a, b);
}

int64_t call_go_variadic_sum(int32_t seed, int32_t a, int64_t b, int32_t *p) {
    return go_variadic_sum(seed, a, b, p);
}

int32_t call_go_variadic_fmt(char *out, uint32_t cap, int32_t x, const char *tag) {
    return go_variadic_fmt(out, cap, "%s=%d", tag, x);
}
`,
		"interop_test.go": `package cvarargse2e

import (
	"C/./bridge.h"
	"C/stdio"
	"runtime/cgo"
	"testing"
	"unsafe"
)

//sigo:export goVariadicSum go_variadic_sum
func goVariadicSum(seed int32, args cgo.VarArgs) int64 {
	ap := args.VAList()
	var apCopy cgo.VAList
	cgo.CopyVAList(&apCopy, &ap)
	aCopy := cgo.NextVAListArg[int32](&apCopy)

	a := cgo.NextArg[int32](&args)
	b := cgo.NextArg[int64](&args)
	p := cgo.NextArg[*int32](&args)
	if aCopy != a {
		return -999
	}
	return int64(seed) + int64(a) + b + int64(*p)
}

func formatViaVAList(out *byte, cap uint32, fmt *byte, ap cgo.VAList) int32 {
	return stdio.vsnprintf(unsafe.Pointer(out), uintptr(cap), unsafe.Pointer(fmt), ap)
}

//sigo:export goVariadicFmt go_variadic_fmt
func goVariadicFmt(out *byte, cap uint32, fmt *byte, args cgo.VarArgs) int32 {
	return formatViaVAList(out, cap, fmt, args.VAList())
}

func TestVarArgsAndOpaqueCFunc(t *testing.T) {
	addPtr := bridge.get_add_fn()
	mulPtr := bridge.get_mul_fn()

	// 1. Direct zero-overhead cgo.Func[Fn](ptr)(args...)
	if got := cgo.Func[func(int32, int32) int32](addPtr)(17, 25); got != 42 {
		t.Fatalf("direct cgo.Func add = %d, want 42", got)
	}

	// 2. Stored Go func value from cgo.Func[Fn](ptr)
	mulFn := cgo.Func[func(int32, int32) int32](mulPtr)
	if got := mulFn(6, 7); got != 42 {
		t.Fatalf("stored cgo.Func mul = %d, want 42", got)
	}

	// 3. Optional complement: C function-pointer typedef casts
	if got := bridge.math_cb_t(addPtr)(11, 22); got != 33 {
		t.Fatalf("direct math_cb_t cast = %d, want 33", got)
	}
	storedCB := bridge.math_cb_t(mulPtr)
	if got := storedCB(5, 9); got != 45 {
		t.Fatalf("stored math_cb_t = %d, want 45", got)
	}
	if unsafe.Pointer(storedCB) != mulPtr {
		t.Fatalf("unsafe.Pointer(storedCB) mismatch")
	}
	if got := bridge.invoke_cb_from_c(storedCB, 8, 9); got != 72 {
		t.Fatalf("invoke_cb_from_c(storedCB) = %d, want 72", got)
	}

	// 4. Go-implemented C variadic function pulling int32 + int64 + *int32 + CopyVAList
	pv := int32(100)
	if got := bridge.call_go_variadic_sum(1, 20, 0x100000005, &pv); got != 0x10000007e {
		t.Fatalf("call_go_variadic_sum = %#x, want 0x10000007e", got)
	}

	// 5. Go-implemented C variadic function forwarding cgo.VAList -> stdio.vsnprintf
	var buf [32]byte
	n := bridge.call_go_variadic_fmt(unsafe.Pointer(&buf[0]), uint32(len(buf)), 42, "ok")
	if n != 5 || string(buf[:n]) != "ok=42" {
		t.Fatalf("call_go_variadic_fmt = (%d, %q), want (5, \"ok=42\")", n, string(buf[:n]))
	}
}
`,
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	env := append(os.Environ(), "SIGOROOT="+root)

	t.Run("ARM_CortexM7_QEMU", func(t *testing.T) {
		cmd := exec.Command(sigoc, "test", "--no-tui", "-v", "--cpu=mps2an500", "-O", "2", ".")
		cmd.Dir = dir
		cmd.Env = env
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("ARM QEMU test failed: %v\n%s", err, out)
		}
	})

	if _, err := exec.LookPath("qemu-system-riscv32"); err == nil {
		t.Run("RISCV32_QEMU", func(t *testing.T) {
			cmd := exec.Command(sigoc, "test", "--no-tui", "-v", "--cpu=rv32virt", "-O", "2", ".")
			cmd.Dir = dir
			cmd.Env = env
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("RISC-V QEMU test failed: %v\n%s", err, out)
			}
		})
	}

	t.Run("Xtensa_ESP32S3_Compile", func(t *testing.T) {
		cmd := exec.Command(sigoc, "test", "--no-tui", "--compile-only", "--cpu=esp32s3", "-O", "2", ".")
		cmd.Dir = dir
		cmd.Env = env
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("Xtensa compile failed: %v\n%s", err, out)
		}
	})
}

// TestBitcodeSysrootPreservesHardwareFPU verifies that linking against the
// armv7em-fp ThinLTO bitcode sysroot (--cpu=nrf52840 --float=hardfp -O2)
// preserves target CPU and VFPv4-SP-D16 features through ld.lld LTO codegen
// rather than falling back to software __aeabi_f* floating-point libcalls.
func TestBitcodeSysrootPreservesHardwareFPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping hardware FPU codegen test in short mode")
	}

	root, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	sigoc := filepath.Join(root, "bin", "sigoc")
	if _, err := os.Stat(sigoc); err != nil {
		t.Skipf("bin/sigoc not built: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "sysroots", "armv7em-fp", "lib", "bc", "libc.a")); err != nil {
		t.Skipf("armv7em-fp bitcode sysroot not built: %v", err)
	}
	chipDir := filepath.Join(filepath.Dir(root), "chip")
	if _, err := os.Stat(filepath.Join(chipDir, "go.mod")); err != nil {
		t.Skipf("sibling chip repo not present at %s: %v", chipDir, err)
	}

	objdump := filepath.Join(root, "build", "llvm", "install", "bin", "llvm-objdump")
	if _, err := os.Stat(objdump); err != nil {
		if p, lookErr := exec.LookPath("llvm-objdump"); lookErr == nil {
			objdump = p
		} else {
			t.Skip("llvm-objdump not found")
		}
	}

	dir := t.TempDir()
	files := map[string]string{
		"go.mod": "module example.com/fpubc\n\ngo 1.25\n\nrequire pkg.si-go.dev/chip v0.0.0\n\nreplace pkg.si-go.dev/chip => " + chipDir + "\n",
		"main.go": `package main

import (
	"time"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840"
)

var a [64]float32
var b [64]float32

//go:noinline
func dot(x, y *[64]float32) float32 {
	var acc float32
	for i := 0; i < 64; i++ {
		acc += x[i] * y[i]
	}
	return acc
}

func main() {
	seed := float32(time.Now().UnixNano() & 0xff)
	for i := range a {
		a[i] = float32(i)*0.25 + seed
		b[i] = float32(64-i) * 0.125
	}
	if dot(&a, &b) < -1e9 {
		println("neg")
	}
}
`,
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	elfOut := filepath.Join(dir, "fpu.elf")
	cacheDir := t.TempDir()
	cmd := exec.Command(sigoc, "build", "--no-tui", "--cpu=nrf52840", "--float=hardfp", "-O2", "-o", elfOut, ".")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "SIGOROOT="+root, "SIGOCACHE="+cacheDir)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("sigoc build failed: %v\n%s", err, out)
	}

	// Verify firmware.bc entered ld.lld's ThinLTO backend (not RegularLTO) by
	// checking that the ThinLTO cache directory received cached backend objects.
	ltoCacheEntries, err := os.ReadDir(filepath.Join(cacheDir, "thinlto-v1"))
	if err != nil || len(ltoCacheEntries) == 0 {
		t.Fatalf("expected non-empty thinlto-v1 cache after ThinLTO link, got entries=%d err=%v", len(ltoCacheEntries), err)
	}

	disOut, err := exec.Command(objdump, "-d", elfOut).CombinedOutput()
	if err != nil {
		t.Fatalf("llvm-objdump failed: %v\n%s", err, disOut)
	}
	dis := string(disOut)

	hasVFP := strings.Contains(dis, "vmul.f32") ||
		strings.Contains(dis, "vmla.f32") ||
		strings.Contains(dis, "vfma.f32") ||
		strings.Contains(dis, "vadd.f32")
	if !hasVFP {
		t.Fatalf("expected hardware VFP float32 instructions in nrf52840 hardfp ELF, found none")
	}
	for _, softSym := range []string{"<__aeabi_fmul>:", "<__aeabi_fadd>:", "<__mulsf3>:"} {
		if strings.Contains(dis, softSym) {
			t.Fatalf("unexpected software float helper %s linked into nrf52840 hardfp ELF", softSym)
		}
	}
}

// TestUnifiedImportCParityQEMU verifies that standard Go `import "C"` uses the
// unified Clang cimport backend end-to-end on both Cortex-M7 and RISC-V 32:
//   - #include'd header structs (packed, bitfields, anonymous unions), #define
//     macros, enum constants, and external volatile C globals
//   - two-value errno calls, direct C variadic calls (snprintf), Go-keyword
//     fields (pkt.type, pkt.func), non-capturing Go function callbacks
//   - package-scoped static preamble helpers with identical names in two
//     packages (zero symbol collision + LLVM inlining at -O2)
//   - C.CString / C.CBytes / C.GoString / C.GoStringN / C.GoBytes, //go:build cgo,
//     //export + _cgo_export.h, and //sigo:safe --safety=strict noescape borrows.
func TestUnifiedImportCParityQEMU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping unified import \"C\" QEMU E2E test in -short mode")
	}
	sigoRoot, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	sigoc := filepath.Join(sigoRoot, "bin", "sigoc")
	if _, err := os.Stat(sigoc); err != nil {
		t.Skipf("bin/sigoc not built (%v)", err)
	}
	if _, err := exec.LookPath("qemu-system-arm"); err != nil {
		t.Skip("qemu-system-arm not installed")
	}

	dir := t.TempDir()
	files := map[string]string{
		"go.mod": "module example.com/unifiedcgo\n\ngo 1.24\n",
		"pkg1/pkg1.go": `package pkg1

/*
static int local_helper(int x) { return x * 10 + 1; }
*/
import "C"

func Compute(x int32) int32 { return int32(C.local_helper(C.int(x))) }
`,
		"pkg2/pkg2.go": `package pkg2

/*
static int local_helper(int x) { return x * 100 + 2; }
*/
import "C"

func Compute(x int32) int32 { return int32(C.local_helper(C.int(x))) }
`,
		"cgo_sensor.h": `#ifndef CGO_SENSOR_H
#define CGO_SENSOR_H
#include <stdint.h>

#define CGO_MAGIC 42

enum cgo_status {
    CGO_OK = 0,
    CGO_ERR = 7,
};

typedef int (*cgo_cb_t)(void *user, int code);

struct __attribute__((packed)) cgo_pkt {
    uint8_t type;
    uint8_t flags : 3;
    uint8_t prio  : 5;
    volatile uint32_t reg;
    union {
        uint32_t raw_u32;
        uint8_t  raw_bytes[4];
    };
    cgo_cb_t func;
};

struct vec2 {
    int32_t x;
    int32_t y;
};

extern volatile uint32_t cgo_ticks;
extern int (*cgo_global_hook)(int);
extern int (*cgo_null_hook)(int);
int cgo_dispatch(struct cgo_pkt *pkt, void *user, int code);
int cgo_maybe_fail(int fail);
int32_t cgo_vec2_sum(const struct vec2 *v __attribute__((noescape)));
void cgo_vec2_scale(struct vec2 *v __attribute__((noescape)), int32_t k);
int32_t cgo_call_go_triple(int32_t n);
int32_t cgo_call_go_divmod(int32_t a, int32_t b);
int cgo_sideeffect_val(void);
#endif
`,
		"cgo_sensor.c": `#include "cgo_sensor.h"
#include "_cgo_export.h"
#include <errno.h>

volatile uint32_t cgo_ticks = 50;
int (*cgo_global_hook)(int) = 0;
int (*cgo_null_hook)(int) = 0;

int cgo_dispatch(struct cgo_pkt *pkt, void *user, int code) {
    cgo_ticks++;
    if (!pkt || !pkt->func) return -1;
    int r = pkt->func(user, code + pkt->type + pkt->flags + (int)pkt->prio);
    return r + (int)(pkt->reg & 0xffu) + (int)(pkt->raw_u32 & 0xffu);
}

int cgo_maybe_fail(int fail) {
    if (fail) {
        errno = EINVAL;
        return -1;
    }
    errno = 0;
    return 99;
}

int32_t cgo_vec2_sum(const struct vec2 *v) {
    return v->x + v->y;
}

void cgo_vec2_scale(struct vec2 *v, int32_t k) {
    v->x *= k;
    v->y *= k;
}

int32_t cgo_call_go_triple(int32_t n) {
    return GoTriple(n);
}

int32_t cgo_call_go_divmod(int32_t a, int32_t b) {
    struct GoDivMod_return r = GoDivMod(a, b);
    return r.r0 * 100 + r.r1;
}
`,
		"sideeffect_only.go": `package unifiedcgo

/*
int cgo_sideeffect_val(void) { return 77; }
*/
import "C"
`,
		"cgo_only.go": `//go:build cgo

package unifiedcgo

/*
#include "cgo_sensor.h"
static int preamble_bonus(int v) { return v + 5; }
*/
import "C"
import "mem"

//export GoTriple
func GoTriple(n int32) int32 {
	return n * 3
}

//export GoDivMod
func GoDivMod(a, b C.int) (C.int, C.int) {
	return a / b, a % b
}

func cgoTagActiveValue() int32 {
	return int32(C.preamble_bonus(C.CGO_MAGIC))
}

//sigo:safe
func safeCGoScaleAndSum(x, y, k int32) int32 {
	v := C.struct_vec2{x: x, y: y}
	m := mem.BorrowMut(&v)
	C.cgo_vec2_scale(m, k)
	r := mem.Borrow(&v)
	return C.cgo_vec2_sum(r)
}
`,
		"unified_cgo_test.go": `package unifiedcgo

/*
#include <stdio.h>
#include <stdlib.h>
#include "cgo_sensor.h"
*/
import "C"
import (
	"testing"
	"unsafe"

	"example.com/unifiedcgo/pkg1"
	"example.com/unifiedcgo/pkg2"
)

func myCGoCB(user unsafe.Pointer, code int32) int32 {
	scale := *(*int32)(user)
	return code * scale
}

func myGlobalHook(x C.int) C.int {
	return x * 2
}

//sigo:trusted
func TestUnifiedImportC(t *testing.T) {
	// 1. Header macros, enums, globals, packed struct, bitfields, anon union, keyword fields.
	if C.CGO_MAGIC != 42 || C.CGO_OK != 0 || C.CGO_ERR != 7 {
		t.Fatalf("macro/enum mismatch: %d %d %d", C.CGO_MAGIC, C.CGO_OK, C.CGO_ERR)
	}
	if C.sizeof_int != 4 || C.sizeof_struct_cgo_pkt != 14 {
		t.Fatalf("sizeof mismatch: int=%d pkt=%d", C.sizeof_int, C.sizeof_struct_cgo_pkt)
	}

	var scale int32 = 3
	pkt := C.struct_cgo_pkt{
		type:    2,
		flags:   5,
		prio:    11,
		reg:     0x12340010,
		raw_u32: 0x00000005,
		func:    myCGoCB,
	}
	if pkt.type != 2 || pkt.flags != 5 || pkt.prio != 11 || pkt.raw_bytes[0] != 5 {
		t.Fatalf("packed/bitfield/union mismatch")
	}
	if got := C.cgo_dispatch(&pkt, &scale, 10); got != 105 {
		t.Fatalf("cgo_dispatch = %d, want 105", got)
	}
	if C.cgo_ticks != 51 {
		t.Fatalf("cgo_ticks = %d, want 51", C.cgo_ticks)
	}

	// 2. Two-value errno calls via import "C".
	v, err := C.cgo_maybe_fail(0)
	if err != nil || v != 99 {
		t.Fatalf("cgo_maybe_fail(0) = (%d, %v), want (99, nil)", v, err)
	}
	v2, err2 := C.cgo_maybe_fail(1)
	if err2 == nil || v2 != -1 {
		t.Fatalf("cgo_maybe_fail(1) = (%d, %v), want (-1, non-nil)", v2, err2)
	}

	// 3. Direct C variadic call (snprintf) via import "C".
	var buf [64]C.char
	written := C.snprintf(&buf[0], 64, "v=%d %s", C.int(42), "ok")
	if written != 7 || C.GoString(&buf[0]) != "v=42 ok" {
		t.Fatalf("snprintf/GoString mismatch: written=%d got=%q", written, C.GoString(&buf[0]))
	}

	// 4. Same-named static preamble functions in two packages (zero collision).
	if g1, g2 := pkg1.Compute(4), pkg2.Compute(4); g1 != 41 || g2 != 402 {
		t.Fatalf("package-scoped static helpers mismatch: pkg1=%d pkg2=%d", g1, g2)
	}

	// 5. //go:build cgo file, //export + _cgo_export.h, and //sigo:safe noescape borrows.
	if got := cgoTagActiveValue(); got != 47 {
		t.Fatalf("cgoTagActiveValue = %d, want 47", got)
	}
	if got := C.cgo_call_go_triple(14); got != 42 {
		t.Fatalf("cgo_call_go_triple(14) = %d, want 42", got)
	}
	if got := C.cgo_call_go_divmod(29, 6); got != 405 {
		t.Fatalf("cgo_call_go_divmod(29, 6) = %d, want 405", got)
	}
	if q, rem := GoDivMod(29, 6); q != 4 || rem != 5 {
		t.Fatalf("GoDivMod(29, 6) = (%d, %d), want (4, 5)", q, rem)
	}
	if got := C.cgo_sideeffect_val(); got != 77 {
		t.Fatalf("cgo_sideeffect_val() = %d, want 77", got)
	}
	if got := safeCGoScaleAndSum(3, 4, 5); got != 35 {
		t.Fatalf("safeCGoScaleAndSum = %d, want 35", got)
	}

	// 5b. Untypedef'd global C function-pointer variable nil checks, calls, and Go func wrapping.
	if C.cgo_global_hook != nil {
		t.Fatalf("expected initial C.cgo_global_hook == nil")
	}
	var nilFn func(C.int) C.int = C.cgo_null_hook
	if nilFn != nil {
		t.Fatalf("expected nilFn == nil for NULL C function pointer")
	}
	C.cgo_global_hook = myGlobalHook
	if C.cgo_global_hook == nil {
		t.Fatalf("expected assigned C.cgo_global_hook != nil")
	}
	if got := C.cgo_global_hook(21); got != 42 {
		t.Fatalf("C.cgo_global_hook(21) = %d, want 42", got)
	}
	var fn func(C.int) C.int = C.cgo_global_hook
	if fn == nil || fn(21) != 42 {
		t.Fatalf("wrapped C.cgo_global_hook(21) failed")
	}

	// 6. Upstream CGo helpers including empty/nil edge cases.
	cs := C.CString("unified-cgo")
	defer C.free(unsafe.Pointer(cs))
	if C.GoString(cs) != "unified-cgo" || C.GoStringN(cs, 7) != "unified" {
		t.Fatalf("GoString/GoStringN mismatch")
	}
	emptyCS := C.CString("")
	defer C.free(unsafe.Pointer(emptyCS))
	if C.GoString(emptyCS) != "" || C.GoString(nil) != "" {
		t.Fatalf("empty/nil GoString mismatch")
	}
	cb := C.CBytes([]byte{1, 2, 3, 4})
	defer C.free(cb)
	back := C.GoBytes(cb, 4)
	if len(back) != 4 || back[0] != 1 || back[3] != 4 {
		t.Fatalf("CBytes/GoBytes mismatch: %v", back)
	}
	emptyCB := C.CBytes(nil)
	defer C.free(emptyCB)
	if emptyCB == nil {
		t.Fatalf("CBytes(nil) returned nil")
	}
	if bnil := C.GoBytes(nil, 4); bnil != nil {
		t.Fatalf("GoBytes(nil, 4) = %v, want nil", bnil)
	}
}
`,
	}

	for name, body := range files {
		full := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	env := slices.DeleteFunc(os.Environ(), func(kv string) bool {
		return strings.HasPrefix(kv, "CC=") || strings.HasPrefix(kv, "LD=") ||
			strings.HasPrefix(kv, "GOWORK=") || strings.HasPrefix(kv, "GOROOT=")
	})
	env = append(env, "GOWORK=off", "SIGOROOT="+sigoRoot)

	// Run on Cortex-M7 (mps2an500) with --safety=strict -O2.
	cmd := exec.Command(sigoc, "test", "--no-tui", "-v", "--cpu=mps2an500", "--safety=strict", "-O", "2", ".")
	cmd.Dir = dir
	cmd.Env = env
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("mps2an500 sigoc test failed: %v\n%s", err, out)
	}

	// Verify static preamble helpers were inlined and eliminated at -O2.
	elfOut := filepath.Join(dir, "unified_cgo.elf")
	compileCmd := exec.Command(sigoc, "test", "--no-tui", "--compile-only", "--cpu=mps2an500", "--safety=strict", "-O", "2", "-o", elfOut, ".")
	compileCmd.Dir = dir
	compileCmd.Env = env
	if out, err := compileCmd.CombinedOutput(); err != nil {
		t.Fatalf("mps2an500 compile-only failed: %v\n%s", err, out)
	}
	f, err := elf.Open(elfOut)
	if err != nil {
		t.Fatalf("open ELF: %v", err)
	}
	defer f.Close()
	syms, err := f.Symbols()
	if err != nil {
		t.Fatalf("read ELF symbols: %v", err)
	}
	for _, s := range syms {
		if strings.Contains(s.Name, "__sigo_cinline_") && strings.HasSuffix(s.Name, "_local_helper") {
			t.Fatalf("expected static preamble helper %s to be inlined and eliminated at -O2", s.Name)
		}
	}

	// Also verify on RISC-V 32 (rv32virt) when qemu-system-riscv32 is installed.
	if _, err := exec.LookPath("qemu-system-riscv32"); err == nil {
		rvCmd := exec.Command(sigoc, "test", "--no-tui", "-v", "--cpu=rv32virt", "--safety=strict", "-O", "2", ".")
		rvCmd.Dir = dir
		rvCmd.Env = env
		if out, err := rvCmd.CombinedOutput(); err != nil {
			t.Fatalf("rv32virt sigoc test failed: %v\n%s", err, out)
		}
	}
}

// TestModulesCYAMLAndArchiveLinkQEMU verifies `target.yaml` `modules.C`
// configuration with `-I<dir>` / `-D...` in `cflags` and `-L<dir>` / `-lmylib.a`
// in `ldflags`, linking a real static archive (`mylib.a` without a `lib` prefix)
// and executing the binary on ARM Cortex-M7 QEMU.
func TestModulesCYAMLAndArchiveLinkQEMU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping modules.C QEMU E2E test in -short mode")
	}
	sigoRoot, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	sigoc := filepath.Join(sigoRoot, "bin", "sigoc")
	if _, err := os.Stat(sigoc); err != nil {
		t.Skipf("bin/sigoc not built (%v)", err)
	}
	if _, err := exec.LookPath("qemu-system-arm"); err != nil {
		t.Skip("qemu-system-arm not found on PATH")
	}
	arBin, err := exec.LookPath("llvm-ar")
	if err != nil {
		arBin, err = exec.LookPath("ar")
		if err != nil {
			t.Skip("llvm-ar/ar not found on PATH")
		}
	}
	clangBin := filepath.Join(sigoRoot, "bin", "clang")
	if _, err := os.Stat(clangBin); err != nil {
		clangBin, err = exec.LookPath("clang")
		if err != nil {
			t.Skip("clang not found")
		}
	}

	dir := t.TempDir()
	incDir := filepath.Join(dir, "sdk", "inc")
	libDir := filepath.Join(dir, "sdk", "lib")
	if err := os.MkdirAll(incDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(libDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Build a real Cortex-M7 static archive named `mylib.a` (no `lib` prefix).
	cSrcPath := filepath.Join(libDir, "mylib.c")
	objPath := filepath.Join(libDir, "mylib.o")
	arcPath := filepath.Join(libDir, "mylib.a")
	if err := os.WriteFile(cSrcPath, []byte("int mylib_scale(int x) { return x * 9; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	ccCmd := exec.Command(clangBin,
		"--target=thumbv7em-unknown-none-eabihf",
		"-mthumb", "-mcpu=cortex-m7", "-mfloat-abi=hard", "-mfpu=fpv5-d16",
		"-O2", "-c", cSrcPath, "-o", objPath)
	if out, err := ccCmd.CombinedOutput(); err != nil {
		t.Fatalf("compiling mylib.c failed: %v\n%s", err, out)
	}
	arCmd := exec.Command(arBin, "rcs", arcPath, objPath)
	if out, err := arCmd.CombinedOutput(); err != nil {
		t.Fatalf("creating mylib.a failed: %v\n%s", err, out)
	}
	_ = os.Remove(cSrcPath)
	_ = os.Remove(objPath)

	files := map[string]string{
		"go.mod": "module example.com/modulescyaml\n\ngo 1.24\n",
		"sdk/inc/mylib.h": `#ifndef MYLIB_H
#define MYLIB_H
#ifndef MYLIB_BONUS
#error MYLIB_BONUS define missing from modules.C cflags
#endif
int mylib_scale(int x);
#endif
`,
		"target.yaml": `cpu: mps2an500
float: hardfp
modules:
  C:
    - name: ""
      cflags:
        - -Isdk/inc
        - -DMYLIB_BONUS=5
      ldflags:
        - -Lsdk/lib
        - -lmylib.a
`,
		"mylib_test.go": `package modulescyaml

import (
	"C/mylib.h"
	"testing"
)

func TestModulesCArchive(t *testing.T) {
	if got := mylib.mylib_scale(6) + mylib.MYLIB_BONUS; got != 59 {
		t.Fatalf("mylib_scale(6) + MYLIB_BONUS = %d, want 59", got)
	}
}
`,
	}
	for name, body := range files {
		full := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	env := slices.DeleteFunc(os.Environ(), func(kv string) bool {
		return strings.HasPrefix(kv, "CC=") || strings.HasPrefix(kv, "LD=") ||
			strings.HasPrefix(kv, "GOWORK=") || strings.HasPrefix(kv, "GOROOT=")
	})
	env = append(env, "GOWORK=off", "SIGOROOT="+sigoRoot)

	cmd := exec.Command(sigoc, "test", "--no-tui", "-v", "--config", "target.yaml", ".")
	cmd.Dir = dir
	cmd.Env = env
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("sigoc test --config target.yaml failed: %v\n%s", err, out)
	}
}
