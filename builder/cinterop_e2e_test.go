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

	"c/stdio"
	"c/./sensor.h"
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
	"c/./bridge.h"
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
	"c/./bridge.h"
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
	"c/./esc.h"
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
	"c/./mut.h"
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
