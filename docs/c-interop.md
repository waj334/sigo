# Native C Interoperability & CGo

<!-- toc -->
**Contents**

- [Overview](#overview)
  - [Two Entry Points, One Compiler Pipeline](#two-entry-points-one-compiler-pipeline)
- [Native C Header Imports (`import "C/..."`)](#native-c-header-imports-import-c)
  - [Import Path Resolution](#import-path-resolution)
  - [Lowercase Symbols & Go Reserved Keywords](#lowercase-symbols--go-reserved-keywords)
  - [Co-Located `.c` Source Files](#co-located-c-source-files)
- [Standard Go `import "C"` Compatibility](#standard-go-import-c-compatibility)
  - [Preambles, `#cgo` Pragmas & Build Tags](#preambles-cgo-pragmas--build-tags)
  - [CGo Primitive Type Aliases](#cgo-primitive-type-aliases)
  - [Built-In Conversion Helpers (`C.CString`, `C.GoString`, `C.CBytes`, `C.GoBytes`)](#built-in-conversion-helpers-ccstring-cgostring-ccbytes-cgobytes)
  - [Per-Package `static` & `static inline` Isolation](#per-package-static--static-inline-isolation)
  - [Side-Effect-Only `import "C"`](#side-effect-only-import-c)
- [C Types, Record Layouts, Macros & Globals](#c-types-record-layouts-macros--globals)
  - [Structs, Packed Layouts, Unions & Bitfields](#structs-packed-layouts-unions--bitfields)
  - [Macros, Enums & `sizeof_*` Constants](#macros-enums--sizeof_-constants)
  - [External & `volatile` Global Variables](#external--volatile-global-variables)
- [Calling C Functions, Variadics, `errno` & `defer` / `go`](#calling-c-functions-variadics-errno--defer--go)
  - [Zero-Overhead Calls & Ergonomic Argument Coercions](#zero-overhead-calls--ergonomic-argument-coercions)
  - [Direct C Variadic Calls](#direct-c-variadic-calls)
  - [Two-Value `errno` Calls](#two-value-errno-calls)
  - [Using `defer` and `go` with C Calls](#using-defer-and-go-with-c-calls)
- [Callbacks, C Function Pointers, `//export` & Variadic Go Callbacks](#callbacks-c-function-pointers-export--variadic-go-callbacks)
  - [Passing Go Functions to C](#passing-go-functions-to-c)
  - [Calling & Inspecting C Function Pointers (`cgo.Func`)](#calling--inspecting-c-function-pointers-cgofunc)
  - [Exporting Go Functions to C (`//export` & `_cgo_export.h`)](#exporting-go-functions-to-c-export--_cgo_exporth)
  - [Writing C Variadic Callbacks in Go (`cgo.VarArgs` & `cgo.VAList`)](#writing-c-variadic-callbacks-in-go-cgovarargs--cgovalist)
- [Compile-Time Memory Safety (`--safety=strict`) & `cgo.Handle`](#compile-time-memory-safety---safetystrict--cgohandle)
  - [Passing `mem.Ref` & `mem.Mut` to C](#passing-memref--memmut-to-c)
  - [`noescape` Annotations](#noescape-annotations)
  - [Safe Opaque State with `runtime/cgo.Handle`](#safe-opaque-state-with-runtimecgohandle)
  - [`//sigo:trusted` FFI Wrappers](#sigotrusted-ffi-wrappers)
- [Compiler Flags, SDK `modules.C` & Caching](#compiler-flags-sdk-modulesc--caching)
  - [File-Level Directives (`//sigo:cflag`, `//sigo:clib`)](#file-level-directives-sigocflag-sigoclib)
  - [Project-Wide SDK Modules in `target.yaml` (`modules.C`)](#project-wide-sdk-modules-in-targetyaml-modulesc)
  - [Persistent C AST & Bitcode Caches](#persistent-c-ast--bitcode-caches)
- [Formatting & Language Server (`sigoc fmt` & `sigoc lsp`)](#formatting--language-server-sigoc-fmt--sigoc-lsp)
<!-- /toc -->

SiGo provides first-class, **Clang-backed C interoperability** designed for bare-metal embedded firmware. Rather than invoking upstream `cmd/cgo` or routing calls through a runtime `cgocall` stack-switching trampoline, SiGo parses C headers and preambles directly with the target Clang compiler, lowers C operations natively into GoIR/LLVM IR, and links C bitcode into the Go LLVM module **before optimization**.

The result is:
- **Zero call-boundary overhead** — direct C ABI calls (`go.c.call`) with no stack switching or wrapper functions.
- **Cross-language LLVM inlining & LTO** — `static inline` header helpers, `import "C"` preamble functions, and co-located `.c` sources compile to LLVM bitcode and inline directly into Go callers at `-O2`/`-Oz`.
- **Exact target ABI fidelity** — packed structs, unions, anonymous nested aggregates, bitfields, `volatile` accesses, variadics, and multi-return `//export` shims match Clang's exact target layout and calling convention across all supported architectures.
- **Memory-safety integration** — `mem.Ref[T]` / `mem.Mut[T]` borrows and `__attribute__((noescape))` / `#cgo noescape` work natively under `--safety=strict`.

---

## Overview

### Two Entry Points, One Compiler Pipeline

SiGo supports **both** its native header-import syntax (`import "C/..."`) and standard Go CGo (`import "C"`). Both share the exact same Clang AST/layout importer (`compiler/cimport`), GoIR lowering passes, LLVM bitcode merger, borrow checker, and `sigoc lsp` language server—and both can be mixed freely within the same module or package.

| Capability | Native C Import (`import "C/..."`) | Standard Go CGo (`import "C"`) |
| --- | --- | --- |
| Import syntax | `import "C/stdio.h"`, `import "C/./sensor.h"` | Preamble comment + `import "C"` |
| Inline C code in `.go` files | No (use co-located `.c` / `.h` files) | Yes (per-package preamble bitcode unit) |
| `#include`d structs, unions, bitfields, macros, enums, globals | Full Clang AST & layout | Full Clang AST & layout |
| Go reserved-keyword C names (`pkt.type`, `C.select`) | Supported directly | Supported directly |
| Direct C variadics & two-value `errno` calls | Supported | Supported |
| `static inline` / preamble `static` LLVM inlining | Supported | Supported (package-scoped, zero collisions) |
| Upstream `C.int`/`C.uchar`/`C.void` & `C.CString`/`C.GoBytes` | Use Go types & `runtime/cgo` helpers | Built directly into package `C` |
| `//export` + auto-generated `_cgo_export.h` | Supported | Supported |
| `//sigo:safe` + `--safety=strict` `noescape` borrows | Supported | Supported |
| `sigoc lsp` hover, completion & jump-to-`.h` | Supported | Supported |

Use **`import "C/..."`** for new SiGo drivers, HAL wrappers, and SDK bindings where clean Go files without inline C comment blocks are preferred. Use **`import "C"`** when porting existing Go CGo code or when a small inline C wrapper/macro adapter belongs right next to Go code.

---

## Native C Header Imports (`import "C/..."`)

With native C header imports, any C header in the target sysroot, a configured SDK `modules.C` `-I` include path, or your own project directory can be imported as a normal Go package with a `C/` prefix:

```go
package main

import (
	"C/stdio.h"
	"C/./sensor.h"
)

func readFormatted() string {
	var buf [64]int8
	val := sensor.read_raw()
	stdio.snprintf(&buf[0], uintptr(len(buf)), "raw=%d", val)
	return string(buf[:])
}
```

### Import Path Resolution

Paths beginning with `C/` resolve directly to C `#include` directives and derived Go package identifiers:

| Go Import Path | Resolved C Directive | Default Go Package Name |
| --- | --- | --- |
| `"C/stdio.h"` | `#include <stdio.h>` | `stdio` |
| `"C/lwip/pbuf.h"` | `#include <lwip/pbuf.h>` | `pbuf` |
| `"C/./sensor.h"` | `#include "<pkgDir>/sensor.h"` | `sensor` |
| `"C/./sub/my-driver.h"` | `#include "<pkgDir>/sub/my-driver.h"` | `my_driver` |
| `"C/../shared/regs.h"` | `#include "<pkgDir>/../shared/regs.h"` | `regs` |

- Include the `.h` extension explicitly (`"C/.../myheader.h"`) for clarity; if a path omits `.h`/`.hh`/`.hpp` (e.g. `"C/stdio"`), `.h` is appended automatically.
- Paths starting with `C/./` or `C/../` resolve relative to the importing Go file's directory (`#include "..."`). All other `C/` paths resolve through system, sysroot, `//sigo:cflag -I...`, and `modules.C` `-I...` include paths (`#include <...>`).
- Standard Go import aliases work as expected (e.g. `import lwipc "C/./lwip_headers.h"`).

### Lowercase Symbols & Go Reserved Keywords

C identifiers do not follow Go's capitalization export rule and frequently collide with Go keywords (`type`, `func`, `chan`, `default`, `select`, `map`, `range`, `return`, `interface`).

SiGo's parser, typechecker, formatter (`sigoc fmt`), and LSP (`sigoc lsp`) allow **all** non-static C symbols to be accessed by their exact C names—lowercase and Go keywords included:

```go
pkt := sensor.struct_pkt{
	type:    2,
	default: 1,
	func:    onPacket,
}
rc := sensor.select(pkt.type)
```

> **Note:** Standard `gofmt` rejects Go keywords in selector/field positions (`pkt.type`). Format SiGo projects using `sigoc fmt` instead.

### Co-Located `.c` Source Files

Any `.c` files placed in the same directory as a Go package are automatically cross-compiled to LLVM bitcode (`.bc`) using the package's target flags, `//sigo:cflag` directives, `modules.C`, and generated `_cgo_export.h` include path, and merged into the firmware LLVM module before optimization. No separate `Makefile` or C build system is required for small C companions.

---

## Standard Go `import "C"` Compatibility

Standard Go `import "C"` uses the exact same Clang importer and bitcode pipeline without invoking upstream `cmd/cgo`, without requiring a host C compiler, and without staging copies of `$GOMODCACHE`.

```go
package sensor

/*
#cgo CFLAGS: -I${SRCDIR}/include -DSENSOR_REV=2
#cgo LDFLAGS: -lmysensor
#include <stdlib.h>
#include "sensor.h"

static int scale_reading(int raw) {
	return raw * SENSOR_REV + 1;
}
*/
import "C"
import "unsafe"

func ScaledLabel(raw int32) string {
	v := C.scale_reading(C.int(raw))
	cs := C.CString("ok")
	defer C.free(unsafe.Pointer(cs))
	if v > 0 {
		return C.GoString(cs)
	}
	return ""
}
```

### Preambles, `#cgo` Pragmas & Build Tags

- **Standalone and grouped imports:** The comment block immediately preceding `import "C"` or the `"C"` spec inside a grouped `import ( ... )` block is extracted as that file's C preamble. Multiple files in the same Go package have their preambles concatenated into a single per-package C unit, with `#line` directives preserving original `.go` file names and line numbers in Clang diagnostics.
- **`#cgo` directives:** SiGo parses `#cgo [build-tags] CFLAGS|CPPFLAGS|CXXFLAGS|LDFLAGS: ...` lines in preamble comments, evaluates Go build-tag expressions against the active target/user build tags, and expands `${SRCDIR}` to the package's directory.
- **`#cgo noescape` & `#cgo nocallback`:** Recognized and wired into SiGo's borrow checker (`--safety=check|strict`) identically to Clang's `__attribute__((noescape))`.
- **`//go:build cgo`:** SiGo automatically enables the `cgo` build tag across `sigoc build`, `sigoc flash`, `sigoc test`, and `sigoc lsp`, so files guarded with `//go:build cgo` compile out of the box.

### CGo Primitive Type Aliases

When importing `"C"`, SiGo automatically populates all upstream CGo primitive aliases mapped to the target's exact ABI widths:

| CGo Type | C Type | Typical 32-Bit MCU Go Type |
| --- | --- | --- |
| `C.char`, `C.schar`, `C.uchar` | `char`, `signed char`, `unsigned char` | `int8` / `uint8` (per target signedness), `int8`, `uint8` |
| `C.short`, `C.ushort` | `short`, `unsigned short` | `int16`, `uint16` |
| `C.int`, `C.uint` | `int`, `unsigned int` | `int32`, `uint32` |
| `C.long`, `C.ulong` | `long`, `unsigned long` | `int32`, `uint32` (ILP32) / `int64`, `uint64` (LP64) |
| `C.longlong`, `C.ulonglong` | `long long`, `unsigned long long` | `int64`, `uint64` |
| `C.float`, `C.double` | `float`, `double` | `float32`, `float64` |
| `C.complexfloat`, `C.complexdouble` | `float _Complex`, `double _Complex` | `complex64`, `complex128` |
| `C.bool`, `C._Bool` | `bool`, `_Bool` | `bool` |
| `C.size_t`, `C.ssize_t`, `C.uintptr_t`, `C.intptr_t`, `C.ptrdiff_t` | `<stddef.h>` / `<stdint.h>` | `uint32` / `int32` (32-bit targets) |
| `C.int8_t` .. `C.uint64_t` | `<stdint.h>` | `int8` .. `uint64` |
| `C.void` | `void` (e.g. `*C.void`) | `unsafe.Pointer` element target |

### Built-In Conversion Helpers (`C.CString`, `C.GoString`, `C.CBytes`, `C.GoBytes`)

All five standard CGo memory conversion helpers are built directly into package `C` and lowered via native GoIR operations + target libc `malloc`/`strlen`:

| Helper | Signature | Notes |
| --- | --- | --- |
| `C.CString(s)` | `func(string) *C.char` | Allocates `len(s)+1` bytes via `malloc` and NUL-terminates. Caller frees with `C.free(unsafe.Pointer(p))`. |
| `C.CBytes(b)` | `func([]byte) unsafe.Pointer` | Copies `b` into a `malloc` buffer (allocates 1 byte when `len(b) == 0` so non-nil). Caller frees with `C.free(p)`. |
| `C.GoString(p)` | `func(*C.char) string` | Copies a NUL-terminated C string into a Go `string` (`nil` returns `""`). |
| `C.GoStringN(p, n)` | `func(*C.char, C.int) string` | Copies `n` bytes from `p` into a Go `string` (`nil` or `n <= 0` returns `""`). |
| `C.GoBytes(p, n)` | `func(unsafe.Pointer, C.int) []byte` | Copies `n` bytes from `p` into a Go `[]byte` (`nil` or `n <= 0` returns `nil`). |

The same helpers are also available for preamble-free `import "C/..."` code in the **`runtime/cgo`** package: `cgo.CString`, `cgo.CBytes`, `cgo.GoString`, `cgo.GoStringN`, `cgo.GoBytes`, and `cgo.Free`.

### Per-Package `static` & `static inline` Isolation

Each Go package that uses `import "C"` compiles its preamble into its **own** cached LLVM bitcode unit. Any `static` or `static inline` preamble functions referenced from Go receive package-scoped internal wrapper symbols (`__sigo_cinline_<pkgHash>_<name>`) and are internalized when merged into the LLVM module.

- Two different Go packages can both define `static int helper(int x)` (and `static` C globals) in their preambles with **zero linker collisions**.
- At `-O2`/`-Oz`, LLVM inlines those preamble `static` functions directly into their Go callers and eliminates the out-of-line wrapper symbols completely.

### Side-Effect-Only `import "C"`

A `.go` file may import `"C"` purely for `#cgo CFLAGS`/`LDFLAGS` directives or to contribute non-static C definitions (such as weak hooks or hardware handlers) without referencing `C.*` in Go code—SiGo suppresses unused-import errors for `"C"`, matching upstream `cmd/cgo`.

---

## C Types, Record Layouts, Macros & Globals

### Structs, Packed Layouts, Unions & Bitfields

SiGo queries Clang's `-fdump-record-layouts` for the exact target architecture and stores exact byte sizes, alignments, byte offsets, and bitfield offsets/widths in GoIR metadata:

- **Packed structs (`__attribute__((packed))`):** Every field access uses exact byte offsets (`go.c.byte_gep`) and 1-byte aligned loads/stores so unaligned hardware protocol frames never fault or misalign.
- **Unions & anonymous inline aggregates:** Overlapping fields inside `union { ... }` and anonymous nested `struct` / `union` members are promoted and accessed at their exact Clang byte offsets.
- **Bitfields:** Reading and writing C bitfields emits dedicated `go.c.bitfield.load` and `go.c.bitfield.store` operations preserving signedness, bit width, and `volatile` qualification.
- **Opaque/incomplete structs:** Forward-declared C structs without a visible body map to structs embedding `cgo.Incomplete`, allowing typed pointers (`*C.FILE`, `*lwipc.tcp_pcb`) while preventing accidental by-value copies or comparisons.
- **Tag aliases:** C tags are exposed both by typedef name (e.g. `C.vec2`, `sensor.vec2`) and by tag-prefixed name (`C.struct_vec2`, `C.union_reg`, `C.enum_status`).

```c
// sensor.h
struct __attribute__((packed)) frame {
    uint8_t  type;
    uint8_t  flags : 3;
    uint8_t  prio  : 5;
    volatile uint32_t reg;
    union {
        uint32_t raw_u32;
        uint8_t  raw_bytes[4];
    };
};
```

```go
f := sensor.struct_frame{
	type:    2,
	flags:   5,
	prio:    11,
	raw_u32: 0x00000005,
}
// f.raw_bytes[0] == 5, f.flags == 5, f.prio == 11, sensor.sizeof_struct_frame == 10
```

### Macros, Enums & `sizeof_*` Constants

- **Object-like `#define` macros:** Evaluated via Clang (`-dM -E`) into typed/untyped Go constants—supporting integer literals, bit-shift/arithmetic expressions (`(1 << 5) | 0x3`), floats, and string literals.
- **Enums:** Enumerators are exposed as Go constants (`sensor.OK`, `C.CGO_ERR`).
- **`sizeof_*` constants:** For every non-opaque C type, struct, and union, SiGo defines `sizeof_<name>`, `sizeof_struct_<tag>`, and `sizeof_union_<tag>` matching Clang's exact `sizeof(...)` on the target.

### External & `volatile` Global Variables

External C global variables are accessed directly via `go.c.global` (no helper functions required):
- Reads (`x := sensor.ticks`), writes (`sensor.ticks = 0`), and address-of (`&sensor.ticks`) work naturally.
- Variables qualified `volatile` in C emit volatile LLVM loads and stores so hardware registers and ISR-shared flags are never cached in CPU registers or eliminated by LLVM.

---

## Calling C Functions, Variadics, `errno` & `defer` / `go`

### Zero-Overhead Calls & Ergonomic Argument Coercions

C calls lower straight to `go.c.call` using the target's native C ABI. To eliminate boilerplate at Go-to-C call sites, SiGo performs checked compile-time coercions when calling C functions or initializing C struct fields/globals:

- **String constants to `const char *` / `char *`:** Passing a Go string constant (`"v=%d"`) emits a zero-allocation, NUL-terminated `.rodata` string pointer (`go.c.cstring`)—no `C.CString`/`C.free` needed for constant strings.
- **`*T` to `void *` / `const void *`:** Any Go pointer `*T` can be passed directly to a C `void *` parameter without wrapping in `unsafe.Pointer(...)`.
- **`*[N]T` array decay:** A pointer to a fixed-size Go array `*[N]T` decays automatically to `*T` (element 0 pointer) when passed to a C `T *` parameter.

### Direct C Variadic Calls

Variadic C functions (`printf`, `snprintf`, `ioctl`, etc.) are callable directly from both `import "C/..."` and `import "C"`:

```go
var buf [64]C.char
n := C.snprintf(&buf[0], 64, "v=%d %s", C.int(42), "ok")
```

Trailing variadic arguments automatically apply standard C default argument promotions (`float32` → `float64`, `int8`/`int16` → `int32`, `uint8`/`uint16` → `uint32`, and string constants → `.rodata` NUL-terminated `const char *`).

### Two-Value `errno` Calls

Any real C function (excluding the 5 Go-side `C.CString`/`C.GoBytes` helpers) can be called in upstream CGo's two-value `errno` form:

```go
v, err := C.cgo_maybe_fail(flag)
if err != nil {
	// err wraps the target libc errno value (non-nil iff errno != 0)
}
```

### Using `defer` and `go` with C Calls

Both `defer` and `go` work directly on C functions, CGo helpers, and C function pointers:

```go
cs := C.CString("hello")
defer C.free(unsafe.Pointer(cs))

go driver.poll_loop(ctxPtr)
```

Arguments (and dynamic C function-pointer callees) are evaluated immediately at the `defer`/`go` statement site per the Go specification, and the synthesized call wrapper inherits `//sigo:safe` / `//sigo:trusted` attributes from its enclosing function.

---

## Callbacks, C Function Pointers, `//export` & Variadic Go Callbacks

### Passing Go Functions to C

Any non-capturing top-level Go function or non-capturing `func(...) { ... }` literal can be passed directly where C expects a function pointer—in C function arguments, struct fields, or global variables:

```go
func onPacket(user unsafe.Pointer, code int32) int32 {
	scale := *(*int32)(user)
	return code * scale
}

pkt := C.struct_cgo_pkt{
	func: onPacket, // zero-allocation C ABI trampoline (go.c.trampoline)
}
```

Capturing closures cannot be passed as bare C function pointers (C has no closure environment register); pass a `cgo.Handle` or context pointer through the C callback's `void *user` parameter instead.

### Calling & Inspecting C Function Pointers (`cgo.Func`)

C function pointers—whether declared via a typedef (`typedef int (*cb_t)(int);`) or untypedef'd directly on a global or struct field (`extern int (*irq_hook)(int);`)—support full Go ergonomics:

- **Nil checks:** `if C.irq_hook != nil { ... }` compares the raw C function pointer directly against `NULL`.
- **Direct calls:** `res := C.irq_hook(21)` or `res := pkt.func(user, 10)` lowers directly to `go.call_indirect`.
- **Assigning to Go `func` variables:** `var fn func(C.int) C.int = C.irq_hook` wraps non-NULL C function pointers into a zero-allocation Go callable thunk while preserving `NULL` as Go `nil` (`fn == nil`).
- **Calling opaque `void *` function addresses (`cgo.Func`):** When a C API or ROM jump table returns a function address as `unsafe.Pointer` / `void *`, use `cgo.Func[Fn](ptr)`:
  ```go
  import "runtime/cgo"

  // Emits a single direct C-ABI indirect call in the caller's section (e.g. .iram1):
  rc := cgo.Func[func(int32) int32](romEntryPtr)(42)
  ```

### Exporting Go Functions to C (`//export` & `_cgo_export.h`)

Annotate any top-level Go function with `//export CSymbolName` to expose it to C code:

```go
//export GoDivMod
func GoDivMod(a, b C.int) (C.int, C.int) {
	return a / b, a % b
}
```

- SiGo automatically generates `_cgo_export.h` for every package containing `//export` declarations and puts its directory on the include path when compiling C preambles and co-located `.c` files in that package.
- **Single-return & `void` exports** bind directly to the C symbol with zero wrapper overhead.
- **Multi-return (`struct <Name>_return`) and aggregate (`GoString`/`GoSlice`) exports** automatically emit a Clang-compiled C-ABI shim matching `_cgo_export.h` (e.g. handling ARM32 AAPCS `sret` for >4-byte return structs) while keeping the Go function callable normally from Go (`q, rem := GoDivMod(29, 6)`).
- For bare-metal symbols that don't need `_cgo_export.h` (such as linker entry points or weak overrides), `//sigo:export [LinkName]` is also available.

### Writing C Variadic Callbacks in Go (`cgo.VarArgs` & `cgo.VAList`)

To implement a C variadic function (`void log_cb(const char *fmt, ...)`) or a `va_list` callback in Go, use `runtime/cgo`'s compiler-recognized variadic primitives:

```go
import (
	"C/stdio.h"
	"runtime/cgo"
)

// Emitted with the target C variadic (...) calling convention (auto va_start / va_end):
func myLog(fmt *int8, va cgo.VarArgs) int32 {
	// Forward the active va_list directly to C vsnprintf:
	var buf [128]int8
	ap := va.VAList()
	return stdio.vsnprintf(&buf[0], uintptr(len(buf)), fmt, ap)
}

// Or extract typed arguments directly (C va_arg):
func sumInts(count int32, va cgo.VarArgs) int32 {
	var total int32
	for i := int32(0); i < count; i++ {
		total += cgo.NextArg[int32](&va)
	}
	return total
}
```

`cgo.NextVAListArg[T](&ap)` and `cgo.CopyVAList(&dst, &src)` are also provided for explicit `va_list` manipulation across ARM32, RISC-V 32, and Xtensa ABIs.

---

## Compile-Time Memory Safety (`--safety=strict`) & `cgo.Handle`

SiGo's borrow checker (`--safety=check` and `--safety=strict`) understands C pointer constness and escape annotations directly. See [Compile-Time Memory Safety](memory-safety.md) for the full ownership model.

### Passing `mem.Ref` & `mem.Mut` to C

In `//sigo:safe` functions, you can pass checked borrows directly to C pointer parameters without dropping down to raw pointers:

- `mem.Ref[T]` is accepted for `const T *` and `const void *` parameters (enforcing read-only access—passing a `mem.Ref[T]` to a mutable `T *` parameter is a compile-time error).
- `mem.Mut[T]` is accepted for mutable `T *`, `const T *`, `void *`, and `const void *` parameters (enforcing exclusive mutable borrow rules).

### `noescape` Annotations

Inside a `//sigo:safe` function, passing a Go/stack pointer to a C parameter that might retain (escape) that pointer is rejected at compile time. Mark non-escaping C parameters using either:
- Clang's parameter attribute in a `.h` header:
  ```c
  int32_t vec2_sum(const struct vec2 *v __attribute__((noescape)));
  void vec2_scale(struct vec2 *v __attribute__((noescape)), int32_t k);
  ```
- Or `#cgo noescape <funcName>` in an `import "C"` preamble.

```go
//sigo:safe
func scaleAndSum(x, y, k int32) int32 {
	v := C.struct_vec2{x: x, y: y}
	m := mem.BorrowMut(&v)
	C.vec2_scale(m, k)
	r := mem.Borrow(&v)
	return C.vec2_sum(r)
}
```

### Safe Opaque State with `runtime/cgo.Handle`

When a C driver retains a `void *user` context pointer across asynchronous callbacks or interrupts, pin the Go object in the handle table and pass the integer handle instead of a raw Go pointer:

```go
import (
	"runtime/cgo"
	"unsafe"
)

h := cgo.NewHandle(driverState)
defer h.Delete()
driver.register_callback(onEvent, unsafe.Pointer(uintptr(h)))

func onEvent(ctx unsafe.Pointer) {
	st := cgo.Handle(uintptr(ctx)).Value().(*DriverState)
	st.HandleEvent()
}
```

### `//sigo:trusted` FFI Wrappers

For low-level wrappers that call `C.CString`/`C.free`, cast raw pointers, or interface with unannotated vendor SDK headers under `--safety=strict`, annotate the minimal wrapper function with `//sigo:trusted` so callers can remain `//sigo:safe`.

---

## Compiler Flags, SDK `modules.C` & Caching

### File-Level Directives (`//sigo:cflag`, `//sigo:clib`)

When using `import "C/..."` (or alongside `import "C"`), attach compiler and linker flags directly in Go files with `${SRCDIR}` expansion—for example, selecting per-chip SDK headers and prebuilt vendor archives using standard Go build tags (as used in `pkg.si-go.dev/drivers/espressif/esp32`):

```go
//go:build esp32s3

package radio

//sigo:cflag -I${SRCDIR}/include -I${SRCDIR}/include/esp32s3
//sigo:clib -L${SRCDIR}/lib/esp32s3 -T${SRCDIR}/ld/esp32s3_rom.ld phy coexist

import (
	radioc "C/./radio_headers.h"
	"C/stdio.h"
)
```

- `//sigo:cflag <flags...>` adds preprocessor/compiler flags (`-I`, `-D`, `-std=...`) scoped to that package's C header imports, preambles, and co-located `.c` files.
- `//sigo:clib <lib-or-flag...>` adds linker libraries (bare names like `mydriver` become `-lmydriver`; flags starting with `-` such as `-L${SRCDIR}/lib` are passed verbatim).

### Project-Wide SDK Modules in `target.yaml` (`modules.C`)

For board/vendor SDKs shared across multiple packages, declare C modules once in `target.yaml` under `modules.C` (either at the top level or per core under `cores:`). Pass include paths (`-I<dir>`) and preprocessor macros (`-D...`) in `cflags`, and pass library search paths (`-L<dir>`) and libraries (`-l<name>` or `-l<archive>.a`) in `ldflags`:

```yaml
cpu: stm32h747xi-cm7
modules:
  C:
    - name: hal-sdk
      cflags:
        - -DSTM32H747xx
        - -DUSE_HAL_DRIVER
        - -Ivendor/cmsis/Include
        - -Ivendor/hal/Inc
        - -Wno-unused-parameter
      ldflags:
        - -Lvendor/hal/lib
        - -lstm32hal
        - -lcustom_dsp.a
```

Relative paths in `-I<dir>`, `-isystem`, `-iquote`, `-L<dir>`, `-T<script>`, and direct `.a`/`.o` paths resolve relative to `target.yaml` (falling back to the Go module root), while absolute paths are used verbatim. Explicit `.a` names such as `-lcustom_dsp.a` are resolved automatically for `ld.lld`. Both `sigoc build`/`sigoc test` and `sigoc lsp` load `modules.C` automatically from `target.yaml`.

### Persistent C AST & Bitcode Caches

To keep incremental builds fast, SiGo caches parsed Clang header/preamble models and compiled C bitcode units under `$SIGOCACHE` (defaulting to your OS user cache directory under `sigo/`):

- `$SIGOCACHE/cimport-v1/` — JSON-serialized Clang AST, record layouts, and macro tables keyed by target flags, defines, and header dependency timestamps.
- `$SIGOCACHE/cimport-bc-v1/` — Compiled target LLVM bitcode (`.bc`) for `static inline` wrappers, `import "C"` preambles, `//export` ABI shims, and co-located `.c` files with `.d` header-dependency tracking.

Pass `--no-cache` to bypass persistent caches for a build, or run `sigoc clean` to clear cached artifacts.

---

## Formatting & Language Server (`sigoc fmt` & `sigoc lsp`)

- **`sigoc fmt`**: Drop-in Go formatter backed by SiGo's `internal/go/format` that supports Go reserved-keyword C selectors (`pkt.type`, `C.select`) and `//sigo:*` directives cleanly.
- **`sigoc lsp`**: Native Language Server Protocol server over stdio (`sigoc lsp [--config target.yaml] [--cpu ...] [--float ...] [--tags ...]`). It resolves both `import "C/..."` headers and `import "C"` preambles using the exact target Clang configuration and provides:
  - Live Go + C typechecking diagnostics (including `#line`-mapped preamble errors).
  - Autocompletion for C functions, macros, enums, globals, struct/union/bitfield members, lowercase C identifiers, Go-keyword fields, and `//sigo:*` directives.
  - Rich hover cards displaying C signatures, `#define` values, exact target struct sizes, field byte offsets, and bitfield bit offsets/widths.
  - Cross-language **Go-to-Definition** jumping straight from Go call sites or field references into the originating `.h` header file and line number.
