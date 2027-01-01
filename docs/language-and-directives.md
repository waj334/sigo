# Compiler Directives, Embedded Packages & Standard Library

<!-- toc -->
**Contents**

- [Compiler Directives (`//sigo:*` and `//go:*`)](#compiler-directives-sigo-and-go)
  - [Examples](#examples)
- [Embedded Intrinsics & Low-Level Packages](#embedded-intrinsics--low-level-packages)
  - [`volatile` — Memory-Mapped I/O (MMIO)](#volatile--memory-mapped-io-mmio)
  - [`asm` & `asm/register` — Checked Inline Assembly](#asm--asmregister--checked-inline-assembly)
  - [`nonstandard`](#nonstandard)
  - [`sync` Extensions](#sync-extensions)
- [Stack Sizing & Custom Linker Scripts](#stack-sizing--custom-linker-scripts)
- [Supported Standard Library Packages](#supported-standard-library-packages)
  - [Native SiGo Implementations (`src/`)](#native-sigo-implementations-src)
  - [Host Go Standard Library Packages Staged Automatically (`src/index.yaml`)](#host-go-standard-library-packages-staged-automatically-srcindexyaml)
<!-- /toc -->

SiGo compiles Go 1.24+ syntax (including generics, closures, goroutines, channels, `defer`/`panic`/`recover`, range-over-func iterators, and CGo) to bare-metal machine code via MLIR (`GoIR`) and LLVM.

---

## Compiler Directives (`//sigo:*` and `//go:*`)

Directives are placed immediately above a function or variable declaration (with no blank line in between). Both `//sigo:<directive>` and `//go:<directive>` prefixes are accepted for shared directives.

| Directive | Target | Description |
| --- | --- | --- |
| `//sigo:interrupt <VectorSymbol>` | `func()` | Marks the function as a hardware interrupt handler (`nowritebarrier`, exported under `<VectorSymbol>`). |
| `//sigo:section <SectionName>` | `func` or `var` | Places the function or global variable into a custom ELF linker section (e.g. `//sigo:section .qspi_flash` or `//sigo:section .ramfunc`). |
| `//sigo:export [LinkName]` | `func` or `var` | Exports the symbol with external linkage under `LinkName` (or its Go name if omitted). |
| `//export <CName>` | top-level `func` | Standard CGo export: exposes the Go function to C under `<CName>` and generates `_cgo_export.h` (including target C-ABI shims for multi-return/aggregate signatures). See [Native C Interoperability & CGo](c-interop.md). |
| `//sigo:extern <LinkName>` | body-less `func` or `var` | Binds a body-less Go declaration to an external C/assembly symbol `<LinkName>`. |
| `//sigo:cflag <Flags>` | file / package | Passes extra Clang flags (`-I`, `-D`, `-std=...`, expanding `${SRCDIR}`) when parsing `import "C/..."` headers and compiling package C sources/preambles. See [Native C Interoperability & CGo](c-interop.md). |
| `//sigo:clib <LibsOrFlags>` | file / package | Adds C libraries (`foo` -> `-lfoo`) or linker flags (`-L${SRCDIR}/lib`) for packages using C interop. |
| `//sigo:linkage weak` | `func` or `var` | Emits the symbol with weak linkage so application or board packages can override default handlers/hooks. |
| `//sigo:align <Bytes>` | `var` | Enforces minimum byte alignment (power of two) on a global variable (e.g. DMA descriptors or vector tables). On a `//go:embed` variable it aligns the embedded bytes, which constant data otherwise only aligns to 1: use it for a file handed to a DMA engine. |
| `//sigo:required` | `func` or `var` | Prevents dead-code / linker garbage collection from stripping an unreferenced symbol. |
| `//sigo:stacksize <Bytes>` | `func`, `go ...`, or `func(){}` | Overrides the goroutine or coroutine stack size (rounded up to 8 bytes) for a specific function or `go` statement. |
| `//sigo:define <NAME> [VALUE]` | package/file | Passes `-D<NAME>[=<VALUE>]` when preprocessing linker scripts (`.ld`) and assembling `.s`/`.asm` files. `VALUE` is the rest of the line, verbatim, so it can hold a linker-script fragment. `target.yaml`'s `regions` and `linkerDefines` and the `-D` flag override it. Every build tag is also defined, as `_GO_BUILD_TAG_<tag>=1` (any character other than a letter, digit or underscore becomes `_`), so a linker script or assembly file can test one with `#ifdef _GO_BUILD_TAG_nilguard`. |
| `//sigo:asset <path> [args...]` | `var` | Invokes SiGo's asset pipeline on `<path>` for custom binary asset embedding. |
| `//go:embed <pattern>` | `var` (`string`, `[]byte`) | Embeds static files into read-only flash memory (`import _ "embed"`). |
| `//go:inline` / `//go:noinline` | `func` | Controls function inlining in both GoIR and LLVM (`//go:inline` inlines at all optimization levels, `-O0` included; `//go:noinline` forbids inlining and takes precedence). |
| `//go:nosplit` / `//go:nowritebarrier` | `func` | Low-level function attributes for runtime and ISR code. |
| `//sigo:safe` / `//sigo:trusted` | `package` or `func` | Opts code into compile-time borrow checking (`safe`) or marks a low-level hardware/FFI escape hatch (`trusted`). See [Compile-Time Memory Safety](memory-safety.md). |
| `//sigo:affine` / `//sigo:drop` | `struct` / method | Declares a move-only (single-owner) struct and its deterministic RAII cleanup method inserted automatically at scope exit. |
| `//sigo:ro` / `//sigo:mut` / `//sigo:move` | method / interface | Declares receiver mutability (`ro` read-only, `mut` exclusive mutable) or ownership-consuming (`move`) semantics. Inferred automatically on concrete methods with bodies. |
| `//sigo:lifetime <map> [disjoint]` | `func` / interface | Binds returned borrow(s) to input parameter lifetime(s) (e.g. `//sigo:lifetime a\|b` or `//sigo:lifetime m, m disjoint`). |

### Examples

```go
// Place a large lookup table in external QSPI NOR flash:
//sigo:section .qspi_flash
//sigo:align 32
var fontAtlas = [65536]byte{ /* ... */ }

// Hardware timer interrupt service routine:
//sigo:interrupt TIM2_IRQHandler
func tim2ISR() {
	// Avoid heap allocations and blocking channel/mutex ops inside ISRs!
}

// Per-goroutine stack size override:
func startWorker() {
	//sigo:stacksize 8192
	go heavyTLSWorker()
}
```

> **Interrupt Handler Rule**: Interrupt handlers execute preemptively outside goroutine context. Blocking `chan` operations, blocking `sync.Mutex.Lock()`, and `sync.Cond.Wait()` are not allowed in an ISR. Non-blocking channel sends and receives **are** supported inside an ISR when written in a `select` statement with a mandatory `default:` branch (e.g. `select { case ch <- val: default: }`); the compiler rejects bare channel sends/receives, `for range ch`, and `select` without `default:` inside `//sigo:interrupt` functions. You can also use `sync/atomic`, `volatile`, `sync.NewCriticalSection`, or `event.Event.Signal` (to wake a goroutine parked in `Wait` / `WaitTimeout`).

---

## Embedded Intrinsics & Low-Level Packages

### `volatile` — Memory-Mapped I/O (MMIO)
Provides guaranteed single-instruction volatile loads and stores that LLVM will never elide, coalesce, or reorder:
- `volatile.LoadUint8`, `LoadUint16`, `LoadUint32`, `LoadUint64`, `LoadUintptr`, `LoadPointer`
- `volatile.StoreUint8`, `StoreUint16`, `StoreUint32`, `StoreUint64`, `StoreUintptr`, `StorePointer` (and signed `Int*` variants)

### `asm` & `asm/register` — Checked Inline Assembly
Type- and constraint-checked inline assembly lowered directly to LLVM inline asm:

```go
import (
	"asm"
	"asm/register"
)

func readPRIMASK() uint32 {
	var mask uint32
	asm.Inline("mrs {{dst}}, primask", asm.Out(asm.Alias("dst"), &mask))
	return mask
}

func dsb() {
	asm.Inline("dsb sy", asm.Clobber(register.Memory))
}
```

### `nonstandard`
- `nonstandard.PointerOf(fn)` returns the code address (`unsafe.Pointer`) of a declared function (useful for dynamic interrupt vector tables in RAM).

### `sync` Extensions
In addition to standard `Mutex`, `RWMutex`, `WaitGroup`, `Once`, `Cond`, and `Map`, SiGo's `sync` package includes bare-metal interrupt synchronization:
- `sync.DisableInterrupts()` / `sync.EnableInterrupts()`
- `cs := sync.NewCriticalSection(nil); cs.Begin(); ...; cs.End()`

---

## Stack Sizing & Custom Linker Scripts

- **Goroutine stacks (`-s` / `--stack-size`, default `4096`)**: Each `go` statement allocates a fixed stack of `--stack-size` bytes unless overridden with `//sigo:stacksize N`. Formatting floats/integers via `fmt` (`snprintf`) typically requires at least `3–4 KB` at `-O0`.
- **Coroutine stacks (`--coro-stack-size`, default `512`)**: Used by pull iterators (`iter.Pull`).
- **Main stack (`runtime.MainStackSize`)**: Configurable in an `init()` function when `main()` needs a larger stack than the default goroutine stack size.
- **Custom memory layout (`target.ld`)**: Place a `target.ld` file in your package or module root alongside `target.yaml` to define custom `MEMORY` regions or output sections (such as `.qspi_flash` or DMA buffers in uncached `SRAM`).
- **Region selection (`regions`, `linkerDefines`)**: To move code or data into another region of the chip's memory map, such as running from QSPI flash, set `regions` in `target.yaml` instead of writing a linker script (see [Running a Program From External Flash](flashing.md#running-a-program-from-external-flash)).

## Nil Checks Left to the MPU (`nilguard`)

Every dereference that could be of a nil pointer is checked, which costs code at every access. With `--tags=nilguard`, a Cortex-M core with an ARMv7-M MPU (Cortex-M3, M4 and M7) makes the first 4 KB of the address space fault on any access instead, and a fault there becomes the usual `runtime error: invalid memory address or nil pointer dereference` panic, which `recover` catches. A check is then dropped when the access right after it lies wholly within 4 KB of the pointer; others stay. On the GIGA R1 example this saves 27 KB of code at `-O0` and 7 KB at `-Oz`.

- The build fails on cores without that MPU, and the runtime aborts at reset if the MPU is missing.
- Nothing may live in the first 4 KB: the linker scripts move code and data out of it, but the vector table may stay at address 0. Where flash starts at 0 and the program does too (an nRF52840 or SAMD51 without a bootloader), about 3.5 KB of flash after the vector table goes unused. Where address 0 is ITCM (STM32H7, i.MX RT1062), its first 4 KB go unused, and the RT1062's `.fastcode` starts after them.
- On an nRF52840 with a bootloader, Nordic's boot code at 0x0–0xFFF is inside the guard. Nothing calls into it while the program runs, but a program that used Nordic's Bluetooth stack (the SoftDevice) would need it, and can't use `nilguard`.
- The on-target GDB stub (`gdbstub`) still reads and writes the first 4 KB. An external debug probe isn't affected: the MPU doesn't check its accesses. A debugger set to halt on MemManage or HardFault faults halts at every nil access the guard catches, recovered or not.
- The guard uses the highest-numbered MPU region, and enables the MemManage fault.
- A load whose value is never used (`_ = p.f`) is kept volatile, so it still faults. With optimization, LLVM may still drop a load whose value becomes unused later, or move an access past other memory accesses: a nil dereference may then not panic, or panic a few instructions from where a check would have.

## Freestanding Builds (CMSIS Flash Loaders)

A package without `main` built to a `.flm` output is compiled freestanding, as a CMSIS flash loader: `//sigo:export` names its entry points and `//sigo:section DevDscr` places its `FlashDevice`. It runs without the runtime: no heap, scheduler, garbage collector or package initialization, and a panic traps. The language rules that need those are build errors with a source location, not silent changes. See [Writing a Loader in Go](flashing.md#writing-a-loader-in-go).

---

## Supported Standard Library Packages

### Native SiGo Implementations (`src/`)
`arena`, `asm`, `asset`, `bufio`, `cache`, `cmp`, `container/list`, `container/ring`, `crypto` (including hardware-friendly `crypto/tls` via mbedTLS), `embed`, `encoding/binary`, `event`, `encoding/hex`, `fmt`, `io`, `iter`, `log`, `math`, `math/rand`, `mem`, `net` (lwIP TCP/UDP/DNS/SNTP), `nonstandard`, `os` (bare-metal env, stdio hooks, `os.Exit`), `pool`, `reflect`, `runtime`, `runtime/cgo`, `safe/binary`, `safe/bytes`, `safe/collections`, `safe/errors`, `safe/fmt`, `safe/hash`, `safe/io`, `safe/json`, `safe/strconv`, `safe/sync`, `sort`, `sync`, `sync/atomic`, `testing`, `time`, `unsafe`, `volatile`.

### Host Go Standard Library Packages Staged Automatically (`src/index.yaml`)
`bytes`, `cmp`, `context`, `errors`, `io`, `math`, `math/bits`, `net/netip`, `net/url`, `path`, `slices`, `strconv`, `strings`, `unicode`, `unicode/utf8`, `unique`, `weak`.
