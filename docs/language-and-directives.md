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
| `//sigo:extern <LinkName>` | body-less `func` or `var` | Binds a body-less Go declaration to an external C/assembly symbol `<LinkName>`. |
| `//sigo:linkage weak` | `func` or `var` | Emits the symbol with weak linkage so application or board packages can override default handlers/hooks. |
| `//sigo:align <Bytes>` | `var` | Enforces minimum byte alignment (power of two) on a global variable (e.g. DMA descriptors or vector tables). |
| `//sigo:required` | `func` or `var` | Prevents dead-code / linker garbage collection from stripping an unreferenced symbol. |
| `//sigo:stacksize <Bytes>` | `func`, `go ...`, or `func(){}` | Overrides the goroutine or coroutine stack size (rounded up to 8 bytes) for a specific function or `go` statement. |
| `//sigo:define <NAME> [VALUE]` | package/file | Passes `-D<NAME>[=<VALUE>]` when preprocessing linker scripts (`.ld`) and assembling `.s`/`.asm` files. `VALUE` is the rest of the line, verbatim, so it can hold a linker-script fragment. `target.yaml`'s `regions` and `linkerDefines` and the `-D` flag override it. |
| `//sigo:asset <path> [args...]` | `var` | Invokes SiGo's asset pipeline on `<path>` for custom binary asset embedding. |
| `//go:embed <pattern>` | `var` (`string`, `[]byte`) | Embeds static files into read-only flash memory (`import _ "embed"`). |
| `//go:noinline` / `//go:nosplit` / `//go:nowritebarrier` | `func` | Low-level function attributes for runtime and ISR code. |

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

> **Interrupt Handler Rule**: Interrupt handlers execute preemptively outside goroutine context. Blocking `chan` operations, blocking `sync.Mutex.Lock()`, and `sync.Cond.Wait()` panic if called from an ISR; use `sync/atomic`, `volatile`, `sync.NewCriticalSection`, or non-blocking `mailbox` primitives instead. To wake a goroutine from an ISR, call `event.Event.Signal`; the goroutine parks in `Wait` or `WaitTimeout`.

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

## Freestanding Builds (CMSIS Flash Loaders)

A package without `main` built to a `.flm` output is compiled freestanding, as a CMSIS flash loader: `//sigo:export` names its entry points and `//sigo:section DevDscr` places its `FlashDevice`. It runs without the runtime: no heap, scheduler, garbage collector or package initialization, and a panic traps. The language rules that need those are build errors with a source location, not silent changes. See [Writing a Loader in Go](flashing.md#writing-a-loader-in-go).

---

## Supported Standard Library Packages

### Native SiGo Implementations (`src/`)
`asm`, `asset`, `bufio`, `cache`, `cmp`, `container/list`, `container/ring`, `crypto` (including hardware-friendly `crypto/tls` via mbedTLS), `embed`, `encoding/binary`, `event`, `encoding/hex`, `fmt`, `io`, `iter`, `log`, `mailbox`, `math`, `math/rand`, `net` (lwIP TCP/UDP/DNS/SNTP), `nonstandard`, `os` (bare-metal env, stdio hooks, `os.Exit`), `pool`, `reflect`, `runtime`, `sort`, `sync`, `sync/atomic`, `testing`, `time`, `unsafe`, `volatile`.

### Host Go Standard Library Packages Staged Automatically (`src/index.yaml`)
`bytes`, `cmp`, `context`, `errors`, `io`, `math`, `math/bits`, `net/netip`, `net/url`, `path`, `slices`, `strconv`, `strings`, `unicode`, `unicode/utf8`, `unique`, `weak`.
