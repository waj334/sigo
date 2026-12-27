# Manual Memory Management (`mem`, `arena`, and `--gc=none`)

<!-- toc -->
**Contents**

- [Choosing a Memory Strategy](#choosing-a-memory-strategy)
- [Architecture & Implementation Details](#architecture--implementation-details)
  - [GC Root Ranges](#gc-root-ranges)
  - [Goroutine-Scoped Ambient Allocator (`g.alloc`)](#goroutine-scoped-ambient-allocator-galloc)
  - [GoIR Compiler Intrinsics](#goir-compiler-intrinsics)
  - [Manual Block Layout & Built-In Containers](#manual-block-layout--built-in-containers)
- [Package `arena` — Scoped Bump Arenas](#package-arena--scoped-bump-arenas)
  - [API Reference](#api-reference)
  - [Example: Static SRAM Telemetry Request Parser](#example-static-sram-telemetry-request-parser)
- [Package `mem` — Ownership-Typed Manual Memory](#package-mem--ownership-typed-manual-memory)
  - [Why Ownership-Typed Wrappers?](#why-ownership-typed-wrappers)
  - [API Reference](#api-reference-1)
  - [Example: Zero-GC Camera/Display Frame Pipeline](#example-zero-gc-cameradisplay-frame-pipeline)
  - [Example: Hybrid MQTT Gateway (GC + `mem` + `arena`)](#example-hybrid-mqtt-gateway-gc--mem--arena)
- [Disabling the Garbage Collector (`--gc=none`)](#disabling-the-garbage-collector---gcnone)
- [Testing for Use-After-Free and Leaks (`-tags memcheck`)](#testing-for-use-after-free-and-leaks--tags-memcheck)
- [Don't Do vs. Do This Instead](#dont-do-vs-do-this-instead)
- [Common Pitfalls & Golden Rules](#common-pitfalls--golden-rules)
<!-- /toc -->

SiGo gives you full standard Go with an incremental tricolor garbage collector by default, **plus** two standard-library packages—`arena` and `mem`—and a `--gc=none` build mode for deterministic, zero-GC-pause firmware. Everything uses 100% standard Go syntax so `gofmt`, `go/types`, and GoLand work without modification.

---

## Choosing a Memory Strategy

| Mechanism | Memory Safety | GC Pause / Overhead | Lifetime Model | Best Use Cases |
| --- | --- | --- | --- | --- |
| **Compiler stack & static promotion** *(automatic)* | 100% safe | Zero | Lexical scope or program lifetime | Local `make([]T, N)` (up to 256 B), slice literals, package-level `make(chan T, N)` and `make([]T, N)` |
| **Default GC heap** | 100% safe | Incremental mark + brief STW remark | Automatic | Control plane, long-lived shared config, infrequent allocations, arbitrary object graphs |
| **`package arena`** (`FromBuffer` / `New` + `Run*`) | Scope discipline + `-tags memcheck` return auditing | Zero GC allocs; O(1) bulk `Reset()` / `Free()` | Request, packet, frame, or phase lifetime | HTTP/MQTT/CBOR/JSON parsing, formatting, string splitting, UI layout passes, scratch buffers |
| **`package mem`** (`Box`, `Slice`, `Chan`, `Map`) | Compile-time ownership types + `-tags memcheck` poisoning/headers | Zero GC allocs; deterministic per-object `Free()` | Independent, cross-goroutine, or long-lived dynamic lifetime | Camera/display framebuffers in PSRAM/SDRAM, DMA rings, long-lived route/connection tables, audio buffers |
| **`--gc=none`** (`gc: none` in `target.yaml`) | Manual / static discipline | Zero GC runtime, zero write barriers | Static, arena, or manual | Hard real-time cores (e.g. Cortex-M4 DSP/radio core), minimal-Flash targets |

> **Start with the simplest safe tier:** Rely on automatic stack/static promotion and the GC first. Introduce `arena.Run*` on hot request/packet paths to eliminate GC churn without changing callee signatures. Reach for `mem.Box`/`Slice`/`Chan`/`Map` when large or long-lived objects cross goroutines with independent lifetimes.

---

## Architecture & Implementation Details

```
User / Driver Code
  ├── package arena  (bump arenas, static SRAM slabs, Run..Run10 ambient scope)
  └── package mem    (ownership-typed Box, Slice, Chan, Map + compiler intrinsics)
         │
         ▼
compiler/ssa (intrinsic lowering -> GoIR dialect ops, never direct runtime.* calls)
  ├── go.type.has_pointers<T>  -> compile-time !go.bool constant (folded in GoIR)
  ├── go.type_descriptor_addr  -> !go.ptr<runtime._type> (zero any-boxing)
  └── go.noescape(%p)          -> breaks escape dataflow in HeapEscapePass
         │
         ▼
goir/lib/Go/Transforms/
  ├── Canonicalizer            (folds go.type.has_pointers -> eliminates dead branches)
  ├── HeapEscapePass           (honors go.noescape; stack-promotes small slices)
  ├── InsertGCWriteBarrierPass (skipped under --gc=none / freestanding)
  └── LowerToCore / LLVM       (erases go.noescape to identity; lowers type descriptors)
         │
         ▼
src/runtime/
  ├── gc.go          (word-aligned gcRootRange registry; g.alloc fast path; allocGC)
  ├── mem_bridge.go  (arenaAllocFast; //sigo:export hooks for mem and arena)
  ├── chan.go        (channelMakeManual / channelFreeManual)
  └── map.go         (per-map manual flag; cCalloc/cFree buckets & entries)
```

### GC Root Ranges

Manual memory (`cCalloc` and static `//sigo:section` buffers) is not tracked in the GC's `startBitmap` / `allocBitmap`, so the collector never frees it—and by default would not scan inside it. If a manual block or arena holds pointers to GC-managed values (such as a `string`, `[]byte`, or GC `*T`), the GC must scan that span as roots so live GC objects are not prematurely collected.

- `runtime.gcAddRootRange(base, size)` registers a word-aligned `[base, end)` span in an O(1) doubly-linked list protected by `gcMu`.
- The collector scans all registered root ranges in **incremental `markStep()`** (`gcScanManualRoots`), in **STW `remark()`**, and in **`fullGCLocked()`**.
- Because STW `remark()` re-scans every root range atomically before sweeping, storing a GC pointer into a registered manual block is GC-sound even without per-store write barriers.
- **Zero cost for pointer-free data:** For POD types where `mem.HasPointers[T]() == false` (such as `[]uint16` pixel buffers, `[]byte` packets, or numeric structs), the root-registration branch is dead-code-eliminated at compile time.

### Goroutine-Scoped Ambient Allocator (`g.alloc`)

Each `runtime.goroutine` has an `alloc *_arenaState` field (default `nil`):

- `runtime.alloc(size)` checks `if g := getg(); g != nil && g.alloc != nil { return arenaAllocFast(g.alloc, size) }` (one load + branch when unused).
- `arenaAllocFast` bump-allocates with 8-byte alignment and zero-fills directly from the active slab without acquiring `gcMu` or touching GC bitmaps.
- Because `runtime.alloc` is the single allocation entry point for Go built-ins, entering `arena.Run*` transparently redirects `make([]T, ...)`, `append` growth, `make(map[K]V)`, `make(chan T, N)`, `string` conversions/concatenation, closures, interface boxing, and stdlib calls (`strings.Split`, `fmt.Sprintf`, etc.) into the arena.
- **Bypasses via `runtime.allocGC`:**
  - `arena.Clone`, `arena.CloneSlice`, and `arena.CloneString` allocate via `allocGC`, so they copy values onto the GC heap even when called directly inside an `arena.Run*` return expression.
  - Runtime-internal descriptors—`goroutine` structs in `addGoroutine`, `deferFrame` in `deferPush`, and `_panicFrame` in `_panic`—always allocate via `allocGC`, so spawning a goroutine, deferring cleanup, or panicking inside a full/temporary arena can never corrupt the scheduler or unwind stack.
- **Child goroutines do not inherit `g.alloc`:** A goroutine launched with `go fn()` inside `arena.Run` starts with `child.alloc = nil`.

### GoIR Compiler Intrinsics

`package mem` exposes two compiler intrinsics (plus an internal `typeDescriptor[T]` helper) implemented as GoIR dialect operations:

| Intrinsic | GoIR Op | Behavior |
| --- | --- | --- |
| `mem.HasPointers[T]() bool` | `go.type.has_pointers` | Evaluates recursively over named types, structs, and non-zero-length arrays. Returns `true` for pointers, `unsafe.Pointer`, slices, strings, maps, chans, interfaces, and functions/closures; `false` for scalars, `uintptr`, `[0]*T`, and POD aggregates. Folded by `TypeHasPointersOp::fold` during canonicalization so `if mem.HasPointers[T]()` eliminates dead branches before LLVM lowering. |
| `mem.NoEscape[T](p *T) *T` | `go.noescape` | Treated as `DoesNotEscape` in `HeapEscapePass` (and preserves `NonHeap` provenance in `InsertGCWriteBarrierPass`). Erased to zero instructions in `LowerToCore`. |
| `mem.typeDescriptor[T]()` *(internal)* | `go.type_descriptor_addr` | Emits the address of `T`'s `runtime._type` descriptor global directly without boxing into `any`, used by `mem.MakeChan` and `mem.MakeMap`. |

### Manual Block Layout & Built-In Containers

- **Aligned blocks (`mem.Box`, `mem.Slice`, `mem.AllocBytes`):** Every allocation reserves a hidden `blockHeader` immediately before the aligned payload address (`payload - sizeof(blockHeader)`). In release builds, `blockHeader` is 2 words (`rawPtr`, `root`); under `-tags memcheck`, it adds `{size, magic, freed}` to validate frees and poison payloads. Alignment can be any power of two (including 32- or 64-byte cache-line/DMA alignment).
- **Manual channels (`mem.Chan`):** `channelMakeManual` allocates `_chanState` plus the inline ring buffer in a single `cCalloc` block, registering the ring buffer as a GC root range only when `mem.HasPointers[T]() == true`. `Free()` unregisters the root range and calls `cFree`.
- **Manual maps (`mem.Map`):** `mapMakeManual` tags `mapState.manual = true`. Bucket arrays and `(key, value)` entries are allocated with `cCalloc` (with per-entry GC root ranges when `HasPointers[K]() || HasPointers[V]()`). `Delete` and `Clear` free entries immediately via `cFree`, and `Free()` releases all remaining entries, buckets, and `mapState`.

---

## Package `arena` — Scoped Bump Arenas

Use `arena` whenever a group of allocations shares a single lifetime (one HTTP/MQTT request, one frame decode, one serialization pass) and you want to run unmodified Go and stdlib code with zero GC allocations.

### API Reference

```go
type Options struct {
	// PointerFree skips GC root-range registration (zero GC scan cost).
	// Only safe when nothing allocated in the arena holds GC pointers.
	PointerFree bool
	// Growable chains additional cCalloc slabs when the initial slab fills.
	// Defaults to true for New and false for FromBuffer.
	Growable bool
}

// Constructors
func New(initialBytes int, opts ...Options) *Arena
func FromBuffer(buf []byte, opts ...Options) *Arena

// Scoped ambient execution (arities 0..10; type parameters inferred from fn).
// Always restores previous g.alloc via defer (including across panics).
// There is intentionally no Bind/Unbind API.
func Run(a *Arena, fn func())
func Run1[R1 any](a *Arena, fn func() R1) R1
func Run2[R1, R2 any](a *Arena, fn func() (R1, R2)) (R1, R2)
// ... through Run10[R1..R10 any](...)

// Direct allocations (usable outside Run*)
func NewValue[T any](a *Arena) *T
func MakeSlice[T any](a *Arena, length, capacity int) []T

// Escape helpers: allocate on the GC heap via runtime.allocGC (bypassing g.alloc)
func Clone[T any](v T) T
func CloneSlice[T any](s []T) []T
func CloneString(s string) string

// Lifecycle & introspection
func (a *Arena) Reset() // O(1) rewind; releases overflow slabs; retains first slab
func (a *Arena) Free()  // Unregisters GC roots and frees heap-owned slabs
func (a *Arena) Used() int
func (a *Arena) Cap() int
```

### Example: Static SRAM Telemetry Request Parser

This handler places a 16 KB scratch arena in internal SRAM (`//sigo:section`), parses raw key-value payloads with ordinary Go maps, slices, and `strings.Split`, exports only the cloned result string, and resets in O(1) after every request.

```go
package main

import (
	"arena"
	"errors"
	"strings"
)

// Place the 16 KB scratch buffer in fast internal SRAM (zero heap malloc/free).
//
//sigo:section .ram_d1
var requestArenaBuf [16 * 1024]byte

// Sentinel errors live in static .rodata (never allocated in the arena).
var (
	errMalformedRequest = errors.New("malformed request")
	errMissingDeviceID  = errors.New("missing device id")
)

type TelemetrySummary struct {
	DeviceID string
	AvgMilli int32
	Samples  int
}

func handleRequest(scratch *arena.Arena, raw []byte) (TelemetrySummary, error) {
	// Reset after every request (O(1); under -tags memcheck, poisons the slab
	// with 0xDE so any escaped pointer fails immediately on next access).
	defer scratch.Reset()

	// Run2 infers (TelemetrySummary, error) from fn. Under -tags memcheck,
	// Run2 audits both return values before returning and panics if any
	// pointer, string, slice, or error still points into scratch.
	return arena.Run2(scratch, func() (TelemetrySummary, error) {
		body := string(raw)
		fields := make(map[string]string, 16)
		samples := make([]int32, 0, 32)

		for _, line := range strings.Split(body, "\n") {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			k, v, ok := strings.Cut(line, "=")
			if !ok {
				return TelemetrySummary{}, errMalformedRequest
			}
			fields[k] = v
			if strings.HasPrefix(k, "s") {
				samples = append(samples, parseMilli(v))
			}
		}

		devID, ok := fields["device"]
		if !ok || devID == "" {
			return TelemetrySummary{}, errMissingDeviceID
		}

		var total int64
		for _, v := range samples {
			total += int64(v)
		}
		var avg int32
		if len(samples) > 0 {
			avg = int32(total / int64(len(samples)))
		}

		// CloneString copies ONLY the small final string onto the GC heap
		// via runtime.allocGC (bypassing g.alloc).
		label := fields["zone"] + ":" + devID
		return TelemetrySummary{
			DeviceID: arena.CloneString(label),
			AvgMilli: avg,
			Samples:  len(samples),
		}, nil
	})
}

func parseMilli(s string) int32 {
	var n int32
	for i := 0; i < len(s); i++ {
		if c := s[i]; c >= '0' && c <= '9' {
			n = n*10 + int32(c-'0')
		}
	}
	return n
}

func main() {
	// Growable: false enforces a hard 16 KB ceiling (deterministic SRAM budget).
	scratch := arena.FromBuffer(requestArenaBuf[:], arena.Options{
		PointerFree: false, // map[string]string holds string pointers; scan as GC root
		Growable:    false,
	})
	defer scratch.Free()

	req := []byte("zone=lab1\ndevice=node07\ns0=2150\ns1=2210\ns2=2180\n")
	for i := 0; i < 1000; i++ {
		summary, err := handleRequest(scratch, req)
		if err != nil {
			println("error:", err.Error())
			continue
		}
		if i == 0 {
			println("device:", summary.DeviceID, "avg:", summary.AvgMilli, "n:", summary.Samples)
		}
	}
}
```

---

## Package `mem` — Ownership-Typed Manual Memory

Use `mem` for objects with **independent, long-lived, or cross-goroutine lifetimes** where a scoped arena does not fit (such as framebuffers handed from a capture goroutine to a display goroutine, or long-lived routing tables).

### Why Ownership-Typed Wrappers?

In Go, bare `*T`, `[]T`, `chan T`, and `map[K]V` carry no allocator provenance. If manual allocation returned bare `[]T` and `mem.FreeSlice([]T)` took a bare `[]T`, it would be easy to:
- Grow a manual slice with built-in `append` (leaking the original manual buffer and passing a GC slice to `FreeSlice`).
- Pass a GC or stack slice to `mem.Append` or `mem.FreeSlice`.
- Capture an outdated slice header in `defer mem.FreeSlice(s)` before `mem.Append` reallocates it (causing a double-free).

To eliminate all three bugs at compile time, `package mem` exposes ownership-typed generic wrappers (`Box[T]`, `Slice[T]`, `Chan[T]`, `Map[K, V]`):
1. **Allocator provenance is in the type:** `Free()`, `Append()`, and `Resize()` are methods exclusively on `mem.*` types—you cannot accidentally pass a GC `*T` or `[]T` to `Free()`, nor overwrite a `mem.Slice[T]` with built-in `append`.
2. **In-place pointer-receiver lifecycle:** `s.Append(...)`, `s.Resize(...)`, and `s.Free()` mutate the `mem.Slice[T]` in place, so `defer s.Free()` always frees the latest backing buffer even after multiple reallocations, and `Free()` clears the handle to `nil`.
3. **Capacity-clamped borrowed views:** `s.View()` and `s.SubView(lo, hi)` return a 3-index slice with `cap == len` (`s.data[:n:n]`). Passing `s.View()` to any function that calls built-in `append(v, x)` forces a separate GC allocation instead of silently mutating `s`'s spare capacity.

### API Reference

| Type | Constructor & Lifecycle | Operations & Borrowed Views |
| --- | --- | --- |
| `mem.Box[T]` | `mem.New[T]() Box[T]`<br>`(*Box[T]).Free()` | `Get() *T`, `Value() T`, `Set(v T)`, `IsNil() bool` |
| `mem.Slice[T]` | `mem.MakeSlice[T](len, cap int) Slice[T]`<br>`(*Slice[T]).Free()` | `Append(elems ...T)`, `Resize(newCap int)`, `SetLen(n int)`, `Reset()`, `Len() int`, `Cap() int`, `IsNil() bool`, `Get(i int) T`, `Set(i int, v T)`, `At(i int) *T`, `View() []T` *(cap == len)*, `SubView(lo, hi int) []T` *(cap == len)*, `Clone() []T` |
| `mem.Chan[T]` | `mem.MakeChan[T](cap int) Chan[T]`<br>`(*Chan[T]).Free()` | `Close()`, `Send(v T)`, `Recv() (T, bool)`, `Len() int`, `Cap() int`, `IsNil() bool`, `View() chan T` |
| `mem.Map[K, V]` | `mem.MakeMap[K, V](hint int) Map[K, V]`<br>`(*Map[K, V]).Free()` | `Get(k K) V`, `Lookup(k K) (V, bool)`, `Set(k K, v V)`, `Delete(k K)`, `Clear()`, `Len() int`, `IsNil() bool`, `View() map[K]V` |
| Raw / Intrinsics | `mem.AllocBytes(size, align uintptr) unsafe.Pointer`<br>`mem.FreeBytes(ptr unsafe.Pointer)` | `mem.HasPointers[T]() bool`, `mem.NoEscape[T](p *T) *T`, `mem.MemCheckStats() Stats` |

### Example: Zero-GC Camera/Display Frame Pipeline

Frames are allocated by the producer, transferred by value (`mem.Box[Frame]`) over a manual channel to a consumer goroutine, tracked in a manual map, and explicitly released after rendering. `mem.HasPointers[uint16]() == false` eliminates GC root registration on every pixel buffer, and `mem.NoEscape` keeps the stack-local DMA descriptor off the heap across an interface call.

```go
package main

import "mem"

const (
	frameWidth  = 320
	frameHeight = 240
	framePixels = frameWidth * frameHeight
)

type Frame struct {
	Seq    uint32
	Width  uint16
	Height uint16
	Pixels mem.Slice[uint16] // 153,600 B POD (HasPointers[uint16]() == false -> 0 GC root cost)
}

func allocFrame(seq uint32) mem.Box[Frame] {
	f := mem.New[Frame]()
	fp := f.Get()
	fp.Seq = seq
	fp.Width = frameWidth
	fp.Height = frameHeight
	fp.Pixels = mem.MakeSlice[uint16](framePixels, framePixels)
	return f
}

func releaseFrame(f *mem.Box[Frame]) {
	if f.IsNil() {
		return
	}
	f.Get().Pixels.Free()
	f.Free()
}

type DMADescriptor struct {
	SrcAddr uintptr
	DstAddr uintptr
	Count   uint32
}

type DMAController interface {
	Submit(desc *DMADescriptor)
}

type FakeDMA struct{}

//go:noinline
func (FakeDMA) Submit(desc *DMADescriptor) {
	// Consumes desc synchronously before returning.
	_ = desc.Count
}

type FrameStats struct {
	Seq      uint32
	Checksum uint32
}

func main() {
	frameQueue := mem.MakeChan[mem.Box[Frame]](2)
	defer frameQueue.Free()

	active := mem.MakeMap[uint32, FrameStats](8)
	defer active.Free()

	done := mem.MakeChan[struct{}](1)
	defer done.Free()

	var dma DMAController = FakeDMA{}

	// Pass ch.View() as <-chan so the worker cannot accidentally Free the channel.
	go func(in <-chan mem.Box[Frame]) {
		checksums := mem.MakeSlice[uint32](0, 4)
		defer checksums.Free() // Pointer receiver: always frees the latest grown buffer!

		for f := range in {
			pixels := f.Get().Pixels.View() // cap-clamped borrowed []uint16

			// Keep DMA descriptor on the stack across the interface call.
			desc := DMADescriptor{
				SrcAddr: uintptr(len(pixels)),
				DstAddr: 0x20000000,
				Count:   uint32(len(pixels) * 2),
			}
			dma.Submit(mem.NoEscape(&desc))

			var sum uint32
			for i := 0; i < len(pixels); i += 64 {
				sum += uint32(pixels[i])
			}
			checksums.Append(sum)
			active.Set(f.Get().Seq, FrameStats{Seq: f.Get().Seq, Checksum: sum})

			// Deterministic reclamation with zero GC pause.
			releaseFrame(&f)
		}

		println("rendered frames:", checksums.Len())
		done.Send(struct{}{})
	}(frameQueue.View())

	// Producer: capture frames and transfer ownership to consumer.
	for seq := uint32(1); seq <= 10; seq++ {
		f := allocFrame(seq)
		f.Get().Pixels.Set(0, uint16(seq*17))
		f.Get().Pixels.Set(framePixels-1, uint16(seq*31))
		frameQueue.Send(f)
		// Ownership transferred: producer must not touch f after Send.
	}

	frameQueue.Close()
	_, _ = done.Recv() // Synchronize before Free on frameQueue / active / done!
	println("tracked entries:", active.Len())
}
```

### Example: Hybrid MQTT Gateway (GC + `mem` + `arena`)

Most real firmware combines all three models cleanly:

```go
package gateway

import (
	"arena"
	"mem"
	"strings"
)

// Long-lived shared configuration stays on the GC heap.
type Config struct {
	Prefix string
}

type Route struct {
	Topic string
	Scale int32
}

type Gateway struct {
	cfg     *Config                 // GC-managed
	routes  mem.Map[string, Route]  // manual long-lived table
	scratch *arena.Arena            // reused per incoming packet
	buf     [4096]byte
}

func New(cfg *Config) *Gateway {
	g := &Gateway{
		cfg:    cfg,
		routes: mem.MakeMap[string, Route](8),
	}
	g.scratch = arena.FromBuffer(g.buf[:])
	return g
}

func (g *Gateway) Close() {
	g.scratch.Free()
	g.routes.Free()
}

func (g *Gateway) AddRoute(key string, r Route) {
	g.routes.Set(key, r)
}

func (g *Gateway) DecodePacket(payload []byte) (string, int32, bool) {
	defer g.scratch.Reset()

	return arena.Run3(g.scratch, func() (string, int32, bool) {
		parts := strings.Split(string(payload), ":")
		if len(parts) != 2 {
			return "", 0, false
		}
		rt, ok := g.routes.Lookup(parts[0])
		if !ok {
			return "", 0, false
		}
		fullTopic := g.cfg.Prefix + "/" + rt.Topic
		val := parseMilli(parts[1]) * rt.Scale
		return arena.CloneString(fullTopic), val, true
	})
}
```

---

## Disabling the Garbage Collector (`--gc=none`)

For hard real-time cores or minimal-Flash targets where all dynamic memory is managed through static buffers, `arena`, and `mem`, you can disable the garbage collector entirely:

- **CLI:**
  ```sh
  sigoc build --gc=none ./cmd/firmware
  sigoc test  --gc=none ./pkg/dsp
  ```
- **`target.yaml`** (top-level or per-core in multi-core AMP targets; `--gc` on the CLI overrides `target.yaml`):
  ```yaml
  cpu: stm32h747xi-cm4
  opt: z
  gc: none
  ```
- **GoLand / IntelliJ SiGo plugin:** Set **Garbage collector** to `none` in the **Build** section of any SiGo Build, Flash, Test, or Debug run configuration (leave empty to inherit `target.yaml`'s `gc:` setting).

What `--gc=none` does:
1. Adds the `nogc` build tag (`src/runtime/gc_mode_none.go`), disabling the `gcmain` collector loop and making `runtime.GC()` a no-op (retired goroutine stacks are still reaped).
2. Attaches the `go.no_gc` module attribute so `InsertGCWriteBarrierPass` is skipped (eliminating write-barrier overhead on every pointer store).
3. Routes any remaining `runtime.allocGC` allocations directly to `cCalloc` (never reclaimed unless allocated inside an `arena` or freed via `mem`).

---

## Testing for Use-After-Free and Leaks (`-tags memcheck`)

Microcontrollers lack an MMU for virtual page unmapping (`mprotect(PROT_NONE)`), so SiGo provides deterministic UAF and leak detection under `-tags memcheck` with **zero cost in normal release builds**:

```sh
sigoc test -t memcheck ./...
```

What `-tags memcheck` enables:

1. **Arena return-value escape auditor (`arena.Run1..Run10`):**
   Before returning `(r1, ...)` to the caller, `Run1..Run10` walks every returned value whose type has `mem.HasPointers[Ri]() == true` (pointers, strings, slices, structs, arrays, maps, chans, closures, and `error`/interfaces via `internal/abi`). If any reachable address falls inside a slab owned by the arena, it **panics immediately** at the return boundary before `Reset()` or `Free()` even runs.
2. **Deterministic `0xDE` poisoning:**
   - `Arena.Reset()` and `Arena.Free()` overwrite slab bytes with `0xDE`.
   - `mem.Box.Free()`, `mem.Slice.Free()`, and `mem.FreeBytes()` overwrite freed payload bytes with `0xDE` before calling `cFree`.
   Any dangling pointer, `View()`, or string reads `0xDEDEDEDE` immediately instead of silently appearing to work until overwritten later.
3. **Header validation & double-free detection:**
   Every `mem` block carries `{size, magic: 0x5160AEAE, freed}` in its guard header:
   - Freeing an aliased copy of an already-freed `mem.Box` or `mem.Slice` panics (`mem memcheck: double free`).
   - Calling `mem.FreeBytes` on a GC pointer, stack pointer, or interior pointer panics (`mem memcheck: invalid free`).
   - Calling `Arena.Free()` twice or `Arena.Reset()` on a freed arena panics.
4. **Active-waiter & leak checks:**
   - `mem.Chan.Free()` panics if any goroutine is still parked sending or receiving on the channel.
   - `mem.MemCheckStats()` (`LiveAllocs`, `LiveBytes`, `LiveChans`, `LiveMaps`) and `arena.Stats()` (`LiveArenas`) let tests assert zero leaks:

```go
func TestNoLeaks(t *testing.T) {
	beforeMem := mem.MemCheckStats()
	beforeArena := arena.Stats()

	runWorkload()

	if after := mem.MemCheckStats(); after != beforeMem {
		t.Fatalf("mem leak: before=%+v after=%+v", beforeMem, after)
	}
	if after := arena.Stats(); after != beforeArena {
		t.Fatalf("arena leak: before=%+v after=%+v", beforeArena, after)
	}
}
```

---

## Don't Do vs. Do This Instead

### 1. Returning uncloned data from `arena.Run*`

**Don't do:**
```go
func parseHost(a *arena.Arena, raw []byte) string {
	defer a.Reset()
	return arena.Run1(a, func() string {
		// BUG: string(raw) allocates inside `a`; Reset() invalidates it!
		return strings.TrimSpace(string(raw))
	})
}
```

**Do this instead:**
```go
func parseHost(a *arena.Arena, raw []byte) string {
	defer a.Reset()
	return arena.Run1(a, func() string {
		host := strings.TrimSpace(string(raw))
		return arena.CloneString(host) // Allocates on GC heap via runtime.allocGC
	})
}
```

### 2. Returning `fmt.Errorf` from inside `arena.Run*`

`fmt.Errorf` allocates its formatted message string and error struct via `runtime.alloc`, which points into the active arena.

**Don't do:**
```go
return arena.Run2(a, func() (int, error) {
	// BUG: error string lives in `a` and becomes UAF after a.Reset()!
	return 0, fmt.Errorf("bad key %s", k)
})
```

**Do this instead:**
```go
var errBadKey = errors.New("bad key") // Static sentinel in .rodata

return arena.Run2(a, func() (int, error) {
	// Option A: return a static sentinel error (zero allocation).
	return 0, errBadKey
	// Option B: clone the formatted message before wrapping it.
	// msg := arena.CloneString(fmt.Sprintf("bad key %s", k))
	// return 0, errors.New(msg) // Note: allocate error outside Run* or clone!
})
```
> **Note on `errors.New` inside `Run*`:** Even if `msg` is cloned, `errors.New(msg)` itself allocates `&errorString{msg}` inside `a` while inside `Run*`. Return a static sentinel error or return `(result, arena.CloneString(errMsg))` and construct the `error` outside `Run*`.

### 3. Passing arena memory to a background goroutine

**Don't do:**
```go
defer a.Reset()
arena.Run(a, func() {
	pkt := parsePacket(raw) // Allocated in `a`
	go processAsync(pkt)    // BUG: `a.Reset()` runs before processAsync finishes!
})
```

**Do this instead:**
```go
defer a.Reset()
payload := arena.Run1(a, func() []byte {
	pkt := parsePacket(raw)
	return arena.CloneSlice(pkt.Payload) // Copy out to GC heap (or mem.Slice)
})
go processAsync(payload)
```
Or, if you want the goroutine to read directly from the arena, synchronize (`<-done`) **before** calling `a.Reset()` / `a.Free()`.

### 4. Marking an arena `PointerFree: true` when it stores GC pointers

**Don't do:**
```go
// BUG: map[string]string and structs holding GC strings contain GC pointers!
// With PointerFree: true, GC will not scan the arena and can collect live strings.
a := arena.FromBuffer(buf[:], arena.Options{PointerFree: true})
```

**Do this instead:**
```go
// Leave PointerFree: false (the default) whenever GC pointers may enter the arena.
a := arena.FromBuffer(buf[:])

// Only set PointerFree: true when allocations are strictly numeric/byte POD data.
podArena := arena.FromBuffer(dspScratch[:], arena.Options{PointerFree: true})
```

### 5. Retaining `mem.Slice.View()` or `mem.Box.Get()` past mutation or `Free()`

**Don't do:**
```go
s := mem.MakeSlice[uint32](2, 4)
defer s.Free()
v := s.View()
s.Append(1, 2, 3, 4, 5) // Reallocates and frees the old buffer!
_ = v[0]                // BUG: v points to freed memory (0xDE under memcheck)!
```

**Do this instead:**
```go
s := mem.MakeSlice[uint32](2, 4)
defer s.Free()
s.Append(1, 2, 3, 4, 5)
v := s.View() // Take a fresh view after growth, and don't retain past Free/Append.
_ = v[0]

// If a copy must outlive s, clone it:
escaped := s.Clone()
```

### 6. Using `mem.NoEscape` when the callee retains the pointer

**Don't do:**
```go
var globalDesc *DMADescriptor

func register(d *DMADescriptor) {
	globalDesc = d // Callee retains d past caller return!
}

func broken() {
	d := DMADescriptor{Count: 64}
	register(mem.NoEscape(&d)) // BUG: globalDesc now dangles into dead stack frame!
}
```

**Do this instead:**
```go
// Only use mem.NoEscape when the callee is guaranteed not to retain the pointer
// past return (e.g. synchronous MMIO register submission).
func safeSubmit(dma DMAController) {
	d := DMADescriptor{Count: 64}
	dma.Submit(mem.NoEscape(&d))
}
```

### 7. Freeing a `mem.Chan` with parked goroutines

**Don't do:**
```go
ch := mem.MakeChan[int](2)
go func(in <-chan int) {
	for v := range in {
		handle(v)
	}
}(ch.View())
ch.Send(1)
ch.Free() // BUG: worker goroutine is still receiving on ch!
```

**Do this instead:**
```go
ch := mem.MakeChan[int](2)
done := mem.MakeChan[struct{}](1)
defer done.Free()
defer ch.Free()

go func(in <-chan int) {
	for v := range in {
		handle(v)
	}
	done.Send(struct{}{})
}(ch.View())

ch.Send(1)
ch.Close()
_, _ = done.Recv() // Wait until worker exits before defer ch.Free() runs.
```

### 8. Copying a `mem.Box` / `mem.Slice` handle and freeing both

**Don't do:**
```go
b := mem.New[SensorData]()
defer b.Free()
b2 := b
b2.Free() // BUG: defer b.Free() will double-free the same block!
```

**Do this instead:**
```go
// Follow single-owner discipline: when transferring ownership (e.g. sending b
// over a channel), do NOT also defer b.Free() in the sender.
b := mem.New[SensorData]()
queue.Send(b)
// Receiver now owns b and calls b.Free().
```

### 9. Passing a GC/stack/interior pointer to `mem.FreeBytes`

**Don't do:**
```go
buf := make([]byte, 64)
mem.FreeBytes(unsafe.Pointer(unsafe.SliceData(buf))) // BUG: GC pointer!

raw := mem.AllocBytes(64, 16)
mem.FreeBytes(unsafe.Add(raw, 8)) // BUG: interior pointer!
```

**Do this instead:**
```go
raw := mem.AllocBytes(64, 16)
defer mem.FreeBytes(raw) // Always pass the exact pointer returned by AllocBytes.
```

---

## Common Pitfalls & Golden Rules

1. **Always run `sigoc test -t memcheck ./...` in CI / on QEMU.** Because bare-metal MCUs have no MMU page-fault guard for freed slabs, `-tags memcheck` is your primary safety net for escaped arena returns, dangling views, double-frees, and leaks.
2. **Never allocate from an interrupt handler (`//sigo:interrupt`).** Both `runtime.alloc` and `cCalloc`/`cFree` abort if called from ISR context. Pre-allocate static buffers, `mem.Slice`, or `arena.FromBuffer` slabs before enabling interrupts, and communicate with goroutines via `sync/atomic`, `volatile`, or `event.Event.Signal`.
3. **Remember `arena.Run*` is scoped to one goroutine.** Do not share a single `*arena.Arena` concurrently across multiple goroutines—give each worker goroutine its own arena (or guard it externally).
4. **Watch out for hidden allocations inside `arena.Run*`.** Interface boxing (`any(x)`), `fmt.Sprintf`, `fmt.Errorf`, `string(bytes)`, `[]byte(str)`, and closure captures all allocate in the active arena. Make sure anything returned out of `Run*` is either a pointer-free value (scalars, POD structs) or explicitly copied via `arena.Clone*`.
5. **Non-growable arenas panic on OOM.** `arena.FromBuffer` defaults to `Growable: false` so RAM usage stays strictly bounded. Size static buffers with headroom (check peak usage with `a.Used()` during testing), or set `Options{Growable: true}` if spilling into heap slabs is acceptable.
6. **Mutating `mem.Map.View()` is safe, but still respects ownership.** Unlike `mem.Slice`, a Go `map` header points directly to `mapState`, so `m.View()[k] = v` and `delete(m.View(), k)` still allocate/free entries via the map's manual allocator. However, never retain `m.View()` past `m.Free()`.
7. **Reuse slices with `s.Reset()` instead of `Free()` + `MakeSlice()`.** On hot loops, `s.Reset()` rewinds `s.Len()` to 0 while keeping the backing allocation (and zeroes pointer elements automatically when `mem.HasPointers[T]()` is true so dead GC objects are not pinned).
8. **Budget a bit of extra goroutine stack under `-tags memcheck`.** The return-value escape auditor walks nested structs/slices recursively (up to depth 8); `sigoc test` defaults to 16 KB stacks, which is plenty, while tight 2–4 KB firmware stacks should be bumped when testing with `-t memcheck`.
