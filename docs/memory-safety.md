# Compile-Time Memory Safety & Borrow Checking

<!-- toc -->
**Contents**

- [Overview](#overview)
- [Safety Modes & Configuration](#safety-modes--configuration)
  - [`target.yaml` and CLI Flags](#targetyaml-and-cli-flags)
  - [Package & Function Boundaries (`//sigo:safe` and `//sigo:trusted`)](#package--function-boundaries-sigosafe-and-sigotrusted)
- [Ownership & Affine (Move-Only) Types](#ownership--affine-move-only-types)
  - [Built-in Owned Containers](#built-in-owned-containers)
  - [Custom Affine Types (`//sigo:affine`) & Move-Out (`mem.Replace`, `//sigo:move`)](#custom-affine-types-sigoaffine--move-out-memreplace-sigomove)
  - [Deterministic Auto-Drop / RAII (`//sigo:drop`)](#deterministic-auto-drop--raii-sigodrop)
- [Borrowing & Aliasing Rules](#borrowing--aliasing-rules)
  - [Borrow Marker Types (`mem.Ref`, `mem.Mut`, `mem.RefSlice`, `mem.MutSlice`)](#borrow-marker-types-memref-memmut-memrefslice-memmutslice)
  - [Aliasing XOR Mutability & Non-Lexical Lifetimes (NLL)](#aliasing-xor-mutability--non-lexical-lifetimes-nll)
  - [Reborrowing & Downgrading](#reborrowing--downgrading)
  - [Disjoint Field Borrows & `SplitAt`](#disjoint-field-borrows--splitat)
- [Method Receivers & Interfaces (`//sigo:ro`, `//sigo:mut`)](#method-receivers--interfaces-sigoro-sigomut)
- [Lifetimes (`//sigo:lifetime`)](#lifetimes-sigolifetime)
  - [When Lifetimes Are Inferred Automatically](#when-lifetimes-are-inferred-automatically)
  - [When `//sigo:lifetime` Must Be Explicit](#when-sigolifetime-must-be-explicit)
  - [Syntax Reference](#syntax-reference)
- [Arenas, Goroutines & Closures](#arenas-goroutines--closures)
- [Hardware & FFI Escape Hatches (`//sigo:trusted`)](#hardware--ffi-escape-hatches-sigotrusted)
- [Embedded Memory-Safe Standard Library (`safe/*`)](#embedded-memory-safe-standard-library-safe)
  - [Package Overview](#package-overview)
  - [Zero-Allocation Telemetry Packet Example](#zero-allocation-telemetry-packet-example)
- [IDE Support (`sigoc ide ownership`)](#ide-support-sigoc-ide-ownership)
- [Directives Reference](#directives-reference)
- [Diagnostic Reference](#diagnostic-reference)
- [Runnable Example](#runnable-example)
<!-- /toc -->

SiGo includes an optional, compile-time **ownership and borrow checker** built directly into GoIR. It enforces **single ownership**, **aliasing XOR mutability**, **non-lexical lifetimes**, **deterministic RAII auto-drop**, and **zero implicit GC heap allocation** in strict mode—while staying 100% standard Go syntax so `gofmt`, `go/types`, and Go IDEs work unmodified.

All borrow wrappers (`mem.Ref[T]`, `mem.Mut[T]`, `mem.RefSlice[T]`, `mem.MutSlice[T]`) are thin, inlined value wrappers with **zero runtime overhead** at `-O2`/`-Oz`.

---

## Overview

SiGo's memory safety is **gradual and opt-in** so you can adopt it package by package or enforce it across an entire `--gc=none` firmware image:

| Tier | Mode | What the compiler enforces |
| --- | --- | --- |
| **Standard Go** *(default)* | `--safety=off` | Normal Go with GC (or manual `mem`/`arena` with `--gc=none`). Functions annotated with `//sigo:safe` are still borrow-checked. |
| **Checked** | `--safety=check` | Borrow checking, move tracking, loan conflict detection, lifetime checks, and deterministic `//sigo:drop` insertion run across the whole program. Implicit GC allocations are still permitted. |
| **Strict** | `--safety=strict` | Everything in `check`, **plus** `StrictSafetyPass` rejects every implicit GC heap allocation (`escape to heap`) outside `//sigo:trusted` functions. Pairs naturally with `--gc=none`. |

> **Combining `--gc=none` and `--safety=strict`:** This gives you deterministic, zero-GC firmware where the compiler statically prevents use-after-free, double-free, dangling stack borrows, data aliasing bugs, forgotten unlocks/releases, and accidental heap escapes.

---

## Safety Modes & Configuration

### `target.yaml` and CLI Flags

Enable checking in `target.yaml` (top-level or per core in multi-core builds):

```yaml
cpu: stm32h747xi-cm7
gc: none
safety: strict
opt: 2
```

Or pass `--safety` on the command line for `sigoc build`, `sigoc flash`, or `sigoc test`:

```sh
sigoc build --gc=none --safety=strict .
sigoc test -p qemu --gc=none --safety=strict ./...
```

Valid values are `off` (default), `check`, and `strict`.

### Package & Function Boundaries (`//sigo:safe` and `//sigo:trusted`)

Use `//sigo:safe` to opt a package or function into compile-time borrow checking even when building with `--safety=off`, and `//sigo:trusted` to isolate low-level hardware/DMA/MMIO/FFI boundaries that require raw pointers or unsafe bridges:

```go
// Opt the entire package into borrow checking:
//sigo:safe
package sensor

// Inside a safe package, individual low-level functions can form a small,
// audited trusted boundary:
//sigo:trusted
func writeMMIO(reg *uint32, val uint32) {
	volatile.StoreUint32(reg, val)
}
```

- **`//sigo:safe`** (package or `func`): Marks the package or function as borrow-checked. Calling `mem.UnsafeRaw*` or other `//sigo:trusted`-only bridges from safe code is rejected at compile time.
- **`//sigo:trusted`** (package or `func`): Opts out of `StrictSafetyPass` and allows calling `mem.UnsafeRawPtr`, `mem.UnsafeRawMutPtr`, `mem.UnsafeRawSlice`, `mem.UnsafeRawMutSlice`, `mem.UnsafeRawSlicePtr`, `mem.UnsafeRawMutSlicePtr`, `mem.UnsafeFromRawSlice`, and `mem.UnsafeFromRawMutSlice`. Keep trusted functions small and expose safe `mem.Ref`/`mem.Mut`/`//sigo:affine` APIs to callers.

---

## Ownership & Affine (Move-Only) Types

An **affine** (move-only) value has a single owner at any point in time. Assigning it to another variable, passing it by value to a function, returning it, or sending it over a channel **moves** ownership and invalidates the source binding.

### Built-in Owned Containers

The manual-memory containers in `package mem` and `safe/collections` are affine:

- `mem.Box[T]`
- `mem.Slice[T]`
- `mem.Chan[T]`
- `mem.Map[K, V]`
- `mem.Mut[T]` and `mem.MutSlice[T]` (exclusive mutable borrows)
- `safe/bytes.Buffer`, `safe/collections.RingBuf[T]`, `safe/sync.MutexGuard[T]`

Given these helpers:

```go
type Reading struct {
	Raw    uint32
	Offset int32
}

// consume takes ownership of b, computes the calibrated value, and frees b.
//sigo:safe
func consume(b mem.Box[Reading]) int32 {
	r := b.Get()
	b.Free()
	return int32(r.Raw) + r.Offset
}

// isValid borrows a Reading read-only without taking ownership.
//sigo:safe
func isValid(r mem.Ref[Reading]) bool {
	return r.Ptr().Raw <= 4095
}

// applyCalibration borrows a Reading mutably without taking ownership.
//sigo:safe
func applyCalibration(r mem.Mut[Reading], offset int32) {
	r.Ptr().Offset = offset
}
```

**Rejected by the compiler (use-after-move and double-free):**

```go
//sigo:safe
func badOwnership() int32 {
	b := mem.New[Reading]()
	b.Set(Reading{Raw: 1024})
	applyCalibration(b.Mut(), -12)

	calibrated := consume(b) // ownership of b moves into consume (which frees it)
	if !isValid(b.Ref()) {   // ERROR: cannot borrow moved value `b`
		b.Free()             // ERROR: cannot free moved value `b`
		return 0
	}
	return calibrated
}
```

**Safe equivalent (borrow before transferring ownership, and let the owner free it once):**

```go
//sigo:safe
func goodOwnership() int32 {
	b := mem.New[Reading]()
	b.Set(Reading{Raw: 1024})
	applyCalibration(b.Mut(), -12)

	if !isValid(b.Ref()) { // shared read-only borrow while b is still owned here
		b.Free()           // caller still owns b on this branch, so it frees b
		return 0
	}
	return consume(b)      // final move transfers ownership to consume (which frees b)
}
```

If a value is moved only on one branch of an `if`/`else`, using it after the join point is rejected as a **use of a possibly-moved value** unless you reinitialize it first.

### Custom Affine Types (`//sigo:affine`) & Move-Out (`mem.Replace`, `//sigo:move`)

Annotate any custom `struct` with `//sigo:affine` to make it move-only—ideal for hardware locks, DMA handles, file descriptors, or exclusive peripheral sessions:

```go
//sigo:affine
type DMATransfer struct {
	stream uint8
	active bool
}

// A method annotated with //sigo:move consumes the receiver so it cannot be
// used again after Wait returns.
//
//sigo:move
func (t DMATransfer) Wait() uint32 {
	// ... wait for DMA completion ...
	return 0
}
```

To move an affine value out of a mutable borrow without leaving uninitialized memory behind, use **`mem.Replace(dst, newVal)`**, which atomically writes `newVal` into `*dst` and returns ownership of the previous value:

```go
//sigo:safe
func swapBuffer(slot mem.Mut[mem.Slice[byte]], next mem.Slice[byte]) mem.Slice[byte] {
	return mem.Replace(slot, next)
}
```

### Deterministic Auto-Drop / RAII (`//sigo:drop`)

Pair `//sigo:affine` with a single cleanup method annotated with `//sigo:drop`. `AutoDropPass` automatically inserts the drop call at **every function return** (normal return and early `return`s) and **before any overwriting assignment** whenever the affine value is still live and has not been moved or explicitly dropped:

```go
//sigo:affine
type BusLock struct {
	bus    *SPIBus
	locked bool
}

//sigo:drop
func (l *BusLock) Release() {
	if l.locked {
		l.bus.deselectCS()
		l.locked = false
	}
}

//sigo:safe
func readRegister(bus *SPIBus, reg byte) (byte, errors.Err) {
	lock := bus.Acquire() // returns BusLock
	if err := bus.writeByte(reg); err.Failed() {
		return 0, err // AutoDropPass inserts lock.Release() here
	}
	return bus.readByte() // AutoDropPass inserts lock.Release() here too
}
```

- Auto-drop runs in reverse declaration order (LIFO) at function exit—without needing `defer` heap frames.
- If you need to release a lock or guard **before** the enclosing function returns (for example, inside a `for` loop before the next iteration re-acquires the same lock), either call the drop method explicitly (`guard.Unlock()`), or place the locked critical section in a small helper function so auto-drop runs when that helper returns.
- If you explicitly call the drop method (e.g. `lock.Release()`) or move the value out (e.g. `return lock`), `AutoDropPass` marks it inactive and will **not** drop it a second time.
- If an affine value may or may not have been moved depending on runtime control flow, `AutoDropPass` inserts a stack-local drop flag (`bool`) and conditionally invokes the drop method only when live.

---

## Borrowing & Aliasing Rules

### Borrow Marker Types (`mem.Ref`, `mem.Mut`, `mem.RefSlice`, `mem.MutSlice`)

Instead of passing raw `*T` or `[]T` everywhere in safe code, pass explicit borrow handles from `package mem`:

| Borrow Type | Access Mode | Copy / Affine | Constructed From |
| --- | --- | --- | --- |
| `mem.Ref[T]` | Shared, read-only single value | Copy (shared) | `mem.Borrow(&x)`, `box.Ref()`, `mut.Ref()`, `slice.BorrowAt(i)` |
| `mem.Mut[T]` | Exclusive, mutable single value | Affine (exclusive) | `mem.BorrowMut(&x)`, `box.Mut()`, `mut.Reborrow()`, `mutSlice.BorrowAt(i)` |
| `mem.RefSlice[T]` | Shared, read-only slice view | Copy (shared) | `mem.BorrowSlice(s)`, `slice.Ref()`, `mutSlice.Ref()`, `r.Sub(lo, hi)`, `r.From(lo)`, `r.To(hi)` |
| `mem.MutSlice[T]` | Exclusive, mutable slice view | Affine (exclusive) | `mem.BorrowSliceMut(s)`, `slice.Mut()`, `mutSlice.Reborrow()`, `m.Sub(lo, hi)`, `m.From(lo)`, `m.To(hi)`, `m.SplitAt(i)` |

Key methods on borrow handles:

- **`mem.Ref[T]`**: `Load() T`, `Ptr() *T` *(read-only enforced)*, `IsNil() bool`
- **`mem.Mut[T]`**: `Load() T`, `Set(v T)`, `Ptr() *T`, `IsNil() bool`, `Ref() mem.Ref[T]`, `Reborrow() mem.Mut[T]`
- **`mem.RefSlice[T]`**: `Len() int`, `IsNil() bool`, `At(i int) T`, `BorrowAt(i int) mem.Ref[T]`, `Sub(lo, hi int)`, `From(lo int)`, `To(hi int)`
- **`mem.MutSlice[T]`**: `Len() int`, `IsNil() bool`, `At(i int) T`, `Set(i int, v T)`, `BorrowAt(i int) mem.Mut[T]`, `Ref()`, `Reborrow()`, `Sub(lo, hi int)`, `From(lo int)`, `To(hi int)`, `SplitAt(i int) (MutSlice[T], MutSlice[T])`, `Clear()`, `Fill(v T)`, `CopyFrom(src RefSlice[T]) int`
- **Package helpers**: `mem.CopySlice(dst, src)`, `mem.ClearSlice(dst)`, `mem.Replace(dst, v)`

> All `RefSlice` / `MutSlice` constructors clamp slice capacity to `len(s)` (`s[:n:n]`), preventing callers from accidentally appending past the borrowed window.

### Aliasing XOR Mutability & Non-Lexical Lifetimes (NLL)

At any program point, an owned place can have **either**:
- **Any number of shared borrows** (`mem.Ref` / `mem.RefSlice`), **or**
- **At most one exclusive mutable borrow** (`mem.Mut` / `mem.MutSlice`).

While any borrow is active, the owner cannot be moved, freed, or (if a shared borrow is active) mutated.

Because SiGo uses **Non-Lexical Lifetimes (NLL)**, a loan ends right after its **last use**—not at the closing `}` of the block:

```go
//sigo:safe
func nllExample() int {
	x := 10

	r1 := mem.Borrow(&x)
	r2 := mem.Borrow(&x) // OK: multiple shared borrows coexist
	sum := r1.Load() + r2.Load()
	// Last use of r1 and r2 was above -> shared loans end here!

	m := mem.BorrowMut(&x) // OK: no shared loan is still active
	m.Set(sum + 1)
	// Last use of m was above -> mutable loan ends here!

	return x
}
```

**Rejected by the compiler (overlapping mutable and shared borrow):**

```go
//sigo:safe
func badOverlap() int {
	x := 10
	r := mem.Borrow(&x)
	m := mem.BorrowMut(&x) // ERROR: cannot mutably borrow `x` while it has an active shared borrow
	m.Set(20)
	return r.Load()
}
```

**Safe equivalent (finish the mutation before taking the shared borrow):**

```go
//sigo:safe
func goodOverlap() int {
	x := 10
	m := mem.BorrowMut(&x)
	m.Set(20)
	// Last use of m was above -> mutable loan ends here (NLL).

	r := mem.Borrow(&x)
	return r.Load() // returns 20
}
```

**Rejected by the compiler (mutating through `mem.Ref`):**

```go
type Point struct {
	X, Y int32
}

//sigo:safe
func badWriteThroughRef(r mem.Ref[Point]) {
	r.Ptr().X = 5 // ERROR: cannot assign through read-only borrow
}
```

**Safe equivalent (accept `mem.Mut[Point]` when mutating):**

```go
//sigo:safe
func setPointX(p mem.Mut[Point]) {
	p.Ptr().X = 5 // OK: exclusive mutable borrow
}
```

### Reborrowing & Downgrading

Because `mem.Mut[T]` and `mem.MutSlice[T]` are affine, passing one to a callee **automatically reborrows** it when passed directly, or you can explicitly create a shorter sub-loan with `.Reborrow()` or downgrade to read-only with `.Ref()`:

```go
type Config struct {
	Baud uint32
	Mode uint32
}

//sigo:safe
func resetDefaults(c mem.Mut[Config]) {
	c.Ptr().Baud = 115200
	c.Ptr().Mode = 0
}

//sigo:safe
func checksum(c mem.Ref[Config]) uint32 {
	return c.Ptr().Baud ^ c.Ptr().Mode
}

//sigo:safe
func process(m mem.Mut[Config]) uint32 {
	resetDefaults(m.Reborrow()) // temporary mutable sub-loan; m is usable again afterward
	return checksum(m.Ref())    // temporary shared borrow; m is usable again afterward
}
```

### Disjoint Field Borrows & `SplitAt`

The borrow checker tracks struct field paths, so you can mutably borrow two **different fields** of the same struct simultaneously:

```go
type Pair struct {
	Left  uint32
	Right uint32
}

//sigo:safe
func updateBoth(p *Pair) {
	l := mem.BorrowMut(&p.Left)
	r := mem.BorrowMut(&p.Right) // OK: disjoint field path from p.Left
	l.Set(1)
	r.Set(2)
}
```

For slices, use **`MutSlice.SplitAt(i)`** to split one mutable slice into two non-overlapping mutable sub-slices that can both be mutated at the same time:

```go
//sigo:safe
func copyHeaderAndPayload(frame mem.MutSlice[byte], hdr, payload mem.RefSlice[byte]) {
	dstHdr, dstBody := frame.SplitAt(hdr.Len())
	dstHdr.CopyFrom(hdr)
	dstBody.CopyFrom(payload)
}
```

---

## Method Receivers & Interfaces (`//sigo:ro`, `//sigo:mut`)

Every pointer-receiver method has a mutability contract:

- **`//sigo:ro`** — The method only reads through the receiver. Callable on both `mem.Ref[T]` (`r.Ptr().ReadOnlyMethod()`) and `mem.Mut[T]`. Assigning to receiver fields or calling a `//sigo:mut` method inside a `//sigo:ro` method is a compile error.
- **`//sigo:mut`** — The method mutates through the receiver. Only callable when you have exclusive mutable access (`mem.Mut[T]` or an owned unborrowed local).

**Automatic inference:** For concrete methods with a body, you do **not** have to annotate every method manually—the compiler automatically infers whether a pointer-receiver method is read-only (`ro`) or mutating (`mut`) by inspecting its body (and the IDE plugin displays inferred annotations as inlay hints). Explicit `//sigo:ro` / `//sigo:mut` is still useful for:

1. **Public API guarantees** (preventing a future edit from silently turning a read-only method into a mutating one), and
2. **Interface method declarations**, which have no body to infer from:

```go
type Counter interface {
	//sigo:ro
	Value() uint32
	//sigo:mut
	Increment()
}
```

When a concrete type implements an interface method:
- A `//sigo:ro` interface method can be implemented by a value receiver or a `//sigo:ro` pointer receiver (never a `//sigo:mut` pointer receiver).
- A `//sigo:mut` interface method can be implemented by a `//sigo:mut` or `//sigo:ro` pointer receiver (or a value receiver).

---

## Lifetimes (`//sigo:lifetime`)

When a function returns a borrow (`mem.Ref`, `mem.Mut`, `mem.RefSlice`, `mem.MutSlice`, or a struct containing one), the borrow checker needs to know **which input parameter(s)** the returned borrow originates from, so the caller keeps those source loans active for as long as the return value is used.

### When Lifetimes Are Inferred Automatically

You do **not** need `//sigo:lifetime` in the common cases:
- **Zero borrow returns** (e.g. `func sum(s mem.RefSlice[int]) int`)
- **Single borrow input** (e.g. `func first(s mem.RefSlice[byte]) mem.Ref[byte]` — unambiguously tied to `s`)
- **Methods** whose return value borrows from the receiver (inferred from the body)
- **Concrete functions** with a body where the compiler can trace which parameter(s) flow into each return slot

### When `//sigo:lifetime` Must Be Explicit

Add `//sigo:lifetime` when:
1. **Interface methods** return a borrow (there is no body to inspect),
2. **External / `//sigo:trusted` functions** hide the dataflow through raw pointers,
3. **Disjoint multi-returns** (like `MutSlice.SplitAt`) return two non-overlapping mutable borrows from the same source, or
4. **Public API contracts** where you want to pin the exact lifetime relationship across refactors.

**Example — union of two inputs (`a|b`):**

```go
// Returned slice may borrow from either a or b, so both stay borrowed until
// the caller finishes using the result.
//
//sigo:lifetime a|b
func longer(a, b mem.RefSlice[byte]) mem.RefSlice[byte] {
	if a.Len() >= b.Len() {
		return a
	}
	return b
}
```

**Example — independent multiple returns (`a, b`):**

```go
// Result 0 borrows from a; result 1 borrows from b.
//
//sigo:lifetime a, b
func trimBoth(a, b mem.RefSlice[byte]) (mem.RefSlice[byte], mem.RefSlice[byte]) {
	return a.From(1), b.From(1)
}
```

**Example — disjoint mutable split (`m, m disjoint`):**

```go
// Both returned mutable slices derive from m but cover non-overlapping regions.
//
//sigo:lifetime m, m disjoint
func splitHeader(m mem.MutSlice[byte]) (mem.MutSlice[byte], mem.MutSlice[byte]) {
	return m.SplitAt(8)
}
```

Returning a borrow of a local stack variable is always rejected:

```go
//sigo:safe
func dangling() mem.Ref[int] {
	local := 42
	return mem.Borrow(&local) // ERROR: cannot return borrow of local variable `local`
}
```

**Safe equivalents (return by value, write into a caller's `mem.Mut`, or return an owned `mem.Box`):**

```go
//sigo:safe
func byValue() int {
	return 42
}

//sigo:safe
func writeInto(out mem.Mut[int]) {
	out.Set(42)
}

//sigo:safe
func ownedBox() mem.Box[int] {
	b := mem.New[int]()
	b.Set(42)
	return b
}
```

### Syntax Reference

```text
//sigo:lifetime <slot0>[, <slot1>, ...] [disjoint]
```

- Each comma-separated `<slot>` corresponds positionally to a return value (use `_` for a non-borrow return value, e.g. `//sigo:lifetime s, _` for `(mem.RefSlice[byte], errors.Err)`).
- Each `<slot>` names one parameter, or a `|`-separated union of parameters (`a|b`), or `static` for immortal read-only data.
- Trailing `disjoint` declares that multiple mutable return slots derived from the same input do not overlap in memory.

---

## Arenas, Goroutines & Closures

- **Arenas (`package arena`):** Values allocated from an `arena.Arena` are tracked as loans tied to that arena. Calling `a.Reset()` or `a.Free()` while any arena-derived value or borrow is still live is rejected at compile time (`cannot reset or free arena while arena-allocated value is still live`).
- **Goroutines (`go`):** A spawned goroutine can outlive the caller's stack frame, so passing a borrowed reference (`mem.Ref`, `mem.Mut`, `mem.RefSlice`, `mem.MutSlice`) into a `go` statement is rejected (`cannot pass borrowed reference to goroutine`). Instead, **move** an owned value (`mem.Box`, `mem.Slice`, `safe/sync.Chan`) or share synchronized state via `safe/sync.Mutex[T]`.
- **Closures:** Capturing a variable by reference creates an implicit loan for the lifetime of the closure; a closure capturing a borrow cannot escape past the borrowed owner's lifetime.

---

## Hardware & FFI Escape Hatches (`//sigo:trusted`)

Embedded firmware inevitably talks to DMA descriptors, MMIO registers, linker-placed RAM sections, and C/assembly drivers. Isolate those lines inside a small `//sigo:trusted` helper:

```go
//sigo:trusted
func dmaTransmit(ch *DMAChannel, buf mem.RefSlice[byte]) errors.Err {
	if buf.Len() == 0 {
		return errors.OK
	}
	ptr := mem.UnsafeRawSlicePtr(buf)
	return ch.startBlocking(ptr, uint32(buf.Len()))
}
```

All callers remain `//sigo:safe`: they pass a `mem.RefSlice[byte]`, so the borrow checker guarantees `buf` is alive and unmodified for the entire duration of `dmaTransmit`.

---

## Embedded Memory-Safe Standard Library (`safe/*`)

Standard Go's `fmt`, `errors`, `io`, `encoding/json`, and `sync` packages rely heavily on heap-allocated `error` interfaces, `any` boxing, reflection, and raw aliasing slices—all of which trigger heap escapes under `--gc=none` + `--safety=strict`.

SiGo ships a native, zero-GC, borrow-checked standard library under **`safe/*`**:

### Package Overview

| Package | Purpose | Key Types & Functions |
| --- | --- | --- |
| `safe/errors` | Zero-allocation value errors | `Err` (`Module`, `Code`, `Msg`, `.OK()`, `.Failed()`, `.Is()`), `OK`, `New`, `Result[T]`, `Ok`, `Fail`, standard sentinels (`ErrEOF`, `ErrShortBuffer`, `ErrFull`, `ErrEmpty`, `ErrSyntax`, …) |
| `safe/io` | Generic, borrow-typed I/O (no interface boxing) | `Reader`, `Writer`, `ByteWriter`, `ReadWriter`, `SliceReader`, `SliceWriter`, `LimitReader[R]`, `Discard`, `WriteAll`, `ReadFull`, `Copy`, `ReadAll` |
| `safe/bytes` | Allocation-free byte slice utilities & owned buffer | `FromString`, `Equal`, `Compare`, `HasPrefix`, `HasSuffix`, `Index`, `IndexByte`, `Contains`, `Count`, `TrimPrefix`, `TrimSuffix`, `TrimSpace`, `Cut`, `Copy`, `Fill`, `ToLowerASCII`, `ToUpperASCII`, `SplitByte`/`SplitIter`, affine `Buffer` |
| `safe/binary` | Bounds-checked endian codecs & cursor streams | `LEUint16/32/64`, `BEUint16/32/64`, `PutLEUint16/32/64`, `PutBEUint16/32/64`, `Reader` (`U8`, `U16LE`, `U32BE`, `Take`, …), `Writer` (`PutU8`, `PutU16LE`, `PutBytes`, …) |
| `safe/strconv` | Zero-allocation number formatting & parsing | `FormatUint`, `FormatInt`, `FormatHex`, `FormatBool`, `FormatFloat`, `ParseUint`, `ParseInt`, `ParseBool` |
| `safe/fmt` | Chainable, zero-allocation structured formatting | `Writer[W]` (`Str`, `Bytes`, `Byte`, `Int`, `Uint`, `Hex`, `HexPad`, `HexUpper`, `Bool`, `Float`), `NewWriter` *(prefer `NewWriter(&sw)` directly over `FormatInto` closures in `--safety=strict` so captured locals do not heap-escape)* |
| `safe/hash` | Streaming & one-shot checksums | `CRC32` (`NewCRC32`, `Update`, `Sum`, `ChecksumIEEE`), `FNV1a32`, `SumFNV1a32`, `FNV1a64`, `SumFNV1a64` |
| `safe/collections` | Embedded containers | Affine `RingBuf[T]` (heap-backed manual `mem.Slice`), stack/static `RingView[T]` (borrows `mem.MutSlice[T]`), `BitSet64` |
| `safe/json` | Zero-allocation streaming JSON parser & encoder | `Parser` (`Next() (Token, errors.Err)`), `Token` (`EqualString`, `Int64`, `Bool`), `Encoder[W]` (`BeginObject`, `EndObject`, `BeginArray`, `EndArray`, `Key`, `String`, `Int`, `Uint`, `Bool`, `Null`) |
| `safe/sync` | Data-carrying locks, channels & atomics | `Mutex[T]` + affine `//sigo:drop` `MutexGuard[T]` (`Lock`, `TryLock`, `With`, `Ref`, `Mut`, `Unlock`), affine `Chan[T]`, `AtomicUint32`, `AtomicInt32`, `AtomicBool`, `Once` |

### Zero-Allocation Telemetry Packet Example

```go
//sigo:safe
package telemetry

import (
	"mem"
	"safe/binary"
	"safe/errors"
	"safe/hash"
)

func encodeFrame(dst mem.MutSlice[byte], seq uint16, payload mem.RefSlice[byte]) (int, errors.Err) {
	w := binary.NewWriter(dst)
	w.PutU16LE(0x5347)                // magic "SG"
	w.PutU16LE(seq)                   // sequence number
	w.PutU16LE(uint16(payload.Len())) // length
	w.PutBytes(payload)
	crc := hash.ChecksumIEEE(w.Bytes())
	w.PutU32LE(crc)
	if w.Err().Failed() {
		return 0, w.Err()
	}
	return w.Written(), errors.OK
}
```

---

## IDE Support (`sigoc ide ownership`)

SiGo exposes ownership and lifetime inference over JSON via `sigoc ide ownership`:

```sh
sigoc ide ownership --safety=strict ./...
sigoc ide ownership --core cm7
```

When using the **SiGo JetBrains / GoLand plugin** (`sigo-support-plugin`), this powers:
- **Inlay hints** showing inferred `ro`/`mut` receiver mutability and inferred `lifetime(...)` mappings on unannotated functions.
- **Quick Documentation** (`Ctrl+Q` / `F1`) displaying explicit and inferred ownership, mutability, affine/drop status, and lifetime contracts.
- **Pin directive intention** (`Alt+Enter`) to materialize an inferred `//sigo:ro`, `//sigo:mut`, or `//sigo:lifetime` directive into source code.
- **Live diagnostics** highlighting borrow conflicts, use-after-move, lifetime mismatches, and strict-mode heap escapes directly in the editor.

---

## Directives Reference

| Directive | Target | Description |
| --- | --- | --- |
| `//sigo:safe` | `package` or `func` | Enables compile-time borrow checking (and forbids `//sigo:trusted`-only raw bridges). |
| `//sigo:trusted` | `package` or `func` | Audited escape hatch: permits `mem.UnsafeRaw*` bridges and opts out of `StrictSafetyPass`. |
| `//sigo:affine` | `type S struct` | Marks the struct as move-only (single ownership; cannot be implicitly copied after move). |
| `//sigo:drop` | `func (*S) M()` | Registers the deterministic RAII cleanup method for an `//sigo:affine` type (inserted automatically by `AutoDropPass`). |
| `//sigo:ro` | `func (*T) M()` or interface method | Declares a read-only receiver (callable through `mem.Ref[T]`; forbids mutating receiver fields). |
| `//sigo:mut` | `func (*T) M()` or interface method | Declares a mutating receiver (requires exclusive `mem.Mut[T]` or owned mutable access). |
| `//sigo:move` | `func (T) M()` | Declares a value-receiver method that consumes ownership of its receiver. |
| `//sigo:lifetime <map> [disjoint]` | `func` or interface method | Explicitly binds returned borrow(s) to input parameter lifetime(s), or declares disjoint mutable split outputs. |

---

## Diagnostic Reference

| Condition | Example Cause | How to Fix |
| --- | --- | --- |
| **Use of moved / possibly-moved value** | Reading, calling, or freeing an affine variable after moving it | Borrow with `.Ref()` / `.Mut()` before the final move, or reinitialize after conditional moves |
| **Loan conflict** | Taking `BorrowMut` while a `Ref` or `Mut` loan is still live, or mutating/freeing an owner while borrowed | Finish using the earlier borrow first (NLL), borrow disjoint struct fields, or split slices with `SplitAt` |
| **Write through read-only borrow** | Assigning through `mem.Ref[T].Ptr()`, calling a `//sigo:mut` method on `mem.Ref`, or mutating inside `//sigo:ro` | Accept `mem.Mut[T]` / mark the method `//sigo:mut`, or return a new value instead |
| **Cannot borrow from read-only borrow** | Attempting to create a `mem.Mut` from a `mem.Ref` or `//sigo:ro` receiver | Pass `mem.Mut[T]` from the caller |
| **Cannot return borrow of local** | Returning `mem.Borrow(&local)` | Return the value directly, write into a caller-provided `mem.Mut[T]` / `mem.MutSlice[T]`, or allocate in an arena/owned `mem.Box` |
| **Lifetime mismatch** | Returning a borrow from a parameter not listed in `//sigo:lifetime` | Update `//sigo:lifetime` (e.g. `//sigo:lifetime a|b`) or return from the declared source |
| **Arena reset/free while live** | Calling `a.Reset()` / `a.Free()` while an arena-allocated slice/pointer is still used afterward | Finish using arena values before `Reset()`/`Free()`, or copy out into caller-owned memory |
| **Borrow passed to `go` statement** | Passing `mem.Ref`/`Mut`/`RefSlice`/`MutSlice` into `go fn(...)` | Pass owned values (`mem.Box`, `mem.Slice`, `safe/sync.Chan`) or share via `safe/sync.Mutex[T]` |
| **Implicit GC heap allocation (`strict`)** | Taking `&local` that escapes to heap, `fmt.Sprintf`, `errors.New`, or non-stack `make` in `--safety=strict` | Use stack buffers with `mem.BorrowSliceMut`, `safe/*` packages, `mem.Box`/`Slice`, or `arena.Arena` |

---

## Runnable Example

See [`examples/qemu/mps2an500/memory-safety`](../examples/qemu/mps2an500/memory-safety) for a complete, zero-GC (`gc: none`, `safety: strict`) program that runs in QEMU with no hardware:

```sh
cd examples/qemu/mps2an500/memory-safety
sigoc flash .                                  # builds (gc: none, safety: strict) and runs on QEMU mps2-an500
sigoc test -p qemu --gc=none --safety=check -v .
```

It demonstrates `//sigo:safe`, `mem.Ref`/`Mut`/`RefSlice`/`MutSlice`, `SplitAt` disjoint borrows, custom `//sigo:affine` + `//sigo:drop` RAII guards, `safe/sync.Mutex[T]` + `MutexGuard[T]`, explicit `//sigo:lifetime`, and zero-allocation binary/CRC32/JSON/ring-buffer processing using `safe/*`.
