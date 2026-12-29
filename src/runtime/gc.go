package runtime

import (
	"sync/atomic"
	"unsafe"
)

var (
	//sigo:extern __gc_scan_start __gc_scan_start
	__gc_scan_start unsafe.Pointer

	//sigo:extern __gc_scan_end __gc_scan_end
	__gc_scan_end unsafe.Pointer

	//sigo:extern __heap_start __heap_start
	__heap_start unsafe.Pointer

	//sigo:extern __heap_end __heap_end
	__heap_end unsafe.Pointer

	//sigo:extern __stack_top __stack_top
	__stack_top unsafe.Pointer

	//sigo:extern __stack_bottom __stack_bottom
	__stack_bottom unsafe.Pointer

	//sigo:align _gc 64
	gc   _gc
	gcMu mutex // Protects GC data structures

	// Deferred barrier queue for write barriers that can't acquire gcMu
	// (e.g. from an ISR, or while the collector holds the lock).
	//
	// This is a single-core ring serialized by the interrupt-disable discipline
	// used elsewhere in the runtime, NOT a lock-free structure. Producers (the
	// write barrier, including from ISR context) and the single consumer
	// (gcFlushBarrierQueue, under gcMu) each touch head/tail/slot only with
	// interrupts disabled, so the tail is never advanced before its slot value
	// is written, and a producer can never be suspended mid-insert. This closes
	// the publish-before-write window that previously let the consumer read a
	// claimed-but-unwritten slot and drop a shade.
	//
	// barrierOverflow records a full queue. A dropped pointer is a lost shade
	// (a black object may reference an unshaded white object), so an overflow
	// forces the next remark to escalate to a full stop-the-world collection
	// instead of trusting the incremental result.
	// Per-core SPSC circular buffers of pointers needing shading (256 slots per core).
	barrierQueues   [maxCores][256]uintptr
	barrierOverflow uint32
)

// gcDebug enables expensive internal consistency checks (e.g. verifying that
// the sweeper never frees a live goroutine struct). The checks are O(number of
// goroutines) per freed object, so they must compile out of normal builds.
const gcDebug = false

const (
	gcWordSize     = unsafe.Sizeof(uintptr(0))
	gcPointerAlign = unsafe.Alignof(uintptr(0))
	gcObjectSize   = unsafe.Sizeof(gcObject{})

	// Bounded work per incremental step.
	// These values balance GC throughput vs. interrupt latency.
	// Lower values = better interrupt response, but slower GC.
	gcMarkBatch  = 64 // words to scan per root scan step
	gcGrayBatch  = 16 // gray objects to process per step
	gcSweepBatch = 8  // objects to sweep per step (reduced for lower latency)
)

// --------------------------------------------------------------------------
// Object header
// --------------------------------------------------------------------------

type gcColor uint8

const (
	gcWhite gcColor = iota
	gcGray
	gcBlack
)

type gcObject struct {
	next     *gcObject // main object list
	grayNext *gcObject // gray worklist linkage
	size     uintptr   // user data size (excluding this header)
	color    gcColor
	// epoch is the gc.epoch value at which color was last written. An
	// object whose epoch differs from the current gc.epoch is implicitly
	// white regardless of its stored color -- see (*_gc).colorOf. This
	// lets a new mark cycle begin by bumping gc.epoch instead of walking
	// every live object to reset it to white.
	epoch uint8
}

// --------------------------------------------------------------------------
// GC phases and sub-states
// --------------------------------------------------------------------------

type gcPhase uint8

const (
	gcIdle gcPhase = iota
	gcMark
	gcRemark
	gcSweep
)

type gcScanState uint8

const (
	gcScanStack gcScanState = iota
	gcScanGoroutines
	gcScanGlobals
	gcScanManualRoots
	gcScanGray
)

// gcRootRange registers a manually managed memory span (e.g. a traced arena
// slab or manual struct/channel/map holding GC pointers) so the collector scans
// pointers out of it during mark, remark, and full GC without ever freeing it.
type gcRootRange struct {
	base uintptr
	end  uintptr
	next *gcRootRange
	prev *gcRootRange
}

var gcRootRanges *gcRootRange

func gcAlignRootRange(base, size uintptr) (uintptr, uintptr) {
	end := base + size
	alignedBase := (base + gcWordSize - 1) &^ (gcWordSize - 1)
	alignedEnd := end &^ (gcWordSize - 1)
	if alignedEnd < alignedBase {
		return alignedBase, alignedBase
	}
	return alignedBase, alignedEnd
}

func gcAddRootRange(base, size uintptr) unsafe.Pointer {
	if !gcEnabled {
		return nil
	}
	raw := cCalloc(1, unsafe.Sizeof(gcRootRange{}))
	if raw == nil {
		abort()
	}
	r := (*gcRootRange)(raw)
	r.base, r.end = gcAlignRootRange(base, size)

	gcMu.lock()
	r.next = gcRootRanges
	if gcRootRanges != nil {
		gcRootRanges.prev = r
	}
	gcRootRanges = r
	gcMu.unlock()
	return raw
}

func gcUpdateRootRange(handle unsafe.Pointer, base, size uintptr) {
	if !gcEnabled || handle == nil {
		return
	}
	r := (*gcRootRange)(handle)
	alignedBase, alignedEnd := gcAlignRootRange(base, size)
	gcMu.lock()
	r.base = alignedBase
	r.end = alignedEnd
	gcMu.unlock()
}

func gcRemoveRootRange(handle unsafe.Pointer) {
	if !gcEnabled || handle == nil {
		return
	}
	r := (*gcRootRange)(handle)
	gcMu.lock()
	if r.prev != nil {
		r.prev.next = r.next
	} else {
		gcRootRanges = r.next
	}
	if r.next != nil {
		r.next.prev = r.prev
	}
	r.next = nil
	r.prev = nil
	gcMu.unlock()
	cFree(handle)
}

// --------------------------------------------------------------------------
// Bitmap -- one bit per pointer-aligned heap slot
// --------------------------------------------------------------------------

type gcBitmap struct {
	words    unsafe.Pointer
	numWords uintptr
}

func (bm *gcBitmap) init(numSlots uintptr) {
	bm.numWords = (numSlots + 31) / 32
	byteSize := bm.numWords * unsafe.Sizeof(uint32(0))
	bm.words = malloc(byteSize)
	if bm.words == nil {
		abort()
	}
	memset(bm.words, 0, byteSize)
}

//go:inline
func (bm *gcBitmap) wordAt(index uintptr) *gcBitmapWord {
	return (*gcBitmapWord)(unsafe.Add(bm.words, index*unsafe.Sizeof(uint32(0))))
}

//go:inline
func (bm *gcBitmap) set(slot uintptr) { bm.wordAt(slot / 32).setBit(slot % 32) }

//go:inline
func (bm *gcBitmap) clear(slot uintptr) { bm.wordAt(slot / 32).clearBit(slot % 32) }

//go:inline
func (bm *gcBitmap) test(slot uintptr) bool { return bm.wordAt(slot / 32).testBit(slot % 32) }

// setRange/clearRange update whole 32-bit words with masks: partial first and
// last words, single stores for the interior, instead of one RMW per bit.

func (bm *gcBitmap) setRange(start, count uintptr) {
	if count == 0 {
		return
	}
	end := start + count // exclusive
	firstWord := start / 32
	lastWord := (end - 1) / 32

	if firstWord == lastWord {
		w := bm.wordAt(firstWord)
		w.set(w.get() | rangeMask(start%32, end-firstWord*32))
		return
	}

	w := bm.wordAt(firstWord)
	w.set(w.get() | rangeMask(start%32, 32))
	for i := firstWord + 1; i < lastWord; i++ {
		bm.wordAt(i).set(0xFFFFFFFF)
	}
	w = bm.wordAt(lastWord)
	w.set(w.get() | rangeMask(0, end-lastWord*32))
}

func (bm *gcBitmap) clearRange(start, count uintptr) {
	if count == 0 {
		return
	}
	end := start + count // exclusive
	firstWord := start / 32
	lastWord := (end - 1) / 32

	if firstWord == lastWord {
		w := bm.wordAt(firstWord)
		w.set(w.get() &^ rangeMask(start%32, end-firstWord*32))
		return
	}

	w := bm.wordAt(firstWord)
	w.set(w.get() &^ rangeMask(start%32, 32))
	for i := firstWord + 1; i < lastWord; i++ {
		bm.wordAt(i).set(0)
	}
	w = bm.wordAt(lastWord)
	w.set(w.get() &^ rangeMask(0, end-lastWord*32))
}

// rangeMask returns a mask with bits [lo, hi) set, where 0 <= lo < hi <= 32.
//
//go:inline
func rangeMask(lo, hi uintptr) uint32 {
	// (1<<hi)-1 with hi==32 must not overflow a uint32 shift.
	high := uint32(0xFFFFFFFF)
	if hi < 32 {
		high = (1 << hi) - 1
	}
	return high &^ ((1 << lo) - 1)
}

func (bm *gcBitmap) findPrevSet(slot uintptr) (uintptr, bool) {
	wordIdx := slot / 32
	bitIdx := slot % 32
	w := bm.wordAt(wordIdx).get()
	masked := w & ((1 << (bitIdx + 1)) - 1)
	if masked != 0 {
		return wordIdx*32 + gcHighBit(masked), true
	}
	for wordIdx > 0 {
		wordIdx--
		w = bm.wordAt(wordIdx).get()
		if w != 0 {
			return wordIdx*32 + gcHighBit(w), true
		}
	}
	return 0, false
}

type gcBitmapWord uint32

//go:inline
func (w *gcBitmapWord) get() uint32 { return uint32(*w) }

//go:inline
func (w *gcBitmapWord) set(v uint32) { *w = gcBitmapWord(v) }

//go:inline
func (w *gcBitmapWord) setBit(bit uintptr) { *w |= gcBitmapWord(1 << bit) }

//go:inline
func (w *gcBitmapWord) clearBit(bit uintptr) { *w &^= gcBitmapWord(1 << bit) }

//go:inline
func (w *gcBitmapWord) testBit(bit uintptr) bool { return (uint32(*w) & (1 << bit)) != 0 }

func gcHighBit(v uint32) uintptr {
	n := uintptr(0)
	if v&0xFFFF0000 != 0 {
		n += 16
		v >>= 16
	}
	if v&0xFF00 != 0 {
		n += 8
		v >>= 8
	}
	if v&0xF0 != 0 {
		n += 4
		v >>= 4
	}
	if v&0xC != 0 {
		n += 2
		v >>= 2
	}
	if v&0x2 != 0 {
		n += 1
	}
	return n
}

// --------------------------------------------------------------------------
// GC state
// --------------------------------------------------------------------------

type _gc struct {
	head *gcObject // main object list

	// Gray worklist -- singly linked via grayNext.
	grayList *gcObject

	// Incremental root scanning state.
	scanState        gcScanState
	currentAddress   uintptr
	endAddress       uintptr
	currentGoroutine *goroutine

	// Incremental sweep state.
	sweepCurr *gcObject
	sweepPrev *gcObject

	// Bitmaps for O(1) object lookup.
	allocBitmap gcBitmap
	startBitmap gcBitmap
	heapBase    uintptr
	heapEnd     uintptr
	numSlots    uintptr

	// Pacing: a new mark cycle starts only after at least triggerBytes of
	// allocation since the previous cycle began; while active, mutators wake
	// gcmain every paceBytes allocated (in addition to scheduler ticks). All
	// fields are protected by gcMu.
	bytesAllocated uintptr
	bytesSinceWake uintptr
	triggerBytes   uintptr
	paceBytes      uintptr

	phase gcPhase

	// epoch identifies the current mark cycle. Starting a new cycle bumps
	// it instead of walking gc.head to reset every object's color to
	// white, which would otherwise be an O(live heap) pause on the
	// gcIdle -> gcMark transition. See gcObject.epoch and colorOf.
	//
	// The counter wraps every 256 cycles. A survivor last stamped at epoch
	// N reads as black again at epoch N+256 without being marked, so it
	// floats for exactly one extra cycle. This is benign (never unsafe --
	// it only delays reclamation) and not worth widening the field for.
	epoch uint8
}

// --------------------------------------------------------------------------
// Bitmap registration
// --------------------------------------------------------------------------

//go:inline
func (gc *_gc) slotIndex(addr uintptr) uintptr {
	return (addr - gc.heapBase) / gcPointerAlign
}

//go:nosplit
//go:nowritebarrier
func (gc *_gc) registerObject(obj *gcObject) {
	dataStart := uintptr(unsafe.Pointer(obj)) + gcObjectSize
	startSlot := gc.slotIndex(dataStart)
	slotCount := obj.size / gcPointerAlign
	gc.startBitmap.set(startSlot)
	gc.allocBitmap.setRange(startSlot, slotCount)
}

//go:nosplit
//go:nowritebarrier
func (gc *_gc) deregisterObject(obj *gcObject) {
	dataStart := uintptr(unsafe.Pointer(obj)) + gcObjectSize
	startSlot := gc.slotIndex(dataStart)
	slotCount := obj.size / gcPointerAlign
	gc.startBitmap.clear(startSlot)
	gc.allocBitmap.clearRange(startSlot, slotCount)
}

// --------------------------------------------------------------------------
// O(1) object lookup
// --------------------------------------------------------------------------

//go:nosplit
//go:nowritebarrier
func (gc *_gc) findObject(val uintptr) *gcObject {
	if val < gc.heapBase || val >= gc.heapEnd {
		return nil
	}

	slot := gc.slotIndex(val)
	if !gc.allocBitmap.test(slot) {
		return nil
	}

	startSlot, found := gc.startBitmap.findPrevSet(slot)
	if !found {
		return nil
	}

	dataStart := gc.heapBase + startSlot*gcPointerAlign

	// Guard: object header must be inside the heap.
	if dataStart < gc.heapBase+gcObjectSize {
		return nil
	}

	obj := (*gcObject)(unsafe.Pointer(dataStart - gcObjectSize))
	if val >= dataStart && val < dataStart+obj.size {
		return obj
	}
	return nil
}

// --------------------------------------------------------------------------
// Write barrier
// --------------------------------------------------------------------------
//
// This GC uses an incremental tricolor marking algorithm with a Dijkstra-style
// insertion barrier. The barrier ensures that:
//
// 1. Any pointer stored into a heap object during marking is shaded (marked gray)
// 2. New allocations during marking are marked black (insertion barrier)
// 3. This maintains the tricolor invariant: no black object points to a white object
//
// The barrier is only active during the Mark and Remark phases. During Idle and
// Sweep phases, stores proceed without barriers for better performance.
//
// NOTE: stack stores are NOT barriered (the compiler only barriers stores into
// heap slots). With an insertion barrier this is only sound if the stack
// re-scan at mark termination is atomic, so remark() runs fully stop-the-world.
//
//go:inline
func gcBarrierActive() bool {
	return gcEnabled && (gc.phase == gcMark || gc.phase == gcRemark)
}

// colorOf returns obj's color for the current cycle. An object stamped with
// a stale epoch (anything from a previous cycle, including a black survivor
// nobody has re-marked yet) reads as white without needing to be touched --
// this is what lets a new cycle start in O(1) instead of resetting gc.head.
//
// PRECONDITION: gcMu is held, or interrupts are disabled (remark/fullGC).
//
//go:inline
//go:nosplit
//go:nowritebarrier
func (gc *_gc) colorOf(obj *gcObject) gcColor {
	if obj.epoch != gc.epoch {
		return gcWhite
	}
	return obj.color
}

// PRECONDITION: gcMu is held, or interrupts are disabled (remark/fullGC).
//
//go:nosplit
//go:nowritebarrier
func (gc *_gc) shade(obj *gcObject) {
	if gc.colorOf(obj) == gcWhite {
		obj.epoch = gc.epoch
		obj.color = gcGray
		obj.grayNext = gc.grayList
		gc.grayList = obj
	}
}

//go:nosplit
//go:nowritebarrier
func (gc *_gc) shadeSafe(obj *gcObject) {
	gcMu.lock()
	gc.shade(obj)
	gcMu.unlock()
}

// The compiler must lower stores into GC-managed heap memory through this helper.
//
// slot must point at a machine-word slot in heap memory.
// val is the word being written.
//
//go:export gcWriteBarrier runtime.gcWriteBarrier
//go:nosplit
//go:nowritebarrier
func gcWriteBarrier(slot *uintptr, val uintptr) {
	// Store first, THEN check the phase. Checking before the store is racy: a
	// PendSV preemption between the check and the store can let the collector
	// start a mark cycle and blacken the destination object, after which the
	// resumed unbarriered store hides a white pointer inside a black object.
	// With the store completed before the phase is observed as idle, any cycle
	// that begins afterwards scans the destination object and finds val.
	*slot = val

	if !gcBarrierActive() {
		return
	}

	// Shade the new value to prevent it from being collected prematurely.
	// This implements a Dijkstra-style insertion barrier.
	//
	// Only heap pointers need shading; skip nil, integers, and stack/global/
	// flash addresses without touching the lock.
	if val >= gc.heapBase && val < gc.heapEnd {
		// Try to shade the object. If we're in an interrupt or can't get the lock,
		// queue it for later processing.
		if !gcTryShade(val) {
			// Failed to shade immediately - queue for deferred processing
			gcQueueBarrier(val)
		}
	}
}

// gcBarrierTryLock takes gcMu for a write barrier without blocking. It
// refuses in exception context or with interrupts masked: gcMu.unlock goes
// through mutexUnlock, which takes schedLock and may yield, so a barrier run
// by schedLock's holder (schedule() in PendSV, or any schedLock critical
// section) would deadlock on the non-reentrant lock. Callers fall back to the
// per-core barrier queue, which needs neither lock.
//
//go:nosplit
//go:nowritebarrier
func gcBarrierTryLock() bool {
	if InInterrupt() || InterruptState() != 0 {
		return false
	}
	return gcMu.tryLock()
}

// gcTryShade attempts to shade an object without blocking.
// Returns true if successful, false if the object needs to be queued.
//
//go:nosplit
//go:nowritebarrier
func gcTryShade(val uintptr) bool {
	// Try to acquire the lock without blocking
	if !gcBarrierTryLock() {
		return false
	}

	// Find and shade the object
	child := gc.findObject(val)
	if child != nil {
		gc.shade(child)
	}

	gcMu.unlock()
	return true
}

// gcQueueBarrier queues a pointer for deferred barrier processing.
// This is used when we can't immediately acquire the GC lock (e.g., from ISR).
//
// The insert is performed with interrupts disabled so that, on this single-core
// target, the value is always written before the tail is advanced and the
// producer can never be preempted mid-insert. The consumer therefore never
// observes a published-but-unwritten slot.
//
//go:nosplit
//go:nowritebarrier
func gcQueueBarrier(val uintptr) {
	// Non-heap values can never need shading; keeping them out of the queue
	// prevents junk from forcing the overflow -> full-STW escalation path.
	if val < gc.heapBase || val >= gc.heapEnd {
		return
	}

	state := DisableInterrupts()

	c := coreID()
	slot := &cpus[c]
	tail := slot.barrierTail
	nextTail := (tail + 1) & 255

	if nextTail == atomic.LoadUint32(&slot.barrierHead) {
		atomic.StoreUint32(&barrierOverflow, 1)
		EnableInterrupts(state)
		return
	}

	// Write the value, THEN publish it with an atomic store to barrierTail.
	barrierQueues[c][tail] = val
	atomic.StoreUint32(&slot.barrierTail, nextTail)

	EnableInterrupts(state)
}

// gcFlushBarrierQueue drains queued barrier entries across all CPU cores.
// PRECONDITION: gcMu is held.
//
//go:nosplit
//go:nowritebarrier
func gcFlushBarrierQueue() {
	hw := numHardwareCores()
	for c := uint32(0); c < hw; c++ {
		slot := &cpus[c]
		for {
			head := atomic.LoadUint32(&slot.barrierHead)
			tail := atomic.LoadUint32(&slot.barrierTail)
			if head == tail {
				break
			}
			val := barrierQueues[c][head]
			atomic.StoreUint32(&slot.barrierHead, (head+1)&255)

			if child := gc.findObject(val); child != nil {
				gc.shade(child)
			}
		}
	}
}

//go:inline
func gcWriteBarrierPtr(slot *unsafe.Pointer, val unsafe.Pointer) {
	gcWriteBarrier((*uintptr)(unsafe.Pointer(slot)), uintptr(val))
}

// Barriered bulk copy into heap memory. The compiler should use this for bulk
// moves/copies whose destination is in the GC heap.
//
//go:export gcWriteBarrierCopy runtime.gcWriteBarrierCopy
//go:nosplit
//go:nowritebarrier
func gcWriteBarrierCopy(dst, src unsafe.Pointer, n uintptr) {
	if n == 0 {
		return
	}

	// Copy first, THEN check the phase -- same ordering rule as
	// gcWriteBarrier. If a mark cycle begins after the copy completes, the
	// destination object has not been scanned yet and marking will see the
	// copied values.
	for i := uintptr(0); i < n; i++ {
		*(*byte)(unsafe.Add(dst, i)) = *(*byte)(unsafe.Add(src, i))
	}

	if !gcBarrierActive() {
		return
	}

	// Destinations outside the GC heap (stacks, globals) need no barrier:
	// those regions are re-scanned in full during the stop-the-world remark.
	d := uintptr(dst)
	if d+n <= gc.heapBase || d >= gc.heapEnd {
		return
	}

	// Shade every heap pointer now present in the destination in ONE pass.
	// Pointers are word-aligned in memory, so only word-aligned addresses
	// inside [d, d+n) can hold them; the unaligned head/tail bytes are data.
	start := (d + gcWordSize - 1) &^ (gcWordSize - 1)
	end := (d + n) &^ (gcWordSize - 1)
	if start >= end {
		return
	}

	if gcBarrierTryLock() {
		// One lock acquisition covers the whole range instead of a
		// tryLock+findObject round trip per word.
		for addr := start; addr < end; addr += gcWordSize {
			val := *(*uintptr)(unsafe.Pointer(addr))
			if child := gc.findObject(val); child != nil {
				gc.shade(child)
			}
		}
		gcMu.unlock()
	} else {
		// Lock unavailable (ISR, or the collector holds it): defer through
		// the barrier queue. gcQueueBarrier filters non-heap values.
		for addr := start; addr < end; addr += gcWordSize {
			gcQueueBarrier(*(*uintptr)(unsafe.Pointer(addr)))
		}
	}
}

// --------------------------------------------------------------------------
// Scanning primitives
// --------------------------------------------------------------------------

// gcScanGuard is the number of bytes left unscanned at the very top of a stack
// region. The conservative scanner reads one machine word at a time, but the
// compiler is free to lower an aligned word load as `LDR Rd, [Rbase, #off]`
// with a positive displacement, where Rbase is below the address being read.
// Near the top of a stack whose high end is flush against the end of mapped
// memory (on this target __stack_top == __dtcm_end == 0x20020000, the first
// unmapped address above DTCM), such a displaced load can reach PAST the last
// valid word and touch unmapped space, taking a precise BusFault at exactly the
// region end. We therefore clamp every stack scan's high bound down by one
// guard span so no read, displaced or not, can cross the boundary. This costs
// at most a few words of conservative coverage at the extreme top of the stack
// (which holds the oldest/return frame words, not live roots that would be
// missed in practice).
const gcScanGuard = 32 // bytes; >= the largest displacement the codegen emits

// gcReadWord reads a single machine word from addr without allowing the
// compiler to fuse it into a wider or displaced access. Out of line and taking
// the address as a uintptr, it lowers to a plain `LDR Rd, [Rbase]` with no
// positive offset relative to addr, so the scanner can never read beyond the
// word it is currently inspecting. This is the load that previously lowered to
// `LDR R0, [R0, #96]` and over-ran __stack_top.
//
// CAUTION: the //go:noinline directive is NOT processed by the compiler (only
// nosplit/nowritebarrier are; see program.go's pragma handling). This function
// stays out of line today only because the standard -O0 build never inlines.
// If builds move to -O1+ or an inliner is added, this must be enforced for
// real (e.g. by honoring noinline as an LLVM attribute), or the displaced-load
// fault at region ends comes back.
//
//go:noinline
//go:nosplit
//go:nowritebarrier
func gcReadWord(addr uintptr) uintptr {
	return *(*uintptr)(unsafe.Pointer(addr))
}

// Scan loops are split at the source level: addresses more than gcScanGuard
// below the range end are read with a direct dereference (even a load the
// codegen displaces forward by up to gcScanGuard bytes stays below the range
// end, and every scanned range ends at or below a mapped address); only the
// final guard span pays the out-of-line gcReadWord call. The split must be
// written out in each loop rather than wrapped in a helper: the compiler does
// not process //go:inline (see program.go's pragma handling) and the standard
// -O0 build never inlines, so a per-word helper call would put a function
// call back on the path this split exists to avoid.

// scanObject scans an object's data for heap pointers.
// This form is used during incremental scanning with interrupts enabled.
func (gc *_gc) scanObject(obj *gcObject) {
	dataStart := uintptr(unsafe.Pointer(obj)) + gcObjectSize
	dataEnd := dataStart + obj.size
	addr := dataStart
	for ; addr+gcScanGuard < dataEnd; addr += gcWordSize {
		val := *(*uintptr)(unsafe.Pointer(addr))
		if child := gc.findObject(val); child != nil {
			gc.shadeSafe(child)
		}
	}
	for ; addr < dataEnd; addr += gcWordSize {
		val := gcReadWord(addr)
		if child := gc.findObject(val); child != nil {
			gc.shadeSafe(child)
		}
	}
}

// scanObjectAtomic scans an object while interrupts are already disabled.
func (gc *_gc) scanObjectAtomic(obj *gcObject) {
	dataStart := uintptr(unsafe.Pointer(obj)) + gcObjectSize
	dataEnd := dataStart + obj.size
	addr := dataStart
	for ; addr+gcScanGuard < dataEnd; addr += gcWordSize {
		val := *(*uintptr)(unsafe.Pointer(addr))
		if child := gc.findObject(val); child != nil {
			gc.shade(child)
		}
	}
	for ; addr < dataEnd; addr += gcWordSize {
		val := gcReadWord(addr)
		if child := gc.findObject(val); child != nil {
			gc.shade(child)
		}
	}
}

// --------------------------------------------------------------------------
// Incremental root scanning
// --------------------------------------------------------------------------

func (gc *_gc) scanRootsIncremental() bool {
	// Same split as the other scan loops (see the comment above scanObject),
	// arranged around the gcMarkBatch work budget: direct loads while the
	// address is a guard span below the range end, gcReadWord for the tail.
	addr := gc.currentAddress
	end := gc.endAddress
	budget := uintptr(gcMarkBatch) * gcWordSize
	limit := addr + budget
	if limit > end {
		limit = end
	}
	for ; addr+gcScanGuard < end && addr < limit; addr += gcWordSize {
		val := *(*uintptr)(unsafe.Pointer(addr))
		if obj := gc.findObject(val); obj != nil {
			gc.shadeSafe(obj)
		}
	}
	for ; addr < limit; addr += gcWordSize {
		val := gcReadWord(addr)
		if obj := gc.findObject(val); obj != nil {
			gc.shadeSafe(obj)
		}
	}
	gc.currentAddress = addr

	if gc.currentAddress >= gc.endAddress {
		return gc.advanceScanState()
	}
	return false
}

func (gc *_gc) advanceScanState() bool {
	switch gc.scanState {
	case gcScanStack:
		st := schedLockAcquire()
		gc.scanState = gcScanGoroutines
		if headGoroutine != nil {
			gc.currentGoroutine = headGoroutine
			gc.currentAddress, gc.endAddress = gcGoroutineStackIncremental(gc.currentGoroutine)
			schedLockRelease(st)
		} else {
			schedLockRelease(st)
			return gc.advanceScanState()
		}

	case gcScanGoroutines:
		st := schedLockAcquire()
		if gc.currentGoroutine != nil && headGoroutine != nil && gc.currentGoroutine.next != headGoroutine {
			gc.currentGoroutine = gc.currentGoroutine.next
			gc.currentAddress, gc.endAddress = gcGoroutineStackIncremental(gc.currentGoroutine)
			schedLockRelease(st)
		} else {
			gc.currentGoroutine = nil
			gc.scanState = gcScanGlobals
			gc.currentAddress = gcGlobalsStart()
			gc.endAddress = gcGlobalsEnd()
			schedLockRelease(st)
		}

	case gcScanGlobals:
		gc.scanState = gcScanManualRoots
		return false

	case gcScanManualRoots:
		gc.scanState = gcScanGray
		return true
	}
	return false
}

// --------------------------------------------------------------------------
// Incremental gray processing
// --------------------------------------------------------------------------

func (gc *_gc) processGrayIncremental() bool {
	// Pop a whole batch under ONE lock acquisition instead of a
	// lock/flush/pop/unlock round trip per object. The popped objects are
	// blackened immediately, so concurrent shading can never re-link them
	// and their grayNext fields are free to chain the private batch.
	gcMu.lock()
	gcFlushBarrierQueue()

	var batch, batchTail *gcObject
	for i := 0; i < gcGrayBatch; i++ {
		obj := gc.grayList
		if obj == nil {
			break
		}
		gc.grayList = obj.grayNext
		obj.grayNext = nil
		obj.color = gcBlack

		if batchTail == nil {
			batch = obj
		} else {
			batchTail.grayNext = obj
		}
		batchTail = obj
	}

	if batch == nil {
		// Queue flushed and nothing gray remains: marking is complete.
		gcMu.unlock()
		return true
	}
	gcMu.unlock()

	// Scan outside the lock; scanObject takes gcMu per discovered child.
	for batch != nil {
		obj := batch
		batch = obj.grayNext
		obj.grayNext = nil
		gc.scanObject(obj)
	}

	gcMu.lock()
	gcFlushBarrierQueue() // Flush again before checking if we're done
	isEmpty := gc.grayList == nil
	gcMu.unlock()
	return isEmpty
}

// --------------------------------------------------------------------------
// Mark phase -- incremental
// --------------------------------------------------------------------------

func (gc *_gc) markStep() {
	switch gc.scanState {
	case gcScanStack, gcScanGoroutines, gcScanGlobals:
		gc.scanRootsIncremental()

	case gcScanManualRoots:
		gcMu.lock()
		for r := gcRootRanges; r != nil; r = r.next {
			if r.end > r.base {
				gc.scanRangeAtomic(r.base, r.end)
			}
		}
		gc.scanState = gcScanGray
		gcMu.unlock()

	case gcScanGray:
		if gc.processGrayIncremental() {
			gc.phase = gcRemark
		}
	}
}

// --------------------------------------------------------------------------
// Remark phase -- stop-the-world final re-scan
// --------------------------------------------------------------------------

func (gc *_gc) remark() {
	gcMu.lock()

	// Recovery: if the deferred barrier queue overflowed during this mark cycle,
	// a dropped pointer may have left a black object referencing an unshaded
	// white object. The incremental result can't be trusted, so discard it and
	// perform a complete stop-the-world collection.
	if atomic.LoadUint32(&barrierOverflow) != 0 {
		atomic.StoreUint32(&barrierOverflow, 0)
		state := gcStopWorld()
		gc.fullGCLocked()
		gcStartWorld(state)
		gcMu.unlock()
		return
	}

	// Remark is a true stop-the-world pause across all active cores.
	state := gcStopWorld()

	// Absorb barriers queued during the concurrent mark phase. No new entries
	// can arrive now that peer cores are parked and local interrupts are off.
	gcFlushBarrierQueue()

	// Re-scan all roots (covers all cores' MSP stacks when NUM_CORES > 1).
	gc.scanRangeAtomic(gcStackBottom(), gcStackTop())

	if headGoroutine != nil {
		g := headGoroutine
		for {
			low, high := gcGoroutineStackAtomic(g)
			gc.scanRangeAtomic(low, high)
			g = g.next
			if g == headGoroutine {
				break
			}
		}
	}

	gc.scanRangeAtomic(gcGlobalsStart(), gcGlobalsEnd())
	for r := gcRootRanges; r != nil; r = r.next {
		if r.end > r.base {
			gc.scanRangeAtomic(r.base, r.end)
		}
	}

	// Drain the gray set to completion within the same atomic region.
	for gc.grayList != nil {
		obj := gc.grayList
		gc.grayList = obj.grayNext
		obj.grayNext = nil
		obj.color = gcBlack
		gc.scanObjectAtomic(obj)
	}

	gcStartWorld(state)

	gc.phase = gcSweep
	gc.sweepCurr = gc.head
	gc.sweepPrev = nil
	gcMu.unlock()
}

// scanRangeAtomic scans a memory range without batching.
// PRECONDITION: interrupts are disabled.
func (gc *_gc) scanRangeAtomic(low, high uintptr) {
	// Split loop; see the comment above scanObject.
	addr := low
	for ; addr+gcScanGuard < high; addr += gcWordSize {
		val := *(*uintptr)(unsafe.Pointer(addr))
		if obj := gc.findObject(val); obj != nil {
			gc.shade(obj)
		}
	}
	for ; addr < high; addr += gcWordSize {
		val := gcReadWord(addr)
		if obj := gc.findObject(val); obj != nil {
			gc.shade(obj)
		}
	}
}

// --------------------------------------------------------------------------
// Sweep phase -- incremental
// --------------------------------------------------------------------------

// gcAssertNotLiveGoroutine aborts if the object about to be freed is a
// goroutine struct still linked in the scheduler ring. Debug builds only
// (gcDebug); walks every goroutine per freed object.
func gcAssertNotLiveGoroutine(curr *gcObject) {
	if headGoroutine == nil {
		return
	}
	cd := uintptr(unsafe.Pointer(curr)) + gcObjectSize // curr's data ptr
	for g := headGoroutine; ; g = g.next {
		if cd == uintptr(unsafe.Pointer(g)) {
			abort() // GC is about to free a live goroutine struct
		}
		if g.next == headGoroutine {
			break
		}
	}
}

func (gc *_gc) sweep() {
	// Process objects one at a time, releasing lock between each.
	// This minimizes lock hold time and reduces interrupt latency.
	gcMu.lock()
	curr := gc.sweepCurr
	prev := gc.sweepPrev

	if curr == nil {
		// Sweep complete
		gc.phase = gcIdle
		gcMu.unlock()
		return
	}

	// Process a small batch
	count := 0
	for count < gcSweepBatch && curr != nil {
		next := curr.next

		if gc.colorOf(curr) == gcWhite {
			// Object is unreachable, free it
			if prev == nil {
				gc.head = next
			} else {
				prev.next = next
			}
			gc.deregisterObject(curr)

			if gcDebug {
				gcAssertNotLiveGoroutine(curr)
			}

			free(unsafe.Pointer(curr))

			// Don't update prev (it stays the same)
		} else {
			// Object survived. Its color/epoch are left as-is: the next
			// cycle's gc.epoch bump makes it read as white again via
			// colorOf without needing a write here.
			curr.grayNext = nil
			prev = curr
		}

		count++
		curr = next
	}

	gc.sweepCurr = curr
	gc.sweepPrev = prev

	if gc.sweepCurr == nil {
		gc.phase = gcIdle
	}
	gcMu.unlock()
}

// --------------------------------------------------------------------------
// Full GC -- stop-the-world
// --------------------------------------------------------------------------

// PRECONDITION: interrupts are disabled.
func (gc *_gc) fullGCLocked() {
	// Bump the epoch so every existing object reads as white via colorOf
	// (see the type above) instead of walking gc.head to reset color,
	// which would add an O(live heap) pass to an already-atomic collection.
	gc.epoch++
	gc.grayList = nil

	gc.scanRangeAtomic(gcStackBottom(), gcStackTop())

	if headGoroutine != nil {
		g := headGoroutine
		for {
			low, high := gcGoroutineStackAtomic(g)
			gc.scanRangeAtomic(low, high)
			g = g.next
			if g == headGoroutine {
				break
			}
		}
	}

	gc.scanRangeAtomic(gcGlobalsStart(), gcGlobalsEnd())
	for r := gcRootRanges; r != nil; r = r.next {
		if r.end > r.base {
			gc.scanRangeAtomic(r.base, r.end)
		}
	}

	for gc.grayList != nil {
		obj := gc.grayList
		gc.grayList = obj.grayNext
		obj.grayNext = nil
		obj.color = gcBlack
		gc.scanObjectAtomic(obj)
	}

	prev := (*gcObject)(nil)
	curr := gc.head
	for curr != nil {
		next := curr.next
		if gc.colorOf(curr) == gcWhite {
			if prev == nil {
				gc.head = next
			} else {
				prev.next = next
			}
			gc.deregisterObject(curr)

			if gcDebug {
				gcAssertNotLiveGoroutine(curr)
			}

			free(unsafe.Pointer(curr))
		} else {
			// Survivor: left as-is, see the comment in sweep().
			prev = curr
		}
		curr = next
	}

	gc.grayList = nil
	gc.scanState = gcScanStack
	gc.currentAddress = 0
	gc.endAddress = 0
	gc.currentGoroutine = nil
	gc.sweepCurr = nil
	gc.sweepPrev = nil
	gc.phase = gcIdle
	gc.bytesAllocated = 0
}

func (gc *_gc) fullGC() {
	gcMu.lock()
	state := gcStopWorld()
	gc.fullGCLocked()
	gcStartWorld(state)
	gcMu.unlock()
}

// --------------------------------------------------------------------------
// GC iteration -- called by gcmain each scheduler tick
// --------------------------------------------------------------------------

// iterate performs one increment of GC work. It reports whether the collector
// is (still) active.
func (gc *_gc) iterate() bool {
	gcMu.lock()
	phase := gc.phase
	if phase == gcIdle {
		if gc.bytesAllocated < gc.triggerBytes {
			// Not enough allocation since the last cycle to justify a new one.
			// Collecting anyway would keep the write barrier active (taxing every
			// heap store) and burn CPU/power re-marking an unchanged heap.
			gcMu.unlock()
			return false
		}
		// Start a new cycle while still holding gcMu.
		//
		// Set the phase first so any heap stores that happen after this point
		// use the write barrier.
		gc.phase = gcMark
		gc.grayList = nil
		gc.bytesAllocated = 0
		gc.bytesSinceWake = 0

		// Bumping the epoch makes every existing object read as white via
		// colorOf on its next check, without the O(live heap) pass of
		// physically walking gc.head to reset color. That pass previously
		// held gcMu for the whole heap, stalling every other allocator user
		// for its duration -- exactly the pause an incremental collector is
		// meant to avoid.
		gc.epoch++

		gc.scanState = gcScanStack
		gc.currentAddress = gcStackBottom()
		gc.endAddress = gcStackTop()
		gc.currentGoroutine = nil
		gc.sweepCurr = nil
		gc.sweepPrev = nil
		gcMu.unlock()
		return true
	}
	gcMu.unlock()

	switch phase {
	case gcMark:
		gc.markStep()

	case gcRemark:
		gc.remark()

	case gcSweep:
		gc.sweep()
	}
	return true
}

// --------------------------------------------------------------------------
// Public API
// --------------------------------------------------------------------------

//go:export initgc runtime.initgc
func initgc() {
	if !gcEnabled {
		return
	}
	gc.phase = gcIdle
	gc.epoch = 0
	gc.grayList = nil
	gc.head = nil
	gc.scanState = gcScanStack
	gc.currentAddress = 0
	gc.endAddress = 0
	gc.currentGoroutine = nil
	gc.sweepCurr = nil
	gc.sweepPrev = nil

	for c := uint32(0); c < maxCores; c++ {
		cpus[c].barrierHead = 0
		cpus[c].barrierTail = 0
	}
	barrierOverflow = 0

	gc.heapBase = uintptr(unsafe.Pointer(&__heap_start))
	heapEnd := uintptr(unsafe.Pointer(&__heap_end))
	gc.numSlots = (heapEnd - gc.heapBase) / gcPointerAlign
	// Slot-aligned end of the managed heap; cached so the write barrier can
	// range-check values with two compares and no multiply.
	gc.heapEnd = gc.heapBase + gc.numSlots*gcPointerAlign
	gc.allocBitmap.init(gc.numSlots)
	gc.startBitmap.init(gc.numSlots)

	// Start a collection cycle after 1/16th of the heap has been allocated
	// since the previous cycle (at least 1 KiB so tiny heaps don't collect
	// on every allocation). While a cycle is active, wake gcmain every
	// triggerBytes/8 allocated (in addition to scheduler ticks).
	gc.bytesAllocated = 0
	gc.bytesSinceWake = 0
	gc.triggerBytes = (gc.heapEnd - gc.heapBase) / 16
	if gc.triggerBytes < 1024 {
		gc.triggerBytes = 1024
	}
	gc.paceBytes = gc.triggerBytes / 8
	if gc.paceBytes < 1024 {
		gc.paceBytes = 1024
	}
}

// zerobase is the shared non-nil address returned for all zero-size allocations.
var zerobase uintptr

//go:export alloc runtime.alloc
func alloc(size uintptr) unsafe.Pointer {
	if size == 0 {
		return unsafe.Pointer(&zerobase)
	}
	if InInterrupt() && !allowAllocFromInterrupt {
		abort()
	}

	if g := getg(); g != nil && g.alloc != nil {
		return arenaAllocFast(g.alloc, size)
	}

	return allocGC(size)
}

// allocGC always allocates on the GC heap (or raw heap under -gc=none),
// bypassing any goroutine-scoped arena allocator. Used by arena.Clone* so
// values cloned inside an arena.Run* callback land safely on the GC heap.
func allocGC(size uintptr) unsafe.Pointer {
	if size == 0 {
		return unsafe.Pointer(&zerobase)
	}
	if InInterrupt() && !allowAllocFromInterrupt {
		abort()
	}
	if !gcEnabled {
		ptr := cCalloc(1, size)
		if ptr == nil {
			abort()
		}
		return ptr
	}

	gcMu.lock()
	ptr := gcAllocLocked(size)
	wakeGC := (gc.phase == gcIdle && gc.bytesAllocated >= gc.triggerBytes) ||
		(gc.phase != gcIdle && gc.bytesSinceWake >= gc.paceBytes)
	if wakeGC {
		gc.bytesSinceWake = 0
	}
	gcMu.unlock()
	if wakeGC {
		gcWake()
	}
	return ptr
}

// cCalloc provides a GC-safe calloc implementation for C libraries (such as
// Mbed TLS) sharing picolibc's heap with the Go runtime. It serializes raw
// malloc calls under gcMu, retries once after a full GC on OOM, and zeros
// the returned block outside the lock. Returns nil on overflow or OOM.
//
//go:export cCalloc runtime.cCalloc
func cCalloc(nmemb, size uintptr) unsafe.Pointer {
	if InInterrupt() && !allowAllocFromInterrupt {
		abort()
	}

	if nmemb != 0 && size > ^uintptr(0)/nmemb {
		return nil
	}

	total := nmemb * size
	if total == 0 {
		total = 1
	}

	gcMu.lock()
	ptr := malloc(total)
	if ptr == nil && gcEnabled {
		state := gcStopWorld()
		gc.fullGCLocked()
		gcStartWorld(state)

		ptr = malloc(total)
	}
	gcMu.unlock()

	if ptr != nil {
		memset(ptr, 0, total)
	}
	return ptr
}

// cFree releases memory allocated by cCalloc under gcMu so picolibc's heap
// metadata cannot race with concurrent Go allocations or GC sweeps.
//
//go:export cFree runtime.cFree
func cFree(ptr unsafe.Pointer) {
	if ptr == nil {
		return
	}
	if InInterrupt() && !allowAllocFromInterrupt {
		abort()
	}

	gcMu.lock()
	free(ptr)
	gcMu.unlock()
}

//go:nosplit
//go:nowritebarrier
func gcAllocLocked(size uintptr) unsafe.Pointer {
	size = (size + gcPointerAlign - 1) &^ (gcPointerAlign - 1)
	if size == 0 {
		size = gcPointerAlign
	}

	allocSize := gcObjectSize + size
	gc.bytesAllocated += allocSize
	gc.bytesSinceWake += allocSize

	ptr := malloc(allocSize)
	if ptr == nil {
		state := gcStopWorld()
		gc.fullGCLocked()
		gcStartWorld(state)

		ptr = malloc(allocSize)
		if ptr == nil {
			abort()
		}
	}

	dataPtr := unsafe.Add(ptr, gcObjectSize)
	memset(dataPtr, 0, size)

	obj := (*gcObject)(ptr)
	obj.size = size

	// With an insertion barrier, new objects can be black.
	// Stores into them during mark/remark must go through the barrier.
	// Stamping the current epoch is what makes colorOf read this as black
	// now rather than as an implicitly-white stale object.
	obj.epoch = gc.epoch
	obj.color = gcBlack
	obj.grayNext = nil

	gc.registerObject(obj)

	obj.next = gc.head
	gc.head = obj

	return dataPtr
}

var (
	gcmainG       *goroutine
	gcmainParked  uint32
	gcWakePending uint32
)

// gcPark parks gcmain until woken by allocation pacing, a retired goroutine,
// or a scheduler tick while a cycle is active. When no other goroutine is
// runnable, the core drops cleanly into idleLoop()'s WFE/WFI sleep.
//
//go:nowritebarrier
func gcPark() {
	state := schedLockAcquire()
	if atomic.LoadUint32(&gcWakePending) != 0 || atomic.LoadUint32(&hasRetiredGoroutines) != 0 {
		atomic.StoreUint32(&gcWakePending, 0)
		schedLockRelease(state)
		return
	}
	atomic.StoreUint32(&gcmainParked, 1)
	goparkRestore(unsafe.Pointer(getg()), state)
}

// gcWakeLocked readies gcmain while schedLock / schedulerSpinLock is already
// held, returning the remote core to wake (or -1).
//
//go:nosplit
//go:nowritebarrier
func gcWakeLocked() int8 {
	atomic.StoreUint32(&gcWakePending, 1)
	g := gcmainG
	if !gcEnabled || g == nil || atomic.LoadUint32(&gcmainParked) == 0 {
		return -1
	}
	atomic.StoreUint32(&gcmainParked, 0)
	atomic.StoreUint32(&gcWakePending, 0)
	_, wakeTarget := goreadyLockedWake(unsafe.Pointer(g))
	return wakeTarget
}

// gcWake readies gcmain if it is currently parked. Safe to call from both
// normal goroutine context and interrupt handlers.
//
//go:nosplit
//go:nowritebarrier
func gcWake() {
	atomic.StoreUint32(&gcWakePending, 1)
	if atomic.LoadUint32(&gcmainParked) == 0 {
		return
	}
	state := schedLockAcquire()
	wakeTarget := gcWakeLocked()
	schedLockRelease(state)
	if wakeTarget >= 0 {
		wakeCore(uint32(wakeTarget))
	}
}

// gctick is called from the platform scheduler tick ISR to drive an active GC
// cycle (or pending goroutine stack reaping) forward without busy-spinning.
// When the heap is quiescent, gctick leaves gcmain parked so idle cores stay
// in WFE/WFI.
//
//go:export gctick runtime.gctick
//go:nosplit
//go:nowritebarrier
func gctick() {
	if !gcEnabled {
		return
	}
	if gc.phase != gcIdle || atomic.LoadUint32(&hasRetiredGoroutines) != 0 {
		gcWake()
	}
}

//go:export gcmain runtime.gcmain
func gcmain() {
	if !gcEnabled {
		return
	}
	gcmainG = getg()
	for {
		// Reclaim the stacks of goroutines that exited since the last pass.
		reapRetiredGoroutines()

		gc.iterate()

		// Park until allocation pacing, a retired goroutine, or a scheduler
		// tick wakes us. Idle cores enter WFE/WFI instead of spinning on gcMu.
		gcPark()
	}
}

// GC triggers a full garbage collection and blocks until complete.
func GC() {
	if !gcEnabled {
		return
	}
	gc.fullGC()
}

// --------------------------------------------------------------------------
// Linker symbol accessors
// --------------------------------------------------------------------------

//go:inline
func gcStackTop() uintptr {
	// __stack_top == __dtcm_end on this target, i.e. the first unmapped address
	// above DTCM. Keep the scan a guard span below it so a displaced load near
	// the end can't fault off the region. The few top words skipped are the
	// initial/return frame, not live roots.
	return uintptr(unsafe.Pointer(&__stack_top)) - gcScanGuard
}

//go:inline
func gcStackBottom() uintptr {
	return uintptr(unsafe.Pointer(&__stack_bottom))
}

//go:inline
func gcGlobalsStart() uintptr {
	return uintptr(unsafe.Pointer(&__gc_scan_start))
}

//go:inline
func gcGlobalsEnd() uintptr {
	return uintptr(unsafe.Pointer(&__gc_scan_end))
}

// gcGoroutineStackIncremental returns the stack range [low, high) to scan
// during concurrent incremental marking. Goroutines actively executing on a
// peer core are skipped here and scanned atomically during STW remark().
func gcGoroutineStackIncremental(g *goroutine) (low, high uintptr) {
	base := uintptr(g.stack)
	high = base + alignStack(g.__func.stackSize) - gcScanGuard
	myG := getg()
	if g == myG {
		low = uintptr(currentStack())
	} else if smpEnabled && g.activeCore >= 0 {
		return high, high
	} else {
		low = uintptr(g.stackTop) &^ stackTopTagMask
	}
	if low < base {
		low = base
	}
	if low > high {
		low = high
	}
	return
}

// gcGoroutineStackAtomic returns the live stack range [low, high) to scan
// during a stop-the-world pause (remark or fullGCLocked).
func gcGoroutineStackAtomic(g *goroutine) (low, high uintptr) {
	base := uintptr(g.stack)
	high = base + alignStack(g.__func.stackSize) - gcScanGuard
	myG := getg()
	if g == myG {
		low = uintptr(currentStack())
	} else if smpEnabled && g.activeCore >= 0 && uint32(g.activeCore) < maxCores {
		low = cpus[g.activeCore].stwSavedPSP
	} else {
		low = uintptr(g.stackTop) &^ stackTopTagMask
	}
	if low < base {
		low = base
	}
	if low > high {
		low = high
	}
	return
}
