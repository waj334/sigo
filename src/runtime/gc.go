package runtime

import (
	"math/bits"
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

	// Exported fast-path flag checked by gcWriteBarrier / gcWriteBarrierCopy.
	// 1 while gc.phase is gcMark or gcRemark; 0 while gcIdle or gcSweep.
	//
	//sigo:export gcWriteBarrierEnabled runtime.gcWriteBarrierEnabled
	gcWriteBarrierEnabled uint32

	// Per-core SPSC circular buffers of pointers needing shading (512 slots per core).
	barrierQueues   [maxCores][512]uintptr
	barrierOverflow uint32
)

const barrierQueueMask = 511

// gcDebug enables expensive internal consistency checks (e.g. verifying that
// the sweeper never frees a live goroutine struct). The checks are O(number of
// goroutines) per freed object, so they must compile out of normal builds.
const gcDebug = false

const (
	gcWordSize     = unsafe.Sizeof(uintptr(0))
	gcPointerAlign = unsafe.Alignof(uintptr(0))
	gcObjectSize   = unsafe.Sizeof(gcObject{})

	// Bounded work per incremental step.
	gcMarkBatch       = 256 // words to scan per root scan step (1 KiB)
	gcGrayBatch       = 64  // large gray objects to process per step
	gcSweepSpanBatch  = 4   // 2 KiB slab spans to sweep per step
	gcSweepLargeBatch = 64  // large objects to sweep per step

	// Segregated small-object slab allocator (objects <= 256 bytes).
	// Allocate 2048 - 32 = 2016 bytes per 2 KiB-aligned span so picolibc's
	// chunk header fits within the same 2 KiB page (2 KiB stride instead of
	// skipping an entire 2 KiB alignment gap per span).
	slabSpanShift     = 11
	slabSpanSize      = uintptr(1) << slabSpanShift // 2048 bytes
	slabSpanMask      = slabSpanSize - 1
	slabSpanAllocSize = slabSpanSize - 32 // 2016 bytes (16-byte aligned)
	slabDataOffset    = uintptr(128)      // header <= 128 B, dataBase 128-byte aligned
	slabMaxSize       = uintptr(512)
	slabNumClasses    = 10
	slabNumPools      = slabNumClasses * 2 // 0..9 = scan, 10..19 = noscan
	slabMaxFreeCache  = 4
	slabBatchSpans    = 16
	gcLocalPaceChunk  = uintptr(4096)
)

// cpuSlabCache holds a core's lock-free per-class active slab spans. Padded to
// 32 words (128 B on 32-bit) so &cpuSlabs[coreID()] compiles to a power-of-2
// shift and stays decoupled from cpuSlot (allowing --gc-sections to strip it
// in minimal / --gc=none binaries).
type cpuSlabCache struct {
	pools [slabNumPools]*slabSpan
	_pad  [32 - slabNumPools]uintptr
}

var cpuSlabs [maxCores]cpuSlabCache

var (
	slabClassSizes = [slabNumClasses]uint16{16, 24, 32, 48, 64, 96, 128, 256, 384, 512}
	slabClassSlots = [slabNumClasses]uint16{118, 78, 59, 39, 29, 19, 14, 7, 4, 3}
)

//go:inline
func slabPoolIndex(classIdx, noscan uint8) uint8 {
	if noscan != 0 {
		return classIdx + slabNumClasses
	}
	return classIdx
}

//go:inline
func slabSizeToClass(size uintptr) uint8 {
	if size <= 16 {
		return 0
	}
	if size <= 24 {
		return 1
	}
	if size <= 32 {
		return 2
	}
	if size <= 48 {
		return 3
	}
	if size <= 64 {
		return 4
	}
	if size <= 96 {
		return 5
	}
	if size <= 128 {
		return 6
	}
	if size <= 256 {
		return 7
	}
	if size <= 384 {
		return 8
	}
	return 9
}

// slabSlotIndex computes off / elemSize for off < slabSpanSize without integer
// division: shifts for power-of-2 classes and exact multiply-shift reciprocals
// for 24, 48, 96, and 384.
//
//go:inline
func slabSlotIndex(off uintptr, classIdx uint8) uintptr {
	switch classIdx {
	case 0:
		return off >> 4
	case 1:
		return (off * 0xAAAB) >> 20
	case 2:
		return off >> 5
	case 3:
		return (off * 0xAAAB) >> 21
	case 4:
		return off >> 6
	case 5:
		return (off * 0xAAAB) >> 22
	case 6:
		return off >> 7
	case 7:
		return off >> 8
	case 8:
		return (off * 0xAAAB) >> 24
	default:
		return off >> 9
	}
}

// slabSpan is the 2 KiB-aligned header at the start of every small-object span.
// All fields fit comfortably inside slabDataOffset (128 bytes).
type slabSpan struct {
	next       *slabSpan
	grayNext   *slabSpan
	freeList   uintptr
	dataBase   uintptr
	allocBits  [4]uint32
	markBits   [4]uint32
	grayBits   [4]uint32
	markEpoch  uint32
	sweepEpoch uint32
	elemSize   uint16
	numSlots   uint16
	freeCount  uint16
	bumpCur    uint16
	bumpLim    uint16
	classIdx   uint8
	noscan     uint8
	inGrayList uint8
	subSpan    uint8
	ownerCore  int8
}

const _ = uint(slabDataOffset - unsafe.Sizeof(slabSpan{}))

// --------------------------------------------------------------------------
// Large-object header (objects > 256 bytes)
// --------------------------------------------------------------------------

type gcColor uint8

const (
	gcWhite gcColor = iota
	gcGray
	gcBlack
)

type gcObject struct {
	next     *gcObject // main large-object list
	grayNext *gcObject // gray worklist linkage
	size     uintptr   // user data size (excluding this header)
	epoch    uint32    // gc.epoch at which color was last written
	color    gcColor
	noscan   uint8
	_pad     [2]uint8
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

	st := gcLock()
	r.next = gcRootRanges
	if gcRootRanges != nil {
		gcRootRanges.prev = r
	}
	gcRootRanges = r
	gcUnlock(st)
	return raw
}

func gcUpdateRootRange(handle unsafe.Pointer, base, size uintptr) {
	if !gcEnabled || handle == nil {
		return
	}
	r := (*gcRootRange)(handle)
	alignedBase, alignedEnd := gcAlignRootRange(base, size)
	st := gcLock()
	r.base = alignedBase
	r.end = alignedEnd
	gcUnlock(st)
}

func gcRemoveRootRange(handle unsafe.Pointer) {
	if !gcEnabled || handle == nil {
		return
	}
	r := (*gcRootRange)(handle)
	st := gcLock()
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
	gcUnlock(st)
	cFree(handle)
}

// --------------------------------------------------------------------------
// Bitmap -- one bit per pointer-aligned heap slot (used for large objects)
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

func (bm *gcBitmap) setRange(start, count uintptr) {
	if count == 0 {
		return
	}
	end := start + count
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
	end := start + count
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

//go:inline
func rangeMask(lo, hi uintptr) uint32 {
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

//go:inline
func gcHighBit(v uint32) uintptr {
	return uintptr(31 - bits.LeadingZeros32(v))
}

// --------------------------------------------------------------------------
// GC state
// --------------------------------------------------------------------------

type _gc struct {
	head     *gcObject // large-object list
	grayList *gcObject // large-object gray worklist

	// Segregated small-object slab allocator state.
	spanDir       unsafe.Pointer // array of *slabSpan indexed by (addr-spanBase)>>11
	spanBase      uintptr
	numSpanPages  uintptr
	slabActive    [slabNumPools]*slabSpan
	slabAll       [slabNumPools]*slabSpan
	slabSearch    [slabNumPools]*slabSpan
	graySpans     *slabSpan
	freeSpans     *slabSpan
	freeSpanCount uint32

	// Incremental root scanning state.
	scanState        gcScanState
	currentAddress   uintptr
	endAddress       uintptr
	currentGoroutine *goroutine

	// Incremental sweep state.
	sweepPoolIdx uint8
	sweepSpan    *slabSpan
	sweepSpanPrv *slabSpan
	sweepCurr    *gcObject
	sweepPrev    *gcObject
	sweepLive    uintptr

	// Bitmaps for O(1) large-object lookup.
	allocBitmap gcBitmap
	startBitmap gcBitmap
	heapBase    uintptr
	heapEnd     uintptr
	numSlots    uintptr

	// Adaptive pacing state (protected by gcMu).
	liveBytes      uintptr
	bytesAllocated uintptr
	bytesSinceWake uintptr
	triggerBytes   uintptr
	paceBytes      uintptr

	phase gcPhase
	epoch uint32
}

// --------------------------------------------------------------------------
// Span directory helpers
// --------------------------------------------------------------------------

//go:inline
func (gc *_gc) spanDirSlot(page uintptr) **slabSpan {
	return (**slabSpan)(unsafe.Add(gc.spanDir, page*unsafe.Sizeof((*slabSpan)(nil))))
}

//go:inline
func (gc *_gc) lookupSpan(addr uintptr) *slabSpan {
	if gc.spanDir == nil {
		return nil
	}
	page := (addr - gc.spanBase) >> slabSpanShift
	if page >= gc.numSpanPages {
		return nil
	}
	span := *gc.spanDirSlot(page)
	if span != nil && addr >= uintptr(unsafe.Pointer(span))+slabSpanAllocSize {
		// addr lies in the trailing [slabSpanAllocSize, slabSpanSize) gap of
		// this 2 KiB page, which picolibc may reuse for the start of a
		// subsequent large object.
		return nil
	}
	return span
}

//go:inline
func (gc *_gc) setSpanDir(span *slabSpan, val *slabSpan) {
	page := (uintptr(unsafe.Pointer(span)) - gc.spanBase) >> slabSpanShift
	if page < gc.numSpanPages {
		*gc.spanDirSlot(page) = val
	}
}

//go:inline
func (gc *_gc) setPhase(p gcPhase) {
	gc.phase = p
	if p == gcMark || p == gcRemark {
		atomic.StoreUint32(&gcWriteBarrierEnabled, 1)
	} else {
		atomic.StoreUint32(&gcWriteBarrierEnabled, 0)
	}
}

//go:inline
func (gc *_gc) updateTriggerLocked() {
	heapSize := gc.heapEnd - gc.heapBase
	minTrig := heapSize / 4
	if minTrig < 4096 {
		minTrig = 4096
	}
	maxTrig := heapSize / 2
	if maxTrig < minTrig {
		maxTrig = minTrig
	}
	trig := gc.liveBytes
	if trig < minTrig {
		trig = minTrig
	}
	if trig > maxTrig {
		trig = maxTrig
	}
	gc.triggerBytes = trig
	gc.paceBytes = trig / 4
	if gc.paceBytes < 2048 {
		gc.paceBytes = 2048
	}
}

// --------------------------------------------------------------------------
// Large-object bitmap registration & lookup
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

//go:nosplit
//go:nowritebarrier
func (gc *_gc) findLargeObject(val uintptr) *gcObject {
	slot := gc.slotIndex(val)
	if !gc.allocBitmap.test(slot) {
		return nil
	}

	startSlot, found := gc.startBitmap.findPrevSet(slot)
	if !found {
		return nil
	}

	dataStart := gc.heapBase + startSlot*gcPointerAlign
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
// Unified shading (slab fast path + large object fallback)
// --------------------------------------------------------------------------

//go:inline
//go:nosplit
//go:nowritebarrier
func (gc *_gc) colorOf(obj *gcObject) gcColor {
	if obj.epoch != gc.epoch {
		return gcWhite
	}
	return obj.color
}

//go:inline
//go:nosplit
//go:nowritebarrier
func (gc *_gc) ensureSpanEpoch(span *slabSpan) {
	if span.markEpoch != gc.epoch {
		span.markBits = [4]uint32{}
		span.grayBits = [4]uint32{}
		span.inGrayList = 0
		span.markEpoch = gc.epoch
	}
}

//go:nosplit
//go:nowritebarrier
func (gc *_gc) shadeLarge(obj *gcObject) {
	if gc.colorOf(obj) == gcWhite {
		obj.epoch = gc.epoch
		if obj.noscan != 0 {
			obj.color = gcBlack
			return
		}
		obj.color = gcGray
		obj.grayNext = gc.grayList
		gc.grayList = obj
	}
}

// shadeValLocked shades whichever managed heap object (slab or large)
// contains val. PRECONDITION: gcMu is held or world is stopped.
//
//go:nosplit
//go:nowritebarrier
func (gc *_gc) shadeValLocked(val uintptr) {
	if val < gc.heapBase || val >= gc.heapEnd {
		return
	}

	if span := gc.lookupSpan(val); span != nil {
		if val < span.dataBase {
			return
		}
		slot := slabSlotIndex(val-span.dataBase, span.classIdx)
		if slot >= uintptr(span.numSlots) {
			return
		}
		w := slot >> 5
		bit := uint32(1) << (slot & 31)
		if (span.allocBits[w] & bit) == 0 {
			return
		}
		gc.ensureSpanEpoch(span)
		if (span.markBits[w] & bit) != 0 {
			return
		}
		span.markBits[w] |= bit
		if span.noscan == 0 {
			span.grayBits[w] |= bit
			if span.inGrayList == 0 {
				span.inGrayList = 1
				span.grayNext = gc.graySpans
				gc.graySpans = span
			}
		}
		return
	}

	if obj := gc.findLargeObject(val); obj != nil {
		gc.shadeLarge(obj)
	}
}

// --------------------------------------------------------------------------
// Write barrier
// --------------------------------------------------------------------------

//go:inline
func gcBarrierActive() bool {
	return gcEnabled && gcBarrierEnabledFast()
}

// The compiler lowers stores into GC-managed heap memory through this helper.
// At -O1+ GoIR inlines this fast path directly at store sites; this symbol
// remains as the -O0 / fallback entry point.
//
//go:export gcWriteBarrier runtime.gcWriteBarrier
//go:nosplit
//go:nowritebarrier
func gcWriteBarrier(slot *uintptr, val uintptr) {
	*slot = val
	if !gcBarrierEnabledFast() {
		return
	}
	gcWriteBarrierSlow(val)
}

//go:noinline
//go:nosplit
//go:nowritebarrier
func gcWriteBarrierSlow(val uintptr) {
	if val < gc.heapBase || val >= gc.heapEnd {
		return
	}
	if !gcTryShade(val) {
		gcQueueBarrier(val)
	}
}

//go:nosplit
//go:nowritebarrier
func gcBarrierTryLock() (uint32, bool) {
	if InInterrupt() || InterruptState() != 0 {
		return 0, false
	}
	if !smpEnabled {
		return DisableInterrupts(), true
	}
	return 0, gcMu.tryLock()
}

//go:nosplit
//go:nowritebarrier
func gcTryShade(val uintptr) bool {
	st, ok := gcBarrierTryLock()
	if !ok {
		return false
	}
	gc.shadeValLocked(val)
	gcUnlock(st)
	return true
}

//go:nosplit
//go:nowritebarrier
func gcQueueBarrier(val uintptr) {
	if val < gc.heapBase || val >= gc.heapEnd {
		return
	}

	state := DisableInterrupts()

	c := coreID()
	slot := &cpus[c]
	tail := slot.barrierTail
	nextTail := (tail + 1) & barrierQueueMask

	if nextTail == atomic.LoadUint32(&slot.barrierHead) {
		atomic.StoreUint32(&barrierOverflow, 1)
		EnableInterrupts(state)
		return
	}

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
			atomic.StoreUint32(&slot.barrierHead, (head+1)&barrierQueueMask)
			gc.shadeValLocked(val)
		}
	}
}

//go:inline
func gcWriteBarrierPtr(slot *unsafe.Pointer, val unsafe.Pointer) {
	gcWriteBarrier((*uintptr)(unsafe.Pointer(slot)), uintptr(val))
}

// Barriered bulk copy into heap memory.
//
//go:export gcWriteBarrierCopy runtime.gcWriteBarrierCopy
//go:nosplit
//go:nowritebarrier
func gcWriteBarrierCopy(dst, src unsafe.Pointer, n uintptr) {
	if n == 0 {
		return
	}

	memcpy(dst, src, n)

	if !gcBarrierEnabledFast() {
		return
	}

	d := uintptr(dst)
	if d+n <= gc.heapBase || d >= gc.heapEnd {
		return
	}

	start := (d + gcWordSize - 1) &^ (gcWordSize - 1)
	end := (d + n) &^ (gcWordSize - 1)
	if start >= end {
		return
	}

	if st, ok := gcBarrierTryLock(); ok {
		for addr := start; addr < end; addr += gcWordSize {
			gc.shadeValLocked(*(*uintptr)(unsafe.Pointer(addr)))
		}
		gcUnlock(st)
	} else {
		for addr := start; addr < end; addr += gcWordSize {
			gcQueueBarrier(*(*uintptr)(unsafe.Pointer(addr)))
		}
	}
}

// --------------------------------------------------------------------------
// Scanning primitives (batched lock-free scan -> single gcMu shade flush)
// --------------------------------------------------------------------------

const gcScanGuard = 32

//go:noinline
//go:nosplit
//go:nowritebarrier
func gcReadWord(addr uintptr) uintptr {
	return *(*uintptr)(unsafe.Pointer(addr))
}

func (gc *_gc) flushScanBatch(buf *[32]uintptr, n int, expectEpoch uint32) {
	if n == 0 {
		return
	}
	st := gcLock()
	if gc.phase == gcMark && gc.epoch == expectEpoch {
		for i := 0; i < n; i++ {
			gc.shadeValLocked(buf[i])
		}
	}
	gcUnlock(st)
}

// scanRangeBatched scans [low, high) outside gcMu, buffering heap-range words
// and flushing them under a single gcMu acquisition per 32 candidates.
func (gc *_gc) scanRangeBatched(low, high uintptr, expectEpoch uint32) {
	var buf [32]uintptr
	n := 0
	base := gc.heapBase
	end := gc.heapEnd

	addr := low
	for ; addr+gcScanGuard < high; addr += gcWordSize {
		val := *(*uintptr)(unsafe.Pointer(addr))
		if val >= base && val < end {
			buf[n] = val
			n++
			if n == len(buf) {
				gc.flushScanBatch(&buf, n, expectEpoch)
				n = 0
			}
		}
	}
	for ; addr < high; addr += gcWordSize {
		val := gcReadWord(addr)
		if val >= base && val < end {
			buf[n] = val
			n++
			if n == len(buf) {
				gc.flushScanBatch(&buf, n, expectEpoch)
				n = 0
			}
		}
	}
	if n > 0 {
		gc.flushScanBatch(&buf, n, expectEpoch)
	}
}

// scanRangeAtomic scans a memory range without batching.
// PRECONDITION: world is stopped / interrupts disabled.
func (gc *_gc) scanRangeAtomic(low, high uintptr) {
	base := gc.heapBase
	end := gc.heapEnd
	addr := low
	for ; addr+gcScanGuard < high; addr += gcWordSize {
		val := *(*uintptr)(unsafe.Pointer(addr))
		if val >= base && val < end {
			gc.shadeValLocked(val)
		}
	}
	for ; addr < high; addr += gcWordSize {
		val := gcReadWord(addr)
		if val >= base && val < end {
			gc.shadeValLocked(val)
		}
	}
}

func (gc *_gc) scanLargeAtomic(obj *gcObject) {
	if obj.noscan != 0 {
		return
	}
	dataStart := uintptr(unsafe.Pointer(obj)) + gcObjectSize
	gc.scanRangeAtomic(dataStart, dataStart+obj.size)
}

func (gc *_gc) scanSpanBitsAtomic(span *slabSpan, grayBits [4]uint32) {
	elemSize := uintptr(span.elemSize)
	dataBase := span.dataBase
	for w := uintptr(0); w < 4; w++ {
		m := grayBits[w]
		for m != 0 {
			b := uintptr(bits.TrailingZeros32(m))
			m &^= uint32(1) << b
			addr := dataBase + ((w<<5)+b)*elemSize
			gc.scanRangeAtomic(addr, addr+elemSize)
		}
	}
}

// --------------------------------------------------------------------------
// Incremental root scanning
// --------------------------------------------------------------------------

func (gc *_gc) scanRootsIncremental(expectEpoch uint32) bool {
	addr := gc.currentAddress
	end := gc.endAddress
	budget := uintptr(gcMarkBatch) * gcWordSize
	limit := addr + budget
	if limit > end {
		limit = end
	}
	gc.scanRangeBatched(addr, limit, expectEpoch)
	gc.currentAddress = limit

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
// Incremental gray processing (slabs + large objects)
// --------------------------------------------------------------------------

func (gc *_gc) processGrayIncremental(expectEpoch uint32) bool {
	st := gcLock()
	if gc.phase != gcMark || gc.epoch != expectEpoch {
		gcUnlock(st)
		return false
	}
	gcFlushBarrierQueue()

	// Fast path: pop one whole gray slab span and scan all its gray slots.
	if span := gc.graySpans; span != nil {
		gc.graySpans = span.grayNext
		span.grayNext = nil
		span.inGrayList = 0
		gbits := span.grayBits
		span.grayBits = [4]uint32{}
		elemSize := uintptr(span.elemSize)
		dataBase := span.dataBase
		gcUnlock(st)

		var buf [32]uintptr
		n := 0
		base := gc.heapBase
		end := gc.heapEnd
		for w := uintptr(0); w < 4; w++ {
			m := gbits[w]
			for m != 0 {
				b := uintptr(bits.TrailingZeros32(m))
				m &^= uint32(1) << b
				low := dataBase + ((w<<5)+b)*elemSize
				high := low + elemSize
				addr := low
				for ; addr+gcScanGuard < high; addr += gcWordSize {
					val := *(*uintptr)(unsafe.Pointer(addr))
					if val >= base && val < end {
						buf[n] = val
						n++
						if n == len(buf) {
							gc.flushScanBatch(&buf, n, expectEpoch)
							n = 0
						}
					}
				}
				for ; addr < high; addr += gcWordSize {
					val := gcReadWord(addr)
					if val >= base && val < end {
						buf[n] = val
						n++
						if n == len(buf) {
							gc.flushScanBatch(&buf, n, expectEpoch)
							n = 0
						}
					}
				}
			}
		}
		if n > 0 {
			gc.flushScanBatch(&buf, n, expectEpoch)
		}

		st = gcLock()
		if gc.phase != gcMark || gc.epoch != expectEpoch {
			gcUnlock(st)
			return false
		}
		gcFlushBarrierQueue()
		done := gc.graySpans == nil && gc.grayList == nil
		gcUnlock(st)
		return done
	}

	// Large-object gray batch.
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
		gcUnlock(st)
		return true
	}
	gcUnlock(st)

	for batch != nil {
		obj := batch
		batch = obj.grayNext
		obj.grayNext = nil
		if obj.noscan == 0 {
			dataStart := uintptr(unsafe.Pointer(obj)) + gcObjectSize
			gc.scanRangeBatched(dataStart, dataStart+obj.size, expectEpoch)
		}
	}

	st = gcLock()
	if gc.phase != gcMark || gc.epoch != expectEpoch {
		gcUnlock(st)
		return false
	}
	gcFlushBarrierQueue()
	done := gc.graySpans == nil && gc.grayList == nil
	gcUnlock(st)
	return done
}

// --------------------------------------------------------------------------
// Mark phase -- incremental
// --------------------------------------------------------------------------

func (gc *_gc) markStep(expectEpoch uint32) {
	switch gc.scanState {
	case gcScanStack, gcScanGoroutines, gcScanGlobals:
		gc.scanRootsIncremental(expectEpoch)

	case gcScanManualRoots:
		st := gcLock()
		if gc.phase == gcMark && gc.epoch == expectEpoch {
			for r := gcRootRanges; r != nil; r = r.next {
				if r.end > r.base {
					gc.scanRangeAtomic(r.base, r.end)
				}
			}
			gc.scanState = gcScanGray
		}
		gcUnlock(st)

	case gcScanGray:
		if gc.processGrayIncremental(expectEpoch) {
			st := gcLock()
			if gc.phase == gcMark && gc.epoch == expectEpoch {
				gc.setPhase(gcRemark)
			}
			gcUnlock(st)
		}
	}
}

// --------------------------------------------------------------------------
// Remark phase -- stop-the-world final re-scan
// --------------------------------------------------------------------------

func (gc *_gc) drainGrayAtomic() {
	for gc.graySpans != nil || gc.grayList != nil {
		for gc.graySpans != nil {
			span := gc.graySpans
			gc.graySpans = span.grayNext
			span.grayNext = nil
			span.inGrayList = 0
			gbits := span.grayBits
			span.grayBits = [4]uint32{}
			gc.scanSpanBitsAtomic(span, gbits)
		}
		for gc.grayList != nil {
			obj := gc.grayList
			gc.grayList = obj.grayNext
			obj.grayNext = nil
			obj.color = gcBlack
			gc.scanLargeAtomic(obj)
		}
	}
}

func (gc *_gc) remark() {
	st := gcLock()
	if gc.phase != gcRemark {
		gcUnlock(st)
		return
	}

	if atomic.LoadUint32(&barrierOverflow) != 0 {
		atomic.StoreUint32(&barrierOverflow, 0)
		state := gcStopWorld()
		gc.fullGCLocked()
		gcStartWorld(state)
		gcUnlock(st)
		return
	}

	state := gcStopWorld()
	gc.detachAllLocalSlabsLocked()

	gcFlushBarrierQueue()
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

	gc.drainGrayAtomic()

	gc.setPhase(gcSweep)
	for i := 0; i < slabNumPools; i++ {
		gc.slabActive[i] = nil
		gc.slabSearch[i] = gc.slabAll[i]
	}
	gc.sweepPoolIdx = 0
	gc.sweepSpan = gc.slabAll[0]
	gc.sweepSpanPrv = nil
	gc.sweepCurr = gc.head
	gc.sweepPrev = nil
	gc.sweepLive = 0

	gcStartWorld(state)
	gcUnlock(st)
}

// --------------------------------------------------------------------------
// Sweep phase -- word-at-a-time slab sweep + large-object sweep
// --------------------------------------------------------------------------

func gcAssertNotLiveGoroutine(curr *gcObject) {
	if headGoroutine == nil {
		return
	}
	cd := uintptr(unsafe.Pointer(curr)) + gcObjectSize
	for g := headGoroutine; ; g = g.next {
		if cd == uintptr(unsafe.Pointer(g)) {
			abort()
		}
		if g.next == headGoroutine {
			break
		}
	}
}

// sweepSpanLocked sweeps a single 2 KiB slab span in word-at-a-time fashion.
// Returns (liveBytes, isEmpty). PRECONDITION: gcMu is held or world stopped.
//
//go:nosplit
//go:nowritebarrier
func (gc *_gc) sweepSpanLocked(span *slabSpan) (uintptr, bool) {
	if span.sweepEpoch == gc.epoch {
		return 0, span.freeCount == span.numSlots
	}
	span.sweepEpoch = gc.epoch
	elemSize := uintptr(span.elemSize)
	dataBase := span.dataBase

	if span.markEpoch != gc.epoch {
		// Entire span had zero live objects in this mark cycle!
		span.allocBits = [4]uint32{}
		span.markBits = [4]uint32{}
		span.grayBits = [4]uint32{}
		span.inGrayList = 0
		span.freeCount = span.numSlots
		span.freeList = 0
		span.bumpCur = 0
		span.bumpLim = span.numSlots
		return 0, true
	}

	liveCount := uintptr(0)
	for w := uintptr(0); w < 4; w++ {
		allocW := span.allocBits[w]
		if allocW == 0 {
			continue
		}
		markW := span.markBits[w]
		liveW := allocW & markW
		deadW := allocW &^ markW
		if liveW != 0 {
			liveCount += uintptr(bits.OnesCount32(liveW))
		}
		if deadW == 0 {
			continue
		}
		span.allocBits[w] = liveW
		for deadW != 0 {
			b := uintptr(bits.TrailingZeros32(deadW))
			deadW &^= uint32(1) << b
			addr := dataBase + ((w<<5)+b)*elemSize
			*(*uintptr)(unsafe.Pointer(addr)) = span.freeList
			span.freeList = addr
			span.freeCount++
		}
	}

	if span.freeCount == span.numSlots {
		span.freeList = 0
		span.bumpCur = 0
		span.bumpLim = span.numSlots
		return 0, true
	}
	return liveCount * elemSize, false
}

//go:nosplit
//go:nowritebarrier
func (gc *_gc) slabInitFreeList(span *slabSpan) {
	span.freeList = 0
	span.bumpCur = 0
	span.bumpLim = span.numSlots
	span.freeCount = span.numSlots
}

// detachAllLocalSlabsLocked returns every per-core cached slab span back to the
// global pool and flushes batched allocation accounting.
// PRECONDITION: world is stopped (STW) and gcLock is held.
//
//go:nosplit
//go:nowritebarrier
func (gc *_gc) detachAllLocalSlabsLocked() {
	if !smpEnabled {
		return
	}
	for c := uint32(0); c < maxCores; c++ {
		slot := &cpus[c]
		if slot.slabAllocBytes != 0 {
			gc.bytesAllocated += slot.slabAllocBytes
			gc.bytesSinceWake += slot.slabAllocBytes
			slot.slabAllocBytes = 0
		}
		cache := &cpuSlabs[c]
		for p := 0; p < slabNumPools; p++ {
			if sp := cache.pools[p]; sp != nil {
				sp.ownerCore = -1
				cache.pools[p] = nil
			}
		}
	}
}

//go:nosplit
//go:nowritebarrier
func (gc *_gc) drainFreeSpansLocked() {
	var kept *slabSpan
	var keptCount uint32
	for gc.freeSpans != nil {
		s := gc.freeSpans
		gc.freeSpans = s.next
		if s.subSpan != 0 {
			s.next = kept
			kept = s
			keptCount++
			continue
		}
		gc.setSpanDir(s, nil)
		free(unsafe.Pointer(s))
	}
	gc.freeSpans = kept
	gc.freeSpanCount = keptCount
}

//go:nosplit
//go:nowritebarrier
func (gc *_gc) recycleEmptySpanLocked(span *slabSpan, allowFree bool) {
	if span.subSpan != 0 || gc.freeSpanCount < slabMaxFreeCache || !allowFree {
		span.next = gc.freeSpans
		gc.freeSpans = span
		gc.freeSpanCount++
		return
	}
	gc.setSpanDir(span, nil)
	free(unsafe.Pointer(span))
}

func (gc *_gc) sweep() {
	st := gcLock()
	if gc.phase != gcSweep {
		gcUnlock(st)
		return
	}

	// 1. Sweep up to gcSweepSpanBatch slab spans per incremental step.
	spansDone := 0
	for gc.sweepPoolIdx < slabNumPools && spansDone < gcSweepSpanBatch {
		poolIdx := gc.sweepPoolIdx
		span := gc.sweepSpan
		prev := gc.sweepSpanPrv
		if span == nil {
			gc.sweepPoolIdx++
			if gc.sweepPoolIdx < slabNumPools {
				gc.sweepSpan = gc.slabAll[gc.sweepPoolIdx]
				gc.sweepSpanPrv = nil
			}
			continue
		}

		next := span.next
		if span.ownerCore >= 0 {
			// Span is exclusively owned by a mutator core's slabLocal cache
			// (claimed only after remark detached all caches and already swept
			// for gc.epoch). Skip without touching it.
			gc.sweepSpanPrv = span
			gc.sweepSpan = next
			spansDone++
			continue
		}
		liveB, empty := gc.sweepSpanLocked(span)
		gc.sweepLive += liveB
		if empty {
			if prev == nil {
				gc.slabAll[poolIdx] = next
			} else {
				prev.next = next
			}
			if gc.slabActive[poolIdx] == span {
				gc.slabActive[poolIdx] = nil
			}
			if gc.slabSearch[poolIdx] == span {
				gc.slabSearch[poolIdx] = next
			}
			span.next = nil
			gc.recycleEmptySpanLocked(span, true)
			gc.sweepSpan = next
		} else {
			if span.freeCount > 0 && (gc.slabActive[poolIdx] == nil || gc.slabActive[poolIdx].freeCount == 0) {
				gc.slabActive[poolIdx] = span
			}
			gc.sweepSpanPrv = span
			gc.sweepSpan = next
		}
		spansDone++
	}

	if gc.sweepPoolIdx < slabNumPools {
		gcUnlock(st)
		return
	}

	// 2. Sweep large objects.
	curr := gc.sweepCurr
	prev := gc.sweepPrev
	count := 0
	for count < gcSweepLargeBatch && curr != nil {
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
			curr.grayNext = nil
			gc.sweepLive += gcObjectSize + curr.size
			prev = curr
		}
		count++
		curr = next
	}

	gc.sweepCurr = curr
	gc.sweepPrev = prev

	if gc.sweepCurr == nil {
		gc.liveBytes = gc.sweepLive
		gc.updateTriggerLocked()
		gc.setPhase(gcIdle)
	}
	gcUnlock(st)
}

// --------------------------------------------------------------------------
// Full GC -- stop-the-world
// --------------------------------------------------------------------------

// PRECONDITION: world is stopped / interrupts disabled, gcLock is held.
func (gc *_gc) fullGCLocked() {
	gc.detachAllLocalSlabsLocked()
	gc.epoch++
	gc.grayList = nil
	gc.graySpans = nil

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

	gc.drainGrayAtomic()

	liveTotal := uintptr(0)

	// Sweep all slab pools. Never call free() on spans if an incremental mark
	// could have been interrupted on another core; instead keep them in
	// freeSpans unless gc.phase was already idle/sweep.
	allowFree := gc.phase != gcMark
	for p := 0; p < slabNumPools; p++ {
		var prev *slabSpan
		curr := gc.slabAll[p]
		gc.slabActive[p] = nil
		for curr != nil {
			next := curr.next
			liveB, empty := gc.sweepSpanLocked(curr)
			liveTotal += liveB
			if empty {
				if prev == nil {
					gc.slabAll[p] = next
				} else {
					prev.next = next
				}
				curr.next = nil
				gc.recycleEmptySpanLocked(curr, allowFree)
			} else {
				if curr.freeCount > 0 && gc.slabActive[p] == nil {
					gc.slabActive[p] = curr
				}
				prev = curr
			}
			curr = next
		}
		gc.slabSearch[p] = gc.slabAll[p]
	}

	// Sweep all large objects.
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
			liveTotal += gcObjectSize + curr.size
			prev = curr
		}
		curr = next
	}

	gc.grayList = nil
	gc.graySpans = nil
	gc.scanState = gcScanStack
	gc.currentAddress = 0
	gc.endAddress = 0
	gc.currentGoroutine = nil
	gc.sweepPoolIdx = 0
	gc.sweepSpan = nil
	gc.sweepSpanPrv = nil
	gc.sweepCurr = nil
	gc.sweepPrev = nil
	gc.liveBytes = liveTotal
	gc.bytesAllocated = 0
	gc.bytesSinceWake = 0
	gc.updateTriggerLocked()
	gc.setPhase(gcIdle)
}

func (gc *_gc) fullGC() {
	st := gcLock()
	reapRetiredGoroutinesLocked()
	state := gcStopWorld()
	gc.fullGCLocked()
	gcStartWorld(state)
	reapRetiredGoroutinesLocked()
	gcUnlock(st)
}

// --------------------------------------------------------------------------
// GC iteration -- called by gcmain
// --------------------------------------------------------------------------

func (gc *_gc) iterate() bool {
	st := gcLock()
	phase := gc.phase
	epoch := gc.epoch
	if phase == gcIdle {
		if gc.bytesAllocated < gc.triggerBytes {
			gcUnlock(st)
			return false
		}
		gc.setPhase(gcMark)
		gc.grayList = nil
		gc.graySpans = nil
		gc.bytesAllocated = 0
		gc.bytesSinceWake = 0
		gc.epoch++

		gc.scanState = gcScanStack
		gc.currentAddress = gcStackBottom()
		gc.endAddress = gcStackTop()
		gc.currentGoroutine = nil
		gc.sweepPoolIdx = 0
		gc.sweepSpan = nil
		gc.sweepSpanPrv = nil
		gc.sweepCurr = nil
		gc.sweepPrev = nil
		gcUnlock(st)
		return true
	}
	gcUnlock(st)

	switch phase {
	case gcMark:
		gc.markStep(epoch)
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
	gc.setPhase(gcIdle)
	gc.epoch = 1
	gc.grayList = nil
	gc.graySpans = nil
	gc.head = nil
	gc.freeSpans = nil
	gc.freeSpanCount = 0
	for i := 0; i < slabNumPools; i++ {
		gc.slabActive[i] = nil
		gc.slabAll[i] = nil
		gc.slabSearch[i] = nil
	}
	gc.scanState = gcScanStack
	gc.currentAddress = 0
	gc.endAddress = 0
	gc.currentGoroutine = nil
	gc.sweepPoolIdx = 0
	gc.sweepSpan = nil
	gc.sweepSpanPrv = nil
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
	gc.heapEnd = gc.heapBase + gc.numSlots*gcPointerAlign
	gc.allocBitmap.init(gc.numSlots)
	gc.startBitmap.init(gc.numSlots)

	gc.spanBase = gc.heapBase &^ slabSpanMask
	gc.numSpanPages = ((gc.heapEnd - gc.spanBase) + slabSpanSize - 1) >> slabSpanShift
	dirBytes := gc.numSpanPages * unsafe.Sizeof((*slabSpan)(nil))
	gc.spanDir = malloc(dirBytes)
	if gc.spanDir == nil {
		abort()
	}
	memset(gc.spanDir, 0, dirBytes)

	gc.liveBytes = 0
	gc.bytesAllocated = 0
	gc.bytesSinceWake = 0
	gc.updateTriggerLocked()
}

// zerobase is the shared non-nil address returned for all zero-size allocations.
var zerobase uintptr

//go:noinline
//go:nowritebarrier
func allocArenaSlow(size uintptr) (unsafe.Pointer, bool) {
	if g := getg(); g != nil && g.alloc != nil {
		return arenaAllocFast(g.alloc, size), true
	}
	return nil, false
}

//go:export alloc runtime.alloc
//go:noinline
//go:nowritebarrier
func alloc(size uintptr) unsafe.Pointer {
	if size == 0 {
		return unsafe.Pointer(&zerobase)
	}
	if InInterrupt() && !allowAllocFromInterrupt {
		abort()
	}

	if activeArenas != 0 {
		if ptr, ok := allocArenaSlow(size); ok {
			return ptr
		}
	}

	return allocGCWithFlagChecked(size, 0)
}

// allocNoscan allocates a pointer-free heap object (scalars, []byte, []int,
// strings, etc.) that the collector marks black immediately without scanning.
//
//go:export allocNoscan runtime.allocNoscan
//go:noinline
//go:nowritebarrier
func allocNoscan(size uintptr) unsafe.Pointer {
	if size == 0 {
		return unsafe.Pointer(&zerobase)
	}
	if InInterrupt() && !allowAllocFromInterrupt {
		abort()
	}

	if activeArenas != 0 {
		if ptr, ok := allocArenaSlow(size); ok {
			return ptr
		}
	}

	return allocGCWithFlagChecked(size, 1)
}

// allocGC always allocates on the GC heap (or raw heap under -gc=none),
// bypassing any goroutine-scoped arena allocator.
//
//go:noinline
//go:nowritebarrier
func allocGC(size uintptr) unsafe.Pointer {
	if size == 0 {
		return unsafe.Pointer(&zerobase)
	}
	if InInterrupt() && !allowAllocFromInterrupt {
		abort()
	}
	return allocGCWithFlagChecked(size, 0)
}

//go:inline
//go:nosplit
//go:nowritebarrier
func slabPopSlot(span *slabSpan, classIdx uint8) (uintptr, uintptr) {
	var addr uintptr
	var slot uintptr
	if span.freeList != 0 {
		addr = span.freeList
		span.freeList = *(*uintptr)(unsafe.Pointer(addr))
		slot = slabSlotIndex(addr-span.dataBase, classIdx)
	} else {
		slot = uintptr(span.bumpCur)
		span.bumpCur++
		addr = span.dataBase + slot*uintptr(span.elemSize)
	}
	span.freeCount--
	w := slot >> 5
	bit := uint32(1) << (slot & 31)
	span.allocBits[w] |= bit
	return addr, slot
}

//go:noinline
//go:nosplit
//go:nowritebarrier
func gcFlushLocalAllocBytes() {
	irq := DisableInterrupts()
	slot := &cpus[coreID()]
	b := slot.slabAllocBytes
	slot.slabAllocBytes = 0
	EnableInterrupts(irq)
	if b == 0 {
		return
	}
	st := gcLock()
	gc.bytesAllocated += b
	gc.bytesSinceWake += b
	wakeGC := (gc.phase == gcIdle && gc.bytesAllocated >= gc.triggerBytes) ||
		(gc.phase != gcIdle && gc.bytesSinceWake >= gc.paceBytes)
	if wakeGC {
		gc.bytesSinceWake = 0
	}
	gcUnlock(st)
	if wakeGC {
		gcWake()
	}
}

//go:inline
//go:nowritebarrier
func allocGCWithFlagChecked(size uintptr, noscan uint8) unsafe.Pointer {
	if !gcEnabled {
		ptr := cCalloc(1, size)
		if ptr == nil {
			abort()
		}
		return ptr
	}

	// SMP per-core lock-free slab fast path when GC write barrier is idle
	// (gcIdle or gcSweep). Eliminates global gcMu CAS on every small alloc.
	if smpEnabled && size <= slabMaxSize && !gcBarrierEnabledFast() {
		irq := DisableInterrupts()
		if !gcBarrierEnabledFast() {
			classIdx := slabSizeToClass(size)
			poolIdx := slabPoolIndex(classIdx, noscan)
			c := coreID()
			slot := &cpus[c]
			if span := cpuSlabs[c].pools[poolIdx]; span != nil && span.freeCount != 0 {
				addr, _ := slabPopSlot(span, classIdx)
				elemSize := uintptr(span.elemSize)
				slot.slabAllocBytes += elemSize
				needFlush := slot.slabAllocBytes >= gcLocalPaceChunk
				EnableInterrupts(irq)
				gcZeroWords(addr, elemSize)
				if needFlush {
					gcFlushLocalAllocBytes()
				}
				return unsafe.Pointer(addr)
			}
		}
		EnableInterrupts(irq)
	}

	st := gcLock()
	var addr uintptr
	var zeroSize uintptr
	var ptr unsafe.Pointer
	if size <= slabMaxSize {
		addr, zeroSize = gc.slabAllocLocked(size, noscan)
		ptr = unsafe.Pointer(addr)
	} else {
		ptr = gcAllocLargeLocked(size, noscan)
	}
	wakeGC := (gc.phase == gcIdle && gc.bytesAllocated >= gc.triggerBytes) ||
		(gc.phase != gcIdle && gc.bytesSinceWake >= gc.paceBytes)
	if wakeGC {
		gc.bytesSinceWake = 0
	}
	gcUnlock(st)
	if zeroSize != 0 {
		gcZeroWords(addr, zeroSize)
	}
	if wakeGC {
		gcWake()
	}
	return ptr
}

//go:inline
//go:nosplit
//go:nowritebarrier
func gcZeroWords(addr, size uintptr) {
	end := addr + size
	for p := addr; p < end; p += gcWordSize {
		*(*uintptr)(unsafe.Pointer(p)) = 0
	}
}

// allocSlabSpanRawLocked allocates a 16-span (32 KiB) 2 KiB-aligned batch
// and links spans 1..15 onto gc.freeSpans (marked subSpan = 1), falling back
// to a single 2 KiB span when contiguous heap space is tight.
// PRECONDITION: gcLock is held.
//
//go:nosplit
//go:nowritebarrier
func (gc *_gc) allocSlabSpanRawLocked() *slabSpan {
	if raw := memalign(slabSpanSize, slabBatchSpans*slabSpanSize); raw != nil {
		first := (*slabSpan)(raw)
		first.subSpan = 1
		gc.setSpanDir(first, first)
		for i := uintptr(slabBatchSpans - 1); i >= 1; i-- {
			s := (*slabSpan)(unsafe.Add(raw, i*slabSpanSize))
			s.subSpan = 1
			gc.setSpanDir(s, s)
			s.next = gc.freeSpans
			gc.freeSpans = s
			gc.freeSpanCount++
		}
		return first
	}
	if raw := memalign(slabSpanSize, slabSpanAllocSize); raw != nil {
		s := (*slabSpan)(raw)
		s.subSpan = 0
		gc.setSpanDir(s, s)
		return s
	}
	return nil
}

// slabRefillLocked finds or allocates an unowned span with at least one free
// slot for poolIdx, performing mutator sweep-assist when in gcSweep.
// PRECONDITION: gcLock is held.
//
//go:noinline
//go:nosplit
//go:nowritebarrier
func (gc *_gc) slabRefillLocked(poolIdx, classIdx, noscan uint8) *slabSpan {
	// 1. Look for an existing unowned span in this pool with free slots (or
	// sweep unswept spans inline during gcSweep as mutator assist).
	for s := gc.slabSearch[poolIdx]; s != nil; s = s.next {
		gc.slabSearch[poolIdx] = s.next
		if s.ownerCore >= 0 {
			continue
		}
		if gc.phase == gcSweep && s.sweepEpoch != gc.epoch {
			liveB, empty := gc.sweepSpanLocked(s)
			gc.sweepLive += liveB
			if empty {
				gc.slabInitFreeList(s)
			}
		}
		if s.freeCount != 0 {
			gc.slabActive[poolIdx] = s
			return s
		}
	}

	// 2. Reuse a cached empty span across classes if available.
	var span *slabSpan
	if gc.freeSpans != nil {
		span = gc.freeSpans
		gc.freeSpans = span.next
		gc.freeSpanCount--
	} else {
		// 3. Allocate a fresh 2 KiB aligned span batch (or single fallback span).
		span = gc.allocSlabSpanRawLocked()
		if span == nil {
			// Reap retired goroutine stacks and drain the stack pool before falling back to a full STW GC.
			reapRetiredGoroutinesLocked()
			drainGoroutineStackPoolLocked()
			span = gc.allocSlabSpanRawLocked()
		}
		if span == nil {
			// Release cached spans or run a full STW GC to reclaim memory.
			state := gcStopWorld()
			gc.fullGCLocked()
			gcStartWorld(state)
			reapRetiredGoroutinesLocked()
			drainGoroutineStackPoolLocked()

			// Re-check pool after fullGC before calling memalign again.
			if s := gc.slabActive[poolIdx]; s != nil && s.ownerCore < 0 && s.freeCount != 0 {
				return s
			}
			if gc.freeSpans != nil {
				span = gc.freeSpans
				gc.freeSpans = span.next
				gc.freeSpanCount--
			} else {
				span = gc.allocSlabSpanRawLocked()
				if span == nil {
					abort()
				}
			}
		}
	}

	span.next = gc.slabAll[poolIdx]
	span.grayNext = nil
	span.dataBase = uintptr(unsafe.Pointer(span)) + slabDataOffset
	span.allocBits = [4]uint32{}
	span.markBits = [4]uint32{}
	span.grayBits = [4]uint32{}
	span.markEpoch = gc.epoch
	span.sweepEpoch = gc.epoch
	span.elemSize = slabClassSizes[classIdx]
	span.numSlots = slabClassSlots[classIdx]
	span.classIdx = classIdx
	span.noscan = noscan
	span.inGrayList = 0
	span.ownerCore = -1
	gc.slabInitFreeList(span)

	gc.slabAll[poolIdx] = span
	gc.slabActive[poolIdx] = span
	if gc.phase == gcSweep && gc.sweepPoolIdx == poolIdx && gc.sweepSpanPrv == nil && gc.sweepSpan != nil {
		gc.sweepSpanPrv = span
	}
	return span
}

//go:inline
//go:nosplit
//go:nowritebarrier
func (gc *_gc) slabAllocLocked(size uintptr, noscan uint8) (uintptr, uintptr) {
	classIdx := slabSizeToClass(size)
	poolIdx := slabPoolIndex(classIdx, noscan)
	span := gc.slabActive[poolIdx]
	if span == nil || span.ownerCore >= 0 || span.freeCount == 0 {
		span = gc.slabRefillLocked(poolIdx, classIdx, noscan)
	}

	addr, slot := slabPopSlot(span, classIdx)
	w := slot >> 5
	bit := uint32(1) << (slot & 31)

	if gc.phase == gcMark || gc.phase == gcRemark {
		gc.ensureSpanEpoch(span)
		span.markBits[w] |= bit
	} else if smpEnabled && span.freeCount != 0 {
		// Claim this swept span into the calling core's lock-free slabLocal
		// cache so subsequent allocations bypass gcMu completely.
		irq := DisableInterrupts()
		c := coreID()
		if old := cpuSlabs[c].pools[poolIdx]; old != nil {
			old.ownerCore = -1
		}
		span.ownerCore = int8(c)
		cpuSlabs[c].pools[poolIdx] = span
		if gc.slabActive[poolIdx] == span {
			gc.slabActive[poolIdx] = nil
		}
		EnableInterrupts(irq)
	}

	elemSize := uintptr(span.elemSize)
	gc.bytesAllocated += elemSize
	gc.bytesSinceWake += elemSize

	return addr, elemSize
}

// cCalloc provides a GC-safe calloc implementation for C libraries (such as
// Mbed TLS) sharing picolibc's heap with the Go runtime.
//
//go:export cCalloc runtime.cCalloc
//go:nowritebarrier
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

	st := gcLock()
	ptr := malloc(total)
	if ptr == nil {
		// Reap retired goroutine stacks, drain the stack pool, and release cached empty slab spans first.
		reapRetiredGoroutinesLocked()
		drainGoroutineStackPoolLocked()
		if gcEnabled {
			gc.drainFreeSpansLocked()
		}
		ptr = malloc(total)
		if ptr == nil && gcEnabled {
			state := gcStopWorld()
			gc.fullGCLocked()
			gc.drainFreeSpansLocked()
			gcStartWorld(state)
			reapRetiredGoroutinesLocked()
			drainGoroutineStackPoolLocked()
			ptr = malloc(total)
		}
	}
	gcUnlock(st)

	if ptr != nil {
		memset(ptr, 0, total)
	}
	return ptr
}

//go:export cFree runtime.cFree
//go:nowritebarrier
func cFree(ptr unsafe.Pointer) {
	if ptr == nil {
		return
	}
	if InInterrupt() && !allowAllocFromInterrupt {
		abort()
	}

	st := gcLock()
	free(ptr)
	gcUnlock(st)
}

//go:noinline
//go:nosplit
//go:nowritebarrier
func gcAllocLargeLocked(size uintptr, noscan uint8) unsafe.Pointer {
	size = (size + gcPointerAlign - 1) &^ (gcPointerAlign - 1)
	if size == 0 {
		size = gcPointerAlign
	}

	allocSize := gcObjectSize + size
	gc.bytesAllocated += allocSize
	gc.bytesSinceWake += allocSize

	ptr := malloc(allocSize)
	if ptr == nil {
		// First reap retired goroutine stacks, drain the stack pool, and drain cached empty spans back
		// to picolibc before paying for a full STW GC.
		reapRetiredGoroutinesLocked()
		drainGoroutineStackPoolLocked()
		gc.drainFreeSpansLocked()
		ptr = malloc(allocSize)
		if ptr == nil {
			state := gcStopWorld()
			gc.fullGCLocked()
			gc.drainFreeSpansLocked()
			gcStartWorld(state)
			reapRetiredGoroutinesLocked()
			drainGoroutineStackPoolLocked()

			ptr = malloc(allocSize)
			if ptr == nil {
				abort()
			}
		}
	}

	dataPtr := unsafe.Add(ptr, gcObjectSize)
	memset(dataPtr, 0, size)

	obj := (*gcObject)(ptr)
	obj.size = size
	obj.epoch = gc.epoch
	obj.color = gcBlack
	obj.noscan = noscan
	obj.grayNext = nil

	gc.registerObject(obj)

	obj.next = gc.head
	gc.head = obj
	if gc.phase == gcSweep && gc.sweepPrev == nil && gc.sweepCurr != nil {
		gc.sweepPrev = obj
	}

	return dataPtr
}

var (
	gcmainG       *goroutine
	gcmainParked  uint32
	gcWakePending uint32
)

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

//go:noinline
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
		reapRetiredGoroutines()
		gc.iterate()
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
