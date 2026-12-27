package mem

import "unsafe"

//sigo:extern mem_cCalloc runtime.mem_cCalloc
func mem_cCalloc(nmemb, size uintptr) unsafe.Pointer

//sigo:extern mem_cFree runtime.mem_cFree
func mem_cFree(ptr unsafe.Pointer)

//sigo:extern mem_memset runtime.mem_memset
func mem_memset(dst unsafe.Pointer, val int, n uintptr)

//sigo:extern mem_gcAddRootRange runtime.mem_gcAddRootRange
func mem_gcAddRootRange(base, size uintptr) unsafe.Pointer

//sigo:extern mem_gcRemoveRootRange runtime.mem_gcRemoveRootRange
func mem_gcRemoveRootRange(handle unsafe.Pointer)

//sigo:extern mem_makeChan runtime.mem_makeChan
func mem_makeChan(chanType unsafe.Pointer, capacity int, hasPtrs bool, out unsafe.Pointer)

//sigo:extern mem_freeChan runtime.mem_freeChan
func mem_freeChan(ch unsafe.Pointer, checkWaiters bool)

//sigo:extern mem_makeMap runtime.mem_makeMap
func mem_makeMap(keyType, valType unsafe.Pointer, capacity int, hasPtrs bool, out unsafe.Pointer)

//sigo:extern mem_freeMap runtime.mem_freeMap
func mem_freeMap(m unsafe.Pointer)

var zeroBase struct{}

func alignUp(v, align uintptr) uintptr {
	return (v + align - 1) &^ (align - 1)
}

func isPowerOfTwo(v uintptr) bool {
	return v != 0 && (v&(v-1)) == 0
}

func allocBlock(size, align uintptr, traced bool) unsafe.Pointer {
	minAlign := unsafe.Alignof(blockHeader{})
	if align < minAlign {
		align = minAlign
	}
	if !isPowerOfTwo(align) {
		panic("mem: alignment must be a power of two")
	}

	allocSize := size
	if allocSize == 0 {
		allocSize = 1
	}

	hdrSize := unsafe.Sizeof(blockHeader{})
	// Ensure total does not overflow uintptr.
	extra := hdrSize + align - 1
	if allocSize > (^uintptr(0))-extra {
		panic("mem: allocation size overflow")
	}
	total := allocSize + extra

	raw := mem_cCalloc(1, total)
	if raw == nil {
		panic("mem: out of memory")
	}

	payload := alignUp(uintptr(raw)+hdrSize, align)
	hdr := (*blockHeader)(unsafe.Pointer(payload - hdrSize))
	hdr.rawPtr = raw
	if traced && size > 0 {
		hdr.root = mem_gcAddRootRange(payload, size)
	}
	memcheckInitHeader(hdr, size)
	return unsafe.Pointer(payload)
}

func freeBlock(ptr unsafe.Pointer) {
	if ptr == nil || ptr == unsafe.Pointer(&zeroBase) {
		return
	}
	hdrSize := unsafe.Sizeof(blockHeader{})
	hdr := (*blockHeader)(unsafe.Pointer(uintptr(ptr) - hdrSize))
	memcheckBeforeFree(hdr, ptr)
	if hdr.root != nil {
		mem_gcRemoveRootRange(hdr.root)
		hdr.root = nil
	}
	raw := hdr.rawPtr
	mem_cFree(raw)
}

// AllocBytes allocates size zero-initialized bytes aligned to align from the
// manual heap. The returned memory is NOT scanned by the GC (pointer-free).
// Release it with FreeBytes.
func AllocBytes(size, align uintptr) unsafe.Pointer {
	return allocBlock(size, align, false)
}

// FreeBytes releases a block previously allocated by AllocBytes.
func FreeBytes(ptr unsafe.Pointer) {
	freeBlock(ptr)
}

// New allocates a zero-initialized value of type T on the manual heap.
// If HasPointers[T]() is true, the allocation is automatically registered as a
// GC root range until Free is called. For pointer-free types, root registration
// is eliminated at compile time.
func New[T any]() *T {
	var zero T
	size := unsafe.Sizeof(zero)
	if size == 0 {
		return (*T)(unsafe.Pointer(&zeroBase))
	}
	return (*T)(allocBlock(size, unsafe.Alignof(zero), HasPointers[T]()))
}

// Free releases a value previously allocated by New[T].
func Free[T any](p *T) {
	if p == nil {
		return
	}
	freeBlock(unsafe.Pointer(p))
}

// MakeSlice allocates a manually managed slice with the given length and
// capacity. If HasPointers[T]() is true, the backing buffer is registered as a
// GC root range until FreeSlice is called.
func MakeSlice[T any](length, capacity int) []T {
	if length < 0 || capacity < length {
		panic("mem.MakeSlice: invalid length or capacity")
	}
	if capacity == 0 {
		return unsafe.Slice((*T)(unsafe.Pointer(&zeroBase)), 0)
	}
	var zero T
	elemSize := unsafe.Sizeof(zero)
	if elemSize == 0 {
		return unsafe.Slice((*T)(unsafe.Pointer(&zeroBase)), capacity)[:length]
	}
	if uintptr(capacity) > (^uintptr(0))/elemSize {
		panic("mem.MakeSlice: capacity overflow")
	}
	ptr := allocBlock(uintptr(capacity)*elemSize, unsafe.Alignof(zero), HasPointers[T]())
	return unsafe.Slice((*T)(ptr), capacity)[:length]
}

// Append appends elems to a manually managed slice s, growing the backing
// buffer via MakeSlice and freeing the old backing buffer if capacity is
// exceeded. Always use mem.Append instead of built-in append on slices owned
// by mem.MakeSlice.
func Append[T any](s []T, elems ...T) []T {
	if len(elems) == 0 {
		return s
	}
	oldLen := len(s)
	need := oldLen + len(elems)
	if need <= cap(s) {
		s = s[:need]
		copy(s[oldLen:], elems)
		return s
	}
	newCap := cap(s) * 2
	if newCap < need {
		newCap = need
	}
	if newCap < 4 {
		newCap = 4
	}
	ns := MakeSlice[T](need, newCap)
	copy(ns, s)
	copy(ns[oldLen:], elems)
	FreeSlice(s)
	return ns
}

// Resize reallocates a manually managed slice s to newCap, preserving up to
// min(len(s), newCap) elements, and frees the old backing buffer.
func Resize[T any](s []T, newCap int) []T {
	if newCap < 0 {
		panic("mem.Resize: negative capacity")
	}
	if newCap == 0 {
		FreeSlice(s)
		return nil
	}
	keepLen := len(s)
	if keepLen > newCap {
		keepLen = newCap
	}
	ns := MakeSlice[T](keepLen, newCap)
	if keepLen > 0 {
		copy(ns, s[:keepLen])
	}
	FreeSlice(s)
	return ns
}

// FreeSlice releases the backing buffer of a slice allocated by MakeSlice,
// Append, or Resize.
func FreeSlice[T any](s []T) {
	if cap(s) == 0 {
		return
	}
	freeBlock(unsafe.Pointer(unsafe.SliceData(s)))
}

// MakeChan allocates a manually managed Go channel backed by cCalloc/cFree.
// If HasPointers[T]() is true, the ring buffer is registered as a GC root range
// until FreeChan is called.
func MakeChan[T any](capacity int) chan T {
	if capacity < 0 {
		panic("mem.MakeChan: negative capacity")
	}
	var ch chan T
	mem_makeChan(typeDescriptor[chan T](), capacity, HasPointers[T](), unsafe.Pointer(&ch))
	memcheckTrackChanCreate()
	return ch
}

// FreeChan releases a manually managed channel allocated by MakeChan.
// No goroutine may be parked sending or receiving on ch when FreeChan is called
// (verified under -tags memcheck).
func FreeChan[T any](ch chan T) {
	if ch == nil {
		return
	}
	mem_freeChan(unsafe.Pointer(&ch), memcheckEnabled)
	memcheckTrackChanFree()
}

// MakeMap allocates a manually managed Go map whose state, buckets, and entries
// are allocated via cCalloc/cFree. Entries deleted via built-in delete(m, k)
// are freed immediately; call FreeMap to release the entire map.
func MakeMap[K comparable, V any](hint int) map[K]V {
	if hint < 0 {
		hint = 0
	}
	var m map[K]V
	hasPtrs := HasPointers[K]() || HasPointers[V]()
	mem_makeMap(typeDescriptor[K](), typeDescriptor[V](), hint, hasPtrs, unsafe.Pointer(&m))
	memcheckTrackMapCreate()
	return m
}

// FreeMap releases a manually managed map and all of its entries and buckets.
func FreeMap[K comparable, V any](m map[K]V) {
	if m == nil {
		return
	}
	mem_freeMap(unsafe.Pointer(&m))
	memcheckTrackMapFree()
}
