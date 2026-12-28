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

// --------------------------------------------------------------------------
// Box[T] — owned single manual allocation
// --------------------------------------------------------------------------

// Box owns a single manually allocated value of type T. Because Box is a
// distinct type from *T, regular GC or stack pointers cannot accidentally be
// passed to Free.
type Box[T any] struct {
	ptr *T
}

// New allocates a zero-initialized value of type T on the manual heap and
// returns an owning Box[T]. If HasPointers[T]() is true, the block is
// automatically registered as a GC root range until Free is called; for
// pointer-free types, root registration is eliminated at compile time.
func New[T any]() Box[T] {
	var zero T
	size := unsafe.Sizeof(zero)
	if size == 0 {
		return Box[T]{ptr: (*T)(unsafe.Pointer(&zeroBase))}
	}
	return Box[T]{ptr: (*T)(allocBlock(size, unsafe.Alignof(zero), HasPointers[T]()))}
}

// Free releases the owned allocation and clears b to nil. Calling Free on a
// nil or already-cleared Box is a no-op; calling Free on an aliased copy of a
// freed Box panics under -tags memcheck.
//
//sigo:drop
func (b *Box[T]) Free() {
	if b == nil || b.ptr == nil {
		return
	}
	p := b.ptr
	b.ptr = nil
	freeBlock(unsafe.Pointer(p))
}

// Get returns a borrowed pointer to the owned value, or nil if b is nil/freed.
// The caller must not retain the pointer past b.Free().
func (b Box[T]) Get() *T {
	return b.ptr
}

// Value returns a copy of the owned value.
func (b Box[T]) Value() T {
	return *b.ptr
}

// Set overwrites the owned value.
func (b Box[T]) Set(v T) {
	*b.ptr = v
}

// IsNil reports whether b owns no allocation.
func (b Box[T]) IsNil() bool {
	return b.ptr == nil
}

// --------------------------------------------------------------------------
// Slice[T] — owned manually allocated slice
// --------------------------------------------------------------------------

// Slice owns a manually allocated backing array of type T. Ownership methods
// (Append, Resize, Free) live exclusively on Slice[T] so GC slices cannot be
// freed or reallocated as manual memory, and built-in append cannot overwrite
// the owning handle.
type Slice[T any] struct {
	data []T
}

// MakeSlice allocates an owned manual slice with the given length and capacity.
// If HasPointers[T]() is true, the backing buffer is registered as a GC root
// range until Free is called.
func MakeSlice[T any](length, capacity int) Slice[T] {
	if length < 0 || capacity < length {
		panic("mem.MakeSlice: invalid length or capacity")
	}
	if capacity == 0 {
		return Slice[T]{data: unsafe.Slice((*T)(unsafe.Pointer(&zeroBase)), 0)}
	}
	var zero T
	elemSize := unsafe.Sizeof(zero)
	if elemSize == 0 {
		return Slice[T]{data: unsafe.Slice((*T)(unsafe.Pointer(&zeroBase)), capacity)[:length]}
	}
	if uintptr(capacity) > (^uintptr(0))/elemSize {
		panic("mem.MakeSlice: capacity overflow")
	}
	ptr := allocBlock(uintptr(capacity)*elemSize, unsafe.Alignof(zero), HasPointers[T]())
	return Slice[T]{data: unsafe.Slice((*T)(ptr), capacity)[:length]}
}

// Free releases the owned backing buffer and clears s to nil. Because Free
// takes a pointer receiver, `defer s.Free()` always frees the latest buffer
// even after Append or Resize reallocates it.
//
//sigo:drop
func (s *Slice[T]) Free() {
	if s == nil || cap(s.data) == 0 {
		if s != nil {
			s.data = nil
		}
		return
	}
	ptr := unsafe.Pointer(unsafe.SliceData(s.data))
	s.data = nil
	freeBlock(ptr)
}

// Append appends elems to s in place, growing the backing buffer via MakeSlice
// and freeing the previous backing buffer if capacity is exceeded. Works on
// the zero-value Slice[T] as well.
func (s *Slice[T]) Append(elems ...T) {
	if len(elems) == 0 {
		return
	}
	oldLen := len(s.data)
	need := oldLen + len(elems)
	if need <= cap(s.data) {
		s.data = s.data[:need]
		copy(s.data[oldLen:], elems)
		return
	}
	newCap := cap(s.data) * 2
	if newCap < need {
		newCap = need
	}
	if newCap < 4 {
		newCap = 4
	}
	ns := MakeSlice[T](need, newCap)
	copy(ns.data, s.data)
	copy(ns.data[oldLen:], elems)
	s.Free()
	s.data = ns.data
}

// Resize reallocates s in place to newCap, preserving up to min(s.Len(), newCap)
// elements and freeing the previous backing buffer.
func (s *Slice[T]) Resize(newCap int) {
	if newCap < 0 {
		panic("mem.Slice.Resize: negative capacity")
	}
	if newCap == 0 {
		s.Free()
		return
	}
	keepLen := len(s.data)
	if keepLen > newCap {
		keepLen = newCap
	}
	ns := MakeSlice[T](keepLen, newCap)
	if keepLen > 0 {
		copy(ns.data, s.data[:keepLen])
	}
	s.Free()
	s.data = ns.data
}

// SetLen adjusts the length of s within [0, s.Cap()] without reallocating.
func (s *Slice[T]) SetLen(n int) {
	if n < 0 || n > cap(s.data) {
		panic("mem.Slice.SetLen: length out of capacity")
	}
	if HasPointers[T]() && n < len(s.data) {
		var zero T
		for i := n; i < len(s.data); i++ {
			s.data[i] = zero
		}
	}
	s.data = s.data[:n]
}

// Reset sets s's length to 0 while retaining its backing capacity. For
// pointer-bearing element types, cleared slots are zeroed so dead GC objects
// are not retained.
func (s *Slice[T]) Reset() {
	s.SetLen(0)
}

// Len returns the number of elements in s.
func (s Slice[T]) Len() int { return len(s.data) }

// Cap returns the capacity of s's backing buffer.
func (s Slice[T]) Cap() int { return cap(s.data) }

// IsNil reports whether s has no backing buffer.
func (s Slice[T]) IsNil() bool { return s.data == nil }

// Get returns the element at index i.
func (s Slice[T]) Get(i int) T { return s.data[i] }

// Set writes v to index i.
func (s Slice[T]) Set(i int, v T) { s.data[i] = v }

// At returns a borrowed pointer to element i. Must not outlive s.Free() or
// a growing Append/Resize.
func (s Slice[T]) At(i int) *T { return &s.data[i] }

// View returns a capacity-clamped borrowed slice (cap == len) over s's active
// elements for interop with standard Go APIs. Clamping cap == len ensures that
// any built-in append on the returned view allocates its own copy rather than
// mutating s's spare capacity. The caller must not retain the view past
// s.Free(), s.Append(), or s.Resize().
func (s Slice[T]) View() []T {
	if s.data == nil {
		return nil
	}
	n := len(s.data)
	return s.data[:n:n]
}

// SubView returns a capacity-clamped borrowed sub-slice s[low:high:high].
func (s Slice[T]) SubView(low, high int) []T {
	if low < 0 || high < low || high > len(s.data) {
		panic("mem.Slice.SubView: slice bounds out of range")
	}
	return s.data[low:high:high]
}

// Clone copies s's elements into a newly allocated standard Go slice.
func (s Slice[T]) Clone() []T {
	if s.data == nil {
		return nil
	}
	out := make([]T, len(s.data))
	copy(out, s.data)
	return out
}

// --------------------------------------------------------------------------
// Chan[T] — owned manually allocated Go channel
// --------------------------------------------------------------------------

// Chan owns a manually allocated Go channel backed by cCalloc/cFree.
type Chan[T any] struct {
	ch chan T
}

// MakeChan allocates an owned manual Go channel. If HasPointers[T]() is true,
// the ring buffer is registered as a GC root range until Free is called.
func MakeChan[T any](capacity int) Chan[T] {
	if capacity < 0 {
		panic("mem.MakeChan: negative capacity")
	}
	var ch chan T
	mem_makeChan(typeDescriptor[chan T](), capacity, HasPointers[T](), unsafe.Pointer(&ch))
	memcheckTrackChanCreate()
	return Chan[T]{ch: ch}
}

// Free releases the owned channel and clears c to nil. No goroutine may be
// parked sending or receiving on c when Free is called (verified under
// -tags memcheck).
//
//sigo:drop
func (c *Chan[T]) Free() {
	if c == nil || c.ch == nil {
		return
	}
	ch := c.ch
	c.ch = nil
	mem_freeChan(unsafe.Pointer(&ch), memcheckEnabled)
	memcheckTrackChanFree()
}

// Close closes the underlying channel.
func (c *Chan[T]) Close() {
	close(c.ch)
}

// Send sends v on the channel.
func (c Chan[T]) Send(v T) {
	c.ch <- v
}

// Recv receives a value from the channel, reporting whether the channel is open.
func (c Chan[T]) Recv() (T, bool) {
	v, ok := <-c.ch
	return v, ok
}

// Len returns the number of elements queued in the channel buffer.
func (c Chan[T]) Len() int { return len(c.ch) }

// Cap returns the channel buffer capacity.
func (c Chan[T]) Cap() int { return cap(c.ch) }

// IsNil reports whether c owns no channel.
func (c Chan[T]) IsNil() bool { return c.ch == nil }

// View returns a borrowed chan T handle for use with select statements,
// for-range loops, or APIs taking <-chan T / chan<- T. Must not outlive c.Free().
func (c Chan[T]) View() chan T { return c.ch }

// --------------------------------------------------------------------------
// Map[K, V] — owned manually allocated Go map
// --------------------------------------------------------------------------

// Map owns a manually allocated Go map whose state, buckets, and entries are
// managed via cCalloc/cFree.
type Map[K comparable, V any] struct {
	m map[K]V
}

// MakeMap allocates an owned manual Go map. Entries deleted via Delete or
// Clear are freed immediately; call Free to release the entire map.
func MakeMap[K comparable, V any](hint int) Map[K, V] {
	if hint < 0 {
		hint = 0
	}
	var m map[K]V
	hasPtrs := HasPointers[K]() || HasPointers[V]()
	mem_makeMap(typeDescriptor[K](), typeDescriptor[V](), hint, hasPtrs, unsafe.Pointer(&m))
	memcheckTrackMapCreate()
	return Map[K, V]{m: m}
}

// Free releases the owned map and all of its entries and buckets, clearing m
// to nil.
//
//sigo:drop
func (m *Map[K, V]) Free() {
	if m == nil || m.m == nil {
		return
	}
	raw := m.m
	m.m = nil
	mem_freeMap(unsafe.Pointer(&raw))
	memcheckTrackMapFree()
}

// Get returns the value stored for k, or the zero value of V if absent.
func (m Map[K, V]) Get(k K) V { return m.m[k] }

// Lookup returns the value stored for k and whether k is present.
func (m Map[K, V]) Lookup(k K) (V, bool) {
	v, ok := m.m[k]
	return v, ok
}

// Set inserts or updates key k with value v.
func (m Map[K, V]) Set(k K, v V) { m.m[k] = v }

// Delete removes key k and immediately frees its manual entry.
func (m Map[K, V]) Delete(k K) { delete(m.m, k) }

// Clear removes and immediately frees all entries in m.
func (m Map[K, V]) Clear() { clear(m.m) }

// Len returns the number of entries in m.
func (m Map[K, V]) Len() int { return len(m.m) }

// IsNil reports whether m owns no map.
func (m Map[K, V]) IsNil() bool { return m.m == nil }

// View returns a borrowed map[K]V handle for iteration or interop. Mutations
// through the view continue to use the map's manual allocator. Must not
// outlive m.Free().
func (m Map[K, V]) View() map[K]V { return m.m }
