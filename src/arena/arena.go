package arena

import (
	"internal/abi"
	"mem"
	"unsafe"
)

//sigo:extern mem_allocGC runtime.mem_allocGC
func mem_allocGC(size uintptr) unsafe.Pointer

//sigo:extern mem_cCalloc runtime.mem_cCalloc
func mem_cCalloc(nmemb, size uintptr) unsafe.Pointer

//sigo:extern mem_cFree runtime.mem_cFree
func mem_cFree(ptr unsafe.Pointer)

//sigo:extern mem_memcpy runtime.mem_memcpy
func mem_memcpy(dst, src unsafe.Pointer, n uintptr)

//sigo:extern mem_memset runtime.mem_memset
func mem_memset(dst unsafe.Pointer, val int, n uintptr)

//sigo:extern mem_gcAddRootRange runtime.mem_gcAddRootRange
func mem_gcAddRootRange(base, size uintptr) unsafe.Pointer

//sigo:extern mem_gcRemoveRootRange runtime.mem_gcRemoveRootRange
func mem_gcRemoveRootRange(handle unsafe.Pointer)

//sigo:extern mem_setGoroutineAlloc runtime.mem_setGoroutineAlloc
func mem_setGoroutineAlloc(state unsafe.Pointer) unsafe.Pointer

var zeroBase struct{}

// arenaState MUST match runtime._arenaState field-for-field.
type arenaState struct {
	cur   uintptr
	end   uintptr
	grow  func(owner unsafe.Pointer, size uintptr) unsafe.Pointer
	owner unsafe.Pointer
}

type slab struct {
	rawPtr unsafe.Pointer
	base   uintptr
	size   uintptr
	used   uintptr
	root   unsafe.Pointer
	next   *slab
	owned  bool
}

// Options configures an Arena created by New or FromBuffer.
type Options struct {
	// PointerFree skips GC root-range registration for the arena's slabs.
	// Only safe when values allocated in the arena contain no GC pointers.
	PointerFree bool
	// Growable allows chaining additional heap slabs via runtime.cCalloc when
	// the initial slab fills. Defaults to true for New and false for FromBuffer.
	Growable bool
}

// Arena is a region-based bump allocator with O(1) Reset and bulk Free.
// Use Run / Run1..Run10 to bind an Arena as the ambient allocator for the
// current goroutine, or NewValue / MakeSlice for explicit arena allocations.
type Arena struct {
	// state must be the first field so &a.state can be passed to runtime.
	state       arenaState
	firstSlab   slab
	current     *slab
	keepAlive   []byte
	pointerFree bool
	growable    bool
	freed       bool
}

func alignUp(v, align uintptr) uintptr {
	return (v + align - 1) &^ (align - 1)
}

// New creates a dynamic slab arena backed by manual heap memory (cCalloc/cFree).
// By default, Growable is true and PointerFree is false.
func New(initialBytes int, opts ...Options) *Arena {
	opt := Options{
		PointerFree: false,
		Growable:    true,
	}
	if len(opts) > 0 {
		opt = opts[0]
	}
	if initialBytes <= 0 {
		initialBytes = 4096
	}

	sz := alignUp(uintptr(initialBytes), 8)
	raw := mem_cCalloc(1, sz)
	if raw == nil {
		panic("arena: out of memory")
	}

	a := (*Arena)(mem_allocGC(unsafe.Sizeof(Arena{})))
	a.pointerFree = opt.PointerFree
	a.growable = opt.Growable
	a.firstSlab = slab{
		rawPtr: raw,
		base:   uintptr(raw),
		size:   sz,
		owned:  true,
	}
	if !a.pointerFree && sz > 0 {
		a.firstSlab.root = mem_gcAddRootRange(a.firstSlab.base, sz)
	}
	a.current = &a.firstSlab
	a.state = arenaState{
		cur:   a.firstSlab.base,
		end:   a.firstSlab.base + sz,
		grow:  arenaGrow,
		owner: unsafe.Pointer(a),
	}
	memcheckTrackArenaCreate()
	return a
}

// FromBuffer creates an arena backed by caller-owned storage (such as a static
// //sigo:section SRAM/DTCM/PSRAM buffer). By default, Growable is false and
// PointerFree is false.
func FromBuffer(buf []byte, opts ...Options) *Arena {
	opt := Options{
		PointerFree: false,
		Growable:    false,
	}
	if len(opts) > 0 {
		opt = opts[0]
	}

	a := (*Arena)(mem_allocGC(unsafe.Sizeof(Arena{})))
	a.pointerFree = opt.PointerFree
	a.growable = opt.Growable
	a.keepAlive = buf

	var base uintptr
	sz := uintptr(len(buf))
	if sz > 0 {
		ptr := unsafe.Pointer(unsafe.SliceData(buf))
		base = uintptr(ptr)
		if !a.pointerFree {
			// Clear any stale contents before registering as a GC root range.
			mem_memset(ptr, 0, sz)
		}
	}

	a.firstSlab = slab{
		rawPtr: nil,
		base:   base,
		size:   sz,
		owned:  false,
	}
	if !a.pointerFree && sz > 0 {
		a.firstSlab.root = mem_gcAddRootRange(base, sz)
	}
	a.current = &a.firstSlab
	a.state = arenaState{
		cur:   base,
		end:   base + sz,
		grow:  arenaGrow,
		owner: unsafe.Pointer(a),
	}
	memcheckTrackArenaCreate()
	return a
}

// arenaGrow is the package-level slow-path callback invoked by runtime.alloc
// when the active goroutine's bump slab has insufficient room.
func arenaGrow(owner unsafe.Pointer, size uintptr) unsafe.Pointer {
	a := (*Arena)(owner)
	return a.growAlloc(size, 8)
}

func (a *Arena) growAlloc(size, align uintptr) unsafe.Pointer {
	if a == nil || a.freed {
		mem_setGoroutineAlloc(nil)
		panic("arena: allocation from freed arena")
	}
	if a.current != nil {
		a.current.used = a.state.cur - a.current.base
	}
	if !a.growable {
		mem_setGoroutineAlloc(nil)
		panic("arena: out of memory")
	}

	if align < 8 {
		align = 8
	}

	// Grow slab capacity geometrically (at least 4 KB or requested size + alignment).
	newCap := uintptr(4096)
	if a.current != nil && a.current.size*2 > newCap {
		newCap = a.current.size * 2
	}
	need := alignUp(size, 8) + align
	if newCap < need {
		newCap = need
	}

	hdrSize := alignUp(unsafe.Sizeof(slab{}), align)
	total := hdrSize + newCap
	raw := mem_cCalloc(1, total)
	if raw == nil {
		mem_setGoroutineAlloc(nil)
		panic("arena: out of memory")
	}

	ns := (*slab)(raw)
	ns.rawPtr = raw
	ns.base = uintptr(raw) + hdrSize
	ns.size = newCap
	ns.owned = true
	if !a.pointerFree {
		ns.root = mem_gcAddRootRange(ns.base, ns.size)
	}

	if a.current != nil {
		a.current.next = ns
	}
	a.current = ns

	base := alignUp(ns.base, align)
	a.state.cur = base + size
	a.state.end = ns.base + ns.size
	// raw was zeroed by mem_cCalloc; no memset needed for the fresh slab.
	return unsafe.Pointer(base)
}

func (a *Arena) allocAligned(size, align uintptr) unsafe.Pointer {
	if a == nil || a.freed {
		panic("arena: allocation from freed arena")
	}
	if align < 8 {
		align = 8
	}
	base := alignUp(a.state.cur, align)
	if base >= a.state.cur && size <= a.state.end-base {
		a.state.cur = base + size
		ptr := unsafe.Pointer(base)
		mem_memset(ptr, 0, size)
		return ptr
	}
	return a.growAlloc(size, align)
}

// Reset rewinds the arena to empty in O(1), releasing any overflow slabs and
// keeping the initial slab ready for immediate reuse.
func (a *Arena) Reset() {
	if a == nil {
		return
	}
	if a.freed {
		memcheckUseAfterFreeArena()
		return
	}

	if a.current != nil {
		a.current.used = a.state.cur - a.current.base
	}

	// Free any overflow slabs chained after firstSlab.
	for s := a.firstSlab.next; s != nil; {
		next := s.next
		if s.root != nil {
			mem_gcRemoveRootRange(s.root)
			s.root = nil
		}
		memcheckPoisonRange(s.base, s.size)
		if s.owned && s.rawPtr != nil {
			mem_cFree(s.rawPtr)
		}
		s = next
	}
	a.firstSlab.next = nil

	// Clear or poison the used prefix of firstSlab.
	used := a.firstSlab.used
	if used > a.firstSlab.size {
		used = a.firstSlab.size
	}
	if memcheckEnabled {
		memcheckPoisonRange(a.firstSlab.base, used)
	} else if !a.pointerFree && used > 0 {
		// Clear stale GC pointers so dead GC objects are not retained across resets.
		mem_memset(unsafe.Pointer(a.firstSlab.base), 0, used)
	}

	a.firstSlab.used = 0
	a.current = &a.firstSlab
	a.state.cur = a.firstSlab.base
	a.state.end = a.firstSlab.base + a.firstSlab.size
}

// Free unregisters all GC root ranges, poisons slabs under -tags memcheck,
// and releases all heap-owned slabs.
//
//sigo:drop
func (a *Arena) Free() {
	if a == nil {
		return
	}
	if a.freed {
		memcheckDoubleFreeArena()
		return
	}

	// Release overflow slabs first.
	for s := a.firstSlab.next; s != nil; {
		next := s.next
		if s.root != nil {
			mem_gcRemoveRootRange(s.root)
			s.root = nil
		}
		memcheckPoisonRange(s.base, s.size)
		if s.owned && s.rawPtr != nil {
			mem_cFree(s.rawPtr)
		}
		s = next
	}
	a.firstSlab.next = nil

	if a.firstSlab.root != nil {
		mem_gcRemoveRootRange(a.firstSlab.root)
		a.firstSlab.root = nil
	}
	memcheckPoisonRange(a.firstSlab.base, a.firstSlab.size)
	if a.firstSlab.owned && a.firstSlab.rawPtr != nil {
		mem_cFree(a.firstSlab.rawPtr)
		a.firstSlab.rawPtr = nil
	}

	a.freed = true
	a.current = nil
	a.keepAlive = nil
	a.state = arenaState{}
	memcheckTrackArenaFree()
}

// Used returns the total number of bytes currently allocated across all slabs.
func (a *Arena) Used() int {
	if a == nil || a.freed {
		return 0
	}
	var total uintptr
	for s := &a.firstSlab; s != nil; s = s.next {
		if s == a.current {
			total += a.state.cur - s.base
		} else {
			total += s.used
		}
	}
	return int(total)
}

// Cap returns the total byte capacity across all currently allocated slabs.
func (a *Arena) Cap() int {
	if a == nil || a.freed {
		return 0
	}
	var total uintptr
	for s := &a.firstSlab; s != nil; s = s.next {
		total += s.size
	}
	return int(total)
}

func (a *Arena) containsAddr(addr uintptr) bool {
	if a == nil || a.freed || addr == 0 {
		return false
	}
	for s := &a.firstSlab; s != nil; s = s.next {
		if s.size > 0 && addr >= s.base && addr < s.base+s.size {
			return true
		}
	}
	return false
}

// NewValue allocates a zero-initialized value of type T directly from a.
func NewValue[T any](a *Arena) *T {
	var zero T
	size := unsafe.Sizeof(zero)
	if size == 0 {
		return (*T)(unsafe.Pointer(&zeroBase))
	}
	return (*T)(a.allocAligned(size, unsafe.Alignof(zero)))
}

// MakeSlice allocates a slice of type []T with the given length and capacity
// directly from a.
func MakeSlice[T any](a *Arena, length, capacity int) []T {
	if length < 0 || capacity < length {
		panic("arena.MakeSlice: invalid length or capacity")
	}
	if capacity == 0 {
		return []T{}
	}
	var zero T
	elemSize := unsafe.Sizeof(zero)
	if elemSize == 0 {
		return unsafe.Slice((*T)(unsafe.Pointer(&zeroBase)), capacity)[:length]
	}
	if uintptr(capacity) > (^uintptr(0))/elemSize {
		panic("arena.MakeSlice: capacity overflow")
	}
	ptr := a.allocAligned(uintptr(capacity)*elemSize, unsafe.Alignof(zero))
	return unsafe.Slice((*T)(ptr), capacity)[:length]
}

// CloneString copies s onto the GC heap, bypassing any active arena allocator.
// Safe to call directly inside an arena.Run* return expression.
func CloneString(s string) string {
	n := len(s)
	if n == 0 {
		return ""
	}
	dst := mem_allocGC(uintptr(n))
	mem_memcpy(dst, unsafe.Pointer(unsafe.StringData(s)), uintptr(n))
	return unsafe.String((*byte)(dst), n)
}

// CloneSlice copies s onto the GC heap, bypassing any active arena allocator.
// Safe to call directly inside an arena.Run* return expression.
func CloneSlice[T any](s []T) []T {
	if s == nil {
		return nil
	}
	n := len(s)
	if n == 0 {
		return []T{}
	}
	var zero T
	elemSize := unsafe.Sizeof(zero)
	total := uintptr(n) * elemSize
	if total == 0 {
		return unsafe.Slice((*T)(mem_allocGC(1)), n)
	}
	dst := mem_allocGC(total)
	mem_memcpy(dst, unsafe.Pointer(unsafe.SliceData(s)), total)
	return unsafe.Slice((*T)(dst), n)
}

type rtEface struct {
	value unsafe.Pointer
	typ   *abi.Type
}

type rtString struct {
	data unsafe.Pointer
	len  int
}

type rtSlice struct {
	data unsafe.Pointer
	len  int
	cap  int
}

// Clone creates a shallow copy of v on the GC heap (bypassing any active arena
// allocator). For pointers, slices, and strings, it copies the referenced
// target/elements/bytes onto the GC heap; for pointer-free value types, it
// returns v directly with zero overhead.
func Clone[T any](v T) T {
	if !mem.HasPointers[T]() {
		return v
	}

	// Unbind g.alloc briefly so boxing `v` into `any` never allocates inside an arena.
	prev := mem_setGoroutineAlloc(nil)
	defer mem_setGoroutineAlloc(prev)

	var boxed any = v
	ef := *(*rtEface)(unsafe.Pointer(&boxed))
	if ef.typ == nil {
		return v
	}

	u := ef.typ.Underlying()
	switch u.Kind() {
	case abi.String:
		sh := *(*rtString)(unsafe.Pointer(&v))
		if sh.len == 0 {
			var empty rtString
			return *(*T)(unsafe.Pointer(&empty))
		}
		dst := mem_allocGC(uintptr(sh.len))
		mem_memcpy(dst, sh.data, uintptr(sh.len))
		out := rtString{data: dst, len: sh.len}
		return *(*T)(unsafe.Pointer(&out))
	case abi.Pointer:
		p := *(*unsafe.Pointer)(unsafe.Pointer(&v))
		if p == nil {
			return v
		}
		elem := u.Elem()
		if elem == nil {
			return v
		}
		sz := elem.Size()
		if sz == 0 {
			var dst unsafe.Pointer = unsafe.Pointer(&zeroBase)
			return *(*T)(unsafe.Pointer(&dst))
		}
		dst := mem_allocGC(sz)
		mem_memcpy(dst, p, sz)
		return *(*T)(unsafe.Pointer(&dst))
	case abi.Slice:
		sl := *(*rtSlice)(unsafe.Pointer(&v))
		if sl.data == nil {
			return v
		}
		elem := u.Elem()
		if elem == nil {
			return v
		}
		total := uintptr(sl.len) * elem.Size()
		var dst unsafe.Pointer
		if total == 0 {
			dst = mem_allocGC(1)
		} else {
			dst = mem_allocGC(total)
			mem_memcpy(dst, sl.data, total)
		}
		out := rtSlice{data: dst, len: sl.len, cap: sl.len}
		return *(*T)(unsafe.Pointer(&out))
	default:
		return v
	}
}
