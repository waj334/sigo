package runtime

import (
	"sync/atomic"
	"unsafe"
)

// activeArenas counts goroutines currently inside an arena.Run* scope.
// Checking this counter in runtime.alloc / runtime.allocNoscan avoids calling
// getg() (IRQ mask + coreID lookup) on normal GC allocations.
var activeArenas uint32

// _arenaState is the hot bump-allocator state pointed to by goroutine.alloc
// while inside an arena.Run* scope. Its layout is mirrored by package arena.
type _arenaState struct {
	cur   uintptr
	end   uintptr
	grow  func(owner unsafe.Pointer, size uintptr) unsafe.Pointer
	owner unsafe.Pointer
}

// arenaAllocFast serves runtime.alloc from the active goroutine's bump arena
// without acquiring gcMu or touching GC bitmaps.
//
//go:noinline
func arenaAllocFast(a *_arenaState, size uintptr) unsafe.Pointer {
	// Align to 8 bytes so 64-bit values and pointers remain naturally aligned.
	const align = uintptr(8)
	base := (a.cur + align - 1) &^ (align - 1)
	if base >= a.cur && size <= a.end-base {
		a.cur = base + size
		ptr := unsafe.Pointer(base)
		memset(ptr, 0, size)
		return ptr
	}
	if a.grow == nil {
		if g := getg(); g != nil && g.alloc != nil {
			g.alloc = nil
			atomic.AddUint32(&activeArenas, ^uint32(0))
		}
		panic(plainError("arena: out of memory"))
	}
	return a.grow(a.owner, size)
}

//sigo:export mem_allocGC runtime.mem_allocGC
func mem_allocGC(size uintptr) unsafe.Pointer {
	return allocGC(size)
}

//sigo:export mem_cCalloc runtime.mem_cCalloc
func mem_cCalloc(nmemb, size uintptr) unsafe.Pointer {
	return cCalloc(nmemb, size)
}

//sigo:export mem_cFree runtime.mem_cFree
func mem_cFree(ptr unsafe.Pointer) {
	cFree(ptr)
}

//sigo:export mem_memcpy runtime.mem_memcpy
func mem_memcpy(dst, src unsafe.Pointer, n uintptr) {
	if n > 0 {
		memcpy(dst, src, n)
	}
}

//sigo:export mem_memset runtime.mem_memset
func mem_memset(dst unsafe.Pointer, val int, n uintptr) {
	if n > 0 {
		memset(dst, val, n)
	}
}

//sigo:export mem_gcAddRootRange runtime.mem_gcAddRootRange
func mem_gcAddRootRange(base, size uintptr) unsafe.Pointer {
	return gcAddRootRange(base, size)
}

//sigo:export mem_gcUpdateRootRange runtime.mem_gcUpdateRootRange
func mem_gcUpdateRootRange(handle unsafe.Pointer, base, size uintptr) {
	gcUpdateRootRange(handle, base, size)
}

//sigo:export mem_gcRemoveRootRange runtime.mem_gcRemoveRootRange
func mem_gcRemoveRootRange(handle unsafe.Pointer) {
	gcRemoveRootRange(handle)
}

//sigo:export mem_setGoroutineAlloc runtime.mem_setGoroutineAlloc
//go:nosplit
//go:nowritebarrier
func mem_setGoroutineAlloc(state unsafe.Pointer) unsafe.Pointer {
	g := getg()
	if g == nil {
		return nil
	}
	prev := unsafe.Pointer(g.alloc)
	g.alloc = (*_arenaState)(state)
	if prev == nil && state != nil {
		atomic.AddUint32(&activeArenas, 1)
	} else if prev != nil && state == nil {
		atomic.AddUint32(&activeArenas, ^uint32(0))
	}
	return prev
}

//sigo:export mem_makeChan runtime.mem_makeChan
func mem_makeChan(chanType unsafe.Pointer, capacity int, hasPtrs bool, out unsafe.Pointer) {
	ch := channelMakeManual((*_type)(chanType), capacity, hasPtrs)
	*(*_channel)(out) = ch
}

//sigo:export mem_freeChan runtime.mem_freeChan
func mem_freeChan(ch unsafe.Pointer, checkWaiters bool) {
	if ch == nil {
		return
	}
	channelFreeManual(*(*_channel)(ch), checkWaiters)
}

//sigo:export mem_makeMap runtime.mem_makeMap
func mem_makeMap(keyType, valType unsafe.Pointer, capacity int, hasPtrs bool, out unsafe.Pointer) {
	m := mapMakeManual((*_type)(keyType), (*_type)(valType), capacity, hasPtrs)
	*(*_map)(out) = m
}

//sigo:export mem_freeMap runtime.mem_freeMap
func mem_freeMap(m unsafe.Pointer) {
	if m == nil {
		return
	}
	mapFreeManual(*(*_map)(m))
}
