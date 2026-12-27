//go:build memcheck

package arena

import (
	"internal/abi"
	"mem"
	"sync/atomic"
	"unsafe"
)

const memcheckEnabled = true

const memcheckPoisonByte = 0xDE

var liveArenas int32

// MemCheckStats reports live arena tracking counters when built with
// -tags memcheck.
type MemCheckStats struct {
	LiveArenas int
}

// Stats returns live arena memcheck statistics.
func Stats() MemCheckStats {
	return MemCheckStats{
		LiveArenas: int(atomic.LoadInt32(&liveArenas)),
	}
}

func memcheckTrackArenaCreate() {
	atomic.AddInt32(&liveArenas, 1)
}

func memcheckTrackArenaFree() {
	atomic.AddInt32(&liveArenas, -1)
}

func memcheckPoisonRange(base, size uintptr) {
	if base != 0 && size > 0 {
		mem_memset(unsafe.Pointer(base), memcheckPoisonByte, size)
	}
}

func memcheckDoubleFreeArena() {
	panic("arena memcheck: double free of arena")
}

func memcheckUseAfterFreeArena() {
	panic("arena memcheck: Reset called on freed arena")
}

type rtMap struct {
	state     unsafe.Pointer
	keyType   *abi.Type
	valueType *abi.Type
}

type rtChan struct {
	capacity int
	chanType *abi.Type
	state    unsafe.Pointer
}

type rtFunc struct {
	f         unsafe.Pointer
	args      unsafe.Pointer
	stackSize uintptr
}

// auditReturn verifies that no pointer, string, slice, map, chan, closure, or
// boxed interface reachable from v points inside any slab owned by a.
func auditReturn[T any](a *Arena, v T) {
	if !mem.HasPointers[T]() {
		return
	}
	var boxed any = v
	ef := *(*rtEface)(unsafe.Pointer(&boxed))
	if ef.typ == nil || ef.typ.IsDirectScalar() {
		return
	}
	u := ef.typ.Underlying()
	switch u.Kind() {
	case abi.Pointer, abi.UnsafePointer:
		p := uintptr(ef.value)
		if a.containsAddr(p) {
			panic("arena memcheck: returned pointer escapes arena")
		}
		if u.Kind() == abi.Pointer && ef.value != nil && u.Elem() != nil {
			auditValue(a, u.Elem(), ef.value, 1)
		}
	default:
		if ef.value != nil {
			auditValue(a, ef.typ, ef.value, 0)
		}
	}
}

func auditValue(a *Arena, typ *abi.Type, ptr unsafe.Pointer, depth int) {
	if typ == nil || ptr == nil || depth > 8 {
		return
	}
	u := typ.Underlying()
	switch u.Kind() {
	case abi.Pointer, abi.UnsafePointer:
		p := *(*uintptr)(ptr)
		if a.containsAddr(p) {
			panic("arena memcheck: returned pointer escapes arena")
		}
		if u.Kind() == abi.Pointer && p != 0 && u.Elem() != nil {
			auditValue(a, u.Elem(), unsafe.Pointer(p), depth+1)
		}
	case abi.String:
		sh := *(*rtString)(ptr)
		if sh.len > 0 && a.containsAddr(uintptr(sh.data)) {
			panic("arena memcheck: returned string escapes arena")
		}
	case abi.Slice:
		sl := *(*rtSlice)(ptr)
		if sl.cap > 0 && a.containsAddr(uintptr(sl.data)) {
			panic("arena memcheck: returned slice escapes arena")
		}
		if sl.len > 0 && sl.data != nil {
			if elem := u.Elem(); elem != nil && elem.Size() > 0 {
				elemSize := elem.Size()
				for i := 0; i < sl.len; i++ {
					auditValue(a, elem, unsafe.Add(sl.data, uintptr(i)*elemSize), depth+1)
				}
			}
		}
	case abi.Map:
		mp := *(*rtMap)(ptr)
		if a.containsAddr(uintptr(mp.state)) {
			panic("arena memcheck: returned map escapes arena")
		}
	case abi.Chan:
		ch := *(*rtChan)(ptr)
		if a.containsAddr(uintptr(ch.state)) {
			panic("arena memcheck: returned chan escapes arena")
		}
	case abi.Func:
		fn := *(*rtFunc)(ptr)
		if a.containsAddr(uintptr(fn.args)) {
			panic("arena memcheck: returned closure escapes arena")
		}
	case abi.Interface:
		ef := *(*rtEface)(ptr)
		if ef.typ == nil {
			return
		}
		dynT := ef.typ
		if typ.IsNonEmptyIface() || u.IsNonEmptyIface() {
			dynT = (*abi.Itab)(unsafe.Pointer(ef.typ)).Typ
		}
		if dynT == nil || dynT.IsDirectScalar() {
			return
		}
		if a.containsAddr(uintptr(ef.value)) {
			panic("arena memcheck: returned interface value escapes arena")
		}
		if ef.value != nil {
			du := dynT.Underlying()
			if du.Kind() == abi.Pointer {
				if du.Elem() != nil {
					auditValue(a, du.Elem(), ef.value, depth+1)
				}
			} else if !dynT.IsDirectIface() {
				auditValue(a, dynT, ef.value, depth+1)
			}
		}
	case abi.Array:
		arr := u.ArrayType()
		if arr != nil && arr.Len > 0 && arr.Elem != nil && arr.Elem.Size() > 0 {
			elemSize := arr.Elem.Size()
			for i := uintptr(0); i < arr.Len; i++ {
				auditValue(a, arr.Elem, unsafe.Add(ptr, i*elemSize), depth+1)
			}
		}
	case abi.Struct:
		st := u.StructType()
		if st != nil {
			for i := range st.Fields {
				f := &st.Fields[i]
				auditValue(a, f.Typ, unsafe.Add(ptr, f.Offset), depth+1)
			}
		}
	}
}
