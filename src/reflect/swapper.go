package reflect

import "unsafe"

// Layouts of the SiGo runtime's interface value, type descriptor and slice
// header (runtime._interface, runtime._type, runtime._slice).
type rtInterface struct {
	value unsafe.Pointer
	typ   *rtType
}

type rtType struct {
	size     uintptr
	data     unsafe.Pointer
	nameData *byte
	nameLen  uint16
	kind     uint8
}

func (t *rtType) name() string { return unsafe.String(t.nameData, t.nameLen) }

type rtNamedTypeData struct {
	underlying *rtType
}

type rtSlice struct {
	array unsafe.Pointer
	len   int
	cap   int
}

// rtKindSlice is runtime.Slice.
const rtKindSlice = 23

// Swapper returns a function that swaps the elements in the provided slice.
//
// Swapper panics if the provided interface is not a slice.
func Swapper(slice any) func(i, j int) {
	iface := (*rtInterface)(unsafe.Pointer(&slice))
	T := iface.typ
	if T != nil && len(T.name()) > 0 {
		// A named slice type: use its underlying type.
		T = (*rtNamedTypeData)(T.data).underlying
	}
	if T == nil || T.kind != rtKindSlice {
		panic("reflect: Swapper of non-slice")
	}
	s := (*rtSlice)(iface.value)
	array, n := s.array, s.len
	size := (*rtType)(T.data).size

	return func(i, j int) {
		if uint(i) >= uint(n) || uint(j) >= uint(n) {
			panic("reflect: slice index out of range")
		}
		if i == j || size == 0 {
			return
		}
		swapMemory(unsafe.Add(array, uintptr(i)*size), unsafe.Add(array, uintptr(j)*size), size)
	}
}

// swapMemory exchanges the size bytes at a and b, a word at a time where
// alignment allows.
func swapMemory(a, b unsafe.Pointer, size uintptr) {
	const word = unsafe.Sizeof(uintptr(0))
	if size%word == 0 && uintptr(a)%word == 0 && uintptr(b)%word == 0 {
		for off := uintptr(0); off < size; off += word {
			pa := (*uintptr)(unsafe.Add(a, off))
			pb := (*uintptr)(unsafe.Add(b, off))
			*pa, *pb = *pb, *pa
		}
		return
	}
	for off := uintptr(0); off < size; off++ {
		pa := (*byte)(unsafe.Add(a, off))
		pb := (*byte)(unsafe.Add(b, off))
		*pa, *pb = *pb, *pa
	}
}
