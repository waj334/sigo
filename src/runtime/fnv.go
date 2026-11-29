package runtime

import "unsafe"

const (
	fnvBasis uint64 = 0xcbf29ce484222325
	fnvPrime uint64 = 0x100000001b3
)

func computeFnv(ptr unsafe.Pointer, size uintptr) uint64 {
	hash := fnvBasis
	for i := uintptr(0); i < size; i++ {
		b := *(*byte)(unsafe.Add(ptr, i))
		hash = hash * fnvPrime
		hash = hash ^ uint64(b)
	}
	return hash
}

// fnvAdd folds size bytes at ptr into the FNV hash h.
func fnvAdd(h uint64, ptr unsafe.Pointer, size uintptr) uint64 {
	for i := uintptr(0); i < size; i++ {
		h = (h * fnvPrime) ^ uint64(*(*byte)(unsafe.Add(ptr, i)))
	}
	return h
}

// fnvByte folds b into the FNV hash h.
func fnvByte(h uint64, b byte) uint64 {
	return (h * fnvPrime) ^ uint64(b)
}
