package sort

import (
	"reflect"
	"unsafe"
)

// Slice sorts the slice x given the provided less function. It panics if x
// is not a slice. The sort is not guaranteed to be stable.
func Slice(x any, less func(i, j int) bool) {
	sortRange(lessSwap{less, reflect.Swapper(x)}, sliceLen(x))
}

// SliceStable sorts the slice x using the provided less function, keeping
// equal elements in their original order. It panics if x is not a slice.
func SliceStable(x any, less func(i, j int) bool) {
	stableRange(lessSwap{less, reflect.Swapper(x)}, sliceLen(x))
}

// lessSwap adapts a less function and a swap function to sorter.
type lessSwap struct {
	less func(i, j int) bool
	swap func(i, j int)
}

func (x lessSwap) Less(i, j int) bool { return x.less(i, j) }
func (x lessSwap) Swap(i, j int)      { x.swap(i, j) }

// SliceIsSorted reports whether the slice x is sorted according to the
// provided less function. It panics if x is not a slice.
func SliceIsSorted(x any, less func(i, j int) bool) bool {
	for i := sliceLen(x) - 1; i > 0; i-- {
		if less(i, i-1) {
			return false
		}
	}
	return true
}

// sliceLen returns the length of the slice held by x. reflect.Swapper
// verifies that x holds a slice.
func sliceLen(x any) int {
	// SiGo's interface value is {value pointer, type}; a slice is stored by
	// pointer to its header {array, len, cap}.
	type iface struct {
		value unsafe.Pointer
		typ   unsafe.Pointer
	}
	type header struct {
		array unsafe.Pointer
		len   int
		cap   int
	}
	i := (*iface)(unsafe.Pointer(&x))
	if i.value == nil {
		return 0
	}
	return (*header)(i.value).len
}
