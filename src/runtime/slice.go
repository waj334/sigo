package runtime

import (
	"unsafe"
)

type _slice struct {
	array unsafe.Pointer
	len   int
	cap   int
}

func sliceMake(elemSize uintptr, n int, m int) _slice {
	return sliceMakeWithFlag(elemSize, n, m, false)
}

func sliceMakeNoscan(elemSize uintptr, n int, m int) _slice {
	return sliceMakeWithFlag(elemSize, n, m, true)
}

//go:inline
func sliceMakeWithFlag(elemSize uintptr, n int, m int, noscan bool) _slice {
	maxElems := ^uintptr(0)
	if elemSize > 0 {
		maxElems = (^uintptr(0) >> 1) / elemSize
	}
	if n < 0 || uintptr(n) > maxElems {
		panic(errorString("makeslice: len out of range"))
	}
	if m < n || uintptr(m) > maxElems {
		panic(errorString("makeslice: cap out of range"))
	}

	result := _slice{
		len: n,
		cap: m,
	}

	// Allocate the underlying array (alloc(0) returns &zerobase, non-nil).
	if noscan {
		result.array = allocNoscan(uintptr(result.cap) * elemSize)
	} else {
		result.array = alloc(uintptr(result.cap) * elemSize)
	}

	// Finally, return the new slice
	return result
}

func sliceAppend(base _slice, incoming _slice, elemSize uintptr) _slice {
	return sliceAppendWithFlag(base, incoming, elemSize, false)
}

func sliceAppendNoscan(base _slice, incoming _slice, elemSize uintptr) _slice {
	return sliceAppendWithFlag(base, incoming, elemSize, true)
}

func sliceGrow(base _slice, newLen int, elemSize uintptr) _slice {
	return sliceGrowWithFlag(base, newLen, elemSize, false)
}

func sliceGrowNoscan(base _slice, newLen int, elemSize uintptr) _slice {
	return sliceGrowWithFlag(base, newLen, elemSize, true)
}

//go:inline
func sliceGrowWithFlag(base _slice, newLen int, elemSize uintptr, noscan bool) _slice {
	if newLen < base.len {
		panic(errorString("growslice: len out of range"))
	}
	newCap := base.cap
	if newCap == 0 {
		newCap = 1
	}
	for newCap < newLen {
		nextCap := newCap
		if nextCap < 256 {
			nextCap *= 2
		} else {
			nextCap += nextCap / 4
		}
		if nextCap <= newCap {
			newCap = newLen
			break
		}
		newCap = nextCap
	}
	if elemSize > 0 && uintptr(newCap) > ^uintptr(0)/elemSize {
		panic(errorString("growslice: cap out of range"))
	}

	var array unsafe.Pointer
	if noscan {
		array = allocNoscan(uintptr(newCap) * elemSize)
	} else {
		array = alloc(uintptr(newCap) * elemSize)
	}
	if base.len > 0 && elemSize > 0 {
		memcpy(array, base.array, uintptr(base.len)*elemSize)
	}
	return _slice{
		array: array,
		len:   newLen,
		cap:   newCap,
	}
}

//go:inline
func sliceAppendWithFlag(base _slice, incoming _slice, elemSize uintptr, noscan bool) _slice {
	if incoming.len == 0 {
		return base
	}

	newLen := base.len + incoming.len
	if newLen < base.len {
		panic(errorString("growslice: len out of range"))
	}
	newCap := base.cap
	array := base.array
	offset := uintptr(base.len) * elemSize
	if newCap < newLen {
		if newCap == 0 {
			newCap = 1
		}
		for newCap < newLen {
			nextCap := newCap
			if nextCap < 256 {
				nextCap *= 2
			} else {
				nextCap += nextCap / 4
			}
			if nextCap <= newCap {
				newCap = newLen
				break
			}
			newCap = nextCap
		}
		if elemSize > 0 && uintptr(newCap) > ^uintptr(0)/elemSize {
			panic(errorString("growslice: cap out of range"))
		}

		// Allocate a new underlying array
		if noscan {
			array = allocNoscan(uintptr(newCap) * elemSize)
		} else {
			array = alloc(uintptr(newCap) * elemSize)
		}

		// Copy the contents of the old array into the new array
		if base.len > 0 && elemSize > 0 {
			memcpy(array, base.array, offset)
		}
	}

	// Copy the incoming elements after the existing elements
	if elemSize > 0 {
		memmove(unsafe.Add(array, offset), incoming.array, uintptr(incoming.len)*elemSize)
	}

	// Return a new slice
	return _slice{
		array: array,
		len:   newLen,
		cap:   newCap,
	}
}

//go:inline
func sliceLen(s _slice) int {
	return s.len
}

//go:inline
func sliceCap(s _slice) int {
	return s.cap
}

func sliceClear(s _slice, elemSize uintptr) {
	if s.len <= 0 || elemSize == 0 {
		return
	}
	// Zero out the backing array of the slice.
	memset(s.array, 0, elemSize*uintptr(s.len))
}

func sliceCopy(dst, src _slice, elemSize uintptr) int {
	// The spec requires copy to transfer min(len(dst), len(src)) elements.
	n := src.len
	if n > dst.len {
		n = dst.len
	}
	if n <= 0 || elemSize == 0 {
		return n
	}

	// Use memmove because dst and src may overlap.
	memmove(dst.array, src.array, uintptr(n)*elemSize)

	// Return the number elements copied
	return n
}

func sliceCopyString(dst _slice, src _string) int {
	// Same rule as sliceCopy: the destination bound is its length, not its
	// capacity.
	n := src.len
	if n > dst.len {
		n = dst.len
	}
	if n <= 0 {
		return 0
	}

	// Copy N chars from the src into dst
	memmove(dst.array, src.array, uintptr(n))

	// Return the number elements copied
	return n
}

func sliceIndexAddr(s _slice, index int, elemSize uintptr) unsafe.Pointer {
	if index < 0 || index >= s.len {
		panicindex(int64(index), true, int64(s.len))
	}
	// Return the address of the element at the specified index
	return unsafe.Add(s.array, uintptr(index)*elemSize)
}

func sliceReslice(s _slice, elemSize uintptr, low, high, max int) _slice {
	if low < 0 || high < low || max < high || max > s.cap {
		panic(errorString("slice bounds out of range"))
	}

	array := s.array
	if low > 0 && low < s.cap {
		array = unsafe.Add(s.array, uintptr(low)*elemSize)
	}

	return _slice{
		array: array,
		len:   high - low,
		cap:   max - low,
	}
}

func sliceAddr(ptr unsafe.Pointer, low, high, max, length int, stride uintptr) _slice {
	if ptr == nil {
		panicmem()
	}

	if low < 0 || high < low || max < high || max > length {
		panic(errorString("slice bounds out of range"))
	}

	array := ptr
	if low > 0 && low < length {
		array = unsafe.Add(ptr, uintptr(low)*stride)
	}

	return _slice{
		array: array,
		len:   high - low,
		cap:   max - low,
	}
}

//go:inline
func sliceIsNil(s _slice) bool {
	return s.array == nil
}

//go:inline
func sliceData(s _slice) unsafe.Pointer {
	return s.array
}

func slice(ptr unsafe.Pointer, length int, elemSize uintptr) _slice {
	if length == 0 {
		if ptr == nil {
			return _slice{}
		}
		return _slice{
			array: ptr,
			len:   0,
			cap:   0,
		}
	}
	if length < 0 {
		panic(errorString("unsafe.Slice: len out of range"))
	}
	if ptr == nil {
		panic(errorString("unsafe.Slice: ptr is nil and len is not zero"))
	}
	if elemSize > 0 {
		if uintptr(length) > ^uintptr(0)/elemSize {
			panic(errorString("unsafe.Slice: len out of range"))
		}
		bytes := uintptr(length) * elemSize
		if bytes > -uintptr(ptr) {
			panic(errorString("unsafe.Slice: len out of range"))
		}
	}
	return _slice{
		array: ptr,
		len:   length,
		cap:   length,
	}
}
