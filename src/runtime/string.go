package runtime

import (
	"unicode/utf8"
	"unsafe"
)

type _string struct {
	array unsafe.Pointer
	len   int
}

func stringLen(s _string) int {
	return s.len
}

func stringConcat(lhs _string, rhs _string) _string {
	// Allocate storage buffer for the new string
	newLen := lhs.len + rhs.len
	newArray := alloc(uintptr(newLen))

	// Copy the contents of the strings into the new buffer
	memcpy(newArray, lhs.array, uintptr(lhs.len))
	memcpy(unsafe.Add(newArray, lhs.len), rhs.array, uintptr(rhs.len))

	// Return a new string
	return _string{
		array: newArray,
		len:   newLen,
	}
}

func stringIndexAddr(str _string, index int) unsafe.Pointer {
	// Index MUST not be greater than the length of the string
	if index >= str.len {
		panic("runtime: index out of range")
	}
	// Return the address of the element at the specified index
	return unsafe.Add(str.array, uintptr(index))
}

func stringCompare(lhs, rhs _string) bool {
	// Fast path
	if lhs.len != rhs.len {
		return false
	}
	// memcmp, not strncmp: Go strings may contain NUL bytes.
	return memcmp(lhs.array, rhs.array, uintptr(lhs.len)) == 0
}

// stringCmp compares two strings lexically by bytes and returns -1, 0 or +1.
// It implements the <, <=, > and >= operators on strings.
//
//go:export stringCmp runtime.stringCmp
func stringCmp(lhs, rhs string) int {
	n := min(len(lhs), len(rhs))
	if n > 0 {
		if c := memcmp(unsafe.Pointer(unsafe.StringData(lhs)), unsafe.Pointer(unsafe.StringData(rhs)), uintptr(n)); c != 0 {
			if c < 0 {
				return -1
			}
			return 1
		}
	}
	switch {
	case len(lhs) < len(rhs):
		return -1
	case len(lhs) > len(rhs):
		return 1
	}
	return 0
}

type _stringIterator struct {
	str   string
	index int
}

func stringRangeInit(str string) _stringIterator {
	return _stringIterator{
		str:   str,
		index: 0,
	}
}

func stringRange(it *_stringIterator) (int, rune, bool) {
	i := it.index
	if len(it.str) > 0 {
		r, size := utf8.DecodeRuneInString(it.str)
		it.str = it.str[size:]
		it.index += size
		return i, r, true
	}
	return -1, 0, false
}

func stringSlice(str _string, low, high int) _string {
	if low == -1 {
		low = 0
	}

	if high == -1 {
		high = str.len
	}

	if 0 > low || low > high || low > str.len || high > str.len {
		panic("runtime error: slice out of bounds [::]")
	}

	newLen := high - low

	result := _string{
		array: alloc(uintptr(newLen)),
		len:   newLen,
	}
	memcpy(result.array, unsafe.Add(str.array, low), uintptr(newLen))
	return result
}

func stringToSlice(str _string) _slice {
	result := _slice{
		array: alloc(uintptr(str.len)),
		len:   str.len,
		cap:   str.len,
	}
	memcpy(result.array, str.array, uintptr(str.len))
	return result
}

func sliceToString(s _slice) _string {
	result := _string{
		array: alloc(uintptr(s.len)),
		len:   s.len,
	}
	memcpy(result.array, s.array, uintptr(s.len))
	return result
}

func stringData(str _string) unsafe.Pointer {
	return str.array
}

func stringFromPointer(ptr unsafe.Pointer, length int) _string {
	return _string{
		array: ptr,
		len:   length,
	}
}
