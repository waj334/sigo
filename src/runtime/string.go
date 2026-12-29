package runtime

import (
	"unicode/utf8"
	"unsafe"
)

type _string struct {
	array unsafe.Pointer
	len   int
}

//go:inline
func stringLen(s _string) int {
	return s.len
}

func stringConcat(lhs _string, rhs _string) _string {
	if lhs.len == 0 {
		return rhs
	}
	if rhs.len == 0 {
		return lhs
	}

	// Allocate storage buffer for the new string
	newLen := lhs.len + rhs.len
	newArray := allocNoscan(uintptr(newLen))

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
	if index < 0 || index >= str.len {
		panicindex(int64(index), true, int64(str.len))
	}
	// Return the address of the element at the specified index
	return unsafe.Add(str.array, uintptr(index))
}

func stringCompare(lhs, rhs _string) bool {
	// Fast path
	if lhs.len != rhs.len {
		return false
	}
	if lhs.len == 0 {
		return true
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
	if low < 0 || high < low || high > str.len {
		panic(errorString("slice bounds out of range"))
	}

	newLen := high - low
	if newLen == 0 {
		return _string{
			array: str.array,
			len:   0,
		}
	}

	return _string{
		array: unsafe.Add(str.array, low),
		len:   newLen,
	}
}

func stringToSlice(str _string) _slice {
	result := _slice{
		array: allocNoscan(uintptr(str.len)),
		len:   str.len,
		cap:   str.len,
	}
	if str.len > 0 {
		memcpy(result.array, str.array, uintptr(str.len))
	}
	return result
}

func sliceToString(s _slice) _string {
	if s.len == 0 {
		return _string{}
	}
	result := _string{
		array: allocNoscan(uintptr(s.len)),
		len:   s.len,
	}
	memcpy(result.array, s.array, uintptr(s.len))
	return result
}

//sigo:export intToString runtime.intToString
func intToString(r int64) string {
	if r < 0 || r > utf8.MaxRune || (0xD800 <= r && r <= 0xDFFF) {
		r = utf8.RuneError
	}
	var buf [utf8.UTFMax]byte
	n := utf8.EncodeRune(buf[:], rune(r))
	p := allocNoscan(uintptr(n))
	memcpy(p, unsafe.Pointer(&buf[0]), uintptr(n))
	return unsafe.String((*byte)(p), n)
}

func stringToRuneSlice(str _string) _slice {
	if str.len == 0 {
		return _slice{
			array: allocNoscan(0),
			len:   0,
			cap:   0,
		}
	}
	s := unsafe.String((*byte)(str.array), str.len)
	n := 0
	for i := 0; i < len(s); {
		_, size := utf8.DecodeRuneInString(s[i:])
		i += size
		n++
	}
	p := allocNoscan(uintptr(n) * 4)
	out := unsafe.Slice((*rune)(p), n)
	idx := 0
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		out[idx] = r
		i += size
		idx++
	}
	return _slice{
		array: p,
		len:   n,
		cap:   n,
	}
}

func runeSliceToString(s _slice) _string {
	if s.len == 0 {
		return _string{}
	}
	runes := unsafe.Slice((*rune)(s.array), s.len)
	total := 0
	for i := 0; i < len(runes); i++ {
		r := runes[i]
		if r < 0 || r > utf8.MaxRune || (0xD800 <= r && r <= 0xDFFF) {
			r = utf8.RuneError
		}
		total += utf8.RuneLen(r)
	}
	p := allocNoscan(uintptr(total))
	buf := unsafe.Slice((*byte)(p), total)
	off := 0
	for i := 0; i < len(runes); i++ {
		off += utf8.EncodeRune(buf[off:], runes[i])
	}
	return _string{
		array: p,
		len:   total,
	}
}

func stringData(str _string) unsafe.Pointer {
	return str.array
}

func stringFromPointer(ptr unsafe.Pointer, length int) _string {
	if length == 0 {
		return _string{}
	}
	if length < 0 {
		panic(errorString("unsafe.String: len out of range"))
	}
	if ptr == nil {
		panic(errorString("unsafe.String: ptr is nil and len is not zero"))
	}
	if uintptr(length) > -uintptr(ptr) {
		panic(errorString("unsafe.String: len out of range"))
	}
	return _string{
		array: ptr,
		len:   length,
	}
}
