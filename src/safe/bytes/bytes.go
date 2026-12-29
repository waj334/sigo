//sigo:safe
package bytes

import (
	"mem"
	"safe/errors"
	"unsafe"
)

// FromString returns a zero-copy read-only mem.RefSlice[byte] view over s.
// Safe because Go strings are immutable and mem.RefSlice[byte] is read-only.
//
//sigo:trusted
func FromString(s string) mem.RefSlice[byte] {
	if len(s) == 0 {
		return mem.UnsafeFromRawSlice[byte](nil)
	}
	return mem.UnsafeFromRawSlice(unsafe.Slice(unsafe.StringData(s), len(s)))
}

// Equal reports whether a and b have the same length and identical bytes.
func Equal(a, b mem.RefSlice[byte]) bool {
	n := a.Len()
	if n != b.Len() {
		return false
	}
	for i := 0; i < n; i++ {
		if a.At(i) != b.At(i) {
			return false
		}
	}
	return true
}

// Compare returns 0 if a == b, -1 if a < b, and +1 if a > b lexicographically.
func Compare(a, b mem.RefSlice[byte]) int {
	n := a.Len()
	if b.Len() < n {
		n = b.Len()
	}
	for i := 0; i < n; i++ {
		ca := a.At(i)
		cb := b.At(i)
		if ca < cb {
			return -1
		}
		if ca > cb {
			return 1
		}
	}
	if a.Len() < b.Len() {
		return -1
	}
	if a.Len() > b.Len() {
		return 1
	}
	return 0
}

// HasPrefix reports whether s begins with prefix.
func HasPrefix(s, prefix mem.RefSlice[byte]) bool {
	if prefix.Len() > s.Len() {
		return false
	}
	return Equal(s.Sub(0, prefix.Len()), prefix)
}

// HasSuffix reports whether s ends with suffix.
func HasSuffix(s, suffix mem.RefSlice[byte]) bool {
	if suffix.Len() > s.Len() {
		return false
	}
	return Equal(s.Sub(s.Len()-suffix.Len(), s.Len()), suffix)
}

// IndexByte returns the index of the first occurrence of c in s, or -1.
func IndexByte(s mem.RefSlice[byte], c byte) int {
	n := s.Len()
	for i := 0; i < n; i++ {
		if s.At(i) == c {
			return i
		}
	}
	return -1
}

// LastIndexByte returns the index of the last occurrence of c in s, or -1.
func LastIndexByte(s mem.RefSlice[byte], c byte) int {
	for i := s.Len() - 1; i >= 0; i-- {
		if s.At(i) == c {
			return i
		}
	}
	return -1
}

// Index returns the index of the first occurrence of sep in s, or -1.
func Index(s, sep mem.RefSlice[byte]) int {
	sn := sep.Len()
	if sn == 0 {
		return 0
	}
	if sn > s.Len() {
		return -1
	}
	if sn == 1 {
		return IndexByte(s, sep.At(0))
	}
	first := sep.At(0)
	limit := s.Len() - sn
	for i := 0; i <= limit; i++ {
		if s.At(i) == first && Equal(s.Sub(i, i+sn), sep) {
			return i
		}
	}
	return -1
}

// Contains reports whether sub occurs within s.
func Contains(s, sub mem.RefSlice[byte]) bool {
	return Index(s, sub) >= 0
}

// Count counts the number of non-overlapping occurrences of sep in s.
func Count(s, sep mem.RefSlice[byte]) int {
	if sep.Len() == 0 {
		return s.Len() + 1
	}
	n := 0
	pos := 0
	for pos <= s.Len()-sep.Len() {
		idx := Index(s.Sub(pos, s.Len()), sep)
		if idx < 0 {
			break
		}
		n++
		pos += idx + sep.Len()
	}
	return n
}

// TrimPrefix returns s without the leading prefix if present.
//
//sigo:lifetime s
func TrimPrefix(s, prefix mem.RefSlice[byte]) mem.RefSlice[byte] {
	if HasPrefix(s, prefix) {
		return s.Sub(prefix.Len(), s.Len())
	}
	return s
}

// TrimSuffix returns s without the trailing suffix if present.
//
//sigo:lifetime s
func TrimSuffix(s, suffix mem.RefSlice[byte]) mem.RefSlice[byte] {
	if HasSuffix(s, suffix) {
		return s.Sub(0, s.Len()-suffix.Len())
	}
	return s
}

func isASCIISpace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f'
}

// TrimSpace returns a sub-borrow of s with leading and trailing ASCII
// whitespace removed.
//
//sigo:lifetime s
func TrimSpace(s mem.RefSlice[byte]) mem.RefSlice[byte] {
	lo := 0
	hi := s.Len()
	for lo < hi && isASCIISpace(s.At(lo)) {
		lo++
	}
	for hi > lo && isASCIISpace(s.At(hi-1)) {
		hi--
	}
	return s.Sub(lo, hi)
}

// Cut slices s around the first instance of sep, returning the sub-borrows
// before and after sep and whether sep was found.
//
//sigo:lifetime s, s, _
func Cut(s, sep mem.RefSlice[byte]) (before, after mem.RefSlice[byte], found bool) {
	idx := Index(s, sep)
	if idx < 0 {
		return s, s.Sub(s.Len(), s.Len()), false
	}
	return s.Sub(0, idx), s.Sub(idx+sep.Len(), s.Len()), true
}

// Copy copies min(dst.Len(), src.Len()) bytes from src to dst and returns the
// number of bytes copied.
func Copy(dst mem.MutSlice[byte], src mem.RefSlice[byte]) int {
	n := dst.Len()
	if src.Len() < n {
		n = src.Len()
	}
	for i := 0; i < n; i++ {
		dst.Set(i, src.At(i))
	}
	return n
}

// Fill sets every element of dst to b.
func Fill(dst mem.MutSlice[byte], b byte) {
	n := dst.Len()
	for i := 0; i < n; i++ {
		dst.Set(i, b)
	}
}

// ToLowerASCII converts ASCII uppercase letters in dst to lowercase in place.
func ToLowerASCII(dst mem.MutSlice[byte]) {
	n := dst.Len()
	for i := 0; i < n; i++ {
		b := dst.At(i)
		if b >= 'A' && b <= 'Z' {
			dst.Set(i, b+('a'-'A'))
		}
	}
}

// ToUpperASCII converts ASCII lowercase letters in dst to uppercase in place.
func ToUpperASCII(dst mem.MutSlice[byte]) {
	n := dst.Len()
	for i := 0; i < n; i++ {
		b := dst.At(i)
		if b >= 'a' && b <= 'z' {
			dst.Set(i, b-('a'-'A'))
		}
	}
}

// --------------------------------------------------------------------------
// Zero-allocation SplitByte pull iterator
// --------------------------------------------------------------------------

// SplitIter yields sub-borrows of a mem.RefSlice[byte] separated by a single
// byte delimiter without allocating a slice of slices.
type SplitIter struct {
	src  mem.RefSlice[byte]
	pos  int
	sep  byte
	done bool
}

// SplitByte creates a pull-iterator splitting s on every occurrence of sep.
//
//sigo:lifetime s
func SplitByte(s mem.RefSlice[byte], sep byte) SplitIter {
	return SplitIter{src: s, sep: sep}
}

// Next returns the next token sub-borrow and true, or an empty slice and false
// once exhausted.
//
//sigo:lifetime it
func (it *SplitIter) Next() (mem.RefSlice[byte], bool) {
	if it.done {
		return it.src.Sub(0, 0), false
	}
	rem := it.src.Sub(it.pos, it.src.Len())
	idx := IndexByte(rem, it.sep)
	if idx < 0 {
		it.done = true
		return rem, true
	}
	tok := it.src.Sub(it.pos, it.pos+idx)
	it.pos += idx + 1
	return tok, true
}

// --------------------------------------------------------------------------
// Buffer — owned growable byte buffer backed by mem.Slice[byte]
// --------------------------------------------------------------------------

// Buffer is an owned, manually allocated byte buffer implementing safe/io's
// Writer and ByteWriter constraints. Automatically freed by AutoDropPass when
// not freed explicitly.
type Buffer struct {
	data mem.Slice[byte]
}

// NewBuffer allocates a Buffer with initial capacity capHint.
func NewBuffer(capHint int) Buffer {
	return Buffer{data: mem.MakeSlice[byte](0, capHint)}
}

// Free releases the buffer's manual backing memory.
//
//sigo:drop
func (b *Buffer) Free() {
	if b == nil {
		return
	}
	b.data.Free()
}

// Reset sets the buffer length to 0 while keeping its backing capacity.
func (b *Buffer) Reset() {
	b.data.Reset()
}

func (b *Buffer) grow(extra int) int {
	oldLen := b.data.Len()
	need := oldLen + extra
	if need > b.data.Cap() {
		newCap := b.data.Cap() * 2
		if newCap < need {
			newCap = need
		}
		if newCap < 16 {
			newCap = 16
		}
		b.data.Resize(newCap)
	}
	b.data.SetLen(need)
	return oldLen
}

// Write appends all bytes of src into b.
func (b *Buffer) Write(src mem.RefSlice[byte]) (int, errors.Err) {
	n := src.Len()
	if n == 0 {
		return 0, errors.OK
	}
	base := b.grow(n)
	for i := 0; i < n; i++ {
		b.data.Set(base+i, src.At(i))
	}
	return n, errors.OK
}

// WriteByte appends a single byte into b.
func (b *Buffer) WriteByte(c byte) errors.Err {
	base := b.grow(1)
	b.data.Set(base, c)
	return errors.OK
}

// WriteString appends all bytes of s into b without allocating.
func (b *Buffer) WriteString(s string) (int, errors.Err) {
	return b.Write(FromString(s))
}

// Bytes returns a shared read-only borrow of the buffer's contents.
//
//sigo:ro
//sigo:lifetime b
func (b *Buffer) Bytes() mem.RefSlice[byte] {
	return b.data.Ref()
}

// MutBytes returns an exclusive mutable borrow of the buffer's contents.
//
//sigo:mut
//sigo:lifetime b
func (b *Buffer) MutBytes() mem.MutSlice[byte] {
	return b.data.Mut()
}

// Len returns the number of bytes currently stored in b.
//
//sigo:ro
func (b *Buffer) Len() int {
	return b.data.Len()
}

// Cap returns the capacity of b's backing allocation.
//
//sigo:ro
func (b *Buffer) Cap() int {
	return b.data.Cap()
}
