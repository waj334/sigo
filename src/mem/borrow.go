package mem

import "unsafe"

// --------------------------------------------------------------------------
// Borrow Marker Types — zero-cost compile-time borrow handles
// --------------------------------------------------------------------------

// Ref is a shared, read-only borrow of a single value of type T (analogous to
// &T in Rust). Ref is Copy while its loan is active; the borrow checker
// forbids mutating through Ref.
type Ref[T any] struct {
	ptr *T
}

// Mut is an exclusive, mutable borrow of a single value of type T (analogous
// to &mut T in Rust). Mut is affine (move-only); passing it to a callee
// implicitly reborrows it, or use Reborrow / Ref explicitly.
type Mut[T any] struct {
	ptr *T
}

// RefSlice is a shared, read-only slice borrow (analogous to &[T] in Rust).
// RefSlice is Copy while its loan is active.
type RefSlice[T any] struct {
	data []T
}

// MutSlice is an exclusive, mutable slice borrow (analogous to &mut [T] in
// Rust). MutSlice is affine (move-only).
type MutSlice[T any] struct {
	data []T
}

// --------------------------------------------------------------------------
// Ref[T] methods
// --------------------------------------------------------------------------

// Load returns a copy of the borrowed value.
//
//sigo:inline
func (r Ref[T]) Load() T {
	return *r.ptr
}

// Ptr returns the underlying pointer for field reads. The borrow checker
// enforces read-only access through the returned pointer.
//
//sigo:inline
func (r Ref[T]) Ptr() *T {
	return r.ptr
}

// IsNil reports whether r wraps a nil pointer.
//
//sigo:inline
func (r Ref[T]) IsNil() bool {
	return r.ptr == nil
}

// --------------------------------------------------------------------------
// Mut[T] methods
// --------------------------------------------------------------------------

// Load returns a copy of the borrowed value.
//
//sigo:inline
func (m Mut[T]) Load() T {
	return *m.ptr
}

// Set overwrites the borrowed value with v.
//
//sigo:inline
func (m Mut[T]) Set(v T) {
	*m.ptr = v
}

// Ptr returns the underlying mutable pointer for field reads and writes.
//
//sigo:inline
func (m Mut[T]) Ptr() *T {
	return m.ptr
}

// IsNil reports whether m wraps a nil pointer.
//
//sigo:inline
func (m Mut[T]) IsNil() bool {
	return m.ptr == nil
}

// Ref downgrades an exclusive mutable borrow to a shared read-only borrow
// bounded by m's lifetime.
//
//sigo:inline
//sigo:lifetime m
func (m Mut[T]) Ref() Ref[T] {
	return Ref[T]{ptr: m.ptr}
}

// Reborrow creates a shorter-lived exclusive sub-loan bounded by m's lifetime.
//
//sigo:inline
//sigo:lifetime m
func (m Mut[T]) Reborrow() Mut[T] {
	return Mut[T]{ptr: m.ptr}
}

// --------------------------------------------------------------------------
// RefSlice[T] methods
// --------------------------------------------------------------------------

// Len returns the number of elements in r.
//
//sigo:inline
func (r RefSlice[T]) Len() int {
	return len(r.data)
}

// IsNil reports whether r wraps a nil slice.
//
//sigo:inline
func (r RefSlice[T]) IsNil() bool {
	return r.data == nil
}

// At returns the element at index i.
//
//sigo:inline
func (r RefSlice[T]) At(i int) T {
	return r.data[i]
}

// BorrowAt returns a shared borrow of element i bounded by r's lifetime.
//
//sigo:inline
//sigo:lifetime r
func (r RefSlice[T]) BorrowAt(i int) Ref[T] {
	return Ref[T]{ptr: &r.data[i]}
}

// Sub returns a sub-borrow covering r[lo:hi], bounded by r's lifetime.
//
//sigo:inline
//sigo:lifetime r
func (r RefSlice[T]) Sub(lo, hi int) RefSlice[T] {
	if lo < 0 || hi < lo || hi > len(r.data) {
		panic("mem.RefSlice.Sub: slice bounds out of range")
	}
	return RefSlice[T]{data: r.data[lo:hi:hi]}
}

// From returns a sub-borrow covering r[lo:], bounded by r's lifetime.
//
//sigo:inline
//sigo:lifetime r
func (r RefSlice[T]) From(lo int) RefSlice[T] {
	if lo < 0 || lo > len(r.data) {
		panic("mem.RefSlice.From: slice bounds out of range")
	}
	n := len(r.data)
	return RefSlice[T]{data: r.data[lo:n:n]}
}

// To returns a sub-borrow covering r[:hi], bounded by r's lifetime.
//
//sigo:inline
//sigo:lifetime r
func (r RefSlice[T]) To(hi int) RefSlice[T] {
	if hi < 0 || hi > len(r.data) {
		panic("mem.RefSlice.To: slice bounds out of range")
	}
	return RefSlice[T]{data: r.data[:hi:hi]}
}

// --------------------------------------------------------------------------
// MutSlice[T] methods
// --------------------------------------------------------------------------

// Len returns the number of elements in m.
//
//sigo:inline
func (m MutSlice[T]) Len() int {
	return len(m.data)
}

// IsNil reports whether m wraps a nil slice.
//
//sigo:inline
func (m MutSlice[T]) IsNil() bool {
	return m.data == nil
}

// At returns the element at index i.
//
//sigo:inline
func (m MutSlice[T]) At(i int) T {
	return m.data[i]
}

// Set writes v to element i.
//
//sigo:inline
func (m MutSlice[T]) Set(i int, v T) {
	m.data[i] = v
}

// BorrowAt returns a mutable borrow of element i bounded by m's lifetime.
//
//sigo:inline
//sigo:lifetime m
func (m MutSlice[T]) BorrowAt(i int) Mut[T] {
	return Mut[T]{ptr: &m.data[i]}
}

// Ref downgrades m to a shared slice borrow bounded by m's lifetime.
//
//sigo:inline
//sigo:lifetime m
func (m MutSlice[T]) Ref() RefSlice[T] {
	n := len(m.data)
	return RefSlice[T]{data: m.data[:n:n]}
}

// Reborrow creates a shorter-lived mutable slice sub-loan bounded by m.
//
//sigo:inline
//sigo:lifetime m
func (m MutSlice[T]) Reborrow() MutSlice[T] {
	n := len(m.data)
	return MutSlice[T]{data: m.data[:n:n]}
}

// Sub returns a mutable sub-borrow covering m[lo:hi], bounded by m's lifetime.
//
//sigo:inline
//sigo:lifetime m
func (m MutSlice[T]) Sub(lo, hi int) MutSlice[T] {
	if lo < 0 || hi < lo || hi > len(m.data) {
		panic("mem.MutSlice.Sub: slice bounds out of range")
	}
	return MutSlice[T]{data: m.data[lo:hi:hi]}
}

// From returns a mutable sub-borrow covering m[lo:], bounded by m's lifetime.
//
//sigo:inline
//sigo:lifetime m
func (m MutSlice[T]) From(lo int) MutSlice[T] {
	if lo < 0 || lo > len(m.data) {
		panic("mem.MutSlice.From: slice bounds out of range")
	}
	n := len(m.data)
	return MutSlice[T]{data: m.data[lo:n:n]}
}

// To returns a mutable sub-borrow covering m[:hi], bounded by m's lifetime.
//
//sigo:inline
//sigo:lifetime m
func (m MutSlice[T]) To(hi int) MutSlice[T] {
	if hi < 0 || hi > len(m.data) {
		panic("mem.MutSlice.To: slice bounds out of range")
	}
	return MutSlice[T]{data: m.data[:hi:hi]}
}

// Clear zeroes all elements of m.
//
//sigo:inline
func (m MutSlice[T]) Clear() {
	clear(m.data)
}

// Fill sets every element of m to v.
//
//sigo:inline
func (m MutSlice[T]) Fill(v T) {
	for i := range m.data {
		m.data[i] = v
	}
}

// CopyFrom copies elements from src into m and returns the number copied.
//
//sigo:inline
func (m MutSlice[T]) CopyFrom(src RefSlice[T]) int {
	return copy(m.data, src.data)
}

// SplitAt splits m at index i into two disjoint mutable slice borrows covering
// m[:i] and m[i:], both bounded by m's lifetime.
//
//sigo:lifetime m, m disjoint
func (m MutSlice[T]) SplitAt(i int) (MutSlice[T], MutSlice[T]) {
	if i < 0 || i > len(m.data) {
		panic("mem.MutSlice.SplitAt: index out of range")
	}
	n := len(m.data)
	return MutSlice[T]{data: m.data[:i:i]}, MutSlice[T]{data: m.data[i:n:n]}
}

// --------------------------------------------------------------------------
// Borrow constructors & swap helpers
// --------------------------------------------------------------------------

// Borrow creates a shared read-only borrow of *p. When p is &x or &x.Field,
// the compiler anchors the loan to x (preserving the struct field path).
//
//sigo:inline
//sigo:lifetime p
func Borrow[T any](p *T) Ref[T] {
	return Ref[T]{ptr: p}
}

// BorrowMut creates an exclusive mutable borrow of *p. When p is &x or
// &x.Field, the compiler anchors the loan to x (preserving the struct field
// path).
//
//sigo:inline
//sigo:lifetime p
func BorrowMut[T any](p *T) Mut[T] {
	return Mut[T]{ptr: p}
}

// BorrowSlice creates a shared read-only slice borrow over s (capacity-clamped
// to len(s)).
//
//sigo:inline
//sigo:lifetime s
func BorrowSlice[T any](s []T) RefSlice[T] {
	n := len(s)
	return RefSlice[T]{data: s[:n:n]}
}

// BorrowSliceMut creates an exclusive mutable slice borrow over s
// (capacity-clamped to len(s)).
//
//sigo:inline
//sigo:lifetime s
func BorrowSliceMut[T any](s []T) MutSlice[T] {
	n := len(s)
	return MutSlice[T]{data: s[:n:n]}
}

// Replace moves the current value out of dst, stores v in its place, and
// returns the previous value (analogous to Rust's std::mem::replace).
//
//sigo:inline
func Replace[T any](dst Mut[T], v T) T {
	old := *dst.ptr
	*dst.ptr = v
	return old
}

// CopySlice copies elements from src into dst and returns the number copied.
//
//sigo:inline
func CopySlice[T any](dst MutSlice[T], src RefSlice[T]) int {
	return copy(dst.data, src.data)
}

// ClearSlice zeroes all elements of dst.
//
//sigo:inline
func ClearSlice[T any](dst MutSlice[T]) {
	clear(dst.data)
}

// --------------------------------------------------------------------------
// Owner borrow methods on Box[T] and Slice[T]
// --------------------------------------------------------------------------

// Ref returns a shared read-only borrow of the value owned by b.
//
//sigo:inline
//sigo:ro
//sigo:lifetime b
func (b *Box[T]) Ref() Ref[T] {
	return Ref[T]{ptr: b.ptr}
}

// Mut returns an exclusive mutable borrow of the value owned by b.
//
//sigo:inline
//sigo:mut
//sigo:lifetime b
func (b *Box[T]) Mut() Mut[T] {
	return Mut[T]{ptr: b.ptr}
}

// Ref returns a shared read-only slice borrow of s's active elements.
//
//sigo:inline
//sigo:ro
//sigo:lifetime s
func (s *Slice[T]) Ref() RefSlice[T] {
	n := len(s.data)
	return RefSlice[T]{data: s.data[:n:n]}
}

// Mut returns an exclusive mutable slice borrow of s's active elements.
//
//sigo:inline
//sigo:mut
//sigo:lifetime s
func (s *Slice[T]) Mut() MutSlice[T] {
	n := len(s.data)
	return MutSlice[T]{data: s.data[:n:n]}
}

// --------------------------------------------------------------------------
// Trusted raw bridges (only callable from //sigo:trusted packages/functions)
// --------------------------------------------------------------------------

// UnsafeRawPtr extracts the raw pointer from a shared borrow for FFI/DMA
// bridges inside //sigo:trusted code.
//
//sigo:trusted
func UnsafeRawPtr[T any](r Ref[T]) *T {
	return r.ptr
}

// UnsafeRawMutPtr extracts the raw pointer from a mutable borrow for FFI/DMA
// bridges inside //sigo:trusted code.
//
//sigo:trusted
func UnsafeRawMutPtr[T any](m Mut[T]) *T {
	return m.ptr
}

// UnsafeRawSlice extracts the raw Go slice header from a shared slice borrow
// inside //sigo:trusted code.
//
//sigo:trusted
func UnsafeRawSlice[T any](r RefSlice[T]) []T {
	return r.data
}

// UnsafeRawMutSlice extracts the raw Go slice header from a mutable slice
// borrow inside //sigo:trusted code.
//
//sigo:trusted
func UnsafeRawMutSlice[T any](m MutSlice[T]) []T {
	return m.data
}

// UnsafeRawSlicePtr returns the backing element pointer of r (or nil if empty)
// for DMA/C bridges inside //sigo:trusted code.
//
//sigo:trusted
func UnsafeRawSlicePtr[T any](r RefSlice[T]) *T {
	return unsafe.SliceData(r.data)
}

// UnsafeRawMutSlicePtr returns the backing element pointer of m (or nil if
// empty) for DMA/C bridges inside //sigo:trusted code.
//
//sigo:trusted
func UnsafeRawMutSlicePtr[T any](m MutSlice[T]) *T {
	return unsafe.SliceData(m.data)
}

// UnsafeFromRawSlice wraps a raw Go slice as a shared RefSlice inside
// //sigo:trusted code.
//
//sigo:trusted
func UnsafeFromRawSlice[T any](s []T) RefSlice[T] {
	n := len(s)
	return RefSlice[T]{data: s[:n:n]}
}

// UnsafeFromRawMutSlice wraps a raw Go slice as a mutable MutSlice inside
// //sigo:trusted code.
//
//sigo:trusted
func UnsafeFromRawMutSlice[T any](s []T) MutSlice[T] {
	n := len(s)
	return MutSlice[T]{data: s[:n:n]}
}
