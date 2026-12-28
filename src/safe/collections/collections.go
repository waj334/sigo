//sigo:safe
package collections

import (
	"mem"
	"safe/errors"
)

// --------------------------------------------------------------------------
// RingBuf[T] — owned fixed-capacity FIFO ring buffer backed by mem.Slice[T]
// --------------------------------------------------------------------------

// RingBuf is an owned circular FIFO queue backed by a manually allocated
// mem.Slice[T] with deterministic //sigo:drop Free().
type RingBuf[T any] struct {
	buf   mem.Slice[T]
	head  int
	count int
}

// MakeRingBuf allocates a RingBuf[T] with fixed capacity cap.
func MakeRingBuf[T any](capacity int) RingBuf[T] {
	if capacity < 0 {
		panic("safe/collections.MakeRingBuf: negative capacity")
	}
	return RingBuf[T]{buf: mem.MakeSlice[T](capacity, capacity)}
}

// Free releases the ring buffer's backing memory.
//
//sigo:drop
func (r *RingBuf[T]) Free() {
	if r == nil {
		return
	}
	r.buf.Free()
	r.head = 0
	r.count = 0
}

// Len returns the number of elements currently queued.
//
//sigo:ro
func (r *RingBuf[T]) Len() int { return r.count }

// Cap returns the maximum capacity of r.
//
//sigo:ro
func (r *RingBuf[T]) Cap() int { return r.buf.Len() }

// IsEmpty reports whether r holds zero elements.
//
//sigo:ro
func (r *RingBuf[T]) IsEmpty() bool { return r.count == 0 }

// IsFull reports whether r is at full capacity.
//
//sigo:ro
func (r *RingBuf[T]) IsFull() bool { return r.count >= r.buf.Len() }

// Push appends v to the back of the queue, returning ErrFull if full.
func (r *RingBuf[T]) Push(v T) errors.Err {
	capacity := r.buf.Len()
	if capacity == 0 || r.count >= capacity {
		return errors.ErrFull
	}
	tail := (r.head + r.count) % capacity
	r.buf.Set(tail, v)
	r.count++
	return errors.OK
}

// Pop removes and returns the front element, or ErrEmpty if empty.
func (r *RingBuf[T]) Pop() (T, errors.Err) {
	var zero T
	if r.count == 0 {
		return zero, errors.ErrEmpty
	}
	v := r.buf.Get(r.head)
	if mem.HasPointers[T]() {
		r.buf.Set(r.head, zero)
	}
	r.head = (r.head + 1) % r.buf.Len()
	r.count--
	return v, errors.OK
}

// Peek returns a copy of the front element without removing it.
//
//sigo:ro
func (r *RingBuf[T]) Peek() (T, errors.Err) {
	var zero T
	if r.count == 0 {
		return zero, errors.ErrEmpty
	}
	return r.buf.Get(r.head), errors.OK
}

// Clear empties r while keeping its allocated storage.
func (r *RingBuf[T]) Clear() {
	if mem.HasPointers[T]() && r.count > 0 {
		var zero T
		capacity := r.buf.Len()
		for i := 0; i < r.count; i++ {
			r.buf.Set((r.head+i)%capacity, zero)
		}
	}
	r.head = 0
	r.count = 0
}

// --------------------------------------------------------------------------
// RingView[T] — zero-allocation FIFO ring over caller-supplied mem.MutSlice[T]
// --------------------------------------------------------------------------

// RingView is a zero-allocation circular FIFO queue backed by a caller-owned
// mem.MutSlice[T] (such as a stack array or static SRAM buffer).
type RingView[T any] struct {
	buf   mem.MutSlice[T]
	head  int
	count int
}

// NewRingView creates a RingView over dst.
//
//sigo:inline
//sigo:lifetime dst
func NewRingView[T any](dst mem.MutSlice[T]) RingView[T] {
	return RingView[T]{buf: dst}
}

//sigo:ro
func (r *RingView[T]) Len() int { return r.count }

//sigo:ro
func (r *RingView[T]) Cap() int { return r.buf.Len() }

//sigo:ro
func (r *RingView[T]) IsEmpty() bool { return r.count == 0 }

//sigo:ro
func (r *RingView[T]) IsFull() bool { return r.count >= r.buf.Len() }

func (r *RingView[T]) Push(v T) errors.Err {
	capacity := r.buf.Len()
	if capacity == 0 || r.count >= capacity {
		return errors.ErrFull
	}
	tail := (r.head + r.count) % capacity
	r.buf.Set(tail, v)
	r.count++
	return errors.OK
}

func (r *RingView[T]) Pop() (T, errors.Err) {
	var zero T
	if r.count == 0 {
		return zero, errors.ErrEmpty
	}
	v := r.buf.At(r.head)
	if mem.HasPointers[T]() {
		r.buf.Set(r.head, zero)
	}
	r.head = (r.head + 1) % r.buf.Len()
	r.count--
	return v, errors.OK
}

//sigo:ro
func (r *RingView[T]) Peek() (T, errors.Err) {
	var zero T
	if r.count == 0 {
		return zero, errors.ErrEmpty
	}
	return r.buf.At(r.head), errors.OK
}

func (r *RingView[T]) Clear() {
	r.head = 0
	r.count = 0
}

// --------------------------------------------------------------------------
// BitSet64 — zero-allocation 64-bit bitset
// --------------------------------------------------------------------------

// BitSet64 stores 64 boolean flags in a single uint64 word.
type BitSet64 uint64

func (b *BitSet64) Set(idx uint) {
	if idx < 64 {
		*b |= 1 << idx
	}
}

func (b *BitSet64) Clear(idx uint) {
	if idx < 64 {
		*b &^= 1 << idx
	}
}

//sigo:ro
func (b *BitSet64) Has(idx uint) bool {
	return idx < 64 && (*b&(1<<idx)) != 0
}

//sigo:ro
func (b *BitSet64) Count() int {
	x := uint64(*b)
	n := 0
	for x != 0 {
		x &= x - 1
		n++
	}
	return n
}

// FirstSet returns the lowest set bit index in [0, 63], or -1 if empty.
//
//sigo:ro
func (b *BitSet64) FirstSet() int {
	x := uint64(*b)
	if x == 0 {
		return -1
	}
	idx := 0
	for (x & 1) == 0 {
		x >>= 1
		idx++
	}
	return idx
}
