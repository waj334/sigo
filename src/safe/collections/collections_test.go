//sigo:safe
package collections_test

import (
	"mem"
	"safe/collections"
	"safe/errors"
	"testing"
)

func TestRingBufRingViewAndBitSet(t *testing.T) {
	before := mem.MemCheckStats()

	// Owned RingBuf (with wrap-around and auto/explicit Free)
	rb := collections.MakeRingBuf[uint32](3)
	if rb.Push(1).Failed() || rb.Push(2).Failed() || rb.Push(3).Failed() {
		t.Fatal("RingBuf initial pushes failed")
	}
	if !rb.IsFull() || !rb.Push(4).Is(errors.ErrFull) {
		t.Fatal("RingBuf should report ErrFull")
	}
	v1, e1 := rb.Pop()
	if e1.Failed() || v1 != 1 {
		t.Fatal("RingBuf Pop 1 failed")
	}
	if rb.Push(4).Failed() {
		t.Fatal("RingBuf wrap-around Push failed")
	}
	for _, want := range []uint32{2, 3, 4} {
		v, err := rb.Pop()
		if err.Failed() || v != want {
			t.Fatalf("Pop = (%d, %s), want %d", v, err.Error(), want)
		}
	}
	if _, emptyErr := rb.Pop(); !emptyErr.Is(errors.ErrEmpty) {
		t.Fatal("expected ErrEmpty")
	}
	rb.Free()

	after := mem.MemCheckStats()
	if after.LiveAllocs != before.LiveAllocs {
		t.Fatalf("RingBuf leaked: %d -> %d", before.LiveAllocs, after.LiveAllocs)
	}

	// Zero-allocation stack-backed RingView
	var backing [4]uint16
	rv := collections.NewRingView(mem.BorrowSliceMut(backing[:]))
	_ = rv.Push(10)
	_ = rv.Push(20)
	pk, _ := rv.Peek()
	if pk != 10 || rv.Len() != 2 {
		t.Fatal("RingView Peek/Len mismatch")
	}
	p1, _ := rv.Pop()
	p2, _ := rv.Pop()
	if p1 != 10 || p2 != 20 || !rv.IsEmpty() {
		t.Fatal("RingView Pop mismatch")
	}

	// BitSet64
	var bs collections.BitSet64
	if bs.FirstSet() != -1 || bs.Count() != 0 {
		t.Fatal("empty BitSet64 mismatch")
	}
	bs.Set(5)
	bs.Set(42)
	if !bs.Has(5) || !bs.Has(42) || bs.Has(6) || bs.Count() != 2 || bs.FirstSet() != 5 {
		t.Fatal("BitSet64 Set/Has/Count/FirstSet mismatch")
	}
	bs.Clear(5)
	if bs.FirstSet() != 42 || bs.Count() != 1 {
		t.Fatal("BitSet64 Clear mismatch")
	}
}
