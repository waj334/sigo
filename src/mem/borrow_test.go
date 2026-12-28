package mem_test

import (
	"mem"
	"testing"
)

type borrowPair struct {
	Left  uint32
	Right uint32
}

type namedRef mem.Ref[borrowPair]
type namedMut mem.Mut[borrowPair]

func (r namedRef) Sum() uint32 {
	p := mem.Ref[borrowPair](r).Ptr()
	return p.Left + p.Right
}

func (m namedMut) AddLeft(v uint32) {
	mem.Mut[borrowPair](m).Ptr().Left += v
}

func TestBorrowBoxAndStackLocals(t *testing.T) {
	// Box Ref and Mut
	b := mem.New[borrowPair]()
	defer b.Free()

	m := b.Mut()
	if m.IsNil() {
		t.Fatal("Box.Mut returned nil")
	}
	m.Set(borrowPair{Left: 10, Right: 20})
	if m.Load().Left != 10 || m.Ptr().Right != 20 {
		t.Fatal("Mut Set/Load/Ptr mismatch")
	}
	m2 := m.Reborrow()
	m2.Ptr().Right = 25

	r := m.Ref()
	if r.IsNil() || r.Load().Right != 25 {
		t.Fatal("Mut.Ref downgrade mismatch")
	}

	// Box shared borrow
	r1 := b.Ref()
	r2 := r1
	if r1.Ptr().Left != 10 || r2.Ptr().Right != 25 {
		t.Fatal("Box.Ref mismatch")
	}

	// Stack local borrows + field borrows
	local := borrowPair{Left: 1, Right: 2}
	lm := mem.BorrowMut(&local)
	lm.Ptr().Left = 7
	lr := mem.Borrow(&local)
	if lr.Load().Left != 7 || lr.Ptr().Right != 2 {
		t.Fatal("stack Borrow/BorrowMut mismatch")
	}

	leftRef := mem.Borrow(&local.Left)
	rightMut := mem.BorrowMut(&local.Right)
	rightMut.Set(99)
	if leftRef.Load() != 7 || local.Right != 99 {
		t.Fatal("field Borrow/BorrowMut mismatch")
	}

	// Replace
	prev := mem.Replace(mem.BorrowMut(&local), borrowPair{Left: 100, Right: 200})
	if prev.Left != 7 || prev.Right != 99 {
		t.Fatalf("Replace returned wrong old value: %+v", prev)
	}
	if local.Left != 100 || local.Right != 200 {
		t.Fatalf("Replace did not store new value: %+v", local)
	}

	// Named borrow wrapper types
	nm := namedMut(mem.BorrowMut(&local))
	nm.AddLeft(5)
	nr := namedRef(mem.Borrow(&local))
	if nr.Sum() != 305 {
		t.Fatalf("namedRef.Sum = %d, want 305", nr.Sum())
	}
}

func TestBorrowSlicesAndSplitAt(t *testing.T) {
	s := mem.MakeSlice[uint32](0, 8)
	defer s.Free()
	s.Append(1, 2, 3, 4, 5, 6)

	rs := s.Ref()
	if rs.IsNil() || rs.Len() != 6 || rs.At(2) != 3 {
		t.Fatal("Slice.Ref mismatch")
	}
	if rs.BorrowAt(4).Load() != 5 {
		t.Fatal("RefSlice.BorrowAt mismatch")
	}
	sub := rs.Sub(1, 4)
	if sub.Len() != 3 || sub.At(0) != 2 || sub.At(2) != 4 {
		t.Fatal("RefSlice.Sub mismatch")
	}

	ms := s.Mut()
	if ms.IsNil() || ms.Len() != 6 {
		t.Fatal("Slice.Mut mismatch")
	}
	ms.Set(0, 10)
	ms.BorrowAt(1).Set(20)

	left, right := ms.SplitAt(3)
	if left.Len() != 3 || right.Len() != 3 {
		t.Fatalf("SplitAt lens = (%d, %d), want (3, 3)", left.Len(), right.Len())
	}
	left.Set(2, 30)
	right.Set(0, 40)
	rightSub := right.Sub(1, 3)
	rightSub.Set(0, 50)
	rightSub.Set(1, 60)

	re := ms.Reborrow()
	reRef := re.Ref()
	want := []uint32{10, 20, 30, 40, 50, 60}
	for i, w := range want {
		if reRef.At(i) != w {
			t.Fatalf("idx %d = %d, want %d", i, reRef.At(i), w)
		}
	}

	// BorrowSlice / BorrowSliceMut on regular Go slices
	raw := []byte{1, 2, 3, 4}
	rb := mem.BorrowSlice(raw)
	if rb.Len() != 4 || rb.At(3) != 4 {
		t.Fatal("BorrowSlice mismatch")
	}
	mb := mem.BorrowSliceMut(raw)
	mb.Set(0, 9)
	if raw[0] != 9 {
		t.Fatal("BorrowSliceMut did not write through")
	}

	// Nil preservation
	var nilSlice []byte
	if !mem.BorrowSlice(nilSlice).IsNil() || !mem.BorrowSliceMut(nilSlice).IsNil() {
		t.Fatal("BorrowSlice on nil should preserve IsNil")
	}
}

func TestUnsafeRawBridges(t *testing.T) {
	v := uint32(42)
	r := mem.Borrow(&v)
	if mem.UnsafeRawPtr(r) != &v {
		t.Fatal("UnsafeRawPtr mismatch")
	}
	m := mem.BorrowMut(&v)
	*mem.UnsafeRawMutPtr(m) = 77
	if v != 77 {
		t.Fatal("UnsafeRawMutPtr write mismatch")
	}

	raw := []uint16{3, 4, 5}
	rs := mem.UnsafeFromRawSlice(raw)
	if len(mem.UnsafeRawSlice(rs)) != 3 || mem.UnsafeRawSlicePtr(rs) != &raw[0] {
		t.Fatal("UnsafeRawSlice / UnsafeRawSlicePtr mismatch")
	}
	ms := mem.UnsafeFromRawMutSlice(raw)
	mem.UnsafeRawMutSlice(ms)[1] = 99
	if raw[1] != 99 || mem.UnsafeRawMutSlicePtr(ms) != &raw[0] {
		t.Fatal("UnsafeRawMutSlice / UnsafeRawMutSlicePtr mismatch")
	}
}
