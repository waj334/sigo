package runtime_test

import "testing"

type (
	arr33   [33]byte
	arr64   [64]byte
	arr1025 [1025]byte
)

// unalignedPair places large [N]byte arrays at non-word-aligned offsets (+1, +2, +3)
// so tests exercise prologue alignment, word-wide body, and byte tail paths.
type unalignedPair struct {
	pad1 byte
	a1   arr1025
	pad2 [2]byte
	b1   arr1025
	pad3 byte
	a3   arr33
	b3   arr33
	z64  arr64
}

func TestLargeArrayEqualityAndZeroCheck(t *testing.T) {
	var u unalignedPair

	// All-zero checks on aligned and unaligned arrays.
	if !(u.a1 == arr1025{}) || !(u.b1 == arr1025{}) || !(u.a3 == arr33{}) || !(u.z64 == arr64{}) {
		t.Fatal("fresh zero arrays must equal zero literal")
	}
	if !(u.a1 == u.b1) || !(u.a3 == u.b3) {
		t.Fatal("identical zero arrays must compare equal")
	}

	// Single non-zero byte at start, prologue boundary, word middle, and final byte.
	for _, pos := range []int{0, 1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 512, 1023, 1024} {
		u.a1[pos] = 0x5a
		if u.a1 == (arr1025{}) {
			t.Fatalf("arr1025 with non-zero byte at %d compared equal to zero", pos)
		}
		if u.a1 == u.b1 {
			t.Fatalf("arr1025 differing at %d compared equal", pos)
		}
		u.b1[pos] = 0x5a
		if !(u.a1 == u.b1) {
			t.Fatalf("arr1025 equal with byte at %d compared unequal", pos)
		}
		u.a1[pos] = 0
		u.b1[pos] = 0
	}

	// Small-ish odd-length array (33 bytes = 2x 16B unrolled + 1B tail) at odd offsets.
	for _, pos := range []int{0, 1, 3, 4, 15, 16, 31, 32} {
		u.a3[pos] = 0x7f
		if u.a3 == (arr33{}) {
			t.Fatalf("arr33 with non-zero byte at %d compared equal to zero", pos)
		}
		if u.a3 == u.b3 {
			t.Fatalf("arr33 differing at %d compared equal", pos)
		}
		u.b3[pos] = 0x7f
		if !(u.a3 == u.b3) {
			t.Fatalf("arr33 equal with byte at %d compared unequal", pos)
		}
		u.a3[pos] = 0
		u.b3[pos] = 0
	}

	// Full populated arrays differing only at final byte.
	for i := range u.a1 {
		v := byte(i*17 + 3)
		u.a1[i] = v
		u.b1[i] = v
	}
	if !(u.a1 == u.b1) {
		t.Fatal("populated identical arr1025 compared unequal")
	}
	u.b1[len(u.b1)-1] ^= 1
	if u.a1 == u.b1 {
		t.Fatal("populated arr1025 differing at final byte compared equal")
	}
}
