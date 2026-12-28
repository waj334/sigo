//sigo:safe
package binary_test

import (
	"mem"
	"safe/binary"
	sbytes "safe/bytes"
	"safe/errors"
	"testing"
)

func TestBinaryCursorRoundtrip(t *testing.T) {
	var raw [32]byte
	w := binary.NewWriter(mem.BorrowSliceMut(raw[:]))
	w.PutU8(0xAA)
	w.PutU16LE(0x1234)
	w.PutU32BE(0xDEADBEEF)
	w.PutU64LE(0x0102030405060708)
	w.PutBytes(sbytes.FromString("SIGO"))
	if w.Err().Failed() || w.Written() != 19 {
		t.Fatalf("Writer failed: written=%d err=%s", w.Written(), w.Err().Error())
	}

	r := binary.NewReader(w.Bytes())
	if r.U8() != 0xAA {
		t.Fatal("U8 mismatch")
	}
	if r.U16LE() != 0x1234 {
		t.Fatal("U16LE mismatch")
	}
	if r.U32BE() != 0xDEADBEEF {
		t.Fatal("U32BE mismatch")
	}
	if r.U64LE() != 0x0102030405060708 {
		t.Fatal("U64LE mismatch")
	}
	tag := r.Take(4)
	if r.Err().Failed() || r.Remaining() != 0 || !sbytes.Equal(tag, sbytes.FromString("SIGO")) {
		t.Fatalf("Take failed: rem=%d err=%s", r.Remaining(), r.Err().Error())
	}

	// Reading past end sets sticky ErrUnexpectedEOF
	_ = r.U8()
	if !r.Err().Is(errors.ErrUnexpectedEOF) {
		t.Fatalf("expected ErrUnexpectedEOF, got %s", r.Err().Error())
	}
}
