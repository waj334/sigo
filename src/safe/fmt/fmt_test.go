//sigo:safe
package fmt_test

import (
	"mem"
	sbytes "safe/bytes"
	"safe/errors"
	sfmt "safe/fmt"
	sio "safe/io"
	"testing"
)

func TestTypedZeroAllocFmt(t *testing.T) {
	var buf [64]byte
	n, err := sfmt.FormatInto(mem.BorrowSliceMut(buf[:]), func(w *sfmt.Writer[*sio.SliceWriter]) {
		w.Str("id=").Uint(7).Str(" temp=").Float(23.5, 1).Str(" reg=0x").HexPad(0xab, 4).Str(" ok=").Bool(true)
	})
	if err.Failed() {
		t.Fatalf("FormatInto failed: %s", err.Error())
	}
	want := sbytes.FromString("id=7 temp=23.5 reg=0x00ab ok=true")
	if !sbytes.Equal(mem.BorrowSlice(buf[:n]), want) {
		t.Fatalf("FormatInto output mismatch (len=%d)", n)
	}

	// Short buffer sticky error
	var tiny [4]byte
	_, tinyErr := sfmt.FormatInto(mem.BorrowSliceMut(tiny[:]), func(w *sfmt.Writer[*sio.SliceWriter]) {
		w.Str("overflow").Int(999)
	})
	if !tinyErr.Is(errors.ErrShortBuffer) {
		t.Fatalf("expected ErrShortBuffer, got %s", tinyErr.Error())
	}
}
