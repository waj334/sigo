//sigo:safe
package io_test

import (
	"mem"
	sbytes "safe/bytes"
	"safe/errors"
	sio "safe/io"
	"testing"
)

func TestSliceReaderWriterAndCopy(t *testing.T) {
	src := sbytes.FromString("hello embedded safe io")
	r := sio.NewSliceReader(src)

	var dstArr [32]byte
	w := sio.NewSliceWriter(mem.BorrowSliceMut(dstArr[:]))

	var scratch [5]byte
	n, err := sio.Copy(&w, &r, mem.BorrowSliceMut(scratch[:]))
	if err.Failed() || n != src.Len() {
		t.Fatalf("Copy = (%d, %s), want (%d, ok)", n, err.Error(), src.Len())
	}
	if !sbytes.Equal(w.Bytes(), src) {
		t.Fatal("copied bytes mismatch")
	}

	// Short buffer detection
	var small [4]byte
	sw := sio.NewSliceWriter(mem.BorrowSliceMut(small[:]))
	nw, werr := sw.Write(src)
	if nw != 4 || !werr.Is(errors.ErrShortBuffer) {
		t.Fatalf("short Write = (%d, %s)", nw, werr.Error())
	}

	// LimitReader + ReadFull
	r.Reset()
	lr := sio.NewLimitReader(&r, 5)
	var head [5]byte
	nr, rerr := sio.ReadFull(&lr, mem.BorrowSliceMut(head[:]))
	if rerr.Failed() || nr != 5 || !sbytes.Equal(mem.BorrowSlice(head[:]), sbytes.FromString("hello")) {
		t.Fatalf("LimitReader ReadFull = (%d, %s)", nr, rerr.Error())
	}
	if _, eofErr := lr.Read(mem.BorrowSliceMut(head[:])); !eofErr.Is(errors.ErrEOF) {
		t.Fatalf("expected EOF, got %s", eofErr.Error())
	}

	// ReadAll into mem.Slice[byte]
	r.Reset()
	out := mem.MakeSlice[byte](0, 8)
	defer out.Free()
	nAll, allErr := sio.ReadAll(&r, &out, mem.BorrowSliceMut(scratch[:]))
	if allErr.Failed() || nAll != src.Len() || !sbytes.Equal(out.Ref(), src) {
		t.Fatalf("ReadAll = (%d, %s)", nAll, allErr.Error())
	}
}
