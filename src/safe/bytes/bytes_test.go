//sigo:safe
package bytes_test

import (
	"mem"
	sbytes "safe/bytes"
	"testing"
)

func TestBytesOperationsAndSplit(t *testing.T) {
	s := sbytes.FromString("  alpha,beta,gamma  ")
	trimmed := sbytes.TrimSpace(s)
	if !sbytes.Equal(trimmed, sbytes.FromString("alpha,beta,gamma")) {
		t.Fatal("TrimSpace mismatch")
	}
	if !sbytes.HasPrefix(trimmed, sbytes.FromString("alpha")) || !sbytes.HasSuffix(trimmed, sbytes.FromString("gamma")) {
		t.Fatal("HasPrefix/HasSuffix mismatch")
	}
	if sbytes.Count(trimmed, sbytes.FromString(",")) != 2 {
		t.Fatal("Count mismatch")
	}
	if !sbytes.Contains(trimmed, sbytes.FromString("beta")) {
		t.Fatal("Contains mismatch")
	}

	before, after, found := sbytes.Cut(trimmed, sbytes.FromString(","))
	if !found || !sbytes.Equal(before, sbytes.FromString("alpha")) || !sbytes.Equal(after, sbytes.FromString("beta,gamma")) {
		t.Fatal("Cut mismatch")
	}

	it := sbytes.SplitByte(trimmed, ',')
	want := [3]string{"alpha", "beta", "gamma"}
	for i := 0; i < 3; i++ {
		tok, ok := it.Next()
		if !ok || !sbytes.Equal(tok, sbytes.FromString(want[i])) {
			t.Fatalf("split token %d mismatch", i)
		}
	}
	if _, ok := it.Next(); ok {
		t.Fatal("expected SplitIter to finish")
	}

	// Mutable case conversion + Copy
	var buf [5]byte
	sbytes.Copy(mem.BorrowSliceMut(buf[:]), sbytes.FromString("HeLLo"))
	sbytes.ToLowerASCII(mem.BorrowSliceMut(buf[:]))
	if !sbytes.Equal(mem.BorrowSlice(buf[:]), sbytes.FromString("hello")) {
		t.Fatal("ToLowerASCII mismatch")
	}
	sbytes.ToUpperASCII(mem.BorrowSliceMut(buf[:]))
	if !sbytes.Equal(mem.BorrowSlice(buf[:]), sbytes.FromString("HELLO")) {
		t.Fatal("ToUpperASCII mismatch")
	}
}

func TestBufferOwnedAndAutoDrop(t *testing.T) {
	before := mem.MemCheckStats()
	runBuffer := func() int {
		b := sbytes.NewBuffer(16)
		_, _ = b.WriteString("key=")
		_ = b.WriteByte('7')
		n := b.Len()
		b.Free()
		return n
	}
	if runBuffer() != 5 {
		t.Fatal("Buffer len mismatch")
	}
	after := mem.MemCheckStats()
	if after.LiveAllocs != before.LiveAllocs {
		t.Fatalf("Buffer leaked: %d -> %d", before.LiveAllocs, after.LiveAllocs)
	}
}
