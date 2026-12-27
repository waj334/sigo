//go:build memcheck

package mem_test

import (
	"mem"
	"testing"
)

func mustPanic(t *testing.T, name string, fn func()) {
	t.Helper()
	panicked := false
	func() {
		defer func() {
			if recover() != nil {
				panicked = true
			}
		}()
		fn()
	}()
	if !panicked {
		t.Fatalf("%s: expected panic under -tags memcheck", name)
	}
}

func TestMemCheckDoubleFreeAndInvalidFree(t *testing.T) {
	before := mem.MemCheckStats()

	p := mem.New[uint64]()
	*p = 0x1122334455667788
	mem.Free(p)

	mustPanic(t, "double free New", func() {
		mem.Free(p)
	})

	gcPtr := new(uint64)
	*gcPtr = 42
	mustPanic(t, "free GC pointer", func() {
		mem.Free(gcPtr)
	})

	gcSlice := make([]byte, 32)
	mustPanic(t, "free GC slice", func() {
		mem.FreeSlice(gcSlice)
	})

	s := mem.MakeSlice[byte](16, 16)
	mustPanic(t, "free interior sub-slice", func() {
		mem.FreeSlice(s[4:])
	})
	mem.FreeSlice(s)

	after := mem.MemCheckStats()
	if after.LiveAllocs != before.LiveAllocs || after.LiveBytes != before.LiveBytes {
		t.Fatalf("leak detected: before=%+v after=%+v", before, after)
	}
}

func TestMemCheckPoisonOnFree(t *testing.T) {
	p := mem.New[[8]byte]()
	for i := range p {
		p[i] = 0xAA
	}
	mem.Free(p)
	// Payload should have been poisoned with 0xDE before cFree.
	if p[0] != 0xDE && p[7] != 0xDE {
		t.Fatalf("expected 0xDE poison byte after Free, got %x ... %x", p[0], p[7])
	}
}
