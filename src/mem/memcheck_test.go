//go:build memcheck

package mem_test

import (
	"mem"
	"testing"
	"unsafe"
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

	// Double-free via aliased Box copy is caught.
	b1 := mem.New[uint64]()
	b2 := b1
	b1.Set(0x1122334455667788)
	b1.Free()
	mustPanic(t, "double free aliased Box", func() {
		b2.Free()
	})

	// Double-free via aliased Slice copy is caught.
	s1 := mem.MakeSlice[byte](16, 16)
	s2 := s1
	s1.Free()
	mustPanic(t, "double free aliased Slice", func() {
		s2.Free()
	})

	// FreeBytes catches freeing GC pointer, GC slice, and interior pointer.
	gcPtr := new(uint64)
	*gcPtr = 42
	mustPanic(t, "FreeBytes on GC pointer", func() {
		mem.FreeBytes(unsafe.Pointer(gcPtr))
	})

	gcSlice := make([]byte, 32)
	mustPanic(t, "FreeBytes on GC slice data", func() {
		mem.FreeBytes(unsafe.Pointer(unsafe.SliceData(gcSlice)))
	})

	raw := mem.AllocBytes(32, 8)
	mustPanic(t, "FreeBytes on interior pointer", func() {
		mem.FreeBytes(unsafe.Add(raw, 4))
	})
	mem.FreeBytes(raw)

	after := mem.MemCheckStats()
	if after.LiveAllocs != before.LiveAllocs || after.LiveBytes != before.LiveBytes {
		t.Fatalf("leak detected: before=%+v after=%+v", before, after)
	}
}

func TestMemCheckPoisonOnFree(t *testing.T) {
	b := mem.New[[8]byte]()
	p := b.Get()
	for i := range p {
		p[i] = 0xAA
	}
	b.Free()
	// Saved borrowed pointer should observe 0xDE poison bytes after Free.
	if p[0] != 0xDE && p[7] != 0xDE {
		t.Fatalf("expected 0xDE poison byte after Box.Free, got %x ... %x", p[0], p[7])
	}

	s := mem.MakeSlice[byte](16, 16)
	view := s.View()
	for i := range view {
		view[i] = 0x55
	}
	s.Free()
	if view[0] != 0xDE && view[15] != 0xDE {
		t.Fatalf("expected 0xDE poison byte after Slice.Free, got %x ... %x", view[0], view[15])
	}
}
