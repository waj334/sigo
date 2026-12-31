package cgo_test

import (
	"runtime/cgo"
	"testing"
	"unsafe"
)

func TestHandleLifecycle(t *testing.T) {
	type payload struct {
		id   int
		name string
	}
	orig := &payload{id: 42, name: "sensor"}
	h := cgo.NewHandle(orig)
	if h == 0 {
		t.Fatal("expected non-zero handle")
	}
	got, ok := h.Value().(*payload)
	if !ok || got != orig || got.id != 42 || got.name != "sensor" {
		t.Fatalf("handle Value mismatch: %+v", got)
	}
	h.Delete()

	// Accessing a deleted handle must panic.
	var panicked bool
	func() {
		defer func() {
			if recover() != nil {
				panicked = true
			}
		}()
		_ = h.Value()
	}()
	if !panicked {
		t.Fatal("expected panic on deleted Handle.Value()")
	}

	// Deleting a zero handle must panic.
	panicked = false
	func() {
		defer func() {
			if recover() != nil {
				panicked = true
			}
		}()
		cgo.Handle(0).Delete()
	}()
	if !panicked {
		t.Fatal("expected panic on zero Handle.Delete()")
	}
}

func TestCStringAndCBytesRoundTrip(t *testing.T) {
	cs := cgo.CString("hello sigo")
	if cs == nil {
		t.Fatal("CString returned nil")
	}
	defer cgo.Free(unsafe.Pointer(cs))

	if got := cgo.GoString(cs); got != "hello sigo" {
		t.Fatalf("GoString = %q, want %q", got, "hello sigo")
	}
	if got := cgo.GoStringN(cs, 5); got != "hello" {
		t.Fatalf("GoStringN = %q, want %q", got, "hello")
	}

	raw := []byte{1, 2, 3, 4, 5}
	cp := cgo.CBytes(raw)
	if cp == nil {
		t.Fatal("CBytes returned nil")
	}
	defer cgo.Free(cp)

	back := cgo.GoBytes(cp, int32(len(raw)))
	if len(back) != len(raw) {
		t.Fatalf("GoBytes len = %d, want %d", len(back), len(raw))
	}
	for i := range raw {
		if back[i] != raw[i] {
			t.Fatalf("GoBytes[%d] = %d, want %d", i, back[i], raw[i])
		}
	}
}
