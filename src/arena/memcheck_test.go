//go:build memcheck

package arena_test

import (
	"arena"
	"errors"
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

func TestArenaMemCheckEscapeAuditor(t *testing.T) {
	before := arena.Stats()

	var buf [4096]byte
	a := arena.FromBuffer(buf[:])

	// 1. Returning uncloned string escapes arena.
	mustPanic(t, "uncloned string", func() {
		_ = arena.Run1(a, func() string {
			return string([]byte("leaked-string"))
		})
	})
	a.Reset()

	// 2. Returning struct containing uncloned string escapes arena.
	type msg struct {
		ID   int
		Text string
	}
	mustPanic(t, "uncloned struct string field", func() {
		_ = arena.Run1(a, func() msg {
			return msg{ID: 1, Text: string([]byte("leaked-field"))}
		})
	})
	a.Reset()

	// 3. Returning uncloned slice escapes arena.
	mustPanic(t, "uncloned slice", func() {
		_ = arena.Run1(a, func() []int {
			s := make([]int, 4)
			s[0] = 7
			return s
		})
	})
	a.Reset()

	// 4. Returning uncloned pointer escapes arena.
	mustPanic(t, "uncloned pointer", func() {
		_ = arena.Run1(a, func() *int {
			x := new(int)
			*x = 99
			return x
		})
	})
	a.Reset()

	// 5. Returning arena-allocated error interface escapes arena.
	mustPanic(t, "uncloned error interface", func() {
		_, _ = arena.Run2(a, func() (int, error) {
			return 0, errors.New(string([]byte("arena-err")))
		})
	})
	a.Reset()

	// 6. Cloned values and static sentinel error pass audit cleanly.
	staticErr := errors.New("static-sentinel")
	s, sl, err := arena.Run3(a, func() (string, []int, error) {
		tmp := make([]int, 2)
		tmp[0], tmp[1] = 3, 4
		return arena.CloneString(string([]byte("safe"))), arena.CloneSlice(tmp), staticErr
	})
	if s != "safe" || len(sl) != 2 || err != staticErr {
		t.Fatalf("unexpected cloned results: %q %v %v", s, sl, err)
	}

	// 7. Slab poisoning with 0xDE on Reset().
	var escapedByte *byte
	arena.Run(a, func() {
		b := make([]byte, 16)
		b[0] = 0x55
		escapedByte = &b[0]
	})
	a.Reset()
	if *escapedByte != 0xDE {
		t.Fatalf("expected 0xDE poison after Reset, got 0x%02x", *escapedByte)
	}

	a.Free()
	mustPanic(t, "double free arena", func() {
		a.Free()
	})

	after := arena.Stats()
	if after.LiveArenas != before.LiveArenas {
		t.Fatalf("arena leak: before=%+v after=%+v", before, after)
	}
}
