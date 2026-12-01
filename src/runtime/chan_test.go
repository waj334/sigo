package runtime_test

import (
	"reflect"
	"runtime"
	"testing"
)

type payload64 struct {
	a uint64
	b float64
	c [3]uint32
}

func TestChanZeroAllocAndSemantics(t *testing.T) {
	// 1. Buffered send, receive, discard, comma-ok, and select hot-path zero-alloc check.
	ch := make(chan payload64, 4)
	empty := make(chan struct{}, 2)
	unbuf := make(chan uint64)

	go func() {
		for i := uint64(0); i < 50; i++ {
			unbuf <- i*7 + 3
		}
		close(unbuf)
	}()

	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)

	var sum uint64
	for i := uint64(0); i < 200; i++ {
		select {
		case ch <- payload64{a: i, b: float64(i) * 1.5, c: [3]uint32{1, 2, uint32(i)}}:
		default:
			t.Fatal("unexpected full buffered channel")
		}

		empty <- struct{}{}
		<-empty

		select {
		case v, ok := <-ch:
			if !ok || v.a != i || v.c[2] != uint32(i) {
				t.Fatalf("mismatch at %d: %+v ok=%v", i, v, ok)
			}
			sum += v.a
		default:
			t.Fatal("unexpected empty buffered channel")
		}
	}

	// Drain unbuffered via select + direct recv + range.
	var unbufCount uint64
	for unbufCount < 25 {
		select {
		case v, ok := <-unbuf:
			if !ok {
				t.Fatal("premature close")
			}
			if v != unbufCount*7+3 {
				t.Fatalf("unbuf mismatch: got %d want %d", v, unbufCount*7+3)
			}
			unbufCount++
		}
	}
	for v := range unbuf {
		if v != unbufCount*7+3 {
			t.Fatalf("range mismatch: got %d want %d", v, unbufCount*7+3)
		}
		unbufCount++
	}
	if unbufCount != 50 {
		t.Fatalf("expected 50 unbuf items, got %d", unbufCount)
	}

	// Closed channel receive must yield zero value and ok=false without allocating.
	ch <- payload64{a: 99, b: 4.5, c: [3]uint32{7, 8, 9}}
	<-ch // discard non-zero-sized element
	close(ch)
	zv, ok := <-ch
	if ok || zv != (payload64{}) {
		t.Fatalf("closed recv expected zero value and ok=false, got %+v ok=%v", zv, ok)
	}

	runtime.ReadMemStats(&after)
	if after.TotalAlloc != before.TotalAlloc {
		t.Fatalf("expected 0 bytes allocated on chan/select/range hot path, got %d bytes (before=%d after=%d)",
			after.TotalAlloc-before.TotalAlloc, before.TotalAlloc, after.TotalAlloc)
	}

	// 2. Verify reflect channel operations still work cleanly.
	rch := make(chan int, 2)
	rv := reflect.ValueOf(rch)
	if v, ok := rv.TryRecv(); v.IsValid() || ok {
		t.Fatalf("expected empty TryRecv to block-fail, got valid=%v ok=%v", v.IsValid(), ok)
	}
	rv.Send(reflect.ValueOf(42))
	gotV, ok := rv.Recv()
	if !ok || gotV.Int() != 42 {
		t.Fatalf("reflect Recv mismatch: got %v ok=%v", gotV, ok)
	}
	rv.Close()
	gotClosed, ok := rv.Recv()
	if ok || gotClosed.Int() != 0 {
		t.Fatalf("reflect closed Recv mismatch: got %v ok=%v", gotClosed, ok)
	}
}
