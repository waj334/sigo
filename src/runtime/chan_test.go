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

func TestChanSelectAtomicSemantics(t *testing.T) {
	// 1. Multi-case non-blocking select (buffered send/recv + default when full/empty).
	a := make(chan int, 2)
	b := make(chan int, 2)

	// Empty channels -> default must run.
	select {
	case <-a:
		t.Fatal("unexpected recv from empty a")
	case <-b:
		t.Fatal("unexpected recv from empty b")
	default:
	}

	// Fill a, verify full a falls back to b, then both full hits default.
	a <- 10
	a <- 20
	select {
	case a <- 30:
		t.Fatal("unexpected send to full a")
	case b <- 30:
	default:
		t.Fatal("unexpected default when b has room")
	}
	b <- 40
	select {
	case a <- 50:
		t.Fatal("unexpected send to full a")
	case b <- 50:
		t.Fatal("unexpected send to full b")
	default:
	}

	// Drain via multi-case non-blocking select with 2-value receive.
	sum := 0
	for i := 0; i < 4; i++ {
		select {
		case v, ok := <-a:
			if !ok {
				t.Fatal("unexpected closed a")
			}
			sum += v
		case v, ok := <-b:
			if !ok {
				t.Fatal("unexpected closed b")
			}
			sum += v
		default:
			t.Fatalf("unexpected default at drain %d", i)
		}
	}
	if sum != 100 {
		t.Fatalf("expected sum 100, got %d", sum)
	}

	// 2. Blocking select receive on closed channel yields zero value and ok=false.
	cl := make(chan payload64)
	never := make(chan int)
	go func() {
		close(cl)
	}()
	select {
	case v, ok := <-cl:
		if ok || v != (payload64{}) {
			t.Fatalf("blocking select closed recv: got %+v ok=%v", v, ok)
		}
	case <-never:
		t.Fatal("unexpected recv from never")
	}

	// 3. Blocking select send woken by close(ch) must panic with send on closed.
	sclosed := make(chan int)
	go func() {
		close(sclosed)
	}()
	panicked := false
	func() {
		defer func() {
			if r := recover(); r != nil {
				panicked = true
			}
		}()
		select {
		case sclosed <- 123:
		case <-never:
		}
	}()
	if !panicked {
		t.Fatal("expected blocking select send on closed channel to panic")
	}

	// 4. Same channel in multiple select cases (send+send and send+recv).
	same := make(chan int, 1)
	select {
	case same <- 1:
	case same <- 2:
	}
	gotSame := <-same
	if gotSame != 1 && gotSame != 2 {
		t.Fatalf("unexpected same-channel value: %d", gotSame)
	}

	// 5. Ignored receive `case <-ch:` with unbuffered blocking select.
	sig := make(chan payload64)
	done := make(chan struct{})
	go func() {
		sig <- payload64{a: 777, b: 3.25, c: [3]uint32{9, 8, 7}}
		close(done)
	}()
	select {
	case <-sig:
	case <-never:
		t.Fatal("unexpected never")
	}
	<-done

	// 6. Pointer sent via select must escape to heap cleanly (not dangle on stack).
	ptrCh := make(chan *int, 1)
	sendLocalPtr := func(val int) {
		local := val
		select {
		case ptrCh <- &local:
		default:
			t.Fatal("unexpected default on buffered ptrCh")
		}
	}
	sendLocalPtr(0x13572468)
	// Clobber stack with another call before dereferencing received pointer.
	var clobber [32]int
	for i := range clobber {
		clobber[i] = i * 17
	}
	gotPtr := <-ptrCh
	if *gotPtr != 0x13572468 {
		t.Fatalf("escaped pointer corrupted: got 0x%x want 0x13572468 (clobber=%d)", *gotPtr, clobber[31])
	}
}
