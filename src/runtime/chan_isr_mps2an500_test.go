//go:build mps2an500

package runtime_test

import (
	"runtime"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"
	"volatile"
)

const (
	nvicISER0 = 0xE000E100
	nvicICER0 = 0xE000E180
	nvicISPR0 = 0xE000E200
)

var (
	isrMode       uint32
	isrInIRQ      uint32
	isrNextVal    uint32
	isrDropped    uint32
	isrRecvSum    uint32
	isrSingleCh   chan uint32
	isrMultiSendA chan uint32
	isrMultiRecvB chan uint32
)

//sigo:interrupt Uartrx0Handler
func testChanSelectISR() {
	if runtime.InInterrupt() {
		atomic.AddUint32(&isrInIRQ, 1)
	}
	switch atomic.LoadUint32(&isrMode) {
	case 1:
		v := atomic.AddUint32(&isrNextVal, 1)
		select {
		case isrSingleCh <- v:
		default:
			atomic.AddUint32(&isrDropped, 1)
		}
	case 2:
		v := atomic.AddUint32(&isrNextVal, 1)
		select {
		case got := <-isrMultiRecvB:
			atomic.AddUint32(&isrRecvSum, got)
		case isrMultiSendA <- v:
		default:
			atomic.AddUint32(&isrDropped, 1)
		}
	}
}

func triggerTestIRQ0() {
	volatile.StoreUint32((*uint32)(unsafe.Pointer(uintptr(nvicISPR0))), 1)
}

func TestChanSelectFromHardwareISR(t *testing.T) {
	// Enable IRQ 0 (Uartrx0Handler) in NVIC.
	volatile.StoreUint32((*uint32)(unsafe.Pointer(uintptr(nvicISER0))), 1)
	defer func() {
		volatile.StoreUint32((*uint32)(unsafe.Pointer(uintptr(nvicICER0))), 1)
	}()

	// 1. Buffered 1-case select send from ISR: 3 fit, 2 drop into default.
	buf := make(chan uint32, 3)
	isrSingleCh = buf
	atomic.StoreUint32(&isrInIRQ, 0)
	atomic.StoreUint32(&isrNextVal, 0)
	atomic.StoreUint32(&isrDropped, 0)
	atomic.StoreUint32(&isrMode, 1)

	for i := 0; i < 5; i++ {
		triggerTestIRQ0()
	}

	if got := atomic.LoadUint32(&isrInIRQ); got != 5 {
		t.Fatalf("expected 5 hardware ISR entries, got %d", got)
	}
	if got := atomic.LoadUint32(&isrDropped); got != 2 {
		t.Fatalf("expected 2 dropped sends when buffer full, got %d", got)
	}
	for want := uint32(1); want <= 3; want++ {
		select {
		case got := <-buf:
			if got != want {
				t.Fatalf("buffered ISR value mismatch: got %d want %d", got, want)
			}
		default:
			t.Fatalf("missing buffered ISR item %d", want)
		}
	}

	// 2. Unbuffered 1-case select from ISR waking a parked goroutine.
	unbuf := make(chan uint32)
	isrSingleCh = unbuf
	atomic.StoreUint32(&isrNextVal, 100)
	atomic.StoreUint32(&isrDropped, 0)

	// With no waiter parked yet, ISR must take default cleanly.
	triggerTestIRQ0()
	if got := atomic.LoadUint32(&isrDropped); got != 1 {
		t.Fatalf("expected 1 drop with no unbuffered waiter, got %d", got)
	}

	// Park a goroutine on unbuf, then trigger ISR from a helper goroutine.
	gotCh := make(chan uint32, 1)
	go func() {
		gotCh <- <-unbuf
	}()
	time.Sleep(2 * time.Millisecond)
	triggerTestIRQ0()

	select {
	case v := <-gotCh:
		if v != 102 {
			t.Fatalf("unbuffered ISR handoff mismatch: got %d want 102", v)
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("timed out waiting for goroutine woken by ISR select send")
	}

	// 3. Multi-case select (recv + send + default) from ISR.
	sendA := make(chan uint32, 1)
	recvB := make(chan uint32, 1)
	isrMultiSendA = sendA
	isrMultiRecvB = recvB
	atomic.StoreUint32(&isrNextVal, 200)
	atomic.StoreUint32(&isrRecvSum, 0)
	atomic.StoreUint32(&isrDropped, 0)
	atomic.StoreUint32(&isrMode, 2)

	// First trigger: recvB empty, sendA has room -> sends 201 to sendA.
	triggerTestIRQ0()
	if got := <-sendA; got != 201 {
		t.Fatalf("multi-case ISR sendA mismatch: got %d want 201", got)
	}

	// Second trigger: fill sendA and recvB -> recvB must be consumed (55).
	sendA <- 999
	recvB <- 55
	triggerTestIRQ0()
	if got := atomic.LoadUint32(&isrRecvSum); got != 55 {
		t.Fatalf("multi-case ISR recvB mismatch: got %d want 55", got)
	}

	// Third trigger: sendA still full, recvB now empty -> must take default.
	triggerTestIRQ0()
	if got := atomic.LoadUint32(&isrDropped); got != 1 {
		t.Fatalf("multi-case ISR expected 1 default drop, got %d", got)
	}
	<-sendA
	atomic.StoreUint32(&isrMode, 0)
}
