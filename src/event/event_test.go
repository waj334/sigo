package event_test

import (
	"event"
	"testing"
	"time"
)

func TestSignalBeforeWait(t *testing.T) {
	var e event.Event
	e.Signal()
	if !e.WaitTimeout(time.Second) {
		t.Fatal("Signal before WaitTimeout was lost")
	}
	if e.IsSet() {
		t.Fatal("WaitTimeout did not consume the event")
	}
}

func TestSignalsMerge(t *testing.T) {
	var e event.Event
	e.Signal()
	e.Signal()
	if !e.WaitTimeout(time.Millisecond) {
		t.Fatal("first wait missed the signal")
	}
	if e.WaitTimeout(5 * time.Millisecond) {
		t.Fatal("two signals woke two waits")
	}
}

func TestWaitTimeoutExpires(t *testing.T) {
	var e event.Event
	start := time.Now()
	if e.WaitTimeout(10 * time.Millisecond) {
		t.Fatal("unsignalled wait reported set")
	}
	if el := time.Since(start); el < 10*time.Millisecond {
		t.Fatalf("returned after %v, before the timeout", el)
	}
}

func TestWaitTimeoutZeroPolls(t *testing.T) {
	var e event.Event
	if e.WaitTimeout(0) {
		t.Fatal("zero timeout reported set on an unset event")
	}
	e.Signal()
	if !e.WaitTimeout(0) {
		t.Fatal("zero timeout missed a pending signal")
	}
}

func TestClearDropsSignal(t *testing.T) {
	var e event.Event
	e.Signal()
	e.Clear()
	if e.WaitTimeout(5 * time.Millisecond) {
		t.Fatal("Clear did not drop the pending signal")
	}
}

func TestSignalWakesParkedWaiter(t *testing.T) {
	var e event.Event
	go func() {
		time.Sleep(5 * time.Millisecond)
		e.Signal()
	}()
	start := time.Now()
	if !e.WaitTimeout(time.Second) {
		t.Fatal("waiter timed out instead of being signalled")
	}
	if el := time.Since(start); el > 500*time.Millisecond {
		t.Fatalf("woke after %v; Signal did not cut the sleep short", el)
	}
}

func TestWaitForever(t *testing.T) {
	var e event.Event
	go func() {
		time.Sleep(2 * time.Millisecond)
		e.Signal()
	}()
	e.Wait() // fails by hanging
}

// A timed-out WaitTimeout must leave nothing behind that a later Signal
// could use to wake the goroutine while it sleeps on something else.
func TestTimeoutLeavesNoStaleWaiter(t *testing.T) {
	var e event.Event
	if e.WaitTimeout(time.Millisecond) {
		t.Fatal("unsignalled wait reported set")
	}
	go func() {
		time.Sleep(2 * time.Millisecond)
		e.Signal()
	}()
	start := time.Now()
	time.Sleep(20 * time.Millisecond)
	if el := time.Since(start); el < 20*time.Millisecond {
		t.Fatalf("time.Sleep returned after %v: woken by a stale Signal", el)
	}
	if !e.WaitTimeout(0) {
		t.Fatal("the Signal was not kept as pending")
	}
}

// Ping-pong between two goroutines: every Signal must be seen exactly once
// when the waiter consumes it before the next one is sent.
func TestPingPong(t *testing.T) {
	var ping, pong event.Event
	const rounds = 200
	go func() {
		for i := 0; i < rounds; i++ {
			ping.Wait()
			pong.Signal()
		}
	}()
	for i := 0; i < rounds; i++ {
		ping.Signal()
		if !pong.WaitTimeout(time.Second) {
			t.Fatalf("round %d: no reply", i)
		}
	}
}
