package time_test

import (
	"runtime"
	"sync/atomic"
	"testing"
	"time"
)

func TestTimerFires(t *testing.T) {
	tm := time.NewTimer(2 * time.Millisecond)
	select {
	case <-tm.C:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("timer did not fire")
	}
	if tm.Stop() {
		t.Fatal("Stop after expiry returned true")
	}
}

func TestTimerStopPreventsFire(t *testing.T) {
	tm := time.NewTimer(5 * time.Millisecond)
	if !tm.Stop() {
		t.Fatal("Stop on an active timer returned false")
	}
	time.Sleep(20 * time.Millisecond)
	select {
	case <-tm.C:
		t.Fatal("stopped timer fired")
	default:
	}
	if tm.Stop() {
		t.Fatal("second Stop returned true")
	}
}

func TestTimerResetAfterStop(t *testing.T) {
	tm := time.NewTimer(time.Hour)
	tm.Stop()
	if tm.Reset(2 * time.Millisecond) {
		t.Fatal("Reset of a stopped timer returned true")
	}
	select {
	case <-tm.C:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("reset timer did not fire")
	}
}

func TestAfterFuncStop(t *testing.T) {
	var fired atomic.Bool
	tm := time.AfterFunc(5*time.Millisecond, func() { fired.Store(true) })
	if tm.C != nil {
		t.Fatal("AfterFunc timer has a non-nil C")
	}
	if !tm.Stop() {
		t.Fatal("Stop on an active AfterFunc returned false")
	}
	time.Sleep(20 * time.Millisecond)
	if fired.Load() {
		t.Fatal("stopped AfterFunc ran f")
	}
}

func TestAfterFuncRuns(t *testing.T) {
	done := make(chan struct{})
	time.AfterFunc(2*time.Millisecond, func() { close(done) })
	select {
	case <-done:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("AfterFunc did not run f")
	}
}

// Stopped timers used to leave a goroutine behind: AfterFunc's waiter
// blocked forever on a channel that Stop never closed, and every
// NewTimer/Reset started its own sleeper goroutine.
func TestTimerStopDoesNotLeakGoroutines(t *testing.T) {
	// Make sure the shared timerLoop goroutine already exists.
	time.NewTimer(time.Millisecond).Stop()
	time.Sleep(5 * time.Millisecond)

	before := runtime.NumGoroutine()
	for i := 0; i < 32; i++ {
		time.AfterFunc(time.Hour, func() {}).Stop()
		tm := time.NewTimer(time.Hour)
		tm.Reset(time.Hour)
		tm.Stop()
	}
	time.Sleep(5 * time.Millisecond)

	if after := runtime.NumGoroutine(); after != before {
		t.Fatalf("goroutines grew from %d to %d after stopping timers", before, after)
	}
}
