//go:build nogc

package runtime_test

import (
	"runtime"
	"testing"
)

// TestNoGCReapsGoroutineStacks verifies that when built with --gc=none:
//   - no gcmain goroutine is spawned (only main + the test runner goroutine), and
//   - the scheduler frees exited goroutine stacks and descriptors so many
//     short-lived goroutines do not exhaust the heap.
func TestNoGCReapsGoroutineStacks(t *testing.T) {
	// testing runs each Test* in a child goroutine of main (2 goroutines total;
	// with gcmain running this would be 3).
	if n := runtime.NumGoroutine(); n != 2 {
		t.Fatalf("NumGoroutine() = %d, want 2 in --gc=none mode (no gcmain)", n)
	}

	// 256 sequential goroutines * 16 KB stack = 4 MiB, which would OOM if
	// retired stacks were not freed by the scheduler.
	done := make(chan struct{})
	for range 256 {
		go func() {
			done <- struct{}{}
		}()
		<-done
	}

	for range 10 {
		runtime.Gosched()
		if runtime.NumGoroutine() == 2 {
			break
		}
	}
	if n := runtime.NumGoroutine(); n != 2 {
		t.Fatalf("NumGoroutine() = %d after workers exited, want 2", n)
	}
}
