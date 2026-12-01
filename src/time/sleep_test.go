package time_test

import (
	"runtime"
	"testing"
	"time"
)

func TestSleepAndTickerZeroAlloc(t *testing.T) {
	done := make(chan struct{}, 2)

	// Start two helper goroutines that sleep concurrently with the main test
	// goroutine so multiple embedded sleepEntry nodes are active on sleepQueue
	// simultaneously.
	start := make(chan struct{})
	for w := 0; w < 2; w++ {
		d := time.Duration(w+1) * time.Millisecond
		go func() {
			<-start
			for i := 0; i < 5; i++ {
				time.Sleep(d)
			}
			done <- struct{}{}
		}()
	}

	// Start a ticker before taking the baseline snapshot so timerLoop is
	// already running and parked on its embedded sleepEntry.
	ticker := time.NewTicker(2 * time.Millisecond)
	<-ticker.C

	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)

	close(start)

	for i := 0; i < 5; i++ {
		time.Sleep(time.Millisecond)
	}
	for i := 0; i < 3; i++ {
		<-ticker.C
	}
	<-done
	<-done

	runtime.ReadMemStats(&after)
	ticker.Stop()

	if after.TotalAlloc != before.TotalAlloc {
		t.Fatalf("expected 0 heap bytes allocated during concurrent Sleep and Ticker ticks, got %d bytes (before=%d after=%d)",
			after.TotalAlloc-before.TotalAlloc, before.TotalAlloc, after.TotalAlloc)
	}
}
