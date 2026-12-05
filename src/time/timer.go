package time

// Timer fires once after a duration. The current time is delivered on
// C when the timer expires, unless the Timer was created by AfterFunc.
// A Timer must be created with NewTimer or AfterFunc; the zero value is
// not usable.
//
// Timers share the timerLoop goroutine and queue with Ticker (a timerEntry
// with period 0 is one-shot), so creating, resetting or stopping a Timer
// never starts a goroutine, and a stopped Timer leaves nothing behind.
type Timer struct {
	C     <-chan Time
	entry *timerEntry
}

func newTimer(d Duration, c chan Time, fn func()) *Timer {
	entry := &timerEntry{
		nextTick: deadlineAfter(d),
		c:        c,
		fn:       fn,
		pending:  true,
	}

	timerQueueMutex.Lock()
	insertTimerEntry(entry)
	timerQueueMutex.Unlock()

	ensureTimerGoroutine()
	wakeTimerGoroutine()

	return &Timer{C: c, entry: entry}
}

// NewTimer creates a new Timer that will send the current time on its
// channel after at least duration d.
func NewTimer(d Duration) *Timer {
	return newTimer(d, make(chan Time, 1), nil)
}

// After waits for the duration to elapse and then sends the current
// time on the returned channel. It is equivalent to NewTimer(d).C.
func After(d Duration) <-chan Time {
	return NewTimer(d).C
}

// AfterFunc waits for the duration to elapse and then calls f in its
// own goroutine. It returns a Timer that can be used to cancel the
// call using its Stop method. The returned Timer's C field is nil.
func AfterFunc(d Duration, f func()) *Timer {
	return newTimer(d, nil, f)
}

// Stop prevents the Timer from firing. It returns true if the call
// stops the timer, false if the timer has already expired or been
// stopped. Stop does not close the channel, to prevent a read from
// the channel succeeding incorrectly.
//
// For an AfterFunc timer, a true result means f will not run.
func (t *Timer) Stop() bool {
	timerQueueMutex.Lock()
	wasActive := t.entry.pending
	if wasActive {
		t.entry.pending = false
		removeTimerEntry(t.entry)
	}
	timerQueueMutex.Unlock()
	// No wake needed: timerLoop at worst wakes once at the old deadline and
	// finds nothing due.
	return wasActive
}

// Reset changes the timer to expire after duration d. It returns true
// if the timer had been active, false if the timer had expired or been
// stopped.
//
// For a Timer created with NewTimer, Reset should be invoked only on
// stopped or expired timers with drained channels (the standard Go
// idiom: if !t.Stop() { <-t.C }; t.Reset(d)).
func (t *Timer) Reset(d Duration) bool {
	timerQueueMutex.Lock()
	wasActive := t.entry.pending
	removeTimerEntry(t.entry)
	// Drain any pending value from a previous firing, so the new
	// firing isn't shadowed by the old one.
	if t.entry.c != nil {
		select {
		case <-t.entry.c:
		default:
		}
	}
	t.entry.nextTick = deadlineAfter(d)
	t.entry.pending = true
	insertTimerEntry(t.entry)
	timerQueueMutex.Unlock()

	ensureTimerGoroutine()
	wakeTimerGoroutine()
	return wasActive
}

func deadlineAfter(d Duration) uint64 {
	now := nanotime()
	if d > 0 {
		return now + uint64(d)
	}
	return now
}
