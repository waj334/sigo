package time

import (
	"runtime"
	"sync/atomic"
	"unsafe"
)

type sleepEntry struct {
	g        unsafe.Pointer
	deadline uint64
	next     *sleepEntry
}

var sleepQueue *sleepEntry

func sleep(d uint64) {
	state := schedLockAcquire()
	entry := (*sleepEntry)(getgSleepEntry())
	sleepOn(entry, d, state)
}

// sleepOn queues the current goroutine on the sleep queue using the provided
// (unqueued) entry and parks until the deadline passes or the goroutine is
// resumed directly. schedLock must already be held; state is the caller's
// saved interrupt state, restored per goparkRestore's protocol.
//
// On return the entry is guaranteed to no longer be on the sleep queue, so a
// caller may reuse it and a stale entry can never fire a wakeup at a
// goroutine that has moved on to wait on something else.
func sleepOn(entry *sleepEntry, d uint64, state uint32) {
	g := getg()
	if g == nil {
		schedLockRelease(state)
		panic("sleep called from non-goroutine")
	}

	entry.g = g
	entry.deadline = nanotime() + d
	entry.next = nil

	arm := false

	if sleepQueue == nil || entry.deadline < sleepQueue.deadline {
		entry.next = sleepQueue
		sleepQueue = entry
		arm = true
	} else {
		curr := sleepQueue
		for curr.next != nil &&
			curr.next.deadline <= entry.deadline {

			curr = curr.next
		}

		entry.next = curr.next
		curr.next = entry
	}

	if arm {
		addsleep(entry.deadline)
	}

	goparkRestore(g, state)

	// The wakeup may have come from goresume rather than the timer. Remove
	// the entry if it is still queued (a no-op when wake already removed it)
	// so it cannot fire later at a goroutine that is parked on something else.
	cleanup := schedLockAcquire()
	removeSleepEntry(entry)
	schedLockRelease(cleanup)
}

// sleepLocked parks the calling goroutine until d nanoseconds pass or another
// goroutine or an interrupt handler readies it (goready/goreadyLocked). d == 0
// parks with no deadline. schedLock must be held, and state is the saved
// interrupt state from schedLockAcquire; the lock is released as the
// goroutine parks, so a waker that takes schedLock cannot miss it.
//
// For packages outside time that park with a timeout (package event). The
// caller must not be on the sleep queue already, which holds because a
// goroutine sleeps on one thing at a time and the entry is embedded in it.
//
//go:export sleepLocked time.sleepLocked
func sleepLocked(d uint64, state uint32) {
	if d == 0 {
		g := getg()
		if g == nil {
			schedLockRelease(state)
			panic("sleep called from non-goroutine")
		}
		goparkRestore(g, state)
		return
	}
	sleepOn((*sleepEntry)(getgSleepEntry()), d, state)
}

//go:export wake runtime.wake
func wake(t uint64) {
	state := schedLockAcquire()

	var ready *sleepEntry

	for sleepQueue != nil && sleepQueue.deadline <= t {
		entry := sleepQueue
		sleepQueue = entry.next

		entry.next = ready
		ready = entry
	}

	if sleepQueue != nil {
		addsleep(sleepQueue.deadline)
	}

	needsSchedule := false

	for ready != nil {
		entry := ready
		ready = ready.next
		g := entry.g
		entry.g = nil
		entry.next = nil

		if goreadyLocked(g) {
			needsSchedule = true
		}
	}

	schedLockRelease(state)

	if needsSchedule {
		runtime.Gosched()
	}
}

// removeSleepEntry removes a specific entry from the sleepQueue.
// Must be called with schedLock held.
func removeSleepEntry(target *sleepEntry) {
	var prev *sleepEntry
	for curr := sleepQueue; curr != nil; curr = curr.next {
		if curr == target {
			if prev == nil {
				sleepQueue = curr.next
			} else {
				prev.next = curr.next
			}
			curr.next = nil
			curr.g = nil
			return
		}
		prev = curr
	}
}

//sigo:export runtime.nextsleep
//sigo:linkage weak
func nextsleep() uint64 {
	state := schedLockAcquire()
	var deadline uint64
	if sleepQueue != nil {
		deadline = sleepQueue.deadline
	}
	schedLockRelease(state)
	return deadline
}

func Sleep(d Duration) {
	if d <= 0 {
		return
	}

	// sleep may return early if this goroutine is resumed directly, so keep
	// sleeping until the deadline has actually passed.
	deadline := nanotime() + uint64(d)
	for {
		now := nanotime()
		if now >= deadline {
			return
		}

		sleep(deadline - now)
	}
}

var fallbackSleepDeadline uint64

// addsleep arms the generic scheduler-tick fallback.
//
// This function is called with schedLock held. It must not block, allocate,
// or enable interrupts.
//
//sigo:export runtime.addsleep
//sigo:linkage weak
func addsleep(deadline uint64) {
	atomic.StoreUint64(&fallbackSleepDeadline, deadline)
}

// checksleep services the weak scheduler-tick sleep timer.
//
// A strong platform addsleep implementation never writes
// fallbackSleepDeadline, so this becomes a cheap zero check.
//
//sigo:export runtime.checksleep
func checksleep(now uint64) {
	deadline := atomic.LoadUint64(&fallbackSleepDeadline)
	if deadline == 0 || now < deadline {
		return
	}

	// Clear before wake. wake may arm the next queue head by calling
	// addsleep again, and that new value must not be overwritten here.
	atomic.CompareAndSwapUint64(&fallbackSleepDeadline, deadline, 0)
	wake(now)
}
