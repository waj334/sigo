// Package event provides Event, a wakeup signal that an interrupt handler
// (or any goroutine) raises and one goroutine waits on, with an optional
// timeout.
//
// It is the parking counterpart of mailbox: mailbox.Recv yields in a loop
// until a value arrives, while Event.Wait parks the goroutine until Signal,
// so the core can idle. Event carries no data; pair it with a queue,
// a ring or a register when the waiter needs to know what happened.
package event

import (
	"time"
	"unsafe"
)

// Event is a binary wakeup signal for a single waiting goroutine.
//
// Signal sets the event and wakes the waiter, if any. Wait and WaitTimeout
// consume it. Signals that arrive while the event is already set merge into
// one, and a Signal before Wait is not lost: Wait returns at once.
//
// The usual pattern is: Clear, check the condition, then Wait. A Signal after
// the Clear makes the Wait return, so an update that lands between the check
// and the Wait is never missed.
//
// The zero value is an unset Event, ready to use. An Event must not be copied
// after first use, and at most one goroutine may wait on it at a time.
type Event struct {
	// Both fields are guarded by the runtime's scheduler lock, which also
	// masks interrupts, so Signal from an interrupt handler cannot run in
	// the middle of Wait.
	waiter unsafe.Pointer // goroutine parked in Wait, or nil
	set    bool
}

// Signal sets the event and wakes the goroutine waiting on it.
//
// Safe from interrupt context. Does not allocate.
func (e *Event) Signal() {
	state := schedLockAcquire()
	e.set = true
	g := e.waiter
	e.waiter = nil
	resched := false
	if g != nil {
		// The waiter is still parked: Wait clears e.waiter under the lock
		// before returning, so g cannot be parked on something else by now.
		resched = goreadyLocked(g)
	}
	schedLockRelease(state)
	if resched {
		gosched()
	}
}

// Clear unsets the event, dropping a pending Signal.
//
// Safe from interrupt context. Does not allocate.
func (e *Event) Clear() {
	state := schedLockAcquire()
	e.set = false
	schedLockRelease(state)
}

// IsSet reports whether the event is set, without consuming it.
func (e *Event) IsSet() bool {
	state := schedLockAcquire()
	set := e.set
	schedLockRelease(state)
	return set
}

// Wait parks the calling goroutine until the event is set, then unsets it.
//
// Not safe from interrupt context.
func (e *Event) Wait() {
	for !e.wait(0) {
	}
}

// WaitTimeout parks the calling goroutine until the event is set or d
// passes. It reports whether the event was set, and unsets it. With d <= 0 it
// does not park: it only consumes a pending Signal.
//
// Not safe from interrupt context. Does not allocate.
func (e *Event) WaitTimeout(d time.Duration) bool {
	if d <= 0 {
		state := schedLockAcquire()
		set := e.set
		e.set = false
		schedLockRelease(state)
		return set
	}
	return e.wait(uint64(d))
}

// wait parks for up to d nanoseconds (0: no deadline) and reports whether
// the event was set.
func (e *Event) wait(d uint64) bool {
	state := schedLockAcquire()
	if e.set {
		e.set = false
		schedLockRelease(state)
		return true
	}
	g := getgPtr()
	if g == nil {
		schedLockRelease(state)
		panic("event: Wait called outside a goroutine")
	}
	if e.waiter != nil {
		schedLockRelease(state)
		panic("event: concurrent Wait on one Event")
	}
	e.waiter = g

	// Releases the lock as the goroutine parks; Signal needs the lock, so it
	// either ran before this point (e.set was true above) or finds e.waiter.
	sleepLocked(d, state)

	state = schedLockAcquire()
	if e.waiter == g {
		// Timed out (or woken by something else): Signal did not take us.
		e.waiter = nil
	}
	set := e.set
	e.set = false
	schedLockRelease(state)
	return set
}

//sigo:extern runtime.schedLockAcquire
func schedLockAcquire() uint32

//sigo:extern runtime.schedLockRelease
func schedLockRelease(state uint32)

//sigo:extern runtime.goreadyLocked
func goreadyLocked(g unsafe.Pointer) bool

//sigo:extern runtime.getgPtr
func getgPtr() unsafe.Pointer

//sigo:extern runtime.gosched
func gosched()

//sigo:extern time.sleepLocked
func sleepLocked(d uint64, state uint32)
