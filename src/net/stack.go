package net

import (
	"errors"
	"sync"
	"time"
)

// MaxStackHandle is the largest handle value a single network backend may
// return. Bit 31 is reserved for net/backend/mux to distinguish two backends.
const MaxStackHandle uint32 = (1 << 31) - 1

var (
	// ErrNoStack is returned when no network backend binding is linked into
	// the firmware image.
	ErrNoStack = errors.New("net: no network stack linked")

	// ErrWouldBlock is returned by non-blocking backend operations when they
	// cannot complete immediately and the caller should wait for net.notify.
	ErrWouldBlock = errors.New("net: operation would block")

	// ErrUnsupported is returned when a backend does not implement an operation.
	ErrUnsupported = errors.New("net: operation not supported")

	errWouldBlock = ErrWouldBlock
)

var (
	notifyMu sync.Mutex
	notifyCh chan struct{}
)

// NotifySnapshot returns a channel that will be closed on the next call to
// Notify (net.notify). Callers must obtain the snapshot before invoking a
// backend entry point so no state transition between the call and blocking in
// Wait can be missed.
func NotifySnapshot() <-chan struct{} {
	notifyMu.Lock()
	if notifyCh == nil {
		notifyCh = make(chan struct{})
	}
	ch := notifyCh
	notifyMu.Unlock()
	return ch
}

// notify wakes every goroutine parked on the shared backend wait channel.
// Drivers and backends call it either as net.Notify() or directly via the
// exported symbol net.notify.
//
//sigo:export net.notify
func notify() {
	notifyMu.Lock()
	if notifyCh != nil {
		close(notifyCh)
		notifyCh = nil
	}
	notifyMu.Unlock()
}

// Notify wakes all goroutines parked waiting for a backend state change.
func Notify() {
	notify()
}

// Wait parks until waitCh is signaled by net.notify, closeCh is closed,
// deadlineCh indicates a deadline change, or deadline expires.
func Wait(waitCh, closeCh <-chan struct{}, deadline time.Time, deadlineCh <-chan struct{}) error {
	var timer *time.Timer
	var timerC <-chan time.Time
	if !deadline.IsZero() {
		rem := time.Until(deadline)
		if rem <= 0 {
			return errDeadlineExceeded
		}
		timer = time.NewTimer(rem)
		timerC = timer.C
	}

	select {
	case <-closeCh:
		if timer != nil {
			timer.Stop()
		}
		return ErrClosed
	case <-waitCh:
		if timer != nil {
			timer.Stop()
		}
		return nil
	case <-timerC:
		return errDeadlineExceeded
	case <-deadlineCh:
		if timer != nil {
			timer.Stop()
		}
		return nil
	}
}

//sigo:export net.stackTCPDial
//sigo:linkage weak
func stackTCPDial(raddr, laddr *TCPAddr, deadline time.Time) (h uint32, local TCPAddr, err error) {
	return 0, TCPAddr{}, ErrNoStack
}

//sigo:export net.stackTCPListen
//sigo:linkage weak
func stackTCPListen(laddr *TCPAddr) (h uint32, local TCPAddr, err error) {
	return 0, TCPAddr{}, ErrNoStack
}

//sigo:export net.stackTCPAccept
//sigo:linkage weak
func stackTCPAccept(lh uint32, deadline time.Time) (h uint32, local, remote TCPAddr, err error) {
	return 0, TCPAddr{}, TCPAddr{}, ErrNoStack
}

//sigo:export net.stackTCPRead
//sigo:linkage weak
func stackTCPRead(h uint32, b []byte, deadline time.Time) (int, error) {
	return 0, ErrNoStack
}

//sigo:export net.stackTCPWrite
//sigo:linkage weak
func stackTCPWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	return 0, ErrNoStack
}

//sigo:export net.stackTCPClose
//sigo:linkage weak
func stackTCPClose(h uint32) error {
	return ErrNoStack
}

//sigo:export net.stackUDPOpen
//sigo:linkage weak
func stackUDPOpen(raddr, laddr *UDPAddr) (h uint32, local UDPAddr, err error) {
	return 0, UDPAddr{}, ErrNoStack
}

//sigo:export net.stackUDPReadFrom
//sigo:linkage weak
func stackUDPReadFrom(h uint32, b []byte, deadline time.Time) (n int, from UDPAddr, err error) {
	return 0, UDPAddr{}, ErrNoStack
}

//sigo:export net.stackUDPWriteTo
//sigo:linkage weak
func stackUDPWriteTo(h uint32, b []byte, to *UDPAddr, deadline time.Time) (int, error) {
	return 0, ErrNoStack
}

//sigo:export net.stackUDPClose
//sigo:linkage weak
func stackUDPClose(h uint32) error {
	return ErrNoStack
}

//sigo:export net.stackLookupIPv4
//sigo:linkage weak
func stackLookupIPv4(name string, deadline time.Time) ([4]byte, error) {
	return [4]byte{}, ErrNoStack
}

// EnsureStartPoll starts the linked network backend's polling loop if it has
// one and it is not already running. The net package invokes this hook
// automatically before opening sockets or resolving hostnames.
func EnsureStartPoll() {
	stackEnsureStartPoll()
}

//sigo:export net.stackEnsureStartPoll
//sigo:linkage weak
func stackEnsureStartPoll() {}

//sigo:export net.stackWake
//sigo:linkage weak
func stackWake() {}
