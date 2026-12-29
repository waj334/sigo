package runtime

import (
	"sync/atomic"
	"unsafe"
)

// mutexRootCount must be a power of two.
const mutexRootCount = 16

// mutexRoot holds parked goroutines whose mutex addresses hash to this root.
// A goroutine's waitAddr distinguishes queues that collide in the same root.
type mutexRoot struct {
	head *goroutine
	tail *goroutine
}

// mutexRoots is protected by schedLockAcquire/schedLockRelease (DisableInterrupts
// on single-core builds, DisableInterrupts + cross-core spinlock on SMP builds).
var mutexRoots [mutexRootCount]mutexRoot

func mutexRootFor(addr *uint32) *mutexRoot {
	index := (uintptr(unsafe.Pointer(addr)) >> 2) & (mutexRootCount - 1)
	return &mutexRoots[index]
}

//go:nowritebarrier
func enqueueMutexWaiter(root *mutexRoot, g *goroutine) {
	g.waitNext = nil

	if root.tail == nil {
		root.head = g
		root.tail = g
		return
	}

	root.tail.waitNext = g
	root.tail = g
}

//go:nowritebarrier
func dequeueMutexWaiter(root *mutexRoot, addr unsafe.Pointer) *goroutine {
	var prev *goroutine
	curr := root.head

	for curr != nil {
		next := curr.waitNext
		if curr.waitAddr == addr {
			if prev == nil {
				root.head = next
			} else {
				prev.waitNext = next
			}

			if root.tail == curr {
				root.tail = prev
			}

			curr.waitNext = nil
			curr.waitAddr = nil
			return curr
		}

		prev = curr
		curr = next
	}

	return nil
}

const (
	mutexLocked    uint32 = 1
	mutexWaiterInc uint32 = 2
)

// mutexLockSlow is the allocation-free contended path for internal/sync.Mutex
// and runtime.mutex.
//
// The public fast path has already observed the mutex as locked (or having
// waiters). This function rechecks while the scheduler state is protected,
// increments the packed waiter count in *addr, queues the current goroutine,
// marks it parked, and yields. Unlock transfers ownership directly to the
// oldest waiter, leaving mutexLocked set.
//
//go:export mutexLockSlow runtime.mutexLockSlow
//go:nowritebarrier
func mutexLockSlow(addr *uint32) {
	// Blocking is impossible from an actual exception handler. Interrupts
	// merely being masked in Thread mode is not an error; that case is handled
	// by temporarily enabling them while this goroutine is parked.
	if InInterrupt() {
		panic("sync: blocking mutex lock from interrupt context")
	}

	interruptState := schedLockAcquire()

	g := getg()
	if g == nil {
		schedLockRelease(interruptState)
		panic("sync: mutex lock outside a goroutine")
	}

	if g.waitAddr != nil || g.waitNext != nil {
		schedLockRelease(interruptState)
		panic("sync: goroutine is already queued on a runtime wait list")
	}

	// Either acquire the mutex if it became free, or atomically publish our
	// waiter count before releasing schedLock so the holder cannot take the
	// uncontended fast-path unlock without waking us.
	for {
		old := atomic.LoadUint32(addr)
		if old&mutexLocked == 0 {
			if atomic.CompareAndSwapUint32(addr, old, old|mutexLocked) {
				schedLockRelease(interruptState)
				return
			}
			continue
		}
		if atomic.CompareAndSwapUint32(addr, old, old+mutexWaiterInc) {
			break
		}
	}

	g.waitAddr = unsafe.Pointer(addr)
	enqueueMutexWaiter(mutexRootFor(addr), g)

	// Publish the parked state before allowing Unlock to run.
	g.state = goroutineParked

	// Do not restore interruptState here. It might indicate that interrupts
	// were disabled before Lock was called, which would prevent PendSV and the
	// lock owner from running. Temporarily enable interrupts while parked.
	schedLockRelease(0)

	for {
		for g.state == goroutineParked {
			gosched()
		}

		state := schedLockAcquire()
		if g.waitAddr == nil {
			// mutexUnlock dequeued this goroutine before waking it, so this is
			// a genuine handoff: this goroutine now owns the lock.
			schedLockRelease(state)
			break
		}

		// Spurious wakeup while still on the wait queue. Returning here would
		// claim a lock this goroutine does not own; park again instead.
		g.state = goroutineParked
		schedLockRelease(state)
	}

	// Unlock handed ownership directly to this goroutine. Restore the
	// interrupt state that was active when Lock was called.
	EnableInterrupts(interruptState)
}

// mutexUnlockLocked releases addr while schedLock is ALREADY held, returning
// (localSched, wakeTarget). Used by channel parking so the channel lock is
// released atomically with marking the goroutine parked under a single
// schedLock critical section.
//
//go:nowritebarrier
func mutexUnlockLocked(addr *uint32) (bool, int8) {
	if atomic.CompareAndSwapUint32(addr, mutexLocked, 0) {
		return false, -1
	}

	old := atomic.LoadUint32(addr)
	if old&mutexLocked == 0 {
		panic("sync: unlock of unlocked mutex")
	}

	waiter := dequeueMutexWaiter(
		mutexRootFor(addr),
		unsafe.Pointer(addr),
	)

	if waiter == nil {
		for {
			cur := atomic.LoadUint32(addr)
			if atomic.CompareAndSwapUint32(addr, cur, cur&^mutexLocked) {
				break
			}
		}
		return false, -1
	}

	atomic.AddUint32(addr, ^uint32(mutexWaiterInc-1))
	return goreadyLockedWake(unsafe.Pointer(waiter))
}

// mutexUnlock releases a sync.Mutex or transfers it to the oldest waiter.
//
//go:export mutexUnlock runtime.mutexUnlock
//go:nowritebarrier
func mutexUnlock(addr *uint32) {
	// Fast path: locked with zero waiters -> release without touching schedLock.
	if atomic.CompareAndSwapUint32(addr, mutexLocked, 0) {
		return
	}

	state := schedLockAcquire()

	old := atomic.LoadUint32(addr)
	if old&mutexLocked == 0 {
		schedLockRelease(state)
		panic("sync: unlock of unlocked mutex")
	}

	waiter := dequeueMutexWaiter(
		mutexRootFor(addr),
		unsafe.Pointer(addr),
	)

	if waiter == nil {
		// Clear only the locked bit (waiter count is 0 under schedLock).
		for {
			cur := atomic.LoadUint32(addr)
			if atomic.CompareAndSwapUint32(addr, cur, cur&^mutexLocked) {
				break
			}
		}
		schedLockRelease(state)
		return
	}

	// Direct handoff: decrement waiter count while keeping mutexLocked set.
	// Only the selected waiter is made runnable, and it returns from
	// mutexLockSlow as the new owner.
	atomic.AddUint32(addr, ^uint32(mutexWaiterInc-1))
	localSched, wakeTarget := goreadyLockedWake(unsafe.Pointer(waiter))
	schedLockRelease(state)

	if wakeTarget >= 0 {
		wakeCore(uint32(wakeTarget))
	}
	if localSched {
		gosched()
	}
}

type mutex struct {
	state uint32
}

//go:inline
func (m *mutex) lock() {
	if atomic.CompareAndSwapUint32(&m.state, 0, mutexLocked) {
		return
	}

	mutexLockSlow(&m.state)
}

// lockShort acquires a short-held runtime mutex (such as a channel lock). On
// SMP targets it spins briefly while the lock is held with zero queued waiters
// so brief cross-core collisions do not trigger PendSV park/wake storms.
//
//go:inline
//go:nowritebarrier
func (m *mutex) lockShort() {
	if atomic.CompareAndSwapUint32(&m.state, 0, mutexLocked) {
		return
	}
	if smpEnabled {
		for spins := 0; spins < 64; spins++ {
			cur := atomic.LoadUint32(&m.state)
			if cur == 0 {
				if atomic.CompareAndSwapUint32(&m.state, 0, mutexLocked) {
					return
				}
			} else if cur != mutexLocked {
				break
			}
		}
	}
	mutexLockSlow(&m.state)
}

//go:inline
func (m *mutex) tryLock() bool {
	return atomic.CompareAndSwapUint32(&m.state, 0, mutexLocked)
}

//go:inline
func (m *mutex) unlock() {
	if atomic.CompareAndSwapUint32(&m.state, mutexLocked, 0) {
		return
	}

	mutexUnlock(&m.state)
}
