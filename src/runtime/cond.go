package runtime

import "unsafe"

// Condition-variable support for the sync package and runtime channels.
//
// Cond waiters use dedicated condWaitNext/condWaitAddr linkage on goroutine and
// separate condRoots buckets so c.L.Unlock() between condEnqueue and condPark
// can safely acquire/release other sync.Mutexes without holding schedLock across
// user code AND without losing any Signal/Broadcast that arrives on another core
// between c.L.Unlock() and condPark().

var condRoots [mutexRootCount]mutexRoot

func condRootFor(addr *uint32) *mutexRoot {
	index := (uintptr(unsafe.Pointer(addr)) >> 2) & (mutexRootCount - 1)
	return &condRoots[index]
}

func enqueueCondWaiter(root *mutexRoot, g *goroutine) {
	g.condWaitNext = nil

	if root.tail == nil {
		root.head = g
		root.tail = g
		return
	}

	root.tail.condWaitNext = g
	root.tail = g
}

func dequeueCondWaiter(root *mutexRoot, addr unsafe.Pointer) *goroutine {
	var prev *goroutine
	curr := root.head

	for curr != nil {
		next := curr.condWaitNext
		if curr.condWaitAddr == addr {
			if prev == nil {
				root.head = next
			} else {
				prev.condWaitNext = next
			}

			if root.tail == curr {
				root.tail = prev
			}

			curr.condWaitNext = nil
			curr.condWaitAddr = nil
			return curr
		}

		prev = curr
		curr = next
	}

	return nil
}

// condEnqueue registers the current goroutine on the condition variable
// identified by addr before the caller releases its predicate lock.
//
// Unlike a naive single-core implementation, condEnqueue releases schedLock
// before returning so c.L.Unlock() never executes under a cross-core spinlock.
// If condWake runs on another core before condPark is entered, condWake clears
// g.condWaitAddr under schedLock and condPark returns immediately without parking.
//
//go:export condEnqueue runtime.condEnqueue
func condEnqueue(addr *uint32) uint32 {
	state := schedLockAcquire()

	if InInterrupt() {
		schedLockRelease(state)
		panic("sync: condition wait from interrupt context")
	}

	g := getg()
	if g == nil {
		schedLockRelease(state)
		panic("sync: condition wait outside a goroutine")
	}

	if g.condWaitAddr != nil || g.condWaitNext != nil {
		schedLockRelease(state)
		panic("sync: goroutine is already queued on a condition wait list")
	}

	g.condWaitAddr = unsafe.Pointer(addr)
	enqueueCondWaiter(condRootFor(addr), g)

	// Release schedLock while preserving caller's original interrupt mask to
	// return as state; EnableInterrupts(state) is restored inside schedLockRelease.
	schedLockRelease(state)
	return state
}

// condPark parks the current goroutine previously registered by condEnqueue
// unless condWake has already dequeued it.
//
//go:export condPark runtime.condPark
func condPark(addr *uint32, state uint32) {
	st := schedLockAcquire()
	g := getg()
	if g.condWaitAddr == nil {
		// Already woken between condEnqueue and condPark (e.g. by another core).
		schedLockRelease(st)
		EnableInterrupts(state)
		return
	}

	g.state = goroutineParked

	// Temporarily enable interrupts while parked so PendSV and wakers can run.
	schedLockRelease(0)

	for {
		for g.state == goroutineParked {
			gosched()
		}

		chk := schedLockAcquire()
		if g.condWaitAddr == nil {
			schedLockRelease(chk)
			break
		}

		// Spurious wakeup while still queued: park again.
		g.state = goroutineParked
		schedLockRelease(chk)
	}

	EnableInterrupts(state)
}

// condWake makes one (all=false) or every (all=true) goroutine waiting on
// addr runnable. It never blocks, so it is safe to call from interrupt
// handlers.
//
//go:export condWake runtime.condWake
func condWake(addr *uint32, all bool) {
	state := schedLockAcquire()

	root := condRootFor(addr)
	needsLocalSchedule := false
	var wakeMask uint32

	for {
		g := dequeueCondWaiter(root, unsafe.Pointer(addr))
		if g == nil {
			break
		}

		localSched, wakeTarget := goreadyLockedWake(unsafe.Pointer(g))
		if localSched {
			needsLocalSchedule = true
		}
		if wakeTarget >= 0 {
			wakeMask |= uint32(1) << uint32(wakeTarget)
		}

		if !all {
			break
		}
	}

	schedLockRelease(state)

	if wakeMask != 0 {
		for c := uint32(0); c < maxCores; c++ {
			if (wakeMask & (uint32(1) << c)) != 0 {
				wakeCore(c)
			}
		}
	}
	if needsLocalSchedule {
		gosched()
	}
}
