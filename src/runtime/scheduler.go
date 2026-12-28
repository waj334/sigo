package runtime

import (
	"internal/chacha8rand"
	"sync/atomic"
	"unsafe"
)

type goroutineState uint8

const (
	goroutineNotStarted goroutineState = iota
	goroutineReady
	goroutineRunning
	goroutinePanicking
	goroutineRecovered
	goroutineParked
	goroutineExiting
)

const idleGoroutineStackSize uintptr = 1024

type _func struct {
	f         unsafe.Pointer
	args      unsafe.Pointer
	stackSize uintptr
}

type goroutineSleepEntry struct {
	g        unsafe.Pointer
	deadline uint64
	next     unsafe.Pointer
}

// Keep stackTop (+0), __func (+4..+16), and stack (+16) at fixed offsets for
// PendSvHandler in chip/arm/cortexm/goroutine.S.
type goroutine struct {
	stackTop    unsafe.Pointer
	__func      _func
	stack       unsafe.Pointer
	next        *goroutine
	prev        *goroutine
	state       goroutineState
	goexiting   bool
	activeCore  int8
	pinnedCore  int8
	lockOSCount uint16
	deferStack  *deferStack
	deferCallPC uintptr
	panicValue  any
	panics      *_panicFrame
	chacha8     chacha8rand.State

	waitNext     *goroutine
	waitAddr     unsafe.Pointer
	condWaitNext *goroutine
	condWaitAddr unsafe.Pointer
	runNext      *goroutine
	inRunQ       bool
	chanSudog    sudog
	sleepEntry   goroutineSleepEntry
	alloc        *_arenaState
}

//sigo:extern goroutineStackSize runtime._goroutineStackSize
//sigo:extern initGoroutine runtime.initGoroutine
//sigo:extern alignStack runtime.alignStack
//sigo:extern gosched runtime.gosched

//sigo:export headGoroutine runtime.headGoroutine
//go:export schedule runtime.schedule
//go:export addGoroutine runtime.addGoroutine
//go:export removeGoroutine runtime.removeGoroutine
//go:export gopark runtime.gopark
//go:export goparkRestore runtime.goparkRestore
//go:export goready runtime.goready
//go:export goreadyLocked runtime.goreadyLocked
//go:export goresume runtime.goresume
//go:export getg runtime.getg

var (
	headGoroutine        *goroutine
	runHead              *goroutine
	runTail              *goroutine
	retiredGoroutines    *goroutine
	hasRetiredGoroutines uint32
	goroutineStackSize   uintptr

	// MainStackSize overrides the default stack size for the initial main
	// goroutine when non-zero, leaving spawned goroutines at goroutineStackSize.
	MainStackSize uintptr
)

// runqPush appends g to the O(1) global runnable queue.
// PRECONDITION: schedLock (or schedulerSpinAcquire) is held.
//
//go:nosplit
//go:nowritebarrier
func runqPush(g *goroutine) {
	if g == nil || g.inRunQ {
		return
	}
	g.runNext = nil
	g.inRunQ = true
	if runTail == nil {
		runHead = g
		runTail = g
		return
	}
	runTail.runNext = g
	runTail = g
}

// runqRemove unlinks g from the runnable queue if present.
// PRECONDITION: schedLock (or schedulerSpinAcquire) is held.
//
//go:nosplit
//go:nowritebarrier
func runqRemove(g *goroutine) {
	if g == nil || !g.inRunQ {
		return
	}
	var prev *goroutine
	for cur := runHead; cur != nil; cur = cur.runNext {
		if cur == g {
			if prev == nil {
				runHead = cur.runNext
			} else {
				prev.runNext = cur.runNext
			}
			if runTail == cur {
				runTail = prev
			}
			cur.runNext = nil
			cur.inRunQ = false
			return
		}
		prev = cur
	}
	g.runNext = nil
	g.inRunQ = false
}

// runqPopForCore pops the first runnable goroutine permitted to run on myCore.
// In the common (unpinned) case this is O(1) from runHead.
// PRECONDITION: schedLock (or schedulerSpinAcquire) is held.
//
//go:nosplit
//go:nowritebarrier
func runqPopForCore(myCore uint32) *goroutine {
	var prev *goroutine
	for cur := runHead; cur != nil; {
		next := cur.runNext
		if canScheduleOnCore(cur, myCore) {
			if prev == nil {
				runHead = next
			} else {
				prev.runNext = next
			}
			if runTail == cur {
				runTail = prev
			}
			cur.runNext = nil
			cur.inRunQ = false
			return cur
		}
		if cur.state != goroutineNotStarted && cur.state != goroutineReady {
			// Prune stale non-runnable entry defensively.
			if prev == nil {
				runHead = next
			} else {
				prev.runNext = next
			}
			if runTail == cur {
				runTail = prev
			}
			cur.runNext = nil
			cur.inRunQ = false
			cur = next
			continue
		}
		prev = cur
		cur = next
	}
	return nil
}

func initGoroutine(unsafe.Pointer)
func alignStack(n uintptr) uintptr
func gosched()

//go:nosplit
//go:nowritebarrier
func hasRunnableForCore(myCore uint32) bool {
	if target := cpus[myCore].targetGoroutine; canScheduleOnCore(target, myCore) {
		return true
	}
	for cur := runHead; cur != nil; cur = cur.runNext {
		if canScheduleOnCore(cur, myCore) {
			return true
		}
	}
	return false
}

func idleLoop() {
	for {
		if !gcEnabled {
			reapRetiredGoroutines()
		}
		c := coreID()
		state := schedLockAcquire()
		hasWork := hasRunnableForCore(c)
		if !hasWork {
			atomic.StoreUint32(&cpus[c].isIdle, 1)
		}
		schedLockRelease(state)
		if !hasWork {
			waitForEvent()
			atomic.StoreUint32(&cpus[c].isIdle, 0)
		}
		gosched()
	}
}

func ensureIdleGoroutines() {
	if atomic.LoadUint32(&idleStacksInit) == 2 {
		return
	}
	if !atomic.CompareAndSwapUint32(&idleStacksInit, 0, 1) {
		for atomic.LoadUint32(&idleStacksInit) != 2 {
		}
		return
	}

	fn := idleLoop
	fv := *(*_func)(unsafe.Pointer(&fn))
	hw := numHardwareCores()
	stackSz := alignStack(idleGoroutineStackSize)

	for c := uint32(0); c < hw; c++ {
		gcMu.lock()
		stk := malloc(stackSz)
		gcMu.unlock()
		if stk == nil {
			abort()
		}

		ig := &idleGoroutines[c]
		*ig = goroutine{
			stack:    stk,
			stackTop: stk,
			__func: _func{
				f:         fv.f,
				args:      fv.args,
				stackSize: stackSz,
			},
			state:      goroutineNotStarted,
			activeCore: -1,
			pinnedCore: int8(c),
		}
		initGoroutine(unsafe.Pointer(ig))
		cpus[c].idleGoroutine = ig
	}

	atomic.StoreUint32(&idleStacksInit, 2)
}

func canScheduleOnCore(g *goroutine, myCore uint32) bool {
	if g == nil || g.activeCore != -1 {
		return false
	}
	if g.state != goroutineNotStarted && g.state != goroutineReady {
		return false
	}
	if g.pinnedCore >= 0 && uint32(g.pinnedCore) != myCore {
		return false
	}
	return true
}

// schedule selects the context PendSV should restore on the calling core.
//
// PendSV has already disabled local interrupts (cpsid i) and saved outgoing's
// complete software context to outgoing.stackTop before calling schedule.
//go:nowritebarrier
func schedule() bool {
	schedulerSpinAcquire()

	myCore := coreID()
	slot := &cpus[myCore]
	outgoing := slot.currentGoroutine
	idleG := slot.idleGoroutine

	if headGoroutine == nil && idleG == nil {
		slot.targetGoroutine = nil
		slot.lastGoroutine = outgoing
		schedulerSpinRelease()
		return false
	}

	// Do not switch away during panic handling.
	if outgoing != nil {
		switch outgoing.state {
		case goroutinePanicking, goroutineRecovered:
			slot.lastGoroutine = outgoing
			schedulerSpinRelease()
			return false
		}
	}

	allowUserWork := true
	if smpEnabled && myCore != 0 {
		allowUserWork = myCore < activeMaxProcs()
	}
	var next *goroutine

	if allowUserWork && headGoroutine != nil {
		// Fast path 1: direct handoff via this core's targetGoroutine hint.
		if target := slot.targetGoroutine; target != nil {
			slot.targetGoroutine = nil
			if target == outgoing {
				if outgoing.pinnedCore < 0 || uint32(outgoing.pinnedCore) == myCore {
					if outgoing.state == goroutineReady {
						outgoing.state = goroutineRunning
					}
					if outgoing.state == goroutineRunning {
						slot.lastGoroutine = outgoing
						schedulerSpinRelease()
						return false
					}
				}
			} else if canScheduleOnCore(target, myCore) {
				runqRemove(target)
				next = target
			}
		}

		// Fast path 2: O(1) pop from the runnable queue (skips all parked goroutines).
		if next == nil {
			next = runqPopForCore(myCore)
		}

		// Keep outgoing if nothing else is runnable and outgoing is still runnable
		// and permitted on myCore.
		if next == nil && outgoing != nil && outgoing != idleG &&
			(outgoing.state == goroutineRunning || outgoing.state == goroutineReady) &&
			(outgoing.pinnedCore < 0 || uint32(outgoing.pinnedCore) == myCore) {
			next = outgoing
		}
	}

	// Fall back to this core's dedicated idle goroutine when no user goroutine
	// is runnable on myCore (e.g. all user goroutines parked or GOMAXPROCS cap).
	if next == nil && idleG != nil {
		next = idleG
	}

	if next == nil || next == outgoing {
		if outgoing != nil && outgoing.state == goroutineReady {
			outgoing.state = goroutineRunning
		}
		slot.lastGoroutine = outgoing
		schedulerSpinRelease()
		return false
	}

	slot.lastGoroutine = outgoing
	slot.currentGoroutine = next

	var migratedTarget int8 = -1
	var gcWakeTarget int8 = -1
	if outgoing != nil {
		outgoing.activeCore = -1
		switch outgoing.state {
		case goroutineRunning:
			outgoing.state = goroutineReady
			if outgoing != idleG {
				runqPush(outgoing)
				if outgoing.pinnedCore >= 0 && uint32(outgoing.pinnedCore) != myCore {
					migratedTarget = outgoing.pinnedCore
					cpus[outgoing.pinnedCore].targetGoroutine = outgoing
				}
			}
		case goroutineExiting:
			slot.lastGoroutine = nil
			unlinkGoroutine(outgoing)
			retireGoroutine(outgoing)
			if gcEnabled {
				gcWakeTarget = gcWakeLocked()
			}
		}
	}

	next.activeCore = int8(myCore)
	next.state = goroutineRunning
	if next != idleG {
		atomic.StoreUint32(&slot.isIdle, 0)
	}

	schedulerSpinRelease()

	if migratedTarget >= 0 {
		wakeCore(uint32(migratedTarget))
	}
	if gcWakeTarget >= 0 && gcWakeTarget != migratedTarget {
		wakeCore(uint32(gcWakeTarget))
	}
	return true
}

// allocGoroutineStack allocates a goroutine stack from the heap. When the heap
// has no block that large and collect is set, it runs a full collection and
// retries before releasing gcMu. Collecting and retrying under the one lock
// matters with several allocators: gcMu hands off to its waiters in order, so
// releasing it between the collection and the retry lets them take the freed
// memory first, and under steady allocation the retry never succeeds.
func allocGoroutineStack(size uintptr, collect bool) unsafe.Pointer {
	gcMu.lock()
	stack := malloc(size)
	if stack == nil && collect && gcEnabled {
		state := gcStopWorld()
		gc.fullGCLocked()
		gcStartWorld(state)
		stack = malloc(size)
	}
	gcMu.unlock()
	return stack
}

func addGoroutine(f _func) {
	if f.f == nil {
		return
	}

	ensureIdleGoroutines()

	stackSize := f.stackSize
	if stackSize == 0 {
		if headGoroutine == nil && MainStackSize != 0 {
			stackSize = MainStackSize
		} else {
			stackSize = goroutineStackSize
		}
	}

	canWait := !InInterrupt() && getg() != nil
	if !gcEnabled && canWait {
		reapRetiredGoroutines()
	}
	stack := allocGoroutineStack(stackSize, canWait)
	if stack == nil && canWait {
		for tries := 0; stack == nil && tries < 2_000_000 &&
			headGoroutine != nil && headGoroutine.next != headGoroutine; tries++ {
			reapRetiredGoroutines()
			gosched()
			stack = allocGoroutineStack(stackSize, true)
		}
	}
	if stack == nil {
		abort()
	}

	// Allocate the goroutine descriptor on the GC heap (bypassing any active
	// caller arena) so the scheduler ring never points into a temporary arena.
	newGoroutine := (*goroutine)(allocGC(unsafe.Sizeof(goroutine{})))
	*newGoroutine = goroutine{
		stack:    stack,
		stackTop: stack,
		__func: _func{
			f:         f.f,
			args:      f.args,
			stackSize: stackSize,
		},
		state:      goroutineNotStarted,
		activeCore: -1,
		pinnedCore: -1,
	}

	gint := uintptr(unsafe.Pointer(newGoroutine))
	newGoroutine.chacha8.Init64([4]uint64{
		uint64(gint >> 8),
		uint64(gint >> 16),
		uint64(gint >> 24),
		uint64(gint >> 32),
	})

	initGoroutine(unsafe.Pointer(newGoroutine))

	state := schedLockAcquire()

	oldHead := headGoroutine
	headGoroutine = newGoroutine
	if oldHead == nil {
		headGoroutine.next = headGoroutine
		headGoroutine.prev = headGoroutine
	} else {
		headGoroutine.next = oldHead
		headGoroutine.prev = oldHead.prev

		oldHead.prev.next = headGoroutine
		oldHead.prev = headGoroutine
	}
	runqPush(newGoroutine)
	myCore := coreID()

	schedLockRelease(state)

	if smpEnabled {
		wakeIdlePeerCore(myCore)
	}
}

// removeGoroutine terminates the currently executing goroutine.
//go:nowritebarrier
func removeGoroutine(ptr unsafe.Pointer) {
	g := (*goroutine)(ptr)

	state := schedLockAcquire()
	slot := &cpus[coreID()]

	if g != slot.currentGoroutine {
		schedLockRelease(state)
		panic("cannot remove a goroutine that is not currently running")
	}

	g.state = goroutineExiting
	for c := uint32(0); c < maxCores; c++ {
		if cpus[c].targetGoroutine == g {
			cpus[c].targetGoroutine = nil
		}
	}

	schedLockRelease(state)

	for {
		gosched()
	}
}

//go:nowritebarrier
func gopark(ptr unsafe.Pointer) {
	state := schedLockAcquire()
	goparkRestore(ptr, state)
}

// goparkRestore parks a goroutine while schedLock is already held, releases
// schedLock (restoring the caller's interrupt state), and yields until resumed.
//go:nowritebarrier
func goparkRestore(ptr unsafe.Pointer, state uint32) {
	g := (*goroutine)(ptr)
	g.state = goroutineParked

	schedLockRelease(state)

	for g.state == goroutineParked {
		gosched()
	}
}

//go:nowritebarrier
func goready(ptr unsafe.Pointer) bool {
	state := schedLockAcquire()
	localSched, wakeTarget := goreadyLockedWake(ptr)
	schedLockRelease(state)
	if wakeTarget >= 0 {
		wakeCore(uint32(wakeTarget))
	}
	return localSched
}

// goreadyBatch wakes every goroutine in a singly-linked sudog-like wakeup list
// under a single schedLock acquisition.
//go:nowritebarrier
func goreadyWakeSlice(gs []*goroutine) {
	if len(gs) == 0 {
		return
	}
	state := schedLockAcquire()
	var wakeMask uint32
	for _, g := range gs {
		_, wt := goreadyLockedWake(unsafe.Pointer(g))
		if wt >= 0 {
			wakeMask |= uint32(1) << uint32(wt)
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
}

// goreadyLocked requires schedLock to be held.
//go:nowritebarrier
func goreadyLocked(ptr unsafe.Pointer) bool {
	localSched, wakeTarget := goreadyLockedWake(ptr)
	if wakeTarget >= 0 {
		wakeCore(uint32(wakeTarget))
	}
	return localSched
}

// goreadyLockedWake transitions a parked goroutine to ready while schedLock is
// held and returns (pendLocalSchedule, remoteCoreToWake).
//go:nowritebarrier
func goreadyLockedWake(ptr unsafe.Pointer) (bool, int8) {
	g := (*goroutine)(ptr)
	if g == nil || g.state != goroutineParked {
		return false, -1
	}

	myCore := coreID()

	// If g is STILL physically active on some CPU (marked parked just before
	// that CPU's PendSV saved its context), flip its state back to Running in
	// place so neither CPU double-restores g's stack!
	if g.activeCore >= 0 {
		g.state = goroutineRunning
		return false, -1
	}

	g.state = goroutineReady
	runqPush(g)

	if g.pinnedCore >= 0 {
		dst := uint32(g.pinnedCore)
		cpus[dst].targetGoroutine = g
		if dst == myCore {
			return true, -1
		}
		return false, int8(dst)
	}

	if smpEnabled {
		limit := activeMaxProcs()
		for c := uint32(0); c < limit; c++ {
			if c != myCore && atomic.LoadUint32(&cpus[c].isIdle) != 0 {
				cpus[c].targetGoroutine = g
				return false, int8(c)
			}
		}
	}

	cpus[myCore].targetGoroutine = g
	return true, -1
}

//go:nowritebarrier
func goresume(ptr unsafe.Pointer) {
	if goready(ptr) {
		gosched()
	}
}

func runnable(g *goroutine) bool {
	if g == nil || g.activeCore != -1 {
		return false
	}
	return g.state == goroutineNotStarted ||
		g.state == goroutineReady
}

//go:nosplit
//go:nowritebarrier
func getg() *goroutine {
	if !smpEnabled {
		return cpus[0].currentGoroutine
	}
	state := DisableInterrupts()
	g := cpus[coreID()].currentGoroutine
	EnableInterrupts(state)
	return g
}

//go:export getgPtr runtime.getgPtr
//go:nosplit
//go:nowritebarrier
func getgPtr() unsafe.Pointer {
	return unsafe.Pointer(getg())
}

//go:export getgSleepEntry runtime.getgSleepEntry
//go:nosplit
//go:nowritebarrier
func getgSleepEntry() unsafe.Pointer {
	g := getg()
	if g == nil {
		return nil
	}
	return unsafe.Pointer(&g.sleepEntry)
}

// unlinkGoroutine removes g from the runnable ring.
// PRECONDITION: schedLock is held (or inside schedule() under schedulerSpinAcquire).
func unlinkGoroutine(g *goroutine) {
	if gcEnabled && gc.phase == gcMark &&
		gc.scanState == gcScanGoroutines &&
		gc.currentGoroutine == g {

		if g.next == g {
			gc.currentGoroutine = nil
			gc.scanState = gcScanGlobals
			gc.currentAddress = gcGlobalsStart()
			gc.endAddress = gcGlobalsEnd()
		} else {
			gc.currentGoroutine = g.prev
			gc.currentAddress = gc.endAddress
		}
	}

	if g.next == g {
		headGoroutine = nil
	} else {
		g.prev.next = g.next
		g.next.prev = g.prev

		if headGoroutine == g {
			headGoroutine = g.next
		}
	}

	for c := uint32(0); c < maxCores; c++ {
		if cpus[c].targetGoroutine == g {
			cpus[c].targetGoroutine = nil
		}
	}

	runqRemove(g)
	g.next = nil
	g.prev = nil
}

func retireGoroutine(g *goroutine) {
	g.next = retiredGoroutines
	retiredGoroutines = g
	atomic.StoreUint32(&hasRetiredGoroutines, 1)
}

func reapRetiredGoroutines() {
	if atomic.LoadUint32(&hasRetiredGoroutines) == 0 {
		return
	}
	state := schedLockAcquire()
	g := retiredGoroutines
	retiredGoroutines = nil
	atomic.StoreUint32(&hasRetiredGoroutines, 0)
	schedLockRelease(state)

	for g != nil {
		next := g.next
		g.next = nil

		if g.stack != nil {
			gcMu.lock()
			free(g.stack)
			gcMu.unlock()

			g.stack = nil
			g.stackTop = nil
		}

		if !gcEnabled {
			gcMu.lock()
			free(unsafe.Pointer(g))
			gcMu.unlock()
		}

		g = next
	}
}
