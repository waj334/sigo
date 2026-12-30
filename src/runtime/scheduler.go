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

// Low tag bits stored in goroutine.stackTop by voluntary cooperative switches
// (runtime.archCoopSwitch / runtime.archCoopSwitchToPendSV). Stack pointers
// are at least 4-byte aligned on all supported ISAs (ARM, RISC-V, Xtensa), so
// bits [1:0] distinguish cooperative frames from full trap/exception frames (0):
//   - stackTopTagCoop: saved cooperatively (callee-saved registers only)
//   - stackTopTagFP:   callee-saved FP registers are included in the frame
const (
	stackTopTagCoop uintptr = 1 << 0
	stackTopTagFP   uintptr = 1 << 1
	stackTopTagMask uintptr = stackTopTagCoop | stackTopTagFP
)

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

// Keep stackTop (+0), __func (+4..+16), stack (+16), and fpu (+20) at fixed
// offsets for PendSvHandler and UsageFaultHandler in chip/arm/cortexm/goroutine.S.
type goroutine struct {
	stackTop    unsafe.Pointer
	__func      _func
	stack       unsafe.Pointer
	fpu         archFPUState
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
	chacha8     *chacha8rand.State

	waitNext     *goroutine
	waitAddr     unsafe.Pointer
	condWaitNext *goroutine
	condWaitAddr unsafe.Pointer
	runNext      *goroutine
	inRunQ       bool
	chanSudog    sudog
	chanVal4     uint32
	cheaprand    uint32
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
	freeGoroutineStacks  uintptr
	goroutineStackSize   uintptr

	// coopSwitchScratch provides a tiny per-core scratch stack used only during
	// archCoopSwitchToPendSV's trap entry so exception stacking never touches
	// either the outgoing goroutine's stack (already released on SMP) or the
	// core's idle goroutine stack.
	coopSwitchScratch [maxCores][128]uintptr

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

// archIdleWait puts an idle core to sleep until woken by a scheduler interrupt
// or cross-core IPI, then restores savedState. Targets with interrupt-driven
// IPIs override this with WFI while interrupts remain masked so an IPI arriving
// after releasing schedLock stays pending and wakes WFI immediately, while SEV
// from peer spinlocks does not spuriously wake idle cores.
//
//sigo:export archIdleWait runtime.archIdleWait
//sigo:linkage archIdleWait weak
//go:nosplit
//go:nowritebarrier
func archIdleWait(savedState uint32) {
	EnableInterrupts(savedState)
	waitForEvent()
}

func idleLoop() {
	for {
		if !gcEnabled {
			reapRetiredGoroutines()
		}
		c := coreID()
		state := schedLockAcquire()
		lwWake := flushLocalWakeLocked(c, &cpus[c])
		hasWork := hasRunnableForCore(c)
		if !hasWork {
			atomic.StoreUint32(&cpus[c].isIdle, 1)
		}
		if smpEnabled {
			schedulerSpinRelease()
		}
		if lwWake >= 0 {
			wakeCore(uint32(lwWake))
		}
		if !hasWork {
			archIdleWait(state)
			atomic.StoreUint32(&cpus[c].isIdle, 0)
			continue
		}
		EnableInterrupts(state)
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
		st := gcLock()
		stk := malloc(stackSz)
		gcUnlock(st)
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

// archCoopSwitchReady reports whether the target architecture implements
// voluntary cooperative goroutine switching (runtime.archCoopSwitch /
// runtime.archCoopSwitchToPendSV). Targets override these weak defaults in
// assembly (e.g. chip/arm/cortexm/goroutine.S).
//
//sigo:export archCoopSwitchReady runtime.archCoopSwitchReady
//sigo:linkage archCoopSwitchReady weak
//go:nosplit
//go:nowritebarrier
func archCoopSwitchReady() bool {
	return false
}

//sigo:export archCoopSwitch runtime.archCoopSwitch
//sigo:linkage archCoopSwitch weak
//go:nosplit
//go:nowritebarrier
func archCoopSwitch(outgoing, next *goroutine, savedPrimask uint32, activeCorePtr *int8) bool {
	return false
}

//sigo:export archCoopSwitchToPendSV runtime.archCoopSwitchToPendSV
//sigo:linkage archCoopSwitchToPendSV weak
//go:nosplit
//go:nowritebarrier
func archCoopSwitchToPendSV(outgoing *goroutine, slot *cpuSlot, idleScratchSP uintptr, activeCorePtr *int8) bool {
	return false
}

// flushLocalWakeLocked promotes any goroutine stashed in slot.localWake by a
// lock-free SMP channel handoff into the scheduler run queues.
// PRECONDITION: schedLock (or schedulerSpinAcquire) is held.
//
//go:nosplit
//go:nowritebarrier
func flushLocalWakeLocked(myCore uint32, slot *cpuSlot) int8 {
	if !smpEnabled {
		return -1
	}
	lw := slot.localWake
	if lw == nil {
		return -1
	}
	slot.localWake = nil
	_, wt := goreadyLockedWakeLocal(unsafe.Pointer(lw), false)
	return wt
}

// setTargetGoroutine places g in cpus[dst].targetGoroutine, pushing any
// displaced target onto the global runnable queue so it is never lost.
// PRECONDITION: schedLock (or schedulerSpinAcquire) is held.
//
//go:nosplit
//go:nowritebarrier
func setTargetGoroutine(dst uint32, g *goroutine) {
	old := cpus[dst].targetGoroutine
	if old != nil && old != g {
		runqPush(old)
	}
	cpus[dst].targetGoroutine = g
}

// popNextForCore selects the next runnable user goroutine for myCore in O(1)
// time: first from this core's owned targetGoroutine slot, then from runHead,
// and on SMP by stealing an eligible targetGoroutine from a peer core.
// PRECONDITION: schedLock (or schedulerSpinAcquire) is held.
//
//go:nosplit
//go:nowritebarrier
func popNextForCore(myCore uint32, slot *cpuSlot) *goroutine {
	if target := slot.targetGoroutine; target != nil {
		slot.targetGoroutine = nil
		if canScheduleOnCore(target, myCore) {
			if target.inRunQ {
				runqRemove(target)
			}
			return target
		}
	}
	if next := runqPopForCore(myCore); next != nil {
		return next
	}
	if smpEnabled {
		limit := activeMaxProcs()
		for c := uint32(0); c < limit; c++ {
			if c == myCore {
				continue
			}
			if t := cpus[c].targetGoroutine; canScheduleOnCore(t, myCore) {
				cpus[c].targetGoroutine = nil
				if t.inRunQ {
					runqRemove(t)
				}
				return t
			}
		}
	}
	return nil
}

// schedule selects the context PendSV should restore on the calling core.
//
// PendSV has already disabled local interrupts (cpsid i) and saved outgoing's
// complete software context to outgoing.stackTop before calling schedule.
//
//go:nowritebarrier
func schedule() bool {
	schedulerSpinAcquire()

	myCore := coreID()
	slot := &cpus[myCore]
	if smpEnabled && slot.ipiPending != 0 {
		atomic.StoreUint32(&slot.ipiPending, 0)
	}
	localWakeTarget := flushLocalWakeLocked(myCore, slot)
	outgoing := slot.currentGoroutine
	idleG := slot.idleGoroutine

	if headGoroutine == nil && idleG == nil {
		slot.targetGoroutine = nil
		slot.lastGoroutine = outgoing
		schedulerSpinRelease()
		if localWakeTarget >= 0 {
			wakeCore(uint32(localWakeTarget))
		}
		return false
	}

	// Do not switch away during panic handling.
	if outgoing != nil {
		switch outgoing.state {
		case goroutinePanicking, goroutineRecovered:
			slot.lastGoroutine = outgoing
			schedulerSpinRelease()
			if localWakeTarget >= 0 {
				wakeCore(uint32(localWakeTarget))
			}
			return false
		}
	}

	allowUserWork := true
	if smpEnabled && myCore != 0 {
		allowUserWork = myCore < activeMaxProcs()
	}
	var next *goroutine

	if allowUserWork && headGoroutine != nil {
		// Fast path 1: owned targetGoroutine slot (no runqPush/runqRemove round-trip).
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
						if localWakeTarget >= 0 {
							wakeCore(uint32(localWakeTarget))
						}
						return false
					}
				}
			} else if canScheduleOnCore(target, myCore) {
				if target.inRunQ {
					runqRemove(target)
				}
				next = target
			}
		}

		// Fast path 2: O(1) pop from runnable queue or SMP peer target steal.
		if next == nil {
			next = runqPopForCore(myCore)
		}
		if next == nil && smpEnabled {
			limit := activeMaxProcs()
			for c := uint32(0); c < limit; c++ {
				if c == myCore {
					continue
				}
				if t := cpus[c].targetGoroutine; canScheduleOnCore(t, myCore) {
					cpus[c].targetGoroutine = nil
					if t.inRunQ {
						runqRemove(t)
					}
					next = t
					break
				}
			}
		}

		// Keep outgoing if nothing else is runnable and outgoing is still runnable
		// and permitted on myCore.
		if next == nil && outgoing != nil && outgoing != idleG &&
			(outgoing.state == goroutineRunning || outgoing.state == goroutineReady) &&
			(outgoing.pinnedCore < 0 || uint32(outgoing.pinnedCore) == myCore) {
			next = outgoing
		}
	} else if !allowUserWork && slot.targetGoroutine != nil {
		// Evict any target left on a core above GOMAXPROCS back to runq.
		t := slot.targetGoroutine
		slot.targetGoroutine = nil
		if t.state == goroutineReady || t.state == goroutineNotStarted {
			runqPush(t)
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
		if localWakeTarget >= 0 {
			wakeCore(uint32(localWakeTarget))
		}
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
				if outgoing.pinnedCore >= 0 && uint32(outgoing.pinnedCore) != myCore {
					migratedTarget = outgoing.pinnedCore
					setTargetGoroutine(uint32(outgoing.pinnedCore), outgoing)
				} else {
					runqPush(outgoing)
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
	if next != idleG && slot.isIdle != 0 {
		atomic.StoreUint32(&slot.isIdle, 0)
	}

	schedulerSpinRelease()

	if migratedTarget >= 0 {
		wakeCore(uint32(migratedTarget))
	}
	if gcWakeTarget >= 0 && gcWakeTarget != migratedTarget {
		wakeCore(uint32(gcWakeTarget))
	}
	if localWakeTarget >= 0 && localWakeTarget != migratedTarget && localWakeTarget != gcWakeTarget {
		wakeCore(uint32(localWakeTarget))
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
	stdPool := size == goroutineStackSize && size >= unsafe.Sizeof(uintptr(0))
	st := gcLock()
	if stdPool {
		if freeGoroutineStacks == 0 && atomic.LoadUint32(&hasRetiredGoroutines) != 0 {
			reapRetiredGoroutinesLocked()
		}
		if freeGoroutineStacks != 0 {
			stk := unsafe.Pointer(freeGoroutineStacks)
			freeGoroutineStacks = *(*uintptr)(stk)
			gcUnlock(st)
			memset(stk, 0, size)
			return stk
		}
	}
	stack := malloc(size)
	if stack == nil {
		reapRetiredGoroutinesLocked()
		if stdPool && freeGoroutineStacks != 0 {
			stk := unsafe.Pointer(freeGoroutineStacks)
			freeGoroutineStacks = *(*uintptr)(stk)
			gcUnlock(st)
			memset(stk, 0, size)
			return stk
		}
		if !stdPool {
			drainGoroutineStackPoolLocked()
		}
		if gcEnabled {
			gc.drainFreeSpansLocked()
		}
		stack = malloc(size)
	}
	if stack == nil && collect && gcEnabled {
		state := gcStopWorld()
		gc.fullGCLocked()
		gc.drainFreeSpansLocked()
		gcStartWorld(state)
		reapRetiredGoroutinesLocked()
		if stdPool && freeGoroutineStacks != 0 {
			stk := unsafe.Pointer(freeGoroutineStacks)
			freeGoroutineStacks = *(*uintptr)(stk)
			gcUnlock(st)
			memset(stk, 0, size)
			return stk
		}
		if !stdPool {
			drainGoroutineStackPoolLocked()
		}
		stack = malloc(size)
	}
	gcUnlock(st)
	return stack
}

// otherGoroutinesCanProgress reports whether any goroutine other than myG
// (and gcmainG) can make progress and potentially exit to free stack memory.
//
//go:nosplit
//go:nowritebarrier
func otherGoroutinesCanProgress(myG *goroutine) bool {
	if atomic.LoadUint32(&hasRetiredGoroutines) != 0 {
		return true
	}
	state := schedLockAcquire()
	canProgress := false
	if headGoroutine != nil {
		g := headGoroutine
		for {
			if g != myG && g != gcmainG {
				if g.activeCore >= 0 || g.state != goroutineParked || g.sleepEntry.g != nil {
					canProgress = true
					break
				}
			}
			g = g.next
			if g == headGoroutine {
				break
			}
		}
	}
	schedLockRelease(state)
	return canProgress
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
		myG := getg()
		for tries := 0; stack == nil && tries < 2_000_000 &&
			otherGoroutinesCanProgress(myG); tries++ {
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
//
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
		if cpus[c].localWake == g {
			cpus[c].localWake = nil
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

// parkSwitchLocked parks g and switches directly to the next runnable goroutine
// via cooperative assembly switching when available, falling back to PendSV
// when no runnable user goroutine exists (idle) or on targets without
// archCoopSwitch.
//
// PRECONDITION: schedLock is held, g.state == goroutineParked.
// Always releases schedLock and restores savedPrimask before returning.
//
//go:nowritebarrier
func parkSwitchLocked(g *goroutine, savedPrimask uint32, wakeA int8, wakeB int8) {
	if archCoopSwitchReady() && !InInterrupt() {
		myCore := coreID()
		slot := &cpus[myCore]
		if smpEnabled {
			if lw := slot.localWake; lw != nil {
				slot.localWake = nil
				_, lwWake := goreadyLockedWakeLocal(unsafe.Pointer(lw), true)
				if lwWake >= 0 {
					if wakeA < 0 {
						wakeA = lwWake
					} else if wakeB < 0 && wakeA != lwWake {
						wakeB = lwWake
					}
				}
			}
		}
		allowUserWork := !smpEnabled || myCore == 0 || myCore < activeMaxProcs()
		var next *goroutine
		if allowUserWork {
			next = popNextForCore(myCore, slot)
		}
		if next != nil && next != g {
			if (uintptr(next.stackTop) & stackTopTagCoop) != 0 {
				slot.lastGoroutine = g
				slot.currentGoroutine = next
				next.activeCore = int8(myCore)
				next.state = goroutineRunning
				if slot.isIdle != 0 {
					atomic.StoreUint32(&slot.isIdle, 0)
				}
				if !smpEnabled {
					g.activeCore = -1
				}
				if wakeA >= 0 {
					wakeCore(uint32(wakeA))
				}
				if wakeB >= 0 && wakeB != wakeA {
					wakeCore(uint32(wakeB))
				}
				// archCoopSwitch saves g, sets g.activeCore = -1 and releases
				// schedulerSpinLock on SMP, switches SP to next, restores
				// next's callee-saved context, and restores savedPrimask.
				archCoopSwitch(g, next, savedPrimask, &g.activeCore)
				// When g later resumes (either via coopSwitch or PendSV
				// promotion), ensure the caller's interrupt mask is restored.
				if savedPrimask != 0 {
					EnableInterrupts(savedPrimask)
				}
				return
			}
			// next has a trap/PendSV frame (first run or preempted by tick):
			// still save g cooperatively so the very next hop enters fast
			// coopSwitch, then hand off through the trap/PendSV path using
			// this core's private scratch stack.
			setTargetGoroutine(myCore, next)
			if wakeA >= 0 {
				wakeCore(uint32(wakeA))
			}
			if wakeB >= 0 && wakeB != wakeA {
				wakeCore(uint32(wakeB))
			}
			scratchTop := (uintptr(unsafe.Pointer(&coopSwitchScratch[myCore][0])) + unsafe.Sizeof(coopSwitchScratch[0])) &^ 15
			archCoopSwitchToPendSV(g, slot, scratchTop, &g.activeCore)
			if savedPrimask != 0 {
				EnableInterrupts(savedPrimask)
			}
			return
		}
	}

	schedLockRelease(0)
	if wakeA >= 0 {
		wakeCore(uint32(wakeA))
	}
	if wakeB >= 0 && wakeB != wakeA {
		wakeCore(uint32(wakeB))
	}
	for g.state == goroutineParked {
		gosched()
	}
	EnableInterrupts(savedPrimask)
}

// goparkRestore parks a goroutine while schedLock is already held, releases
// schedLock (restoring the caller's interrupt state), and yields until resumed.
//
//go:nowritebarrier
func goparkRestore(ptr unsafe.Pointer, state uint32) {
	g := (*goroutine)(ptr)
	g.state = goroutineParked
	parkSwitchLocked(g, state, -1, -1)
}

//go:nowritebarrier
func goready(ptr unsafe.Pointer) bool {
	state := schedLockAcquire()
	localSched, wakeTarget := goreadyLockedWakeLocal(ptr, false)
	schedLockRelease(state)
	if wakeTarget >= 0 {
		wakeCore(uint32(wakeTarget))
	}
	return localSched
}

// goreadyLocal readies a parked goroutine while preferring the calling core
// when no other runnable work is queued locally. Used for unbuffered channel
// handoffs so 1-to-1 ping-pong does not bounce across SMP cores via IPIs.
//
//go:nowritebarrier
func goreadyLocal(ptr unsafe.Pointer) bool {
	state := schedLockAcquire()
	localSched, wakeTarget := goreadyLockedWakeLocal(ptr, true)
	schedLockRelease(state)
	if wakeTarget >= 0 {
		wakeCore(uint32(wakeTarget))
	}
	return localSched
}

// goreadyBatch wakes every goroutine in a singly-linked sudog-like wakeup list
// under a single schedLock acquisition.
//
//go:nowritebarrier
func goreadyWakeSlice(gs []*goroutine) {
	if len(gs) == 0 {
		return
	}
	state := schedLockAcquire()
	var wakeMask uint32
	for _, g := range gs {
		_, wt := goreadyLockedWakeLocal(unsafe.Pointer(g), false)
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
//
//go:nowritebarrier
func goreadyLocked(ptr unsafe.Pointer) bool {
	localSched, wakeTarget := goreadyLockedWakeLocal(ptr, false)
	if wakeTarget >= 0 {
		wakeCore(uint32(wakeTarget))
	}
	return localSched
}

// goreadyLockedWake transitions a parked goroutine to ready while schedLock is
// held and returns (pendLocalSchedule, remoteCoreToWake).
//
//go:nowritebarrier
func goreadyLockedWake(ptr unsafe.Pointer) (bool, int8) {
	return goreadyLockedWakeLocal(ptr, false)
}

// goreadyLockedWakeLocal transitions a parked goroutine to ready while
// schedLock is held. The chosen core's targetGoroutine owns the runnable slot
// directly (displacing any prior target to runq) to avoid runqPush+runqRemove
// churn on 1-to-1 handoffs.
//
//go:nowritebarrier
func goreadyLockedWakeLocal(ptr unsafe.Pointer, preferLocal bool) (bool, int8) {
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

	if g.pinnedCore >= 0 {
		dst := uint32(g.pinnedCore)
		setTargetGoroutine(dst, g)
		if dst == myCore {
			return true, -1
		}
		return false, int8(dst)
	}

	if smpEnabled {
		if preferLocal && cpus[myCore].targetGoroutine == nil && runHead == nil {
			cpus[myCore].targetGoroutine = g
			return true, -1
		}
		limit := activeMaxProcs()
		for c := uint32(0); c < limit; c++ {
			if c != myCore && atomic.LoadUint32(&cpus[c].isIdle) != 0 {
				setTargetGoroutine(c, g)
				return false, int8(c)
			}
		}
	}

	setTargetGoroutine(myCore, g)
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
//
//go:nowritebarrier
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
		if cpus[c].localWake == g {
			cpus[c].localWake = nil
		}
	}

	runqRemove(g)
	g.next = nil
	g.prev = nil
}

//go:nowritebarrier
func retireGoroutine(g *goroutine) {
	g.next = retiredGoroutines
	retiredGoroutines = g
	atomic.StoreUint32(&hasRetiredGoroutines, 1)
}

// drainGoroutineStackPoolLocked releases cached standard-sized goroutine
// stacks back to the C heap when an allocation runs low on memory.
// PRECONDITION: gcLock is held.
//
//go:nosplit
//go:nowritebarrier
func drainGoroutineStackPoolLocked() {
	for freeGoroutineStacks != 0 {
		stk := unsafe.Pointer(freeGoroutineStacks)
		freeGoroutineStacks = *(*uintptr)(stk)
		free(stk)
	}
}

// reapRetiredGoroutinesLocked frees or pools stacks of exited goroutines while
// gcLock is already held. Used by OOM recovery and fullGC paths so unreaped
// stacks do not trigger spurious out-of-memory aborts or false GC retention.
// PRECONDITION: gcLock is held.
//
//go:nosplit
//go:nowritebarrier
func reapRetiredGoroutinesLocked() {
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
			if g.__func.stackSize == goroutineStackSize && goroutineStackSize >= unsafe.Sizeof(uintptr(0)) {
				*(*uintptr)(g.stack) = freeGoroutineStacks
				freeGoroutineStacks = uintptr(g.stack)
			} else {
				free(g.stack)
			}
			g.stack = nil
			g.stackTop = nil
		}
		if !gcEnabled {
			free(unsafe.Pointer(g))
		}
		g = next
	}
}

func reapRetiredGoroutines() {
	if atomic.LoadUint32(&hasRetiredGoroutines) == 0 {
		return
	}
	st := gcLock()
	reapRetiredGoroutinesLocked()
	gcUnlock(st)
}
