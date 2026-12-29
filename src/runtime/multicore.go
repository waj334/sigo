package runtime

import (
	"sync/atomic"
	"unsafe"
)

const (
	lockIDSched      uint32 = 0
	lockIDLibc       uint32 = 1
	lockIDAtomicBase uint32 = 8 // 8..15

	ipiReasonSched uint32 = 1
	ipiReasonSTW   uint32 = 2
)

// cpuSlot holds per-core scheduler, exception-return, and GC stop-the-world
// state. Keep the first four fields at offsets 0, 4, 8, and 12 on 32-bit
// targets because PendSvHandler in chip/arm/cortexm/goroutine.S accesses them
// directly relative to runtime.currentCPUSlot() / runtime.cpus.
type cpuSlot struct {
	currentGoroutine *goroutine // +0 (32-bit)
	lastGoroutine    *goroutine // +4 (32-bit)
	lastExcReturn    uintptr    // +8 (32-bit)
	lastRestorePSP   uintptr    // +12 (32-bit)
	idleGoroutine    *goroutine
	targetGoroutine  *goroutine
	stwSavedPSP      uintptr
	stwSavedMSP      uintptr
	isIdle           uint32
	stwStopped       uint32
	barrierHead      uint32
	barrierTail      uint32
	ipiPending       uint32
	localWake        *goroutine
	slabAllocBytes   uintptr
	_pad             [1]uintptr
}

//sigo:extern _numCores runtime._numCores
var _numCores uintptr

//sigo:export cpus runtime.cpus
var cpus [maxCores]cpuSlot

var (
	idleGoroutines [maxCores]goroutine
	idleStacksInit uint32
	gomaxprocsVal  uint32
)

func numHardwareCores() uint32 {
	n := uint32(_numCores)
	if n == 0 {
		n = 1
	}
	if n > maxCores {
		n = maxCores
	}
	return n
}

func activeMaxProcs() uint32 {
	v := atomic.LoadUint32(&gomaxprocsVal)
	if v == 0 {
		n := numHardwareCores()
		if atomic.CompareAndSwapUint32(&gomaxprocsVal, 0, n) {
			return n
		}
		v = atomic.LoadUint32(&gomaxprocsVal)
	}
	return v
}

// currentCPUSlot returns a pointer to the calling CPU core's cpuSlot.
// Called from PendSvHandler in exception context.
//
//go:export currentCPUSlot runtime.currentCPUSlot
//go:nosplit
//go:nowritebarrier
func currentCPUSlot() unsafe.Pointer {
	return unsafe.Pointer(&cpus[coreID()])
}

// lastExcReturnForCore returns the most recent EXC_RETURN observed by PendSV on
// the calling core (used by HardFault diagnostics).
//
//go:export currentLastExcReturn runtime.currentLastExcReturn
//go:nosplit
//go:nowritebarrier
func currentLastExcReturn() uintptr {
	return cpus[coreID()].lastExcReturn
}

// currentLastRestorePSP returns the most recent PSP restored by PendSV on the
// calling core (used by HardFault diagnostics).
//
//go:export currentLastRestorePSP runtime.currentLastRestorePSP
//go:nosplit
//go:nowritebarrier
func currentLastRestorePSP() uintptr {
	return cpus[coreID()].lastRestorePSP
}

//go:export schedLockAcquire runtime.schedLockAcquire
//go:nosplit
//go:nowritebarrier
func schedLockAcquire() uint32 {
	return schedLockAcquireImpl()
}

//go:export schedLockRelease runtime.schedLockRelease
//go:nosplit
//go:nowritebarrier
func schedLockRelease(state uint32) {
	schedLockReleaseImpl(state)
}

// CoreID returns the zero-based hardware core index on which the caller is
// currently executing (always 0 on single-core targets).
func CoreID() int {
	return int(coreID())
}

// NumCPU returns the number of hardware CPU cores configured for this target.
func NumCPU() int {
	return int(numHardwareCores())
}

// GOMAXPROCS sets the maximum number of CPU cores that may execute user
// goroutines simultaneously and returns the previous setting. If n < 1, it
// returns the current setting without changing it. Values above NumCPU() are
// clamped to NumCPU().
func GOMAXPROCS(n int) int {
	prev := int(activeMaxProcs())
	if n < 1 {
		return prev
	}
	hw := int(numHardwareCores())
	if n > hw {
		n = hw
	}
	atomic.StoreUint32(&gomaxprocsVal, uint32(n))
	if smpEnabled {
		for c := uint32(1); c < uint32(hw); c++ {
			wakeCore(c)
		}
	}
	gosched()
	return prev
}

// PinToCore pins the calling goroutine to the specified zero-based core index.
// If the goroutine is currently executing on a different core, PinToCore
// migrates it before returning so CoreID() == core upon return.
func PinToCore(core int) {
	if InInterrupt() {
		panic("runtime: PinToCore from interrupt context")
	}
	hw := int(numHardwareCores())
	if core < 0 || core >= hw {
		panic("runtime: PinToCore core index out of range")
	}
	state := schedLockAcquire()
	g := cpus[coreID()].currentGoroutine
	if g == nil {
		schedLockRelease(state)
		return
	}
	g.pinnedCore = int8(core)
	myCore := int(coreID())
	schedLockRelease(state)

	if myCore != core {
		wakeCore(uint32(core))
		for int(coreID()) != core {
			gosched()
		}
	}
}

// UnpinCore clears any explicit PinToCore affinity on the calling goroutine
// (unless it is still locked via LockOSThread).
func UnpinCore() {
	if InInterrupt() {
		panic("runtime: UnpinCore from interrupt context")
	}
	state := schedLockAcquire()
	g := cpus[coreID()].currentGoroutine
	if g != nil && g.lockOSCount == 0 {
		g.pinnedCore = -1
	}
	schedLockRelease(state)
}

// LockOSThread wires the calling goroutine to its current hardware CPU core
// until a matching number of UnlockOSThread calls have completed.
func LockOSThread() {
	if InInterrupt() {
		panic("runtime: LockOSThread from interrupt context")
	}
	state := schedLockAcquire()
	c := coreID()
	g := cpus[c].currentGoroutine
	if g != nil {
		if g.lockOSCount == 0 && g.pinnedCore < 0 {
			g.pinnedCore = int8(c)
		}
		g.lockOSCount++
	}
	schedLockRelease(state)
}

// UnlockOSThread undoes an earlier LockOSThread call. If the nesting count
// reaches zero, the goroutine becomes eligible to run on any active core.
func UnlockOSThread() {
	if InInterrupt() {
		panic("runtime: UnlockOSThread from interrupt context")
	}
	state := schedLockAcquire()
	g := cpus[coreID()].currentGoroutine
	if g != nil && g.lockOSCount > 0 {
		g.lockOSCount--
		if g.lockOSCount == 0 {
			g.pinnedCore = -1
		}
	}
	schedLockRelease(state)
}
