//go:build smp

package runtime

import "sync/atomic"

const (
	maxCores   = 4
	smpEnabled = true
)

//sigo:extern archCoreID runtime.archCoreID
//sigo:extern archSpinLock runtime.archSpinLock
//sigo:extern archSpinUnlock runtime.archSpinUnlock
//sigo:extern archWakeCore runtime.archWakeCore
//sigo:extern archWaitForEvent runtime.archWaitForEvent
//sigo:extern archSendEvent runtime.archSendEvent

func archCoreID() uint32
func archSpinLock(id uint32)
func archSpinUnlock(id uint32)
func archWakeCore(core uint32, reason uint32)
func archWaitForEvent()
func archSendEvent()

var (
	// cpusOnline tracks which cores have entered the scheduler and enabled
	// cross-core IPIs (bit 0 = Core 0).
	cpusOnline uint32 = 1

	// gcSTWRequested is non-zero while a stop-the-world GC pause is active.
	//
	//go:export gcSTWRequested runtime.gcSTWRequested
	gcSTWRequested uint32
)

//go:nosplit
//go:nowritebarrier
func coreID() uint32 {
	id := archCoreID()
	if id >= maxCores {
		return 0
	}
	return id
}

//go:nosplit
//go:nowritebarrier
func schedLockAcquireImpl() uint32 {
	state := DisableInterrupts()
	archSpinLock(lockIDSched)
	return state
}

//go:nosplit
//go:nowritebarrier
func schedLockReleaseImpl(state uint32) {
	archSpinUnlock(lockIDSched)
	EnableInterrupts(state)
}

//go:nosplit
//go:nowritebarrier
func schedulerSpinAcquire() {
	archSpinLock(lockIDSched)
}

//go:nosplit
//go:nowritebarrier
func schedulerSpinRelease() {
	archSpinUnlock(lockIDSched)
}

//go:nosplit
//go:nowritebarrier
func wakeCore(core uint32) {
	if core >= numHardwareCores() || core == coreID() {
		return
	}
	if (atomic.LoadUint32(&cpusOnline) & (uint32(1) << core)) == 0 {
		return
	}
	if atomic.SwapUint32(&cpus[core].ipiPending, 1) != 0 {
		return
	}
	archWakeCore(core, ipiReasonSched)
	archSendEvent()
}

//go:nosplit
//go:nowritebarrier
func wakeIdlePeerCore(myCore uint32) {
	limit := activeMaxProcs()
	online := atomic.LoadUint32(&cpusOnline)
	for c := uint32(0); c < limit; c++ {
		if c == myCore || (online&(uint32(1)<<c)) == 0 {
			continue
		}
		if atomic.LoadUint32(&cpus[c].isIdle) != 0 {
			if atomic.SwapUint32(&cpus[c].ipiPending, 1) == 0 {
				archWakeCore(c, ipiReasonSched)
				archSendEvent()
			}
			return
		}
	}
}

//go:inline
//go:nosplit
//go:nowritebarrier
func gcLock() uint32 {
	gcMu.lockShort()
	return 0
}

//go:inline
//go:nosplit
//go:nowritebarrier
func gcUnlock(_ uint32) {
	gcMu.unlock()
}

//go:inline
//go:nosplit
//go:nowritebarrier
func gcBarrierEnabledFast() bool {
	return atomic.LoadUint32(&gcWriteBarrierEnabled) != 0
}

//go:nosplit
//go:nowritebarrier
func waitForEvent() {
	archWaitForEvent()
}

//go:nosplit
//go:nowritebarrier
func sendEvent() {
	archSendEvent()
}

// gcStopWorld parks all online peer cores in their IPI handler with callee-saved
// registers spilled onto MSP and PSP recorded in cpus[c].stwSavedPSP, then
// disables local interrupts on the collector core.
// PRECONDITION: gcMu is held.
//
//go:nosplit
//go:nowritebarrier
func gcStopWorld() uint32 {
	// Mask interrupts before reading the core ID. Callers hold only gcMu, a
	// sleeping mutex, so PendSV could otherwise migrate this goroutine to
	// another core after coreID, and it would then wait for itself to stop.
	// Peers still take the STW IPI: gcMu admits one requester at a time.
	state := DisableInterrupts()
	myCore := coreID()
	online := atomic.LoadUint32(&cpusOnline)
	peers := online &^ (uint32(1) << myCore)
	if peers == 0 {
		return state
	}

	for c := uint32(0); c < maxCores; c++ {
		if (peers & (uint32(1) << c)) != 0 {
			atomic.StoreUint32(&cpus[c].stwStopped, 0)
		}
	}

	atomic.StoreUint32(&gcSTWRequested, 1)
	archSendEvent()

	for c := uint32(0); c < maxCores; c++ {
		if (peers & (uint32(1) << c)) != 0 {
			archWakeCore(c, ipiReasonSTW)
		}
	}

	for c := uint32(0); c < maxCores; c++ {
		if (peers & (uint32(1) << c)) != 0 {
			spins := uint32(0)
			for atomic.LoadUint32(&cpus[c].stwStopped) == 0 {
				spins++
				if (spins & 0xFF) == 0 {
					// Re-check online mask and re-poke in case peer just unmasked IRQs.
					if (atomic.LoadUint32(&cpusOnline) & (uint32(1) << c)) == 0 {
						break
					}
					archWakeCore(c, ipiReasonSTW)
					archSendEvent()
				}
			}
		}
	}

	return state
}

// gcStartWorld releases peer cores parked by gcStopWorld and restores local
// interrupt state on the collector core.
//
//go:nosplit
//go:nowritebarrier
func gcStartWorld(state uint32) {
	if atomic.LoadUint32(&gcSTWRequested) != 0 {
		atomic.StoreUint32(&gcSTWRequested, 0)
		archSendEvent()
	}
	EnableInterrupts(state)
}

// handleIPI is invoked from the platform's cross-core interrupt assembly stub
// after pushing callee-saved registers onto MSP.
//
//go:export handleIPI runtime.handleIPI
//go:nosplit
//go:nowritebarrier
func handleIPI(reason uint32, savedPSP uintptr, savedMSP uintptr) {
	if atomic.LoadUint32(&gcSTWRequested) != 0 || (reason&ipiReasonSTW) != 0 {
		c := coreID()
		cpus[c].stwSavedPSP = savedPSP
		cpus[c].stwSavedMSP = savedMSP
		atomic.StoreUint32(&cpus[c].stwStopped, 1)
		archSendEvent()

		for atomic.LoadUint32(&gcSTWRequested) != 0 {
			// A requester that ended the last pause and began the next one
			// before this core woke has cleared stwStopped again: this core
			// is still parked, so acknowledge the new pause too.
			if atomic.LoadUint32(&cpus[c].stwStopped) == 0 {
				atomic.StoreUint32(&cpus[c].stwStopped, 1)
				archSendEvent()
			}
			archWaitForEvent()
		}
		atomic.StoreUint32(&cpus[c].stwStopped, 0)
	}

	if (reason & ipiReasonSched) != 0 {
		atomic.StoreUint32(&cpus[coreID()].ipiPending, 0)
		gosched()
	}
}

// initSecondaryCoreRuntime marks a newly booted secondary core online right
// before it enables interrupts and enters PendSV scheduling.
//
//go:export initSecondaryCoreRuntime runtime.initSecondaryCoreRuntime
//go:nosplit
//go:nowritebarrier
func initSecondaryCoreRuntime() {
	c := coreID()
	if c == 0 || c >= maxCores {
		return
	}
	for {
		old := atomic.LoadUint32(&cpusOnline)
		if atomic.CompareAndSwapUint32(&cpusOnline, old, old|(uint32(1)<<c)) {
			break
		}
	}
}
