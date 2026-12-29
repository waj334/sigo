//go:build !smp

package runtime

const (
	maxCores   = 1
	smpEnabled = false
)

//go:inline
//go:nosplit
//go:nowritebarrier
func coreID() uint32 {
	return 0
}

//go:inline
//go:nosplit
//go:nowritebarrier
func schedLockAcquireImpl() uint32 {
	return DisableInterrupts()
}

//go:inline
//go:nosplit
//go:nowritebarrier
func schedLockReleaseImpl(state uint32) {
	EnableInterrupts(state)
}

//go:inline
//go:nosplit
//go:nowritebarrier
func schedulerSpinAcquire() {}

//go:inline
//go:nosplit
//go:nowritebarrier
func schedulerSpinRelease() {}

//go:inline
//go:nosplit
//go:nowritebarrier
func wakeCore(_ uint32) {}

//go:inline
//go:nosplit
//go:nowritebarrier
func wakeIdlePeerCore(_ uint32) {}

// archWaitForEvent puts an idle core into a low-power wait state until an
// interrupt or event arrives. Platform packages override this weak default
// with WFE/WFI.
//
//sigo:export archWaitForEvent runtime.archWaitForEvent
//sigo:linkage archWaitForEvent weak
//go:nosplit
//go:nowritebarrier
func archWaitForEvent() {}

//go:inline
//go:nosplit
//go:nowritebarrier
func waitForEvent() {
	archWaitForEvent()
}

//go:inline
//go:nosplit
//go:nowritebarrier
func sendEvent() {}

//go:inline
//go:nosplit
//go:nowritebarrier
func gcStopWorld() uint32 {
	return DisableInterrupts()
}

//go:inline
//go:nosplit
//go:nowritebarrier
func gcStartWorld(state uint32) {
	EnableInterrupts(state)
}

//go:inline
//go:nosplit
//go:nowritebarrier
func gcLock() uint32 {
	return DisableInterrupts()
}

//go:inline
//go:nosplit
//go:nowritebarrier
func gcUnlock(state uint32) {
	EnableInterrupts(state)
}

//go:inline
//go:nosplit
//go:nowritebarrier
func gcBarrierEnabledFast() bool {
	return gcWriteBarrierEnabled != 0
}
