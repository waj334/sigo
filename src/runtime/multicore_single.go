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

//go:inline
//go:nosplit
//go:nowritebarrier
func waitForEvent() {}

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
