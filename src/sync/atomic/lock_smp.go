//go:build smp

package atomic

//sigo:extern archSpinLock runtime.archSpinLock
//sigo:extern archSpinUnlock runtime.archSpinUnlock

func archSpinLock(id uint32)
func archSpinUnlock(id uint32)

const (
	atomicLockStripeBase = 8
	atomicLockStripeMask = 7
)

func atomicStripeFor(addr uintptr) uint32 {
	return atomicLockStripeBase + uint32((addr>>3)&atomicLockStripeMask)
}

func atomicLock(addr uintptr) uint32 {
	state := disableInterrupts()
	archSpinLock(atomicStripeFor(addr))
	return state
}

func atomicUnlock(addr uintptr, state uint32) {
	archSpinUnlock(atomicStripeFor(addr))
	enableInterrupts(state)
}
