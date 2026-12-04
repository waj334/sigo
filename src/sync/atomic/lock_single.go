//go:build !smp

package atomic

func atomicLock(_ uintptr) uint32 {
	return disableInterrupts()
}

func atomicUnlock(_ uintptr, state uint32) {
	enableInterrupts(state)
}
