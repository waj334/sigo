package runtime

//sigo:extern EnableInterrupts runtime.EnableInterrupts
//sigo:extern DisableInterrupts runtime.DisableInterrupts
//sigo:extern InterruptStatus runtime.InterruptStatus
//sigo:extern InInterrupt runtime.InInterrupt
//sigo:extern InterruptState runtime.InterruptState

func EnableInterrupts(state uint32)
func DisableInterrupts() uint32
func InterruptStatus() uint32
func InInterrupt() bool

// InterruptState returns the platform's local interrupt-mask state; non-zero
// means interrupts are masked on the calling core.
func InterruptState() uint32

//go:export allowAllocFromInterrupt runtime.allowAllocFromInterrupt
var allowAllocFromInterrupt = false
