//go:build arm

package runtime

import "unsafe"

// archFPUState holds lazily-saved Cortex-M callee-saved VFP registers (s16-s31).
// Kept immediately after goroutine.stack (+16) so goroutine.S accesses valid at
// +20 and regs at +24 on 32-bit ARM:
//   - valid == 0: no saved s16-s31 in regs (never used FP, or saved on PendSV frame)
//   - valid == 1: s16-s31 saved in regs with CPACR disabled
//   - valid == 2: s16-s31 loaded into hardware by UsageFaultHandler (CPACR enabled)
type archFPUState struct {
	valid uint32
	regs  [16]uint32
}

const (
	_ = uint(20 - unsafe.Offsetof(goroutine{}.fpu))
	_ = uint(unsafe.Offsetof(goroutine{}.fpu) - 20)
	_ = uint(24 - (unsafe.Offsetof(goroutine{}.fpu) + unsafe.Offsetof(archFPUState{}.regs)))
	_ = uint((unsafe.Offsetof(goroutine{}.fpu) + unsafe.Offsetof(archFPUState{}.regs)) - 24)
)
