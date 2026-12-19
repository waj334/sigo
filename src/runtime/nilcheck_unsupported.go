//go:build nilguard && (!arm || riscv || xtensa)

package runtime

// The nilguard build tag leaves the compiler's nil checks for accesses near
// address 0 to a fault the platform raises for them. Only Cortex-M platforms
// with an ARMv7-M MPU (pkg.si-go.dev/chip/arm/cortexm) provide one.
var _ = nilguardIsOnlySupportedOnCortexM
