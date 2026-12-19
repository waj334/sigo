//go:build riscv && !fpu

package runtime

// picolibc's setjmp saves ra, s0-s11 and sp: 56 bytes. The RISC-V
// sysroots use the soft-float ilp32 ABI, so no FP registers.
type jmp_buf [7]int64
