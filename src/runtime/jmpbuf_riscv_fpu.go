//go:build riscv && fpu

package runtime

// picolibc's setjmp saves ra, s0-s11 and sp, then fs0-fs11 under a
// hardware-float ABI: 56 + 96 bytes with D. The RISC-V sysroots are
// soft-float today, so this is the most it could save, not what it does.
type jmp_buf [19]int64
