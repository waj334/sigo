//go:build arm && !riscv && !xtensa && !fpu

package runtime

// picolibc's setjmp saves r4-r10, fp, sp (ip in Thumb-2) and lr: 40 bytes.
// A sysroot without an FPU saves no VFP registers.
type jmp_buf [5]int64
