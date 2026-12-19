//go:build arm && !riscv && !xtensa && fpu

package runtime

// picolibc's setjmp saves r4-r10, fp, sp (ip in Thumb-2) and lr, then VFP
// d8-d15: 104 bytes. The fpu tag is set exactly when the sysroot (-fp) is
// built with an FPU.
type jmp_buf [13]int64
