//go:build !arm && !riscv && !xtensa

package runtime

// Elsewhere, picolibc's ARM _JBLEN: 160 bytes.
type jmp_buf [20]int64
