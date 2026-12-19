//go:build xtensa

package runtime

// pkg.si-go.dev/chip/xtensa/lx's setjmp saves its a0 and a1 and the
// caller's a0-a3: 24 bytes.
type jmp_buf [3]int64
