//go:build !nilguard

package runtime

import "unsafe"

// nilcheck is the compiler's nil check: every go.check.nilPtr becomes a call
// to it, always inlined, before an access whose last byte is at offset off
// from p (all ones when no access follows the check at a known offset).
//
//sigo:alwaysinline
func nilcheck(p unsafe.Pointer, off uintptr) {
	if p == nil {
		panicmem()
	}
}
