//go:build nilguard

package runtime

import "unsafe"

// nilGuardSize is the size of the region at address 0 that a nilguard
// platform makes fault on every access, and that turns such a fault into
// panicmem.
const nilGuardSize = 4096

// nilcheck is the compiler's nil check: every go.check.nilPtr becomes a call
// to it, always inlined, before an access whose last byte is at offset off
// from p (all ones when no access follows the check at a known offset).
//
// When p is nil, an access that lies wholly inside the guard region faults
// before anything else happens, so only accesses reaching past it need
// checking. off is a constant at every
// call, so inlining folds the test away.
//
//sigo:alwaysinline
func nilcheck(p unsafe.Pointer, off uintptr) {
	if off >= nilGuardSize && p == nil {
		panicmem()
	}
}
