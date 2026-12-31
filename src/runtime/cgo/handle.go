// Package cgo provides runtime support for C interop, matching Go's standard
// runtime/cgo package (`Handle`, `Incomplete`) plus zero-boilerplate C string
// and byte buffer conversion helpers.
package cgo

import "sync"

// Handle provides a way to pass values that contain Go pointers (pointers to
// memory allocated by Go) between Go and C without breaking GC or //sigo:safe
// rules. A Handle is an integer value that can represent any Go value.
//
// The underlying Go value is kept alive by the handle table until Delete is
// called. The zero value of a Handle is not valid and thus is safe to use as
// a sentinel in C APIs.
type Handle uintptr

var (
	handlesMu sync.Mutex
	handles   map[uintptr]any
	handleIdx uintptr
)

// NewHandle returns a handle for a given value.
//
// The handle is valid until the program calls Delete on it. The handle uses
// resources, and this package assumes that C code may hold on to the handle,
// so a program must explicitly call Delete when the handle is no longer needed.
func NewHandle(v any) Handle {
	handlesMu.Lock()
	handleIdx++
	if handleIdx == 0 {
		handlesMu.Unlock()
		panic("runtime/cgo: ran out of handle space")
	}
	h := handleIdx
	if handles == nil {
		handles = make(map[uintptr]any)
	}
	handles[h] = v
	handlesMu.Unlock()
	return Handle(h)
}

// Value returns the associated Go value for a valid handle.
//
// The method panics if the handle is invalid.
func (h Handle) Value() any {
	handlesMu.Lock()
	v, ok := handles[uintptr(h)]
	handlesMu.Unlock()
	if !ok {
		panic("runtime/cgo: misuse of an invalid Handle")
	}
	return v
}

// Delete invalidates a handle. This method should only be called once the
// program no longer needs to pass the handle to C and the C code no longer
// has a copy of the handle value.
//
// The method panics if the handle is invalid.
func (h Handle) Delete() {
	handlesMu.Lock()
	_, ok := handles[uintptr(h)]
	if ok {
		delete(handles, uintptr(h))
	}
	handlesMu.Unlock()
	if !ok {
		panic("runtime/cgo: misuse of an invalid Handle")
	}
}
