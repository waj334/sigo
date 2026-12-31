package cgo

import "unsafe"

// VAList represents a target-ABI C `va_list` value (e.g. for forwarding to
// `stdio.vsnprintf` or implementing a C callback accepting `va_list`).
// The compiler lowers VAList to the target's exact C ABI representation
// (`[1]uint32` on ARM32, `unsafe.Pointer` on RISC-V 32, `[3]uint32` on Xtensa).
type VAList struct {
	_ [3]uintptr
}

// VarArgs is a compiler-recognized sentinel parameter type. When declared as
// the final parameter of a Go function, the compiler emits the function with
// the C variadic (`...`) calling convention, automatically invoking `va_start`
// in the prologue and `va_end` before every return.
type VarArgs struct {
	_ [0]byte
}

// VAList returns the active C `va_list` for forwarding to C functions such as
// `stdio.vsnprintf` or Go helpers accepting a `cgo.VAList`.
func (v *VarArgs) VAList() VAList {
	return VAList{}
}

// NextArg extracts the next variadic argument of type T from v (C `va_arg`).
// T must be a C-compatible scalar or pointer type (e.g. int32, uint32, int64,
// uint64, float64, *U, unsafe.Pointer).
func NextArg[T any](v *VarArgs) T {
	var zero T
	return zero
}

// NextVAListArg extracts the next variadic argument of type T from an explicit
// C `va_list` value.
func NextVAListArg[T any](ap *VAList) T {
	var zero T
	return zero
}

// CopyVAList copies a C `va_list` state from src into dst (C `va_copy`).
func CopyVAList(dst, src *VAList) {}

// Func converts an opaque C function pointer (`void *` / `unsafe.Pointer`)
// into a callable function value of type Fn without heap allocation.
// Direct calls `cgo.Func[Fn](ptr)(args...)` emit a single raw C-ABI indirect
// call in the caller's section (e.g. `.iram1`).
func Func[Fn any](ptr unsafe.Pointer) Fn {
	var zero Fn
	return zero
}
