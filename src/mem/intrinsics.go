package mem

import "unsafe"

// HasPointers reports at compile time whether T is or transitively contains
// any pointer-bearing Go value (pointer, unsafe.Pointer, slice, string, map,
// chan, interface, or function/closure).
//
// Recognized as a compiler intrinsic and folded to a compile-time boolean
// constant in GoIR so unused GC root registration branches are eliminated.
func HasPointers[T any]() bool {
	return true
}

// NoEscape hides pointer p from escape analysis without changing its runtime
// value. Lowered to a zero-cost identity operation after escape analysis.
//
// The caller is responsible for ensuring that p is not retained beyond the
// lifetime of the referenced value.
func NoEscape[T any](p *T) *T {
	return p
}

// typeDescriptor returns the runtime type descriptor pointer for T without
// boxing into an interface value. Recognized as a compiler intrinsic and
// lowered to go.type_descriptor_addr.
func typeDescriptor[T any]() unsafe.Pointer {
	return nil
}
