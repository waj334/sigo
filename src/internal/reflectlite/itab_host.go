//go:build !baremetal

package reflectlite

import "unsafe"

func reflectlite_itabLookup(concreteT, interT unsafe.Pointer) unsafe.Pointer {
	return concreteT
}
