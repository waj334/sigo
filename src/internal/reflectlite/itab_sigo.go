//go:build baremetal

package reflectlite

import "unsafe"

//sigo:extern reflectlite_itabLookup runtime.reflect_itabLookup
func reflectlite_itabLookup(concreteT, interT unsafe.Pointer) unsafe.Pointer
