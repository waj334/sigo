//go:build !thumb2

package main

import "math/bits"

func rbit32(v uint32) uint32 {
	return bits.Reverse32(v)
}

func clz32(v uint32) uint32 {
	return uint32(bits.LeadingZeros32(v))
}

func ctz32(v uint32) uint32 {
	return uint32(bits.TrailingZeros32(v))
}
