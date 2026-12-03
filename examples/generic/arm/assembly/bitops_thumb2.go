//go:build thumb2

package main

import (
	"asm"
	"asm/register"
)

// rbit32 reverses all 32 bits in a single cycle using the Thumb-2 RBIT
// instruction (useful for reflected CRCs, bit-reversed FFTs, and LSB-first
// serial protocols where software needs shifts/masks or lookup tables).
func rbit32(v uint32) uint32 {
	var out uint32
	asm.Inline("rbit {{out}}, {{v}}",
		asm.Out(register.R, &out),
		asm.In(register.R, v))
	return out
}

// clz32 counts leading zeros in a single cycle using CLZ (useful for O(1)
// priority bitmap scheduling, fixed-point normalization, and integer log2).
func clz32(v uint32) uint32 {
	var out uint32
	asm.Inline("clz {{out}}, {{v}}",
		asm.Out(register.R, &out),
		asm.In(register.R, v))
	return out
}

// ctz32 counts trailing zeros in two cycles without branches by pairing RBIT
// with CLZ (ARM Cortex-M has no dedicated CTZ instruction). Returns 32 for 0.
func ctz32(v uint32) uint32 {
	var out uint32
	asm.Inline(`
	rbit {{out}}, {{v}}
	clz {{out}}, {{out}}`,
		asm.Out(register.R, &out),
		asm.In(register.R, v))
	return out
}
