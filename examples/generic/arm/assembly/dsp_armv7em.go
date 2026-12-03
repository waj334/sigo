//go:build armv7em

package main

import (
	"asm"
	"asm/register"
)

// ssat16 clamps a signed 32-bit value to the signed 16-bit range [-32768, 32767]
// in a single cycle with zero branches (ideal for audio mixing and control loops).
func ssat16(v int32) int16 {
	var out int32
	asm.Inline("ssat {{out}}, #16, {{v}}",
		asm.Out(register.R, &out),
		asm.In(register.R, v),
		asm.Clobber(register.CC))
	return int16(out)
}

// usat12 clamps a signed 32-bit value directly to the unsigned 12-bit DAC
// range [0, 4095] in a single branchless instruction.
func usat12(v int32) uint16 {
	var out uint32
	asm.Inline("usat {{out}}, #12, {{v}}",
		asm.Out(register.R, &out),
		asm.In(register.R, v),
		asm.Clobber(register.CC))
	return uint16(out)
}

// qadd32 performs 32-bit signed saturating addition using QADD, clamping to
// [math.MinInt32, math.MaxInt32] on overflow instead of wrapping.
func qadd32(a, b int32) int32 {
	var out int32
	asm.Inline("qadd {{out}}, {{a}}, {{b}}",
		asm.Out(register.R, &out),
		asm.In(register.R, a),
		asm.In(register.R, b),
		asm.Clobber(register.CC))
	return out
}

// dotProductI16 computes the dot product of two int16 slices using the ARMv7E-M
// SMLAD SIMD instruction, multiplying two int16 pairs and accumulating both
// products into a 32-bit accumulator in a single cycle.
func dotProductI16(a, b []int16) int32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}

	var acc int32
	i := 0
	for ; i+1 < n; i += 2 {
		pa := uint32(uint16(a[i])) | (uint32(uint16(a[i+1])) << 16)
		pb := uint32(uint16(b[i])) | (uint32(uint16(b[i+1])) << 16)
		asm.Inline("smlad {{acc}}, {{pa}}, {{pb}}, {{acc}}",
			asm.InOut(register.R, &acc),
			asm.In(register.R, pa),
			asm.In(register.R, pb),
			asm.Clobber(register.CC))
	}
	if i < n {
		acc += int32(a[i]) * int32(b[i])
	}
	return acc
}
