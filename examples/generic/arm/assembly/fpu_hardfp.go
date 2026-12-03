//go:build fpu

package main

import (
	"asm"
	"asm/register"
)

// sqrtF32 computes the IEEE-754 single-precision square root in hardware using
// a single VSQRT.F32 instruction.
func sqrtF32(x float32) float32 {
	var out float32
	asm.Inline("vsqrt.f32 {{out}}, {{x}}",
		asm.Out(register.T, &out),
		asm.In(register.T, x))
	return out
}

// fmaF32 computes (a * b) + c with single rounding in one VFMA.F32 instruction,
// avoiding intermediate rounding error and halving latency vs separate mul+add.
func fmaF32(a, b, c float32) float32 {
	acc := c
	asm.Inline("vfma.f32 {{acc}}, {{a}}, {{b}}",
		asm.InOut(register.T, &acc),
		asm.In(register.T, a),
		asm.In(register.T, b))
	return acc
}
