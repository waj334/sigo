//go:build riscv || riscv64

package register

import (
	"asm"
)

// RISC-V register constraint classes.
const (
	// F selects a floating-point register (needs the F or D extension).
	F asm.RegisterClass = "f"

	// CR selects a compressible GPR (x8-x15, s0-s1 and a0-a5) for C-extension instructions.
	CR asm.RegisterClass = "cr"
)

// General-purpose registers by ABI name.
const (
	Zero asm.Register = "zero" // x0, hardwired zero
	RA   asm.Register = "ra"   // x1, return address
	SP   asm.Register = "sp"   // x2, stack pointer
	GP   asm.Register = "gp"   // x3, global pointer
	TP   asm.Register = "tp"   // x4, thread pointer

	// Temporaries (caller-saved).
	T0 asm.Register = "t0"
	T1 asm.Register = "t1"
	T2 asm.Register = "t2"
	T3 asm.Register = "t3"
	T4 asm.Register = "t4"
	T5 asm.Register = "t5"
	T6 asm.Register = "t6"

	// Saved registers (callee-saved); s0 doubles as the frame pointer.
	S0  asm.Register = "s0"
	S1  asm.Register = "s1"
	S2  asm.Register = "s2"
	S3  asm.Register = "s3"
	S4  asm.Register = "s4"
	S5  asm.Register = "s5"
	S6  asm.Register = "s6"
	S7  asm.Register = "s7"
	S8  asm.Register = "s8"
	S9  asm.Register = "s9"
	S10 asm.Register = "s10"
	S11 asm.Register = "s11"
	FP               = S0

	// Arguments and return values (caller-saved).
	A0 asm.Register = "a0"
	A1 asm.Register = "a1"
	A2 asm.Register = "a2"
	A3 asm.Register = "a3"
	A4 asm.Register = "a4"
	A5 asm.Register = "a5"
	A6 asm.Register = "a6"
	A7 asm.Register = "a7"
)
