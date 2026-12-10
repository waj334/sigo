//go:build arm && !riscv && !xtensa

package register

import (
	"asm"
)

// ARM register constraint classes.
const (
	// L selects a low 32-bit GPR (r0-r7 in Thumb-1 and Thumb-2; same as R in ARM mode).
	L asm.RegisterClass = "l"

	// H selects a high 32-bit GPR (r8-r15 in Thumb-2; invalid in ARM mode).
	H asm.RegisterClass = "h"

	// Te selects an even-numbered 32-bit Thumb GPR (r0, r2, r4, r6[, r8, r10, r12, lr]).
	Te asm.RegisterClass = "Te"

	// To selects an odd-numbered 32-bit Thumb GPR (r1, r3, r5, r7[, r9, r11]).
	To asm.RegisterClass = "To"

	// W selects a 32-, 64-, or 128-bit VFP/SIMD register in s0-s31, d0-d31, or q0-q15.
	W asm.RegisterClass = "w"

	// T selects a 32-, 64-, or 128-bit VFP/SIMD register in s0-s31, d0-d15, or q0-q7.
	T asm.RegisterClass = "t"

	// X selects a 32-, 64-, or 128-bit VFP/SIMD register in s0-s15, d0-d7, or q0-q3.
	X asm.RegisterClass = "x"
)

// Core 32-bit general-purpose registers and AAPCS aliases.
const (
	R0  asm.Register = "r0"
	R1  asm.Register = "r1"
	R2  asm.Register = "r2"
	R3  asm.Register = "r3"
	R4  asm.Register = "r4"
	R5  asm.Register = "r5"
	R6  asm.Register = "r6"
	R7  asm.Register = "r7"
	R8  asm.Register = "r8"
	R9  asm.Register = "r9"
	R10 asm.Register = "r10"
	R11 asm.Register = "r11"
	R12 asm.Register = "r12"
	SP  asm.Register = "sp"
	LR  asm.Register = "lr"
	PC  asm.Register = "pc"

	R13 = SP
	R14 = LR
	R15 = PC

	// AAPCS argument / scratch registers (r0-r3).
	A1 = R0
	A2 = R1
	A3 = R2
	A4 = R3

	// AAPCS callee-saved variable registers (r4-r11).
	V1 = R4
	V2 = R5
	V3 = R6
	V4 = R7
	V5 = R8
	V6 = R9
	V7 = R10
	V8 = R11

	// Special-role AAPCS aliases.
	SB  = R9  // Static base register
	TR  = R9  // Thread register
	RFP = R9  // Real frame pointer
	SL  = R10 // Stack limit
	FP  = R11 // Frame pointer
	IP  = R12 // Intra-procedure-call scratch register

	// ARMv8.1-M zero pseudo-register.
	ZR asm.Register = "zr"
)

// 32-bit single-precision floating-point registers (s0-s31).
const (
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
	S12 asm.Register = "s12"
	S13 asm.Register = "s13"
	S14 asm.Register = "s14"
	S15 asm.Register = "s15"
	S16 asm.Register = "s16"
	S17 asm.Register = "s17"
	S18 asm.Register = "s18"
	S19 asm.Register = "s19"
	S20 asm.Register = "s20"
	S21 asm.Register = "s21"
	S22 asm.Register = "s22"
	S23 asm.Register = "s23"
	S24 asm.Register = "s24"
	S25 asm.Register = "s25"
	S26 asm.Register = "s26"
	S27 asm.Register = "s27"
	S28 asm.Register = "s28"
	S29 asm.Register = "s29"
	S30 asm.Register = "s30"
	S31 asm.Register = "s31"
)

// 64-bit double-precision floating-point / SIMD registers (d0-d31).
// Note: D0-D15 alias S0-S31 pairs; D16-D31 are available on 32-D-register VFP/NEON targets.
const (
	D0  asm.Register = "d0"
	D1  asm.Register = "d1"
	D2  asm.Register = "d2"
	D3  asm.Register = "d3"
	D4  asm.Register = "d4"
	D5  asm.Register = "d5"
	D6  asm.Register = "d6"
	D7  asm.Register = "d7"
	D8  asm.Register = "d8"
	D9  asm.Register = "d9"
	D10 asm.Register = "d10"
	D11 asm.Register = "d11"
	D12 asm.Register = "d12"
	D13 asm.Register = "d13"
	D14 asm.Register = "d14"
	D15 asm.Register = "d15"
	D16 asm.Register = "d16"
	D17 asm.Register = "d17"
	D18 asm.Register = "d18"
	D19 asm.Register = "d19"
	D20 asm.Register = "d20"
	D21 asm.Register = "d21"
	D22 asm.Register = "d22"
	D23 asm.Register = "d23"
	D24 asm.Register = "d24"
	D25 asm.Register = "d25"
	D26 asm.Register = "d26"
	D27 asm.Register = "d27"
	D28 asm.Register = "d28"
	D29 asm.Register = "d29"
	D30 asm.Register = "d30"
	D31 asm.Register = "d31"
)

// 128-bit quad-word SIMD / NEON / MVE Helium vector registers (q0-q15).
const (
	Q0  asm.Register = "q0"
	Q1  asm.Register = "q1"
	Q2  asm.Register = "q2"
	Q3  asm.Register = "q3"
	Q4  asm.Register = "q4"
	Q5  asm.Register = "q5"
	Q6  asm.Register = "q6"
	Q7  asm.Register = "q7"
	Q8  asm.Register = "q8"
	Q9  asm.Register = "q9"
	Q10 asm.Register = "q10"
	Q11 asm.Register = "q11"
	Q12 asm.Register = "q12"
	Q13 asm.Register = "q13"
	Q14 asm.Register = "q14"
	Q15 asm.Register = "q15"
)

// Processor status, floating-point status, and vector predication registers.
const (
	CPSR       asm.Register = "cpsr"
	APSR       asm.Register = "apsr"
	APSR_NZCV  asm.Register = "apsr_nzcv"
	FPSCR      asm.Register = "fpscr"
	FPSCR_NZCV asm.Register = "fpscr_nzcv"
	FPEXC      asm.Register = "fpexc"
	VPR        asm.Register = "vpr"
	FPCXTNS    asm.Register = "fpcxtns"
)
