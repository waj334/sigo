//go:build xtensa

package register

import (
	"asm"
)

// Xtensa register constraint classes.
const (
	// F selects a single-precision floating-point register (f0-f15; needs
	// the FPU option, as on the ESP32 and ESP32-S3).
	F asm.RegisterClass = "f"
)

// Address registers of the current window. Under the windowed ABI (the only
// one SiGo uses on Xtensa) a0 holds the return address, with the caller's
// window increment in its two top bits, and a1 the stack pointer; a2-a7 pass
// arguments and a2-a5 return values.
const (
	A0  asm.Register = "a0"
	A1  asm.Register = "a1"
	A2  asm.Register = "a2"
	A3  asm.Register = "a3"
	A4  asm.Register = "a4"
	A5  asm.Register = "a5"
	A6  asm.Register = "a6"
	A7  asm.Register = "a7"
	A8  asm.Register = "a8"
	A9  asm.Register = "a9"
	A10 asm.Register = "a10"
	A11 asm.Register = "a11"
	A12 asm.Register = "a12"
	A13 asm.Register = "a13"
	A14 asm.Register = "a14"
	A15 asm.Register = "a15"

	RA = A0 // return address
	SP = A1 // stack pointer
)

// Floating-point registers (FPU option).
const (
	F0  asm.Register = "f0"
	F1  asm.Register = "f1"
	F2  asm.Register = "f2"
	F3  asm.Register = "f3"
	F4  asm.Register = "f4"
	F5  asm.Register = "f5"
	F6  asm.Register = "f6"
	F7  asm.Register = "f7"
	F8  asm.Register = "f8"
	F9  asm.Register = "f9"
	F10 asm.Register = "f10"
	F11 asm.Register = "f11"
	F12 asm.Register = "f12"
	F13 asm.Register = "f13"
	F14 asm.Register = "f14"
	F15 asm.Register = "f15"
)
