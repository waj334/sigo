package register

import (
	"asm"
)

// Target-independent constraint classes and clobbers.
const (
	// R allocates a register in the target's general-purpose register class.
	R asm.RegisterClass = "r"

	// I constrains an input operand to a compile-time integer immediate.
	I asm.RegisterClass = "i"

	// M constrains an operand to a memory address.
	M asm.RegisterClass = "m"

	// CC marks condition code / status flags as clobbered (~{cc}).
	CC asm.Register = "cc"

	// Memory acts as a compiler read/write memory barrier (~{memory}).
	Memory asm.Register = "memory"
)
