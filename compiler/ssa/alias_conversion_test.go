package ssa

import "testing"

// TestConversionToAliasOfNamedType verifies that converting to an alias of a
// named type yields a value of the named type. Before the fix the conversion
// result kept the underlying type, so comparing it with a constant of the
// named type produced invalid IR ("operand type mismatch").
func TestConversionToAliasOfNamedType(t *testing.T) {
	const src = `package main

type Kind uint8

type Alias = Kind

const Ack Kind = 2

//sigo:export
func isAck(fcf uint16) bool {
	return Alias(fcf&0x07) == Ack
}

//sigo:export
func widen(k uint8) Alias {
	return Alias(k)
}

func main() {
	println(isAck(2), widen(3))
}
`
	ir := lowerProgramForTest(t, src)
	llvmFuncBody(t, ir, "main.isAck")
}
