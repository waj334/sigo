package ssa

import (
	"strings"
	"testing"
)

// TestSliceOfNamedArraySlicesItsAddress verifies that slicing an array whose
// type is named (type T [N]E), directly or through an alias, slices the array
// in place through its address. The frontend used to match only unnamed
// array types, so it loaded a named array by value and sliced the copy:
// writes through the slice (copy(g[1:], ...)) were lost, and lowering the
// slice of an array value could crash the GoIR-to-LLVM conversion.
func TestSliceOfNamedArraySlicesItsAddress(t *testing.T) {
	const src = `package main

type Table [8]uint32

type Alias = Table

var (
	named Table
	alias Alias
)

//sigo:export
func rotateNamed() {
	first := named[1]
	copy(named[1:7], named[2:8])
	named[7] = first
}

//sigo:export
func rotateAlias() {
	first := alias[1]
	copy(alias[1:7], alias[2:8])
	alias[7] = first
}

func main() {
	rotateNamed()
	rotateAlias()
	println(named[0], alias[0])
}
`

	ir := lowerProgramForTest(t, src)

	for _, name := range []string{"main.rotateNamed", "main.rotateAlias"} {
		body := llvmFuncBody(t, ir, name)
		if strings.Contains(body, "-> !llvm.array<8 x i32>") {
			t.Errorf("%s: expected no by-value load of the whole array:\n%s", name, body)
		}
		if !strings.Contains(body, "llvm.getelementptr inbounds") && !strings.Contains(body, "sliceAddr") {
			t.Errorf("%s: expected inline inbounds GEP slicing of the array address:\n%s", name, body)
		}
	}
}
