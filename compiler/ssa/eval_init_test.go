package ssa

import (
	"strings"
	"testing"
)

// TestEvalInitPassFoldsLookupTableToRodata verifies that a pure package init()
// populating a fixed lookup table (such as a CRC-32 table) is evaluated at
// compile time into a static immutable LLVM constant in .rodata with no
// remaining init function call.
func TestEvalInitPassFoldsLookupTableToRodata(t *testing.T) {
	const src = `package main

var crcTable [16]uint32

func init() {
	for i := uint32(0); i < 16; i++ {
		c := i
		for j := 0; j < 8; j++ {
			if c&1 != 0 {
				c = 0xEDB88320 ^ (c >> 1)
			} else {
				c >>= 1
			}
		}
		crcTable[i] = c
	}
}

//go:noinline
func lookup(i int) uint32 {
	return crcTable[i&15]
}

func main() {
	_ = lookup(1)
}
`

	ir := lowerProgramForTest(t, src)

	if !strings.Contains(ir, `@main.crcTable`) {
		t.Fatalf("expected @main.crcTable in lowered IR:\n%s", ir)
	}
	if !strings.Contains(ir, `constant`) || !strings.Contains(ir, `1996959894`) {
		t.Fatalf("expected @main.crcTable to be folded to constant containing 1996959894 (0x77073096), got:\n%s", ir)
	}
	if strings.Contains(ir, `llvm.call @main.init`) {
		t.Fatalf("expected @main.init to be erased after compile-time evaluation, got:\n%s", ir)
	}
}
