package ssa

import (
	"strings"
	"testing"
)

// TestLargeArrayCompareUsesMemcmp verifies that large bitwise-comparable array
// equality lowers to memcmp (or __sigo_memiszero when comparing against a zero
// literal) without first-class aggregate loads or stack spills, while
// non-bitwise-comparable arrays (floats, strings, bools) use an element loop
// and intervening writes prevent skipping the load.
func TestLargeArrayCompareUsesMemcmp(t *testing.T) {
	const src = `package main

type Big [71680]byte
type Small [32]byte
type Floats [32]float64
type Strings [32]string
type AnyArr [32]any

var (
	bigA, bigB Big
	smallA     Small
	floatsA    Floats
	floatsB    Floats
	strsA      Strings
	strsB      Strings
	anyA       AnyArr
)

//go:noinline
func mutateSmall(p *Small) Small {
	p[0] = 99
	return *p
}

//sigo:export
func eqBig(a, b *Big) bool {
	return *a == *b
}

//sigo:export
func eqZero(a *Big) bool {
	return *a == Big{}
}

//sigo:export
func eqClobbered(a *Small) bool {
	return *a == mutateSmall(a)
}

//sigo:export
func eqFloats(a, b *Floats) bool {
	return *a == *b
}

//sigo:export
func eqStrings(a, b *Strings) bool {
	return *a == *b
}

//sigo:export
func eqSliceElems(s []Big, i, j int) bool {
	return s[i] == s[j]
}

//sigo:export
func eqNamedAndUnnamedAny(a *AnyArr, b *[32]any) bool {
	return *a == *b
}

//sigo:export
func eqNamedAndUnnamedBytes(a *Small, b *[32]byte) bool {
	return *a == *b
}

func main() {
	println(eqBig(&bigA, &bigB))
	println(eqZero(&bigA))
	println(eqClobbered(&smallA))
	println(eqFloats(&floatsA, &floatsB))
	println(eqStrings(&strsA, &strsB))
	println(eqSliceElems([]Big{bigA, bigB}, 0, 1))
	var unnamedAny [32]any
	var unnamedBytes [32]byte
	println(eqNamedAndUnnamedAny(&anyA, &unnamedAny))
	println(eqNamedAndUnnamedBytes(&smallA, &unnamedBytes))
}
`

	ir := lowerProgramForTest(t, src)

	// eqBig: lowers directly to @memcmp without a first-class 71 KB load or alloca.
	bigBody := llvmFuncBody(t, ir, "main.eqBig")
	if !strings.Contains(bigBody, "@memcmp(") {
		t.Errorf("main.eqBig: expected llvm.call @memcmp:\n%s", bigBody)
	}
	if strings.Contains(bigBody, "!llvm.array<71680 x i8>") {
		t.Errorf("main.eqBig: expected no first-class 71680-byte array load/alloca:\n%s", bigBody)
	}

	// eqZero: lowers to internal @__sigo_memiszero without a 71 KB zero buffer or load.
	zeroBody := llvmFuncBody(t, ir, "main.eqZero")
	if !strings.Contains(zeroBody, "@__sigo_memiszero(") {
		t.Errorf("main.eqZero: expected llvm.call @__sigo_memiszero:\n%s", zeroBody)
	}
	if strings.Contains(zeroBody, "!llvm.array<71680 x i8>") {
		t.Errorf("main.eqZero: expected no first-class 71680-byte array load/alloca:\n%s", zeroBody)
	}

	// eqSliceElems: bounds-check block splits between LHS and RHS loads must
	// still avoid spilling the 71 KB arrays onto the stack.
	sliceBody := llvmFuncBody(t, ir, "main.eqSliceElems")
	if !strings.Contains(sliceBody, "@memcmp(") {
		t.Errorf("main.eqSliceElems: expected llvm.call @memcmp:\n%s", sliceBody)
	}
	if strings.Contains(sliceBody, "-> !llvm.array<71680 x i8>") || strings.Contains(sliceBody, "x !llvm.array<71680 x i8>") {
		t.Errorf("main.eqSliceElems: expected no first-class 71680-byte array load/alloca:\n%s", sliceBody)
	}

	// eqClobbered: mutateSmall may write *a between evaluating LHS and RHS, so
	// LHS must be loaded before the call rather than reading *a directly afterward.
	clobBody := llvmFuncBody(t, ir, "main.eqClobbered")
	if !strings.Contains(clobBody, "@memcmp(") {
		t.Errorf("main.eqClobbered: expected llvm.call @memcmp:\n%s", clobBody)
	}
	if !strings.Contains(clobBody, "-> !llvm.array<32 x i8>") {
		t.Errorf("main.eqClobbered: expected LHS load to be preserved before call:\n%s", clobBody)
	}

	// eqFloats and eqStrings: must NOT use memcmp (IEEE-754 -0.0/NaN & string contents).
	floatsBody := llvmFuncBody(t, ir, "main.eqFloats")
	if strings.Contains(floatsBody, "@memcmp(") {
		t.Errorf("main.eqFloats: float arrays must not use memcmp:\n%s", floatsBody)
	}
	if !strings.Contains(floatsBody, "llvm.fcmp \"oeq\"") {
		t.Errorf("main.eqFloats: expected element-wise fcmp loop:\n%s", floatsBody)
	}

	strsBody := llvmFuncBody(t, ir, "main.eqStrings")
	if strings.Contains(strsBody, "@memcmp(") {
		t.Errorf("main.eqStrings: string arrays must not use memcmp:\n%s", strsBody)
	}
	if !strings.Contains(strsBody, "@runtime.stringCompare(") {
		t.Errorf("main.eqStrings: expected element-wise stringCompare loop:\n%s", strsBody)
	}
}

// TestLargeArrayCompareFreestanding verifies that freestanding builds (no libc)
// lower large bitwise-comparable array equality to internal @__sigo_memequal
// and @__sigo_memiszero without referencing external @memcmp.
func TestLargeArrayCompareFreestanding(t *testing.T) {
	const src = `package loader

type Page [4096]byte

//sigo:export eqPages
func eqPages(a, b *Page) bool {
	return *a == *b
}

//sigo:export isBlankPage
func isBlankPage(a *Page) bool {
	return *a == Page{}
}
`
	ir, diags := lowerFreestandingForTest(t, src)
	if ir == "" {
		t.Fatalf("freestanding lowering failed:\n%s", diags)
	}
	if strings.Contains(ir, "@memcmp") {
		t.Errorf("freestanding build must not reference external @memcmp:\n%s", ir)
	}
	eqBody := llvmFuncBody(t, ir, "eqPages")
	if !strings.Contains(eqBody, "@__sigo_memequal(") {
		t.Errorf("eqPages: expected @__sigo_memequal:\n%s", eqBody)
	}
	if strings.Contains(eqBody, "!llvm.array<4096 x i8>") {
		t.Errorf("eqPages: expected no first-class 4096-byte array load/alloca:\n%s", eqBody)
	}
	blankBody := llvmFuncBody(t, ir, "isBlankPage")
	if !strings.Contains(blankBody, "@__sigo_memiszero(") {
		t.Errorf("isBlankPage: expected @__sigo_memiszero:\n%s", blankBody)
	}
	if strings.Contains(blankBody, "!llvm.array<4096 x i8>") {
		t.Errorf("isBlankPage: expected no first-class 4096-byte array load/alloca:\n%s", blankBody)
	}
}
