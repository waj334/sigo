package ssa

import (
	"regexp"
	"strings"
	"testing"
)

// TestStaticSliceLiterals verifies that package-level slice and &T{...}
// literals with static elements become globals with static initializers,
// and no constructors: the backing array (or T) a writable global of its
// own, the variable a constant when nothing assigns it.
func TestStaticSliceLiterals(t *testing.T) {
	const src = `package main

type Range16 struct{ Lo, Hi, Stride uint16 }

type RangeTable struct {
	R16         []Range16
	LatinOffset int
}

var sl = []uint16{0x20, 0x7e, 0xa1, 0x377}
var sparse = []int32{3: 7}
var _Lu = &RangeTable{R16: []Range16{{0x41, 0x5a, 1}, {0xc0, 0xd6, 1}}, LatinOffset: 3}
var Lu = _Lu
var tabs = []*RangeTable{_Lu}
var strs = []string{"a", "bc"}
var nested = [][]uint8{{1}, {2, 3}}
var fns = []func(){f}
var assigned = []uint8{1, 2}
var dynamic = []int{seven()}

func f()         {}
func seven() int { return 7 }

func main() {
	sl[0] = 9
	assigned = nil
	println(sl[2], sparse[3], len(Lu.R16), len(tabs), strs[1], len(nested), len(fns), len(assigned), dynamic[0])
}
`
	ir := compileToLLVMIR(t, "static_literal.go", src)

	// String data: a string global, or a point inside one.
	const strData = `(?:@cstr_\d+|getelementptr [a-z ]*\(i8, ptr @cstr_\d+, i32 \d+\))`

	for _, c := range []struct {
		what    string
		pattern string
	}{
		{"backing array", `(?m)^@"main\.sl\$lit" = internal global \[4 x i16\] \[i16 32, i16 126, i16 161, i16 887\](?:, section "\.noptrdata")?, align 2`},
		{"slice of it", `(?m)^@main\.sl = private constant %llvm_struct_runtime\._slice \{ ptr @"main\.sl\$lit", i32 4, i32 4 \}`},
		{"sparse literal", `(?m)^@"main\.sparse\$lit" = internal global \[4 x i32\] \[i32 0, i32 0, i32 0, i32 7\]`},
		{"&T{...}", `(?m)^@"main\._Lu\$lit1" = internal global %llvm_struct_main\.RangeTable \{ %llvm_struct_runtime\._slice \{ ptr @"main\._Lu\$lit", i32 2, i32 2 \}, i32 3 \}`},
		{"pointer to it", `(?m)^@main\._Lu = private constant ptr @"main\._Lu\$lit1"`},
		{"copy of an unwritten global", `(?m)^@main\.Lu = constant ptr @"main\._Lu\$lit1"`},
		{"table of tables", `(?m)^@"main\.tabs\$lit" = internal global \[1 x ptr\] \[ptr @"main\._Lu\$lit1"\]`},
		// A string whose bytes occur in a longer one points into it.
		{"strings", `(?m)^@"main\.strs\$lit" = internal global \[2 x %llvm_struct_runtime\._string\] \[%llvm_struct_runtime\._string \{ ptr ` + strData + `, i32 1 \}, %llvm_struct_runtime\._string \{ ptr ` + strData + `, i32 2 \}\]`},
		{"nested", `(?m)^@"main\.nested\$lit2" = internal global \[2 x %llvm_struct_runtime\._slice\] \[%llvm_struct_runtime\._slice \{ ptr @"main\.nested\$lit", i32 1, i32 1 \}, %llvm_struct_runtime\._slice \{ ptr @"main\.nested\$lit1", i32 2, i32 2 \}\]`},
		{"funcs", `(?m)^@"main\.fns\$lit" = internal global \[1 x %llvm_struct_runtime\._func\] \[%llvm_struct_runtime\._func \{ ptr @"main\.f\$shim"`},
		{"assigned variable stays writable", `(?m)^@main\.assigned = private global %llvm_struct_runtime\._slice \{ ptr @"main\.assigned\$lit", i32 2, i32 2 \}`},
	} {
		if !regexp.MustCompile(c.pattern).MatchString(ir) {
			t.Errorf("%s: no match for %s", c.what, c.pattern)
		}
	}

	for _, name := range []string{"sl", "sparse", "_Lu", "Lu", "tabs", "strs", "nested", "fns", "assigned"} {
		if strings.Contains(ir, "@main."+name+"_ctor(") {
			t.Errorf("main.%s still has a constructor", name)
		}
	}
	if !strings.Contains(ir, "@main.dynamic_ctor(") {
		t.Errorf("main.dynamic, built by a call, has no constructor")
	}
	if t.Failed() {
		for _, l := range regexp.MustCompile(`(?m)^@"?main\..*$`).FindAllString(ir, -1) {
			t.Log(l)
		}
	}
}
