package ssa

import (
	"regexp"
	"testing"
)

// TestInterfaceConstantsShared verifies that every conversion of the same
// non-direct constant to an interface shares one read-only global, aligned for
// its type and unnamed_addr so LLVM may merge it with equal constants, while
// direct-in-word scalars (e.g. uint8) require no .rodata global at all.
func TestInterfaceConstantsShared(t *testing.T) {
	const src = `package main

var sink func(any)

func A() {
	sink(uint8(3))
	sink(int64(7))
	sink("shared")
}

func B() {
	sink(uint8(3))
	sink(int64(7))
	sink(int64(8))
	sink("shared")
	sink(uint8(4))
}

func main() {
	A()
	B()
}
`
	ir := compileToLLVMIR(t, "iface_const.go", src)

	for _, c := range []struct {
		what    string
		pattern string
		want    int
	}{
		{"uint8(3) direct-in-word", `(?m)^@__go_iface_const_\d+ = internal unnamed_addr constant i8 3, align 1$`, 0},
		{"uint8(4) direct-in-word", `(?m)^@__go_iface_const_\d+ = internal unnamed_addr constant i8 4, align 1$`, 0},
		{"int64(7)", `(?m)^@__go_iface_const_\d+ = internal unnamed_addr constant i64 7, align 8$`, 1},
		{"int64(8)", `(?m)^@__go_iface_const_\d+ = internal unnamed_addr constant i64 8, align 8$`, 1},
		{`"shared"`, `(?m)^@__go_iface_const_\d+ = internal unnamed_addr constant %llvm_struct_runtime\._string \{ ptr @[^,]+, i32 6 \}, align 4$`, 1},
	} {
		if n := len(regexp.MustCompile(c.pattern).FindAllString(ir, -1)); n != c.want {
			t.Errorf("%s: %d globals match %s, want %d", c.what, n, c.pattern, c.want)
		}
	}
	if t.Failed() {
		for _, l := range regexp.MustCompile(`(?m)^@__go_iface_const_.*$`).FindAllString(ir, -1) {
			t.Log(l)
		}
	}
}
