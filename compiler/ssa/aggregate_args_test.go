package ssa

import (
	"regexp"
	"strings"
	"testing"
)

// TestSmallAggregateParametersSpilledByElement verifies that a parameter
// whose several elements fit in one argument slot ([4]uint8, a struct of two
// bytes) is spilled to its stack slot element by element, while a string is
// still stored whole. LLVM elides a whole-parameter store when the argument
// came on the stack, and for such aggregates the elided slot holds only the
// first element.
func TestSmallAggregateParametersSpilledByElement(t *testing.T) {
	const src = `package main

type pair struct{ a, b uint8 }

func take(r0, r1, r2, r3 int, arr [4]uint8, p pair, s string) int {
	return r0 + r1 + r2 + r3 + int(arr[1]) + int(p.b) + len(s)
}

// Called through a variable, so it isn't inlined away.
var f = take

func main() {
	println(f(1, 2, 3, 4, [4]uint8{1, 2, 3, 4}, pair{5, 6}, "x"))
}
`
	ir := lowerProgramForTest(t, src)
	start := strings.Index(ir, "llvm.func @main.take(")
	if start < 0 {
		for _, line := range strings.Split(ir, "\n") {
			if strings.Contains(line, "main.take") {
				t.Log(line)
			}
		}
		t.Fatalf("main.take not found")
	}
	body := ir[start:]
	body = body[:strings.Index(body, "\n  }\n")]

	// The function's arguments: %arg4 is arr, %arg5 p, %arg6 s.
	wholeStore := func(arg string) bool {
		return regexp.MustCompile(`llvm\.store %` + arg + `, `).MatchString(body)
	}
	for _, arg := range []string{"arg4", "arg5"} {
		if wholeStore(arg) {
			t.Errorf("%%%s is stored whole:\n%s", arg, body)
		}
		if !strings.Contains(body, "llvm.extractvalue %"+arg) {
			t.Errorf("%%%s is not spilled by element:\n%s", arg, body)
		}
	}
	if !wholeStore("arg6") {
		t.Errorf("the string %%arg6 is not stored whole:\n%s", body)
	}
}
