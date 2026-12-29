package ssa

import (
	"strings"
	"testing"
)

// TestLargeAggregateCopiesUseMemmove verifies that copying a large struct
// from one place in memory to another is lowered to llvm.memmove rather than
// a first-class aggregate load and store. LLVM's instruction selector splits
// those into one operation per scalar element, so a struct holding a
// 128 MiB array (as in $GOROOT/test/nilptr2.go) took tens of GiB to compile.
func TestLargeAggregateCopiesUseMemmove(t *testing.T) {
	const src = `package main

type Big struct {
	i int
	x [128 << 20]byte
	p *int
}

type Small struct {
	i int
	x [64]byte
}

var (
	bp *Big
	gs Small
	gn int
)

func use(v any) {}

func g() int { return 0 }

// Copies *p into a heap box for the interface.
//
//sigo:export
func boxCopy(p *Big) {
	use(*p)
}

// Copies *p into a zeroed local.
//
//sigo:export
func localCopy(p *Big) int {
	t := *p
	return t.i
}

// Calls g, which may write *p, between reading *p and storing it into gs,
// so the copy cannot move to the store.
//
//sigo:export
func clobbered(p *Small) {
	gs, gn = *p, g()
}

func main() {
	boxCopy(bp)
	println(localCopy(bp))
	clobbered(nil)
}
`

	// The functions are exported so symbol DCE keeps them.
	ir := lowerProgramForTest(t, src)

	for _, name := range []string{"main.boxCopy", "main.localCopy"} {
		body := llvmFuncBody(t, ir, name)
		if !strings.Contains(body, "llvm.intr.memmove") {
			t.Errorf("%s: expected the copy to lower to llvm.intr.memmove:\n%s", name, body)
		}
		if strings.Contains(body, `-> !llvm.struct<"llvm_struct_main.Big"`) {
			t.Errorf("%s: expected no first-class load of main.Big:\n%s", name, body)
		}
	}

	body := llvmFuncBody(t, ir, "main.clobbered")
	if strings.Contains(body, "llvm.intr.memmove") ||
		!strings.Contains(body, `-> !llvm.struct<"llvm_struct_main.Small"`) {
		t.Errorf("main.clobbered: the copy must stay a load before the call to g:\n%s", body)
	}
}

// llvmFuncBody returns the text of the llvm.func named name in ir.
func llvmFuncBody(t *testing.T, ir, name string) string {
	t.Helper()
	needle := "@" + name + "("
	start := -1
	for off := 0; off < len(ir); {
		idx := strings.Index(ir[off:], needle)
		if idx < 0 {
			break
		}
		pos := off + idx
		lineStart := strings.LastIndex(ir[:pos], "\n") + 1
		if strings.HasPrefix(strings.TrimSpace(ir[lineStart:pos]), "llvm.func") {
			start = lineStart
			break
		}
		off = pos + len(needle)
	}
	if start < 0 {
		t.Fatalf("llvm.func @%s not found in the lowered module", name)
	}
	body := ir[start:]
	if end := strings.Index(body[1:], "\n  llvm.func "); end >= 0 {
		body = body[:end+1]
	}
	return body
}
