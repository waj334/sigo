package ssa

import (
	"regexp"
	"strings"
	"testing"
)

// TestDebugInfoHeapVariables verifies that a variable moved to the heap is
// declared through a stack slot holding its address, with DW_OP_deref. A
// declaration of the runtime.alloc result itself lives in a register, and at
// -O0 that location ends at the first block boundary, so the variable read
// as optimized out inside loops.
func TestDebugInfoHeapVariables(t *testing.T) {
	const src = `package main

//go:noinline
func set(p *bool, n int) { *p = n%2 == 0 }

func Run() int {
	ready := false
	set(&ready, 1)
	total := 0
	for i := 0; i < 3; i++ {
		total += i
		set(&ready, i)
	}
	if ready {
		total++
	}
	return total
}

func main() {
	_ = Run()
}
`
	ir := compileToLLVMIR(t, "heapvar.go", src)
	start := regexp.MustCompile(`(?m)^define [^@]*@main\.Run\(`).FindStringIndex(ir)
	if start == nil {
		t.Fatal("main.Run not found")
	}
	body := ir[start[0]:]
	body = body[:strings.Index(body, "\n}\n")]

	// The variable's metadata node.
	m := regexp.MustCompile(`(?m)^(![0-9]+) = !DILocalVariable\(name: "ready"`).FindStringSubmatch(ir)
	if m == nil {
		t.Fatal("no DILocalVariable for ready")
	}
	declRe := regexp.MustCompile(`#dbg_declare\(ptr (%[0-9]+), ` + regexp.QuoteMeta(m[1]) + `, (![0-9]+|!DIExpression\([^)]*\))`)
	decl := declRe.FindStringSubmatch(body)
	if decl == nil {
		t.Fatalf("no #dbg_declare of ready in main.Run:\n%s", body)
	}
	slot, expr := decl[1], decl[2]
	if expr != "!DIExpression(DW_OP_deref)" {
		t.Errorf("ready is declared with %s, want !DIExpression(DW_OP_deref)", expr)
	}
	if !regexp.MustCompile(`(?m)^\s*` + regexp.QuoteMeta(slot) + ` = alloca ptr`).MatchString(body) {
		t.Errorf("ready is declared on %s, want a ptr alloca:\n%s", slot, body)
	}
	// The slot holds what runtime.alloc / runtime.allocNoscan returned.
	allocRe := regexp.MustCompile(`(?m)^\s*(%[0-9]+) = call ptr @runtime\.alloc(?:Noscan)?\(`)
	stored := false
	for _, a := range allocRe.FindAllStringSubmatch(body, -1) {
		if strings.Contains(body, "store ptr "+a[1]+", ptr "+slot) {
			stored = true
		}
	}
	if !stored {
		t.Errorf("no runtime.alloc result is stored to %s:\n%s", slot, body)
	}
}
