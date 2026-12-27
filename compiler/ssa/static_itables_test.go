package ssa

import (
	"regexp"
	"strings"
	"testing"
)

// TestStaticItablesEmissionAndThunks verifies:
//  1. Static .rodata @__itab.* globals are emitted for (T, I), (*T, I), and direct scalars.
//  2. Non-pointer boxed structs use no-nilcheck __iface_val_thunk.*, pointer types use
//     nil-checking __iface_thunk.*, direct scalars use __iface_direct_thunk.*, and
//     pointer-receiver methods go directly into the itab without a thunk.
//  3. Megamorphic interface calls lower to O(1) !invariant.load itab slot dispatch
//     with zero calls to runtime.interfaceLookUp*.
//  4. Uncalled slots inside multi-method @__itab.* globals are pruned to null.
func TestStaticItablesEmissionAndThunks(t *testing.T) {
	const src = `package main

type Pair interface {
	Called(x int) int
	Uncalled(x int) int
}

type Boxed struct {
	a int
	b int
}

//go:noinline
func (s Boxed) Called(x int) int { return s.a + s.b + x }

//go:noinline
func (s Boxed) Uncalled(x int) int { return s.a - x }

type PtrOnly struct{ a int }

//go:noinline
func (p *PtrOnly) Called(x int) int { return p.a + x }

//go:noinline
func (p *PtrOnly) Uncalled(x int) int { return p.a - x }

type DirectCode int

//go:noinline
func (d DirectCode) Called(x int) int { return int(d) + x }

//go:noinline
func (d DirectCode) Uncalled(x int) int { return int(d) - x }

//go:noinline
//sigo:export
func invokePair(p Pair, x int) int {
	return p.Called(x)
}

func main() {
	b := Boxed{a: 1, b: 2}
	var po PtrOnly
	_ = invokePair(b, 10)
	_ = invokePair(&b, 10)
	_ = invokePair(&po, 10)
	_ = invokePair(DirectCode(5), 10)
}
`

	ir := compileToLLVMIRWithOpt(t, "static_itables.go", src, "0")

	// O(1) itab dispatch in main.invokePair: invariant slot load, no runtime lookup.
	invokeBody := extractLLVMFuncBody(t, ir, "main.invokePair")
	if strings.Contains(invokeBody, "runtime.interfaceLookUp") {
		t.Errorf("expected O(1) itab dispatch without runtime.interfaceLookUp:\n%s", invokeBody)
	}
	if !strings.Contains(invokeBody, "!invariant.load") {
		t.Errorf("expected !invariant.load on itab slot load in main.invokePair:\n%s", invokeBody)
	}

	// Verify 4 static .rodata @__itab.* globals with slot-level pruning:
	// each Pair itab has 2 slots, and Uncalled must be nulled out in every one!
	itabRe := regexp.MustCompile(`(?m)^@__itab\.[^\s=]+ = internal constant \{ ptr, ptr, \[2 x ptr\] \} \{[^\n]+\}(?:, align \d+)?$`)
	itabs := itabRe.FindAllString(ir, -1)
	if len(itabs) != 4 {
		t.Fatalf("expected 4 static .rodata @__itab.* globals for Pair, got %d:\n%v", len(itabs), itabs)
	}

	sawValThunk, sawPtrThunk, sawDirectThunk, sawDirectPtrMethod := false, false, false, false
	for _, line := range itabs {
		if !strings.Contains(line, "ptr null") {
			t.Errorf("expected Uncalled slot to be pruned to ptr null in static itab:\n%s", line)
		}
		if strings.Contains(line, "@__iface_val_thunk.main.Boxed.Called") {
			sawValThunk = true
		}
		if strings.Contains(line, "@__iface_thunk.main.Boxed.Called") {
			sawPtrThunk = true
		}
		if strings.Contains(line, "@__iface_direct_thunk.main.DirectCode.Called") {
			sawDirectThunk = true
		}
		if strings.Contains(line, "@main.PtrOnly.Called") {
			sawDirectPtrMethod = true
		}
	}
	if !sawValThunk {
		t.Errorf("expected boxed (Boxed, Pair) itab to use no-nilcheck @__iface_val_thunk.main.Boxed.Called")
	}
	if !sawPtrThunk {
		t.Errorf("expected (*Boxed, Pair) itab to use nil-checking @__iface_thunk.main.Boxed.Called")
	}
	if !sawDirectThunk {
		t.Errorf("expected (DirectCode, Pair) itab to use @__iface_direct_thunk.main.DirectCode.Called")
	}
	if !sawDirectPtrMethod {
		t.Errorf("expected (*PtrOnly, Pair) itab to point directly at @main.PtrOnly.Called")
	}

	// No-nilcheck value thunk must NOT call runtime.panicmem and MUST tail-call.
	valThunkBody := extractLLVMFuncBody(t, ir, "__iface_val_thunk.main.Boxed.Called")
	if strings.Contains(valThunkBody, "@runtime.panicmem(") {
		t.Errorf("expected __iface_val_thunk.main.Boxed.Called not to emit nil check:\n%s", valThunkBody)
	}
	if !strings.Contains(valThunkBody, "tail call i32 @main.Boxed.Called(") {
		t.Errorf("expected __iface_val_thunk.main.Boxed.Called to emit tail call:\n%s", valThunkBody)
	}
}

// TestStaticItabTableEmittedOnDynamicLookup verifies that @__sigo_static_itabs
// is emitted in .rodata when runtime.itabLookup is reachable (e.g. dynamic
// `any -> non-empty interface` assertion).
func TestStaticItabTableEmittedOnDynamicLookup(t *testing.T) {
	const src = `package main

type Greeter interface {
	Greet() string
}

type Dog struct{ name string }

//go:noinline
func (d *Dog) Greet() string { return d.name }

//go:noinline
//sigo:export
func assertGreeter(a any) string {
	g, ok := a.(Greeter)
	if !ok {
		return ""
	}
	return g.Greet()
}

func main() {
	d := &Dog{name: "rex"}
	var g Greeter = d
	_ = g.Greet()
	_ = assertGreeter(d)
}
`

	ir := compileToLLVMIRWithOpt(t, "static_itab_table.go", src, "0")
	if !strings.Contains(ir, "@__sigo_static_itabs = internal constant [") {
		t.Errorf("expected @__sigo_static_itabs .rodata table when dynamic itab lookup is reachable")
	}
	if !strings.Contains(ir, "@runtime.staticItabTable = ") || !strings.Contains(ir, "constant %llvm_struct_runtime._list") {
		t.Errorf("expected @runtime.staticItabTable to be populated as a constant _list in .rodata")
	}
}
