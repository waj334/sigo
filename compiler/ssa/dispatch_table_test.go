package ssa

import (
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestDispatchTableFlatSortedAndDenseIDs verifies that TypeInfo emits:
// 1. Hot contiguous sorted [M x %llvm_struct_runtime._methodDispatch] arrays
//    with dense 16-bit IDs and pointer-receiver flags (bit 0).
// 2. Parallel cold [M x %llvm_struct_runtime._methodMeta] arrays.
// 3. Flattened sorted [N x %llvm_struct_runtime._interfaceMethodData] arrays.
// 4. Dense i16 method IDs passed to runtime.interfaceLookUp at call sites.
func TestDispatchTableFlatSortedAndDenseIDs(t *testing.T) {
	const src = `package main

type BigIface interface {
	M1() int
	M2() int
	M3() int
	M4() int
}

type Impl struct{ base int }

//go:noinline
func (x *Impl) M1() int { return x.base + 1 }
//go:noinline
func (x Impl) M2() int { return x.base + 2 }
//go:noinline
func (x *Impl) M3() int { return x.base + 3 }
//go:noinline
func (x Impl) M4() int { return x.base + 4 }

//go:noinline
//sigo:export
func callAll(b BigIface) int {
	return b.M1() + b.M2() + b.M3() + b.M4()
}

func main() {
	var v Impl
	_ = callAll(&v)
}
`

	// Use -O0 so DevirtualizePass does not eliminate runtime.interfaceLookUp,
	// letting us inspect both the call sites and the flat sorted tables.
	ir := compileToLLVMIRWithOpt(t, "dispatch_table.go", src, "0")

	if strings.Contains(ir, "_funcData") {
		t.Errorf("expected legacy _funcData to be replaced by _methodDispatch/_methodMeta")
	}

	// Verify runtime.interfaceLookUp takes i16 dense IDs (small sequential integers).
	callBody := extractLLVMFuncBody(t, ir, "main.callAll")
	lookupRe := regexp.MustCompile(`@runtime\.interfaceLookUp\(%llvm_struct_runtime\._interface %\d+, i16 (\d+)\)`)
	matches := lookupRe.FindAllStringSubmatch(callBody, -1)
	if len(matches) != 4 {
		t.Fatalf("expected 4 i16 runtime.interfaceLookUp calls in main.callAll, got %d:\n%s", len(matches), callBody)
	}
	seenIDs := map[int]bool{}
	for _, m := range matches {
		id, err := strconv.Atoi(m[1])
		if err != nil || id <= 0 || id > 500 {
			t.Errorf("expected small dense method ID in (0, 500], got %q", m[1])
		}
		seenIDs[id] = true
	}
	if len(seenIDs) != 4 {
		t.Errorf("expected 4 distinct dense method IDs, got %v", seenIDs)
	}

	// Find the contiguous [4 x %llvm_struct_runtime._methodDispatch] global for main.Impl
	// and verify its entries are sorted strictly ascending by id and encode
	// pointerReceiver in flags (2 pointer receivers -> flags=1, 2 value receivers -> flags=0).
	dispRe := regexp.MustCompile(`@slice_arr_type_main\.Impl_\d+_dispatch_\d+ = constant \[4 x %llvm_struct_runtime\._methodDispatch\] \[([^\n]+)\]`)
	dm := dispRe.FindStringSubmatch(ir)
	if dm == nil {
		t.Fatalf("expected contiguous [4 x %%llvm_struct_runtime._methodDispatch] global for main.Impl")
	}
	entryRe := regexp.MustCompile(`%llvm_struct_runtime\._methodDispatch \{ i16 (\d+), i16 (\d+), ptr @([^}]+) \}`)
	entries := entryRe.FindAllStringSubmatch(dm[1], -1)
	if len(entries) != 4 {
		t.Fatalf("expected 4 inline _methodDispatch entries, got %d in %q", len(entries), dm[1])
	}
	prevID := 0
	ptrCount, valCount := 0, 0
	for _, e := range entries {
		id, _ := strconv.Atoi(e[1])
		flags, _ := strconv.Atoi(e[2])
		if id <= prevID {
			t.Errorf("expected dispatch table entries sorted strictly ascending by id, got %d after %d", id, prevID)
		}
		prevID = id
		if flags == 1 {
			ptrCount++
		} else if flags == 0 {
			valCount++
		} else {
			t.Errorf("unexpected flags %d in _methodDispatch entry", flags)
		}
	}
	if ptrCount != 2 || valCount != 2 {
		t.Errorf("expected 2 pointer-receiver (flags=1) and 2 value-receiver (flags=0) entries, got ptr=%d val=%d", ptrCount, valCount)
	}

	// Verify parallel cold [4 x %llvm_struct_runtime._methodMeta] global exists.
	metaRe := regexp.MustCompile(`@slice_arr_type_main\.Impl_\d+_meta_\d+ = constant \[4 x %llvm_struct_runtime\._methodMeta\]`)
	if !metaRe.MatchString(ir) {
		t.Errorf("expected parallel [4 x %%llvm_struct_runtime._methodMeta] global for main.Impl")
	}
}

// TestDispatchTablePruneUncalledMethods verifies that pruneUncalledMethods
// inspects the flat [M x %_methodDispatch] array, keeps called method pointers,
// and nulls out uncalled method pointers (so SymbolDCE strips unexported
// uncalled methods and --gc-sections strips unreferenced exported ones).
func TestDispatchTablePruneUncalledMethods(t *testing.T) {
	const src = `package main

type OnlyUsed interface {
	Used() int
}

type Multi struct{ v int }

//go:noinline
func (m *Multi) Used() int { return m.v + 1 }

//go:noinline
func (m *Multi) NeverCalledExported() int { return m.v + 2 }

//go:noinline
func (m *Multi) neverCalledPrivate() int { return m.v + 3 }

//go:noinline
//sigo:export
func invoke(u OnlyUsed) int {
	return u.Used()
}

func main() {
	var m Multi
	_ = invoke(&m)
}
`

	ir := compileToLLVMIRWithOpt(t, "dispatch_prune.go", src, "0")

	if !strings.Contains(ir, "define i32 @main.Multi.Used(") {
		t.Errorf("expected called method @main.Multi.Used to survive pruning")
	}
	if strings.Contains(ir, "define i32 @main.Multi.neverCalledPrivate(") {
		t.Errorf("expected uncalled private method @main.Multi.neverCalledPrivate to be stripped by SymbolDCE")
	}

	dispRe := regexp.MustCompile(`@slice_arr_type_main\.Multi_\d+_dispatch_\d+ = constant \[3 x %llvm_struct_runtime\._methodDispatch\] \[([^\n]+)\]`)
	dm := dispRe.FindStringSubmatch(ir)
	if dm == nil {
		t.Fatalf("expected contiguous [3 x %%llvm_struct_runtime._methodDispatch] global for main.Multi")
	}
	if !strings.Contains(dm[1], "ptr @main.Multi.Used") {
		t.Errorf("expected @main.Multi.Used to remain populated in dispatch table: %s", dm[1])
	}
	if strings.Count(dm[1], "ptr null") != 2 {
		t.Errorf("expected 2 uncalled entries to be nulled out in dispatch table, got: %s", dm[1])
	}
}
