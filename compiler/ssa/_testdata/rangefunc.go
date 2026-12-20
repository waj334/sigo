// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.count(%arg[[#]]: !runtime2E_func)
// CHECK: cmpi %[[#]] slt %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK: call(%[[#]] : !runtime2E_func)(%[[#]]) {signature = !go<function(!go.si) -> (!go.bool)>} : (!go.si) -> !go.bool
// CHECK: not %[[#]] : (!go.bool, !go.bool)
// CHECK: addi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK-LABEL: go.func @main.pairs(%arg[[#]]: !runtime2E_func)
// CHECK: cmpi %[[#]] slt %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK: muli %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: call(%[[#]] : !runtime2E_func)(%[[#]], %[[#]]) {signature = !go<function(!go.si, !go.si) -> (!go.bool)>} : (!go.si, !go.si) -> !go.bool
// CHECK: not %[[#]] : (!go.bool, !go.bool)
// CHECK: addi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK-LABEL: go.func @main.rangeFuncOne()
// CHECK: addressOf @anon_func_{{[0-9A-F]+}} : !go.ptr
// CHECK: insert(%[[#]] : !go.ptr<!go.si>) into (%[[#]] : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.bool>)}>) at 0 : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.bool>)}>
// CHECK: insert(%[[#]] : !go.ptr<!go.bool>) into (%[[#]] : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.bool>)}>) at 1 : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.bool>)}>
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 0 : !runtime2E_func
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 1 : !runtime2E_func
// CHECK: call @main.count(%[[#]]) : (!runtime2E_func) -> ()
// CHECK: cmpi %[[#]] eq %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK-LABEL: go.func @main.rangeFuncTwo()
// CHECK: addressOf @anon_func_{{[0-9A-F]+}} : !go.ptr
// CHECK: insert(%[[#]] : !go.ptr<!go.si>) into (%[[#]] : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.bool>)}>) at 0 : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.bool>)}>
// CHECK: insert(%[[#]] : !go.ptr<!go.bool>) into (%[[#]] : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.bool>)}>) at 1 : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.bool>)}>
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 0 : !runtime2E_func
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 1 : !runtime2E_func
// CHECK: call @main.pairs(%[[#]]) : (!runtime2E_func) -> ()
// CHECK: cmpi %[[#]] eq %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK-LABEL: go.func @main.rangeFuncZero()
// CHECK: addressOf @anon_func_{{[0-9A-F]+}} : !go.ptr
// CHECK: insert(%[[#]] : !go.ptr<!go.si>) into (%[[#]] : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.si>), ("arg$2" !go.ptr<!go.bool>)}>) at 0 : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.si>), ("arg$2" !go.ptr<!go.bool>)}>
// CHECK: insert(%[[#]] : !go.ptr<!go.si>) into (%[[#]] : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.si>), ("arg$2" !go.ptr<!go.bool>)}>) at 1 : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.si>), ("arg$2" !go.ptr<!go.bool>)}>
// CHECK: insert(%[[#]] : !go.ptr<!go.bool>) into (%[[#]] : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.si>), ("arg$2" !go.ptr<!go.bool>)}>) at 2 : !go.struct<{("arg$0" !go.ptr<!go.si>), ("arg$1" !go.ptr<!go.si>), ("arg$2" !go.ptr<!go.bool>)}>
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 0 : !runtime2E_func
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 1 : !runtime2E_func
// CHECK: call @main.ticks(%[[#]]) : (!runtime2E_func) -> ()
// CHECK: cmpi %[[#]] eq %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK-LABEL: go.func @main.ticks(%arg[[#]]: !runtime2E_func)
// CHECK: cmpi %[[#]] slt %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK: call(%[[#]] : !runtime2E_func)() {signature = !go<function() -> (!go.bool)>} : () -> !go.bool
// CHECK: not %[[#]] : (!go.bool, !go.bool)
// CHECK: addi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si

func count(yield func(int) bool) {
	for i := 0; i < 3; i++ {
		if !yield(i) {
			return
		}
	}
}

func rangeFuncOne() {
	for v := range count {
		_ = v
	}
}

func pairs(yield func(int, int) bool) {
	for i := 0; i < 3; i++ {
		if !yield(i, i*2) {
			return
		}
	}
}

func rangeFuncTwo() {
	for k, v := range pairs {
		_ = k
		_ = v
	}
}

func ticks(yield func() bool) {
	for i := 0; i < 3; i++ {
		if !yield() {
			return
		}
	}
}

func rangeFuncZero() {
	count := 0
	for range ticks {
		count++
	}
	_ = count
}
