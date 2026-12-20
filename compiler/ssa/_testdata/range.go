// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.rangeArray(%arg[[#]]: !go.array<!go.si[4]>, %arg[[#]]: !go.si)
// CHECK: cmpi %[[#]] slt %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK: addi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK-LABEL: go.func @main.rangeArrayKeyValue(%arg[[#]]: !go.array<!go.si[4]>, %arg[[#]]: !go.si, %arg[[#]]: !go.si)
// CHECK: cmpi %[[#]] slt %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK: addi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK-LABEL: go.func @main.rangeArrayLiteral(%arg[[#]]: !go.si)
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !go.array<!go.si[4]>) at 0 : !go.array<!go.si[4]>
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !go.array<!go.si[4]>) at 1 : !go.array<!go.si[4]>
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !go.array<!go.si[4]>) at 2 : !go.array<!go.si[4]>
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !go.array<!go.si[4]>) at 3 : !go.array<!go.si[4]>
// CHECK: cmpi %[[#]] slt %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK: addi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK-LABEL: go.func @main.rangeChan(%arg[[#]]: !go.chan<!go.si>, %arg[[#]]: !go.si)
// CHECK: go.chan.range %[[#]], ^bb{{[0-9]+}}, ^bb{{[0-9]+}} : (!go.chan<!go.si>) -> ()
// CHECK-LABEL: go.func @main.rangeMap(%arg[[#]]: !go.map<!go.si, !go.si>, %arg[[#]]: !go.si)
// CHECK: go.map.range %[[#]], ^bb{{[0-9]+}}, ^bb{{[0-9]+}} : (!go.map<!go.si, !go.si>) -> ()
// CHECK-LABEL: go.func @main.rangeMapKeyValue(%arg[[#]]: !go.map<!go.si, !go.si>, %arg[[#]]: !go.si, %arg[[#]]: !go.si)
// CHECK: go.map.range %[[#]], ^bb{{[0-9]+}}, ^bb{{[0-9]+}} : (!go.map<!go.si, !go.si>) -> ()
// CHECK-LABEL: go.func @main.rangeMapLiteral(%arg[[#]]: !go.si)
// CHECK: go.make.map %[[#]] : !go.si : !go.map<!go.si, !go.si>
// CHECK: go.map.addr %[[#]][%[[#]]] : (!go.map<!go.si, !go.si>, !go.ptr<!go.si>) -> !go.ptr<!go.si>
// CHECK: go.map.range %[[#]], ^bb{{[0-9]+}}, ^bb{{[0-9]+}} : (!go.map<!go.si, !go.si>) -> ()
// CHECK-LABEL: go.func @main.rangeSlice(%arg[[#]]: !go.slice<!go.si>, %arg[[#]]: !go.si)
// CHECK: call_builtin "unsafe.SliceData"(%[[#]]) : (!go.slice<!go.si>) -> !go.ptr
// CHECK: call_builtin "len"(%[[#]]) : (!go.slice<!go.si>) -> !go.si
// CHECK: cmpi %[[#]] slt %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK: addi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK-LABEL: go.func @main.rangeSliceKeyValue(%arg[[#]]: !go.slice<!go.si>, %arg[[#]]: !go.si, %arg[[#]]: !go.si)
// CHECK: call_builtin "unsafe.SliceData"(%[[#]]) : (!go.slice<!go.si>) -> !go.ptr
// CHECK: call_builtin "len"(%[[#]]) : (!go.slice<!go.si>) -> !go.si
// CHECK: cmpi %[[#]] slt %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK: addi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK-LABEL: go.func @main.rangeSliceLiteral(%arg[[#]]: !go.si)
// CHECK: go.make.slice(%[[#]] : !go.si, %[[#]] : !go.si) : !go.slice<!go.si>
// CHECK: go.slice.addr(%[[#]] : !go.slice<!go.si>)[%[[#]] : !go.si] : !go.ptr<!go.si>
// CHECK: call_builtin "unsafe.SliceData"(%[[#]]) : (!go.slice<!go.si>) -> !go.ptr
// CHECK: call_builtin "len"(%[[#]]) : (!go.slice<!go.si>) -> !go.si
// CHECK: cmpi %[[#]] slt %[[#]] : (!go.si, !go.si) -> !go.bool
// CHECK: addi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK-LABEL: go.func @main.rangeString(%arg[[#]]: !go.string, %arg[[#]]: !go.si)
// CHECK: go.string.range %[[#]], ^bb{{[0-9]+}}, ^bb{{[0-9]+}} : (!go.string) -> ()
// CHECK-LABEL: go.func @main.rangeStringKeyValue(%arg[[#]]: !go.string, %arg[[#]]: !go.si, %arg[[#]]: !go.si32)
// CHECK: go.string.range %[[#]], ^bb{{[0-9]+}}, ^bb{{[0-9]+}} : (!go.string) -> ()
// CHECK-LABEL: go.func @main.rangeStringLiteral(%arg[[#]]: !go.si)
// CHECK: go.string.range %[[#]], ^bb{{[0-9]+}}, ^bb{{[0-9]+}} : (!go.untyped<string>) -> ()

func rangeArray(arr [4]int, i int) {
	for i = range arr {
	}
}

func rangeArrayLiteral(i int) {
	for i = range [4]int{0, 1, 2, 3} {
	}
}

func rangeArrayKeyValue(arr [4]int, i, v int) {
	for i, v = range arr {
	}
}

func rangeSlice(s []int, i int) {
	for i = range s {
	}
}

func rangeSliceKeyValue(s []int, i, v int) {
	for i, v = range s {
	}
}

func rangeSliceLiteral(i int) {
	for i = range []int{0, 1, 2, 3} {
	}
}

func rangeString(s string, i int) {
	for i = range s {
	}
}

func rangeStringLiteral(i int) {
	for i = range "thisisastring" {
	}
}

func rangeStringKeyValue(s string, i int, v rune) {
	for i, v = range s {
	}
}

func rangeMap(m map[int]int, k int) {
	for k = range m {
	}
}

func rangeMapKeyValue(m map[int]int, k, v int) {
	for k, v = range m {
	}
}

func rangeMapLiteral(k int) {
	for k = range map[int]int{0: 1, 1: 2, 2: 3} {
	}
}

func rangeChan(c chan int, v int) {
	for v = range c {
	}
}
