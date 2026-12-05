// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.testEscape () -> !go.ptr<!go.si> {
// CHECK-LABEL: go.func @main.testNew () -> (!go.ptr<!go.si>, !go.ptr<!go.si>) {
// CHECK: call_builtin "new"() : () -> !go.ptr<!go.si>

func testNew() (*int, *int) {
	var ptr = new(int)
	return ptr, new(int)
}

func testEscape() *int {
	var i int
	return &i
}
