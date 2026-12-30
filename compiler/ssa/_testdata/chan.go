// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.selectStatement()
// CHECK: call_builtin "make"() : () -> !go.chan<!go.si>
// CHECK: %[[SLOT:[0-9]+]] = alloca !go.si : !go.ptr<!go.si>
// CHECK: %[[OK:[0-9]+]] = zero : !go.ptr
// CHECK: go.chan.select(%[[#]]) (%[[SLOT]]) %[[OK]][^bb{{[0-9]+}}] ^bb{{[0-9]+}}, ^bb{{[0-9]+}} {hasDefault, send = array<i1: false>} : (!go.chan<!go.si>, !go.ptr<!go.si>, !go.ptr) -> ()
// CHECK: load %[[SLOT]] : (!go.ptr<!go.si>) -> !go.si
// CHECK: call_builtin "println"(%[[#]]) : (!go.si) -> ()
// CHECK: call_builtin "println"(%[[#]]) : (!go.string) -> ()

func selectStatement() {
	c := make(chan int)
	select {
	case v := <-c:
		println(v)
	default:
		println("default")
	}
}
