// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.selectStatement()
// CHECK: call_builtin "make"() : () -> !go.chan<!go.si>
// CHECK: go.chan.select %[[#]][^bb{{[0-9]+}}] ^bb{{[0-9]+}}, ^bb{{[0-9]+}} {hasDefault, send = array<i1: false>} : (!go.chan<!go.si>) -> ()
// CHECK: go.chan.recv %[[#]] : (!go.chan<!go.si>) -> !go.si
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
