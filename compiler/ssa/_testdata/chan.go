// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.selectStatement () {
// CHECK: call_builtin "make"() : () -> !go.chan<!go.si>
// CHECK: go.chan.select %[[#]][^bb{{[0-9]+}}] ^bb{{[0-9]+}}, ^bb{{[0-9]+}} {hasDefault, send = array<i1: false>} : (!go.chan<!go.si>) -> ()
// CHECK: go.chan.recv %[[#]] : (!go.chan<!go.si>) -> !go.si
// CHECK: go.make.interface %[[#]] {dynamic_type = !go.si} : (!go.ptr<!go.si>) -> !go.interface<any>
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_slice) at 0 : !runtime2E_slice
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !runtime2E_slice) at 1 : !runtime2E_slice
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !runtime2E_slice) at 2 : !runtime2E_slice
// CHECK: bitcast %[[#]] : !runtime2E_slice to !go.slice<!go.interface<any>>
// CHECK: call_builtin "println"(%[[#]]) : (!go.slice<!go.interface<any>>) -> ()
// CHECK: go.make.interface %[[#]] {dynamic_type = !go.string} : (!go.ptr<!go.string>) -> !go.interface<any>

func selectStatement() {
	c := make(chan int)
	select {
	case v := <-c:
		println(v)
	default:
		println("default")
	}
}
