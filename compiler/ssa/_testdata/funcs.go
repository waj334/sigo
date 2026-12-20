// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.Exported()
// CHECK-LABEL: go.func @main.empty()
// CHECK-LABEL: go.func @main.emptyWithReturn()
// CHECK-LABEL: go.func @main.funcArg()
// CHECK: addressOf @main.funcArg$shim : !go.ptr<!go<function(!go.ptr) -> ()>>
// CHECK: bitcast %[[#]] : !go.ptr<!go<function(!go.ptr) -> ()>> to !go.ptr
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 0 : !runtime2E_func
// CHECK: call @main.funcParam(%[[#]]) : (!runtime2E_func) -> ()
// CHECK-LABEL: go.func @main.funcArg$shim(%arg[[#]]: !go.ptr)
// CHECK: call @main.funcArg() : () -> ()
// CHECK-LABEL: go.func @main.funcParam(%arg[[#]]: !runtime2E_func)
// CHECK: call @main.funcParam(%[[#]]) : (!runtime2E_func) -> ()
// CHECK-LABEL: go.func @main.multipleReturnStatements() -> !go.si
// CHECK-LABEL: go.func @main.multipleReturns(%arg[[#]]: !go.si, %arg[[#]]: !go.si) -> (!go.si, !go.si)
// CHECK-LABEL: go.func @main.multipleWithUnnamedParam(%arg[[#]]: !go.si, %arg[[#]]: !go.si, %arg[[#]]: !go.si) -> (!go.si, !go.si)
// CHECK-LABEL: go.func @main.nameResults3(%arg[[#]]: !go.si, %arg[[#]]: !go.si) -> (!go.si, !go.si)
// CHECK: call @main.forwardDeclare() : () -> (!go.si, !go.si)
// CHECK-LABEL: go.func @main.namedResults(%arg[[#]]: !go.si, %arg[[#]]: !go.si) -> (!go.si, !go.si)
// CHECK-LABEL: go.func @main.namedResults2(%arg[[#]]: !go.si, %arg[[#]]: !go.si) -> (!go.si, !go.si)
// CHECK-LABEL: go.func @main.returnBasicLits() -> (!go.si, !go.bool, f32)
// CHECK-LABEL: go.func @main.returnNils() -> (!go.ptr<!go.si>, !go.ptr<f32>, !go.ptr<!go.bool>)
// CHECK-LABEL: go.func @main.returnNils2() -> (!go.ptr<!go.si>, !go.ptr<!go.si>, !go.ptr<!go.si>)
// CHECK-LABEL: go.func @main.singleReturn(%arg[[#]]: !go.si) -> !go.si
// CHECK-LABEL: go.func @main.variadic(%arg[[#]]: !go.si, %arg[[#]]: !go.slice<!go.si>) -> (!go.si, !go.slice<!go.si>)

func forwardDeclare() (a, b int)

func empty() {}

func emptyWithReturn() { return }

func singleReturn(i int) int { return i }

func multipleReturns(a int, b int) (int, int) { return a, b }

func multipleWithUnnamedParam(_ int, a int, b int) (int, int) { return a, b }

func variadic(a int, b ...int) (int, []int) { return a, b }

func namedResults(a, b int) (c, d int) { c, d = a, b; return }

func namedResults2(a, b int) (_, d int) { _, d = a, b; return }

func nameResults3(a, b int) (c, d int) { return forwardDeclare() }

func Exported() {}

type T0 struct{}

func (t *T0) typeMethodPointerReceiver() {}

func (t T0) typeMethodWithMultipleReturns(a, b int) (int, int) { return a, b }

func (t T0) Exported() {}

func returnNils() (*int, *float32, *bool) {
	return nil, nil, nil
}

func returnNils2() (a, b, c *int) {
	return nil, nil, nil
}

func returnBasicLits() (int, bool, float32) {
	return 0, true, 0.5
}

func funcParam(f func()) {
	funcParam(f)
}

func funcArg() {
	funcParam(funcArg)
}

func multipleReturnStatements() int {
	return 0
	return 1
}
