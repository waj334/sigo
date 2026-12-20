// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.testAppend(%arg[[#]]: !go.slice<!go.si>) -> !go.slice<!go.si>
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_slice) at 0 : !runtime2E_slice
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !runtime2E_slice) at 1 : !runtime2E_slice
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !runtime2E_slice) at 2 : !runtime2E_slice
// CHECK: bitcast %[[#]] : !runtime2E_slice to !go.slice<!go.si>
// CHECK: call_builtin "append"(%[[#]], %[[#]]) : (!go.slice<!go.si>, !go.slice<!go.si>) -> !go.slice<!go.si>
// CHECK: slice(%[[#]] : !go.slice<!go.si>)[(%[[#]] : !go.si):] : !go.slice<!go.si>
// CHECK-LABEL: go.func @main.testCap(%arg[[#]]: !go.array<!go.si[4]>, %arg[[#]]: !go.slice<!go.si>, %arg[[#]]: !go.chan<!go.si>) -> (!go.si, !go.si, !go.si)
// CHECK: call_builtin "cap"(%[[#]]) : (!go.slice<!go.si>) -> !go.si
// CHECK: call_builtin "cap"(%[[#]]) : (!go.chan<!go.si>) -> !go.si
// CHECK-LABEL: go.func @main.testClear(%arg[[#]]: !go.map<!go.si, !go.si>, %arg[[#]]: !go.slice<!go.si>)
// CHECK: call_builtin "clear"(%[[#]]) : (!go.map<!go.si, !go.si>) -> ()
// CHECK: call_builtin "clear"(%[[#]]) : (!go.slice<!go.si>) -> ()
// CHECK-LABEL: go.func @main.testClose(%arg[[#]]: !go.chan<!go.si>)
// CHECK: call_builtin "close"(%[[#]]) : (!go.chan<!go.si>) -> ()
// CHECK-LABEL: go.func @main.testComplex() -> (complex<f32>, complex<f64>)
// CHECK-LABEL: go.func @main.testCopySlice(%arg[[#]]: !go.slice<!go.si>, %arg[[#]]: !go.slice<!go.si>) -> !go.si
// CHECK: call_builtin "copy"(%[[#]], %[[#]]) : (!go.slice<!go.si>, !go.slice<!go.si>) -> !go.si
// CHECK-LABEL: go.func @main.testCopyString(%arg[[#]]: !go.slice<!go.ui8>, %arg[[#]]: !go.string) -> !go.si
// CHECK: call_builtin "copy"(%[[#]], %[[#]]) : (!go.slice<!go.ui8>, !go.string) -> !go.si
// CHECK-LABEL: go.func @main.testDelete(%arg[[#]]: !go.map<!go.si, !go.si>)
// CHECK: call_builtin "delete"(%[[#]], %[[#]]) : (!go.map<!go.si, !go.si>, !go.si) -> ()
// CHECK-LABEL: go.func @main.testImag(%arg[[#]]: complex<f32>, %arg[[#]]: complex<f64>) -> (f32, f64)
// CHECK: call_builtin "imag"(%[[#]]) : (complex<f32>) -> f32
// CHECK: call_builtin "imag"(%[[#]]) : (complex<f64>) -> f64
// CHECK-LABEL: go.func @main.testLenArray(%arg[[#]]: !go.array<!go.si[4]>) -> !go.si
// CHECK-LABEL: go.func @main.testLenChan(%arg[[#]]: !go.chan<!go.si>) -> !go.si
// CHECK: call_builtin "len"(%[[#]]) : (!go.chan<!go.si>) -> !go.si
// CHECK-LABEL: go.func @main.testLenMap(%arg[[#]]: !go.map<!go.si, !go.si>) -> !go.si
// CHECK: call_builtin "len"(%[[#]]) : (!go.map<!go.si, !go.si>) -> !go.si
// CHECK-LABEL: go.func @main.testLenSlice(%arg[[#]]: !go.slice<!go.si>) -> !go.si
// CHECK: call_builtin "len"(%[[#]]) : (!go.slice<!go.si>) -> !go.si
// CHECK-LABEL: go.func @main.testLenString(%arg[[#]]: !go.string) -> !go.si
// CHECK: call_builtin "len"(%[[#]]) : (!go.string) -> !go.si
// CHECK-LABEL: go.func @main.testMakeChan() -> (!go.chan<!go.si>, !go.chan<!go.si>)
// CHECK: call_builtin "make"() : () -> !go.chan<!go.si>
// CHECK: call_builtin "make"(%[[#]]) : (!go.si) -> !go.chan<!go.si>
// CHECK: bitcast %[[#]] : !go.chan<!go.si> to !go.chan<!go.si>
// CHECK-LABEL: go.func @main.testMakeMap() -> (!go.map<!go.si, !go.si>, !go.map<!go.si, !go.si>)
// CHECK: call_builtin "make"() : () -> !go.map<!go.si, !go.si>
// CHECK: call_builtin "make"(%[[#]]) : (!go.si) -> !go.map<!go.si, !go.si>
// CHECK-LABEL: go.func @main.testMakeSlice() -> (!go.slice<!go.si>, !go.slice<!go.si>)
// CHECK: call_builtin "make"(%[[#]]) : (!go.si) -> !go.slice<!go.si>
// CHECK: call_builtin "make"(%[[#]], %[[#]]) : (!go.si, !go.si) -> !go.slice<!go.si>
// CHECK-LABEL: go.func @main.testPanic(%arg[[#]]: !go.si)
// CHECK: go.make.interface %[[#]] {dynamic_type = !go.si} : (!go.ptr<!go.si>) -> !go.interface<any>
// CHECK: panic(%[[#]] : !go.interface<any>)
// CHECK-LABEL: go.func @main.testPrint()
// CHECK: go.make.interface %[[#]] {dynamic_type = !go.string} : (!go.ptr<!go.string>) -> !go.interface<any>
// CHECK: go.make.interface %[[#]] {dynamic_type = !go.si} : (!go.ptr<!go.si>) -> !go.interface<any>
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_slice) at 0 : !runtime2E_slice
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !runtime2E_slice) at 1 : !runtime2E_slice
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !runtime2E_slice) at 2 : !runtime2E_slice
// CHECK: bitcast %[[#]] : !runtime2E_slice to !go.slice<!go.interface<any>>
// CHECK: call_builtin "print"(%[[#]]) : (!go.slice<!go.interface<any>>) -> ()
// CHECK-LABEL: go.func @main.testPrintln()
// CHECK: go.make.interface %[[#]] {dynamic_type = !go.string} : (!go.ptr<!go.string>) -> !go.interface<any>
// CHECK: go.make.interface %[[#]] {dynamic_type = !go.si} : (!go.ptr<!go.si>) -> !go.interface<any>
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_slice) at 0 : !runtime2E_slice
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !runtime2E_slice) at 1 : !runtime2E_slice
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !runtime2E_slice) at 2 : !runtime2E_slice
// CHECK: bitcast %[[#]] : !runtime2E_slice to !go.slice<!go.interface<any>>
// CHECK: call_builtin "println"(%[[#]]) : (!go.slice<!go.interface<any>>) -> ()
// CHECK-LABEL: go.func @main.testReal(%arg[[#]]: complex<f32>, %arg[[#]]: complex<f64>) -> (f32, f64)
// CHECK: call_builtin "real"(%[[#]]) : (complex<f32>) -> f32
// CHECK: call_builtin "real"(%[[#]]) : (complex<f64>) -> f64
// CHECK-LABEL: go.func @main.testRecover() -> !go.interface<any>
// CHECK: recover : !go.interface<any>

func testAppend(s []int) []int {
	s = append(s, 0, 1, 2, 3)
	s = append(s[1:], s...)
	return s
}

func testCap(arr [4]int, s []int, c chan int) (int, int, int) {
	return cap(arr), cap(s), cap(c)
}

func testClear(m map[int]int, s []int) {
	clear(m)
	clear(s)
}

func testClose(c chan int) {
	close(c)
}

func testComplex() (complex64, complex128) {
	return complex(float32(0), float32(1)), complex(float64(2), float64(3))
}

func testCopySlice(s []int, dest []int) int {
	return copy(dest, s)
}

func testCopyString(s []byte, str string) int {
	return copy(s, str)
}

func testDelete(m map[int]int) {
	delete(m, 0)
}

func testImag(c64 complex64, c128 complex128) (float32, float64) {
	return imag(c64), imag(c128)
}

func testLenString(str string) int {
	return len(str)
}

func testLenArray(arr [4]int) int {
	return len(arr)
}

func testLenSlice(s []int) int {
	return len(s)
}

func testLenMap(m map[int]int) int {
	return len(m)
}

func testLenChan(c chan int) int {
	return len(c)
}

func testMakeChan() (chan int, chan int) {
	c0 := make(chan int)
	c1 := make(chan int, 10)
	return c0, c1
}

func testMakeMap() (map[int]int, map[int]int) {
	m0 := make(map[int]int)
	m1 := make(map[int]int, 10)
	return m0, m1
}

func testMakeSlice() ([]int, []int) {
	s0 := make([]int, 10)
	s1 := make([]int, 0, 10)
	return s0, s1
}

func testPanic(v int) {
	panic(v)
	panic(0)
}

func testPrint() {
	print("this", "is", "test #", 1)
}

func testPrintln() {
	println("this", "is", "test #", 2)
}

func testReal(c64 complex64, c128 complex128) (float32, float64) {
	return real(c64), real(c128)
}

func testRecover() any {
	return recover()
}
