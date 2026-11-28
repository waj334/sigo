// RUN: FileCheck %s

package main

// Increment, decrement and compound assignment must accept every addressable
// operand kind, evaluate the operand's address once, and use arithmetic that
// matches the operand's type. Functions are emitted in name order, so they
// are declared in name order here too.

var globalArray [4]uint32

type pair struct {
	a, b int
}

// CHECK-LABEL: go.func @main.compoundGlobalArray
// CHECK: %[[P:[0-9]+]] = gep
// CHECK: %[[V:[0-9]+]] = load %[[P]]
// CHECK: %[[R:[0-9]+]] = addi %[[V]]
// CHECK: store %[[R]] into %[[P]]
func compoundGlobalArray() {
	globalArray[3] += 2
}

// CHECK-LABEL: go.func @main.compoundParenDeref
// CHECK: muli
func compoundParenDeref(p *int) {
	(*p) *= 3
}

// CHECK-LABEL: go.func @main.decFloatArray
// CHECK: %[[P:[0-9]+]] = go.slice.addr
// CHECK: %[[V:[0-9]+]] = load %[[P]]
// CHECK: %[[R:[0-9]+]] = subf %[[V]]
// CHECK: store %[[R]] into %[[P]]
func decFloatArray(fs []float64) {
	fs[0]--
}

// CHECK-LABEL: go.func @main.decLocalArray
// CHECK: subi
func decLocalArray(i int) [4]int {
	var arr [4]int
	arr[i]--
	return arr
}

// CHECK-LABEL: go.func @main.incArrayPtr
// CHECK: gep
// CHECK: addi
func incArrayPtr(arr *[4]int) {
	arr[1]++
}

// CHECK-LABEL: go.func @main.incComplex
// CHECK: %[[ONE:[0-9]+]] = constant (#go.complex_number<1.000000e+00 : f64, 0.000000e+00 : f64>) : complex<f64>
// CHECK: addc %[[#]], %[[ONE]]
func incComplex(c complex128) complex128 {
	c++
	return c
}

// CHECK-LABEL: go.func @main.incDeref
// CHECK: addi
func incDeref(p *int) {
	*p++
}

// CHECK-LABEL: go.func @main.incFieldViaIndex
// CHECK: go.slice.addr
// CHECK: %[[P:[0-9]+]] = gep
// CHECK: %[[V:[0-9]+]] = load %[[P]]
// CHECK: %[[R:[0-9]+]] = addi %[[V]]
// CHECK: store %[[R]] into %[[P]]
func incFieldViaIndex(ps []pair) {
	ps[1].b++
}

// CHECK-LABEL: go.func @main.incFloat
// CHECK: addf
func incFloat(f float32) float32 {
	f++
	return f
}

// CHECK-LABEL: go.func @main.incGlobalArray
// CHECK: %[[P:[0-9]+]] = gep
// CHECK: %[[V:[0-9]+]] = load %[[P]]
// CHECK: %[[R:[0-9]+]] = addi %[[V]]
// CHECK: store %[[R]] into %[[P]]
func incGlobalArray() {
	globalArray[2]++
}

// The map entry's address is looked up once and shared by the load and the
// store.
//
// CHECK-LABEL: go.func @main.incMap
// CHECK: %[[P:[0-9]+]] = go.map.addr
// CHECK-NOT: go.map.addr
// CHECK: %[[V:[0-9]+]] = load %[[P]]
// CHECK: %[[R:[0-9]+]] = addi %[[V]]
// CHECK: store %[[R]] into %[[P]]
func incMap(m map[string]int) {
	m["k"]++
}

// CHECK-LABEL: go.func @main.incParen
// CHECK: addi
func incParen(p *int) {
	(*p)++
}

// CHECK-LABEL: go.func @main.incSlice
// CHECK: %[[P:[0-9]+]] = go.slice.addr
// CHECK: %[[V:[0-9]+]] = load %[[P]]
// CHECK: %[[R:[0-9]+]] = addi %[[V]]
// CHECK: store %[[R]] into %[[P]]
func incSlice(s []int) {
	s[0]++
}
