// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.assignAddressToStructMember(%arg[[#]]: !go.ptr<"main.opsS2", !main2EopsS2>)
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !main2EopsS) at 0 : !main2EopsS
// CHECK-LABEL: go.func @main.compareFunc() -> !go.bool
// CHECK: addressOf @main.fn$shim : !go.ptr<!go<function(!go.ptr) -> ()>>
// CHECK: bitcast %[[#]] : !go.ptr<!go<function(!go.ptr) -> ()>> to !go.ptr
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 0 : !runtime2E_func
// CHECK: extract 0 from (%[[#]] : !runtime2E_func) : !go.ptr
// CHECK: ptrtoint %[[#]] : !go.ptr to !go.uiptr
// CHECK: cmpi %[[#]] eq %[[#]] : (!go.uiptr, !go.uiptr) -> !go.bool
// CHECK: xor %[[#]], %[[#]] : (!go.bool, !go.bool) -> !go.bool
// CHECK-LABEL: go.func @main.compareFunc2(%arg[[#]]: !runtime2E_func) -> !go.bool
// CHECK: extract 0 from (%[[#]] : !runtime2E_func) : !go.ptr
// CHECK: ptrtoint %[[#]] : !go.ptr to !go.uiptr
// CHECK: cmpi %[[#]] eq %[[#]] : (!go.uiptr, !go.uiptr) -> !go.bool
// CHECK: xor %[[#]], %[[#]] : (!go.bool, !go.bool) -> !go.bool
// CHECK-LABEL: go.func @main.compareNil(%arg[[#]]: !go.ptr<!go.si>) -> !go.bool
// CHECK: ptrtoint %[[#]] : !go.ptr<!go.si> to !go.uiptr
// CHECK: cmpi %[[#]] eq %[[#]] : (!go.uiptr, !go.uiptr) -> !go.bool
// CHECK-LABEL: go.func @main.compareNil2(%arg[[#]]: !go.interface<any>) -> !go.bool
// CHECK: go.cmp.nil %[[#]] : (!go.interface<any>) -> !go.bool
// CHECK-LABEL: go.func @main.fn$shim(%arg[[#]]: !go.ptr)
// CHECK: call @main.fn() : () -> ()
// CHECK-LABEL: go.func @main.inferUntypedType(%arg[[#]]: !go.uiptr) -> !go.uiptr
// CHECK: constant_decl "constInt"(1 : i64) : !go.untyped<integer>
// CHECK: addi %[[#]], %[[#]] : (!go.uiptr, !go.uiptr) -> !go.uiptr
// CHECK: remui %[[#]], %[[#]] : (!go.uiptr, !go.uiptr) -> !go.uiptr
// CHECK: subi %[[#]], %[[#]] : (!go.uiptr, !go.uiptr) -> !go.uiptr
// CHECK-LABEL: go.func @main.inferUntypedType2() -> f64
// CHECK: sitof %[[#]] : !go.si64 to f64
// CHECK: addf %[[#]], %[[#]] : (f64, f64) -> f64
// CHECK-LABEL: go.func @main.inferUntypedType3() -> !go.bool
// CHECK: cmpi %[[#]] sgt %[[#]] : (!go.si64, !go.si64) -> !go.bool
// CHECK-LABEL: go.func @main.inferUntypedType4(%arg[[#]]: !go.ui8) -> !go.ui8
// CHECK: or %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK-LABEL: go.func @main.inferUntypedType5() -> !go.si16

import "unsafe"

func inferUntypedType(val uintptr) uintptr {
	const constInt = 1
	return (val + constInt) - (val % constInt)
}

func inferUntypedType2() float64 {
	r := int64(1)
	return float64(r) + (1 << 2)
}

func inferUntypedType3() bool {
	var i int64
	return i > 1<<31-1-1
}

func inferUntypedType4(v uint8) uint8 {
	v |= 0x1 << 0
	return v
}

func inferUntypedType5() int16 {
	// Test negation unary op
	return -1
}

func compareNil(x *int) bool {
	return x == nil
}

func compareNil2(x any) bool {
	return x == nil
}

func fn()
func compareFunc() bool {
	return fn != nil
}

func compareFunc2(f func()) bool {
	return f != nil
}

type opsS struct {
	r unsafe.Pointer
}

type opsS2 struct {
	r *opsS
}

func assignAddressToStructMember(s *opsS2) {
	s.r = &opsS{
		r: nil,
	}
}
