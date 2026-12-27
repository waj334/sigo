// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.typeSwitch()
// CHECK: bitcast %[[#]] : !go.interface<any> to !runtime2E_interface
// CHECK: %result, %ok = go.type.assert(%[[#]] : !go.interface<any>) {assertedType = !go.si} : !go.si, !go.bool
// CHECK: %result_0, %ok_1 = go.type.assert(%[[#]] : !go.interface<any>) {assertedType = f32} : f32, !go.bool
// CHECK: %result_2, %ok_3 = go.type.assert(%[[#]] : !go.interface<any>) {assertedType = f64} : f64, !go.bool
// CHECK-LABEL: go.func @main.typeSwitchAssign(%arg[[#]]: !go.interface<any>)
// CHECK: bitcast %[[#]] : !go.interface<any> to !runtime2E_interface
// CHECK: %result, %ok = go.type.assert(%[[#]] : !go.interface<any>) {assertedType = !go.si} : !go.si, !go.bool
// CHECK: cond_br %ok : !go.bool, ^bb[[#]](%result : !go.si), ^bb[[#]]
// CHECK: %result_0, %ok_1 = go.type.assert(%[[#]] : !go.interface<any>) {assertedType = f32} : f32, !go.bool
// CHECK: bitcast %[[#]] : !runtime2E_interface to !go.interface<any>
// CHECK: %result_2, %ok_3 = go.type.assert(%[[#]] : !go.interface<any>) {assertedType = f64} : f64, !go.bool
// CHECK: %result_4, %ok_5 = go.type.assert(%[[#]] : !go.interface<any>) {assertedType = !go.ui8} : !go.ui8, !go.bool
// CHECK-LABEL: go.func @main.typeSwitchNoDefault()
// CHECK: bitcast %[[#]] : !go.interface<any> to !runtime2E_interface
// CHECK: %result, %ok = go.type.assert(%[[#]] : !go.interface<any>) {assertedType = !go.si} : !go.si, !go.bool
// CHECK: %result_0, %ok_1 = go.type.assert(%[[#]] : !go.interface<any>) {assertedType = f32} : f32, !go.bool
// CHECK: %result_2, %ok_3 = go.type.assert(%[[#]] : !go.interface<any>) {assertedType = f64} : f64, !go.bool

func typeSwitch() {
	var v any
	switch v.(type) {
	case int:
	case float32:
	case float64:
	default:
	}
}

func typeSwitchAssign(v any) {
	switch v := v.(type) {
	case int:
	case float32, float64:
	case byte:
	default:
		v = v
	}
}

func typeSwitchNoDefault() {
	var v any
	switch v.(type) {
	case int:
	case float32:
	case float64:
	}
}
