// RUN: FileCheck %s

package main

// Instances are named by a hash of their type arguments, and functions are
// emitted sorted by symbol name: the instances are matched in any order.
// CHECK-DAG: go.func @main.genericFn$instance_[[FNINT:[0-9a-f]+]](%arg[[#]]: !go.si) -> !go.si
// CHECK-DAG: go.func @main.genericFn$instance_[[FNF64:[0-9a-f]+]](%arg[[#]]: f64) -> f64
// CHECK-LABEL: go.func @main.testGenericFn()
// CHECK: call @main.genericFn$instance_[[FNINT]](%[[#]]) : (!go.si) -> !go.si
// CHECK: call @main.genericFn$instance_[[FNF64]](%[[#]]) : (f64) -> f64
// CHECK-LABEL: go.func @main.testGenericStruct() -> (!main2EgenericStruct5Bint5D, !main2EgenericStruct5Bfloat645D)
// CHECK: insert(%[[#]] : !go.si) into (%[[#]] : !main2EgenericStruct5Bint5D) at 0 : !main2EgenericStruct5Bint5D
// CHECK: call @main.genericStruct.genericMember$instance_{{[0-9a-f]+}}(%[[#]]) : (!main2EgenericStruct5Bint5D) -> !main2EgenericStruct5Bint5D
// CHECK: insert(%[[#]] : f64) into (%[[#]] : !main2EgenericStruct5Bfloat645D) at 0 : !main2EgenericStruct5Bfloat645D
// CHECK: call @main.genericStruct.genericMember$instance_{{[0-9a-f]+}}(%[[#]]) : (!main2EgenericStruct5Bfloat645D) -> !main2EgenericStruct5Bfloat645D

func genericFn[P any](p P) P {
	return p
}

func testGenericFn() {
	genericFn(0)
	genericFn(0.0)
}

type genericStruct[P any] struct {
	p P
	i interface {
		generateIfaceMethod(P)
	}
}

func (g genericStruct[P]) genericMember() genericStruct[P] {
	var i interface {
		generateIfaceMethod(P)
	}
	g.i = i
	return g
}

func testGenericStruct() (genericStruct[int], genericStruct[float64]) {
	s0 := genericStruct[int]{p: 0}
	s0.genericMember()
	s1 := genericStruct[float64]{p: 0}
	s1.genericMember()
	return s0, s1
}
