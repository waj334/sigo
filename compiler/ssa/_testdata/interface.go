// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.assignDeclareNilError() -> !error
// CHECK-LABEL: go.func @main.assignNilError(%arg[[#]]: !error)
// CHECK-LABEL: go.func @main.interfaceAssignment(%arg[[#]]: !main2EinterfaceA, %arg[[#]]: !main2EinterfaceB, %arg[[#]]: !main2EinterfaceC)
// CHECK: change %[[#]] : !main2EinterfaceB to !main2EinterfaceA
// CHECK: change %[[#]] : !main2EinterfaceC to !main2EinterfaceA
// CHECK: change %[[#]] : !main2EinterfaceC to !main2EinterfaceB
// CHECK: change %[[#]] : !main2EinterfaceB to !main2EinterfaceC
// CHECK-LABEL: go.func @main.interfaceAssignmentAs(%arg[[#]]: !main2EstructA, %arg[[#]]: !main2EstructAA, %arg[[#]]: !main2EinterfaceA)
// CHECK: go.make.interface %[[#]] {dynamic_type = !main2EstructAA} : (!go.ptr<"main.structAA", !main2EstructAA>) -> !main2EinterfaceA
// CHECK-LABEL: go.func @main.interfaceReturn(%arg[[#]]: !main2EinterfaceB) -> (!main2EinterfaceA, !main2EinterfaceC)
// CHECK: change %[[#]] : !main2EinterfaceB to !main2EinterfaceA
// CHECK: change %[[#]] : !main2EinterfaceB to !main2EinterfaceC
// CHECK-LABEL: go.func @main.interfaceReturnAs(%arg[[#]]: !main2EstructA, %arg[[#]]: !main2EstructAA) -> (!main2EinterfaceA, !main2EinterfaceA)
// CHECK: go.make.interface %[[#]] {dynamic_type = !go.ptr<"main.structA", !main2EstructA>} : (!go.ptr<"main.structA", !main2EstructA>) -> !main2EinterfaceA
// CHECK: go.make.interface %[[#]] {dynamic_type = !main2EstructAA} : (!go.ptr<"main.structAA", !main2EstructAA>) -> !main2EinterfaceA
// CHECK-LABEL: go.func @main.nilError() -> !error

type interfaceA interface {
	a()
	b()
	c()
}

type interfaceB interface {
	a()
	b()
	c()
	d()
}

type interfaceC interface {
	interfaceA
	d()
}

type structA struct{}

func (s *structA) a() {
}

func (s *structA) b() {
}

func (s *structA) c() {
}

type structAA struct{}

func (s structAA) a() {
}

func (s structAA) b() {
}

func (s structAA) c() {
}

func interfaceAssignment(a interfaceA, b interfaceB, c interfaceC) {
	a = b
	a = c
	b = c
	c = b
}

func interfaceReturn(b interfaceB) (interfaceA, interfaceC) {
	return b, b
}

func interfaceAssignmentAs(a structA, aa structAA, i interfaceA) {
	//i = &a
	i = aa
}

func interfaceReturnAs(a structA, aa structAA) (interfaceA, interfaceA) {
	return &a, aa
}

func nilError() error {
	return nil
}

func assignNilError(err error) {
	err = nil
}

func assignDeclareNilError() error {
	err := error(nil)
	return err
}
