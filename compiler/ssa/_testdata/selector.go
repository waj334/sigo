// RUN: FileCheck %s

package main

// Package-level variables, in initialization order.
// CHECK: go.global "main.g" {{.*}} : !main2EselectorStruct init {
// CHECK: go.global "main.gptr" {{.*}} : !go.ptr<"main.selectorStruct", !main2EselectorStruct> init {

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.selectEmbeddedPtrToStruct(%arg[[#]]: !go.ptr<"main.selectorStruct", !main2EselectorStruct>) -> !go.si
// CHECK-LABEL: go.func @main.selectGlobalMember() -> !go.si
// CHECK: addressOf @main.g : !go.ptr<"main.selectorStruct", !main2EselectorStruct>
// CHECK-LABEL: go.func @main.selectGlobalPtrMember() -> !go.si
// CHECK: addressOf @main.gptr : !go.ptr<!go.ptr<"main.selectorStruct", !main2EselectorStruct>>
// CHECK-LABEL: go.func @main.selectMemberStruct(%arg[[#]]: !main2EselectorStruct) -> !go.si
// CHECK-LABEL: go.func @main.selectMemberStructPtr(%arg[[#]]: !main2EselectorStruct) -> !go.si
// CHECK-LABEL: go.func @main.selectMethod(%arg[[#]]: !main2EselectorStruct) -> !runtime2E_func
// CHECK: insert(%[[#]] : !main2EselectorStruct) into (%[[#]] : !go.struct<{("arg$0" !main2EselectorStruct)}>) at 0 : !go.struct<{("arg$0" !main2EselectorStruct)}>
// CHECK: addressOf @main.selectorStruct.fn_main_selectorStruct$methwrapper : !go.ptr<!go<function(!go.ptr<!go.struct<{("arg$0" !main2EselectorStruct)}>>) -> ()>>
// CHECK: bitcast %[[#]] : !go.ptr<!go<function(!go.ptr<!go.struct<{("arg$0" !main2EselectorStruct)}>>) -> ()>> to !go.ptr
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 0 : !runtime2E_func
// CHECK: bitcast %[[#]] : !go.ptr<!go.struct<{("arg$0" !main2EselectorStruct)}>> to !go.ptr
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 1 : !runtime2E_func
// CHECK-LABEL: go.func @main.selectMethodMember(%arg[[#]]: !main2EselectorStruct) -> !runtime2E_func
// CHECK-LABEL: go.func @main.selectPackageFunc() -> !runtime2E_func
// CHECK: addressOf @"pkg.si-go.dev/sigo/compiler/ssa/_testdata/src/somepkg.SomeFunc$shim" : !go.ptr<!go<function(!go.ptr) -> ()>>
// CHECK: bitcast %[[#]] : !go.ptr<!go<function(!go.ptr) -> ()>> to !go.ptr
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 0 : !runtime2E_func
// CHECK-LABEL: go.func @main.selectPackageGlobalMember() -> !go.si
// CHECK: addressOf @"pkg.si-go.dev/sigo/compiler/ssa/_testdata/src/somepkg.SomeValue" : !go.ptr<"pkg.si-go.dev/sigo/compiler/ssa/_testdata/src/somepkg.SomeType", !pkg2Esi-go2Edev2Fsigo2Fcompiler2Fssa2F_testdata2Fsrc2Fsomepkg2ESomeType>
// CHECK-LABEL: go.func @main.selectPackageGlobalPtrMember() -> !go.si
// CHECK: addressOf @"pkg.si-go.dev/sigo/compiler/ssa/_testdata/src/somepkg.SomePtrValue" : !go.ptr<!go.ptr<"pkg.si-go.dev/sigo/compiler/ssa/_testdata/src/somepkg.SomeType", !pkg2Esi-go2Edev2Fsigo2Fcompiler2Fssa2F_testdata2Fsrc2Fsomepkg2ESomeType>>
// CHECK-LABEL: go.func @main.selectPtrEmbeddedPtrToStruct(%arg[[#]]: !go.ptr<"main.selectorStruct", !main2EselectorStruct>) -> !go.si
// CHECK-LABEL: go.func @main.selectPtrMethod(%arg[[#]]: !go.ptr<"main.selectorStruct", !main2EselectorStruct>) -> !runtime2E_func
// CHECK: insert(%[[#]] : !main2EselectorStruct) into (%[[#]] : !go.struct<{("arg$0" !main2EselectorStruct)}>) at 0 : !go.struct<{("arg$0" !main2EselectorStruct)}>
// CHECK: addressOf @main.selectorStruct.fn_ptr_main_selectorStruct$methwrapper : !go.ptr<!go<function(!go.ptr<!go.struct<{("arg$0" !main2EselectorStruct)}>>) -> ()>>
// CHECK: bitcast %[[#]] : !go.ptr<!go<function(!go.ptr<!go.struct<{("arg$0" !main2EselectorStruct)}>>) -> ()>> to !go.ptr
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 0 : !runtime2E_func
// CHECK: bitcast %[[#]] : !go.ptr<!go.struct<{("arg$0" !main2EselectorStruct)}>> to !go.ptr
// CHECK: insert(%[[#]] : !go.ptr) into (%[[#]] : !runtime2E_func) at 1 : !runtime2E_func
// CHECK-LABEL: go.func @main.selectPtrMethodMember(%arg[[#]]: !go.ptr<"main.selectorStruct", !main2EselectorStruct>) -> !runtime2E_func
// CHECK-LABEL: go.func @main.selectPtrToStruct(%arg[[#]]: !go.ptr<"main.selectorStruct", !main2EselectorStruct>) -> !go.si
// CHECK-LABEL: go.func @main.selectStruct(%arg[[#]]: !main2EselectorStruct) -> !go.si
// CHECK-LABEL: go.func @main.selectorStruct.fn_main_selectorStruct$methwrapper(%arg[[#]]: !go.ptr<!go.struct<{("arg$0" !main2EselectorStruct)}>>)
// CHECK: call @main.selectorStruct.fn(%[[#]]) : (!main2EselectorStruct) -> ()
// CHECK-LABEL: go.func @main.selectorStruct.fn_ptr_main_selectorStruct$methwrapper(%arg[[#]]: !go.ptr<!go.struct<{("arg$0" !main2EselectorStruct)}>>)
// CHECK: call @main.selectorStruct.fn(%[[#]]) : (!main2EselectorStruct) -> ()

import "pkg.si-go.dev/sigo/compiler/ssa/_testdata/src/somepkg"

type embeddedStruct struct {
	e int
	f int
	g int
}

type embeddedStructPtr struct {
	h int
	i int
	j int
}

type memberStruct struct {
	k int
	l int
	m int
}

type selectorStruct struct {
	a int
	b int
	c int
	d func()
	embeddedStruct
	*embeddedStructPtr
	o memberStruct
	p *memberStruct
}

var g selectorStruct
var gptr *selectorStruct

func (s selectorStruct) fn() {}

func selectStruct(s selectorStruct) int {
	return s.b
}

func selectPtrToStruct(s *selectorStruct) int {
	return s.c
}

func selectMemberStruct(s selectorStruct) int {
	return s.o.m
}

func selectMemberStructPtr(s selectorStruct) int {
	return s.p.m
}

func selectEmbeddedPtrToStruct(s *selectorStruct) int {
	return s.f
}

func selectPtrEmbeddedPtrToStruct(s *selectorStruct) int {
	return s.i
}

func selectMethod(s selectorStruct) func() {
	return s.fn
}

func selectPtrMethod(s *selectorStruct) func() {
	return s.fn
}

func selectMethodMember(s selectorStruct) func() {
	return s.d
}

func selectPtrMethodMember(s *selectorStruct) func() {
	return s.d
}

func selectGlobalMember() int {
	return g.a
}

func selectGlobalPtrMember() int {
	return gptr.a
}

func selectPackageGlobalMember() int {
	return somepkg.SomeValue.A
}

func selectPackageGlobalPtrMember() int {
	return somepkg.SomePtrValue.A
}

func selectPackageFunc() func() {
	return somepkg.SomeFunc
}
