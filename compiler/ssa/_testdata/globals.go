// RUN: FileCheck %s

package main

// Package-level variables, in initialization order.
// CHECK: go.global "main.globalBoolDecl" {{.*}} : !go.bool init {
// CHECK: go.global "main.globalUntypedBoolDecl" {{.*}} : !go.bool init {
// CHECK: go.global "main.globalComplex64Decl" {{.*}} : complex<f32> init {
// CHECK: go.global "main.globalComplex128Decl" {{.*}} : complex<f64> init {
// CHECK: go.global "main.globalUntypedComplexDecl" {{.*}} : complex<f64> init {
// CHECK: go.global "main.globalFloat32Decl" {{.*}} : f32 init {
// CHECK: go.global "main.globalFloat64Decl" {{.*}} : f64 init {
// CHECK: go.global "main.globalFloatDecl" {{.*}} : f64 init {
// CHECK: go.global "main.globalUntypedFloatDecl" {{.*}} : f64 init {
// CHECK: go.global "main.globalIntDecl" {{.*}} : !go.si init {
// CHECK: go.global "main.globalInt8Decl" {{.*}} : !go.si8 init {
// CHECK: go.global "main.globalInt16Decl" {{.*}} : !go.si16 init {
// CHECK: go.global "main.globalInt32Decl" {{.*}} : !go.si32 init {
// CHECK: go.global "main.globalInt64Decl" {{.*}} : !go.si64 init {
// CHECK: go.global "main.globalUintDecl" {{.*}} : !go.ui init {
// CHECK: go.global "main.globalUint8Decl" {{.*}} : !go.ui8 init {
// CHECK: go.global "main.globalUint16Decl" {{.*}} : !go.ui16 init {
// CHECK: go.global "main.globalUint32Decl" {{.*}} : !go.ui32 init {
// CHECK: go.global "main.globalUint64Decl" {{.*}} : !go.ui64 init {
// CHECK: go.global "main.globalUintptrDecl" {{.*}} : !go.uiptr init {
// CHECK: go.global "main.globalUntypedIntDecl" {{.*}} : !go.si init {
// CHECK: go.global "main.globalStringDecl" {{.*}} : !go.string init {
// CHECK: go.global "main.globalUntypedStringDecl" {{.*}} : !go.string init {
// CHECK: go.global "main.globalunsafePointerDecl" {{.*}} : !go.ptr init {
// CHECK: go.global "main.globalPointerDecl" {{.*}} : !go.ptr<"main.SOME_TYPE", !main2ESOME_TYPE> init {
// CHECK: go.global "main.globalNilunsafePointerDecl" {{.*}} : !go.ptr init {
// CHECK: go.global "main.globalStruct" {{.*}} : !go.struct<{("A" !go.si), ("B" f32), ("C" !go.bool)}> init {
// CHECK: go.global "main.globalInterface" {{.*}} : !go.interface<any> init {
// CHECK: go.global "main.globalInterfacePtr" {{.*}} : !go.interface<any> init {
// CHECK: go.global "main.globalIntializeWithFunc" {{.*}} : !go.si init {

import "unsafe"

type SOME_TYPE struct{}

var (
	globalBoolDecl             bool           = true
	globalUntypedBoolDecl                     = false
	globalComplex64Decl        complex64      = 0.7i
	globalComplex128Decl       complex128     = 0.8i
	globalUntypedComplexDecl                  = 0.9i
	globalFloat32Decl          float32        = 0.9
	globalFloat64Decl          float64        = 0.95
	globalFloatDecl                           = globalFloat64Decl + 1
	globalUntypedFloatDecl                    = 1.1
	globalIntDecl              int            = 0
	globalInt8Decl             int8           = 1
	globalInt16Decl            int16          = 2
	globalInt32Decl            int32          = 3
	globalInt64Decl            int64          = 4
	globalUintDecl             uint           = 5
	globalUint8Decl            uint8          = 6
	globalUint16Decl           uint16         = 7
	globalUint32Decl           uint32         = 8
	globalUint64Decl           uint64         = 9
	globalUintptrDecl          uintptr        = 10
	globalUntypedIntDecl                      = 11
	globalStringDecl           string         = "const_str"
	globalUntypedStringDecl                   = "const_untyped_str"
	globalunsafePointerDecl    unsafe.Pointer = unsafe.Pointer(uintptr(0x41006000))
	globalPointerDecl                         = (*SOME_TYPE)(unsafe.Pointer(uintptr(0x41006000)))
	globalNilunsafePointerDecl unsafe.Pointer = nil
	globalStruct                              = struct {
		A int
		B float32
		C bool
	}{
		A: 0,
		B: 1,
		C: true,
	}
	globalInterface    any = SOME_TYPE{}
	globalInterfacePtr any = &SOME_TYPE{}
)

func initializer() int

var globalIntializeWithFunc = initializer() + 1
