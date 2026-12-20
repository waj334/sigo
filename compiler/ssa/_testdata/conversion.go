// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.aliasToInt(%arg[[#]]: !main2Euint8Alias) -> !go.ui8
// CHECK: bitcast %[[#]] : !main2Euint8Alias to !go.ui8
// CHECK-LABEL: go.func @main.convertExprToAlias(%arg[[#]]: !go.ui8) -> !main2Euint8Alias
// CHECK: and %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: bitcast %[[#]] : !go.ui8 to !main2Euint8Alias
// CHECK: shrui %[[#]], %[[#]] : (!main2Euint8Alias, !go.ui) -> !main2Euint8Alias
// CHECK-LABEL: go.func @main.convertLiteralToAlias() -> !main2Euint8Alias
// CHECK-LABEL: go.func @main.convertToAlias(%arg[[#]]: !go.ui8) -> !main2Euint8Alias
// CHECK: bitcast %[[#]] : !go.ui8 to !main2Euint8Alias
// CHECK-LABEL: go.func @main.floatExtend(%arg[[#]]: f32) -> f64
// CHECK: fext %[[#]] : f32 to f64
// CHECK-LABEL: go.func @main.floatToSignedInt(%arg[[#]]: f64) -> !go.si
// CHECK: ftosi %[[#]] : f64 to !go.si
// CHECK-LABEL: go.func @main.floatToUnsignedInt(%arg[[#]]: f64) -> !go.ui
// CHECK: ftoui %[[#]] : f64 to !go.ui
// CHECK-LABEL: go.func @main.floatTruncate(%arg[[#]]: f64) -> f32
// CHECK: ftrunc %[[#]] : f64 to f32
// CHECK-LABEL: go.func @main.pointerToUnsafePointer(%arg[[#]]: !go.ptr<!go.si>) -> !go.ptr
// CHECK: bitcast %[[#]] : !go.ptr<!go.si> to !go.ptr
// CHECK-LABEL: go.func @main.runeToString(%arg[[#]]: !go.si32) -> !go.string
// CHECK: bitcast %[[#]] : !go.si32 to !go.si32
// CHECK: inttostr(%[[#]] : !go.si32) : !go.string
// CHECK-LABEL: go.func @main.sameFloat(%arg[[#]]: f32) -> f32
// CHECK-LABEL: go.func @main.sameInt(%arg[[#]]: !go.si) -> !go.si
// CHECK-LABEL: go.func @main.sameUnderlyingType() -> !go.string
// CHECK: bitcast %[[#]] : !main2EcustomString$local_{{[0-9]+}} to !go.string
// CHECK-LABEL: go.func @main.signedIntExtend(%arg[[#]]: !go.si8) -> !go.si32
// CHECK: sext %[[#]] : !go.si8 to !go.si32
// CHECK-LABEL: go.func @main.signedIntToFloat(%arg[[#]]: !go.si) -> f64
// CHECK: sitof %[[#]] : !go.si to f64
// CHECK-LABEL: go.func @main.signedIntTrunc(%arg[[#]]: !go.si32) -> !go.si8
// CHECK: itrunc %[[#]] : !go.si32 to !go.si8
// CHECK-LABEL: go.func @main.sliceToString(%arg[[#]]: !go.slice<!go.ui8>) -> !go.string
// CHECK: slicetostr(%[[#]] : !go.slice<!go.ui8>) : !go.string
// CHECK-LABEL: go.func @main.stringToSlice(%arg[[#]]: !go.string) -> !go.slice<!go.ui8>
// CHECK: strtoslice(%[[#]] : !go.string) : !go.slice<!go.ui8>
// CHECK-LABEL: go.func @main.uintptrToUnsafePointer(%arg[[#]]: !go.uiptr) -> !go.ptr
// CHECK: inttoptr %[[#]] : !go.uiptr to !go.ptr
// CHECK-LABEL: go.func @main.unsafePointerToPointer(%arg[[#]]: !go.ptr) -> !go.ptr<!go.si>
// CHECK: bitcast %[[#]] : !go.ptr to !go.ptr<!go.si>
// CHECK-LABEL: go.func @main.unsafePointerToUintptr(%arg[[#]]: !go.ptr) -> !go.uiptr
// CHECK: ptrtoint %[[#]] : !go.ptr to !go.uiptr
// CHECK-LABEL: go.func @main.unsignedIntExtend(%arg[[#]]: !go.ui8) -> !go.ui32
// CHECK: zext %[[#]] : !go.ui8 to !go.ui32
// CHECK-LABEL: go.func @main.unsignedIntToFloat(%arg[[#]]: !go.ui) -> f64
// CHECK: uitof %[[#]] : !go.ui to f64
// CHECK-LABEL: go.func @main.unsignedIntTrunc(%arg[[#]]: !go.ui32) -> !go.ui8
// CHECK: itrunc %[[#]] : !go.ui32 to !go.ui8
// CHECK-LABEL: go.func @main.unsignedToSigned(%arg[[#]]: !go.ui64) -> !go.si64
// CHECK: bitcast %[[#]] : !go.ui64 to !go.si64

import "unsafe"

func signedIntExtend(v int8) int32 {
	return int32(v)
}

func signedIntTrunc(v int32) int8 {
	return int8(v)
}

func unsignedIntExtend(v uint8) uint32 {
	return uint32(v)
}

func unsignedIntTrunc(v uint32) uint8 {
	return uint8(v)
}

func sameInt(v int) int {
	return int(v)
}

func signedIntToFloat(v int) float64 {
	return float64(v)
}

func unsignedIntToFloat(v uint) float64 {
	return float64(v)
}

func runeToString(v rune) string {
	return string(v)
}

func uintptrToUnsafePointer(v uintptr) unsafe.Pointer {
	return unsafe.Pointer(v)
}

func floatToSignedInt(v float64) int {
	return int(v)
}

func floatToUnsignedInt(v float64) uint {
	return uint(v)
}

func floatExtend(v float32) float64 {
	return float64(v)
}

func floatTruncate(v float64) float32 {
	return float32(v)
}

func sameFloat(v float32) float32 {
	return float32(v)
}

func stringToSlice(v string) []byte {
	return []byte(v)
}

func sliceToString(v []byte) string {
	return string(v)
}

func pointerToUnsafePointer(v *int) unsafe.Pointer {
	return unsafe.Pointer(v)
}

func unsafePointerToUintptr(v unsafe.Pointer) uintptr {
	return uintptr(v)
}

func unsafePointerToPointer(v unsafe.Pointer) *int {
	return (*int)(v)
}

func sameUnderlyingType() string {
	type customString string
	var v customString
	return string(v)
}

type uint8Alias uint8

func convertToAlias(v uint8) uint8Alias {
	return uint8Alias(v)
}

func convertLiteralToAlias() uint8Alias {
	return uint8Alias(69)
}

func convertExprToAlias(v uint8) uint8Alias {
	return uint8Alias(v&69) >> 4
}

func unsignedToSigned(v uint64) int64 {
	return int64(v)
}

func aliasToInt(v uint8Alias) uint8 {
	return uint8(v)
}
