// RUN: FileCheck %s

package main

// Functions are emitted sorted by symbol name; the checks follow that order.
// CHECK-LABEL: go.func @main.si(%arg[[#]]: !go.si, %arg[[#]]: !go.si) -> !go.si
// CHECK: addi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: subi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: muli %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: divsi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: remsi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: and %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: or %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: xor %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: andnot %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: shrsi %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK: shl %[[#]], %[[#]] : (!go.si, !go.si) -> !go.si
// CHECK-LABEL: go.func @main.si16(%arg[[#]]: !go.si16, %arg[[#]]: !go.si16) -> !go.si16
// CHECK: addi %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK: subi %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK: muli %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK: divsi %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK: remsi %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK: and %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK: or %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK: xor %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK: andnot %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK: shrsi %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK: shl %[[#]], %[[#]] : (!go.si16, !go.si16) -> !go.si16
// CHECK-LABEL: go.func @main.si32(%arg[[#]]: !go.si32, %arg[[#]]: !go.si32) -> !go.si32
// CHECK: addi %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK: subi %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK: muli %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK: divsi %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK: remsi %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK: and %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK: or %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK: xor %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK: andnot %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK: shrsi %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK: shl %[[#]], %[[#]] : (!go.si32, !go.si32) -> !go.si32
// CHECK-LABEL: go.func @main.si64(%arg[[#]]: !go.si64, %arg[[#]]: !go.si64) -> !go.si64
// CHECK: addi %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK: subi %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK: muli %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK: divsi %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK: remsi %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK: and %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK: or %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK: xor %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK: andnot %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK: shrsi %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK: shl %[[#]], %[[#]] : (!go.si64, !go.si64) -> !go.si64
// CHECK-LABEL: go.func @main.si8(%arg[[#]]: !go.si8, %arg[[#]]: !go.si8) -> !go.si8
// CHECK: addi %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK: subi %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK: muli %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK: divsi %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK: remsi %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK: and %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK: or %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK: xor %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK: andnot %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK: shrsi %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK: shl %[[#]], %[[#]] : (!go.si8, !go.si8) -> !go.si8
// CHECK-LABEL: go.func @main.ui(%arg[[#]]: !go.ui, %arg[[#]]: !go.ui) -> !go.ui
// CHECK: addi %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK: subi %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK: muli %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK: divui %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK: remui %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK: and %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK: or %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK: xor %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK: andnot %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK: shrui %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK: shl %[[#]], %[[#]] : (!go.ui, !go.ui) -> !go.ui
// CHECK-LABEL: go.func @main.ui16(%arg[[#]]: !go.ui16, %arg[[#]]: !go.ui16) -> !go.ui16
// CHECK: addi %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK: subi %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK: muli %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK: divui %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK: remui %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK: and %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK: or %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK: xor %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK: andnot %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK: shrui %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK: shl %[[#]], %[[#]] : (!go.ui16, !go.ui16) -> !go.ui16
// CHECK-LABEL: go.func @main.ui32(%arg[[#]]: !go.ui32, %arg[[#]]: !go.ui32) -> !go.ui32
// CHECK: addi %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK: subi %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK: muli %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK: divui %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK: remui %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK: and %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK: or %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK: xor %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK: andnot %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK: shrui %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK: shl %[[#]], %[[#]] : (!go.ui32, !go.ui32) -> !go.ui32
// CHECK-LABEL: go.func @main.ui64(%arg[[#]]: !go.ui64, %arg[[#]]: !go.ui64) -> !go.ui64
// CHECK: addi %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK: subi %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK: muli %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK: divui %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK: remui %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK: and %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK: or %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK: xor %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK: andnot %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK: shrui %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK: shl %[[#]], %[[#]] : (!go.ui64, !go.ui64) -> !go.ui64
// CHECK-LABEL: go.func @main.ui8(%arg[[#]]: !go.ui8, %arg[[#]]: !go.ui8) -> !go.ui8
// CHECK: addi %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: subi %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: muli %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: divui %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: remui %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: and %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: or %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: xor %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: andnot %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: shrui %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8
// CHECK: shl %[[#]], %[[#]] : (!go.ui8, !go.ui8) -> !go.ui8

func si(a, b int) (result int) {
	result = a + b
	result = a - b
	result = a * b
	result = a / b
	result = a % b

	result = a & b
	result = a | b
	result = a ^ b
	result = a &^ b

	result = a >> b
	result = a << b
	return
}

func si16(a, b int16) (result int16) {
	result = a + b
	result = a - b
	result = a * b
	result = a / b
	result = a % b

	result = a & b
	result = a | b
	result = a ^ b
	result = a &^ b

	result = a >> b
	result = a << b
	return
}

func si32(a, b int32) (result int32) {
	result = a + b
	result = a - b
	result = a * b
	result = a / b
	result = a % b

	result = a & b
	result = a | b
	result = a ^ b
	result = a &^ b

	result = a >> b
	result = a << b
	return
}

func si64(a, b int64) (result int64) {
	result = a + b
	result = a - b
	result = a * b
	result = a / b
	result = a % b

	result = a & b
	result = a | b
	result = a ^ b
	result = a &^ b

	result = a >> b
	result = a << b
	return
}

func si8(a, b int8) (result int8) {
	result = a + b
	result = a - b
	result = a * b
	result = a / b
	result = a % b

	result = a & b
	result = a | b
	result = a ^ b
	result = a &^ b

	result = a >> b
	result = a << b
	return
}

func ui(a, b uint) (result uint) {
	result = a + b
	result = a - b
	result = a * b
	result = a / b
	result = a % b

	result = a & b
	result = a | b
	result = a ^ b
	result = a &^ b

	result = a >> b
	result = a << b
	return
}

func ui16(a, b uint16) (result uint16) {
	result = a + b
	result = a - b
	result = a * b
	result = a / b
	result = a % b

	result = a & b
	result = a | b
	result = a ^ b
	result = a &^ b

	result = a >> b
	result = a << b
	return
}

func ui32(a, b uint32) (result uint32) {
	result = a + b
	result = a - b
	result = a * b
	result = a / b
	result = a % b

	result = a & b
	result = a | b
	result = a ^ b
	result = a &^ b

	result = a >> b
	result = a << b
	return
}

func ui64(a, b uint64) (result uint64) {
	result = a + b
	result = a - b
	result = a * b
	result = a / b
	result = a % b

	result = a & b
	result = a | b
	result = a ^ b
	result = a &^ b

	result = a >> b
	result = a << b
	return
}

func ui8(a, b uint8) (result uint8) {
	result = a + b
	result = a - b
	result = a * b
	result = a / b
	result = a % b

	result = a & b
	result = a | b
	result = a ^ b
	result = a &^ b

	result = a >> b
	result = a << b
	return
}
