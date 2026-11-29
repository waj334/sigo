package reflectlite

import (
	"testing"
	"unsafe"
)

// Construct descriptors directly: these layouts belong to SiGo, so host Go's
// TypeOf cannot supply them when running this regression on the build machine.
func TestComparableNamedComposites(t *testing.T) {
	integer := &_type{kind: uint8(Int)}
	slice := &_type{kind: uint8(Slice)}
	ptr := &_type{kind: uint8(Pointer), data: unsafe.Pointer(slice)}
	structure := func(fields ...*_type) *_type {
		data := &_structTypeData{}
		for _, field := range fields {
			data.fields = append(data.fields, _structFieldData{dataType: field})
		}
		return &_type{kind: uint8(Struct), data: unsafe.Pointer(data)}
	}
	array := func(elem *_type) *_type {
		return &_type{kind: uint8(Array), data: unsafe.Pointer(&_arrayTypeData{length: 2, elementType: elem})}
	}
	named := func(underlying *_type) *_type {
		// Include methods: previously they were misread as a field count.
		data := &_namedTypeData{underlyingType: underlying, methods: []*_funcData{{id: 1}, {id: 2}}}
		return &_type{kind: underlying.kind, name: "named", data: unsafe.Pointer(data)}
	}
	for _, test := range []struct {
		name string
		typ  *_type
		want bool
	}{
		{"unnamed empty struct", structure(), true},
		{"named empty error struct", named(structure()), true},
		{"named comparable struct", named(structure(integer)), true},
		{"named struct with slice", named(structure(slice)), false},
		{"named array", named(array(integer)), true},
		{"named array with slice", named(array(slice)), false},
		{"nested named composite", named(array(named(structure(integer)))), true},
		{"nested uncomparable composite", named(structure(named(array(slice)))), false},
		{"pointer to slice remains comparable", named(structure(ptr)), true},
		{"defined again", named(named(structure(integer))), true},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := test.typ.Comparable(); got != test.want {
				t.Fatalf("Comparable() = %t, want %t", got, test.want)
			}
		})
	}
}

func TestErrorInterfaceReflection(t *testing.T) {
	method := &_funcData{id: 7}
	underlying := &_type{kind: uint8(Interface), data: unsafe.Pointer(&_interfaceData{
		methods: []*_interfaceMethodData{{id: 7}},
	})}
	namedInterface := &_type{kind: uint8(Interface), name: "namedError",
		data: unsafe.Pointer(&_namedTypeData{underlyingType: underlying})}
	concrete := &_type{kind: uint8(Struct), name: "timeout",
		data: unsafe.Pointer(&_namedTypeData{methods: []*_funcData{method}})}
	if !typeImplements(concrete, namedInterface) || !typeImplements(namedInterface, underlying) {
		t.Fatal("named error interface method sets should match")
	}
	missing := &_type{kind: uint8(Struct), name: "other",
		data: unsafe.Pointer(&_namedTypeData{methods: []*_funcData{{id: 8}}})}
	if typeImplements(missing, namedInterface) {
		t.Fatal("unrelated method set must not match")
	}

	var target _interface
	ptrType := &_type{kind: uint8(Pointer), data: unsafe.Pointer(namedInterface)}
	pointer := valueFromInterface(_interface{value: unsafe.Pointer(&target), valueT: ptrType})
	if pointer.IsNil() {
		t.Fatal("non-nil pointer to a nil interface was reported as nil")
	}
	if !valueFromInterface(_interface{valueT: ptrType}).IsNil() {
		t.Fatal("nil pointer was reported as non-nil")
	}
	box := byte(1)
	value := valueFromInterface(_interface{value: unsafe.Pointer(&box), valueT: concrete})
	pointer.Elem().Set(value)
	if target.value != unsafe.Pointer(&box) || target.valueT != concrete {
		t.Fatal("concrete-to-interface assignment lost value or type")
	}
	var other _interface
	srcInterface := Value{typ: namedInterface, ptr: unsafe.Pointer(&target), flag: flagIndir | flag(Interface)}
	dstInterface := Value{typ: underlying, ptr: unsafe.Pointer(&other), flag: flagIndir | flagAddr | flag(Interface)}
	dstInterface.Set(srcInterface)
	if other != target {
		t.Fatal("interface-to-interface assignment lost dynamic type")
	}

	var number = 42
	numberType := &_type{kind: uint8(Int), size: unsafe.Sizeof(number)}
	numberPointer := &_type{kind: uint8(Pointer), size: unsafe.Sizeof(&number), data: unsafe.Pointer(numberType)}
	var storedPointer *int
	dstPointer := Value{typ: numberPointer, ptr: unsafe.Pointer(&storedPointer), flag: flagAddr | flagIndir | flag(Pointer)}
	dstPointer.Set(valueFromInterface(_interface{value: unsafe.Pointer(&number), valueT: numberPointer}))
	if storedPointer != &number || pointer.Elem().IsNil() {
		t.Fatal("pointer value assignment or interface nil check failed")
	}
}
