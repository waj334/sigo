package reflectlite

import "unsafe"

// All structures below must match the corresponding definitions in
// runtime/type.go exactly (field order, types, and sizes).

type _namedTypeData struct {
	underlyingType *_type
	methods        []*_funcData
}

type _funcData struct {
	id      uint32
	funcPtr unsafe.Pointer
	sig     unsafe.Pointer // the signature, tagged in bit 0 with a pointer receiver
	name    string
}

type _signatureTypeData struct {
	receiverType   *_type
	parameterTypes []*_type
	returnTypes    []*_type
}

type _arrayTypeData struct {
	length      uintptr
	elementType *_type
}

type _structTypeData struct {
	fields  []_structFieldData
	pkgPath string
}

type _structFieldData struct {
	dataType *_type
	offset   uintptr
	name     string // the name, then \x00 and the encoded tag if any
}

type _channelTypeData struct {
	elementType *_type
	direction   uint8
}

type _mapTypeData struct {
	keyType     *_type
	elementType *_type
}

type _interfaceData struct {
	methods []*_interfaceMethodData
}

type _interfaceMethodData struct {
	id        uint32
	signature *_signatureTypeData
	name      string
}
