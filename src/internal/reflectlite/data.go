package reflectlite

import "unsafe"

// All structures below must match the corresponding definitions in
// runtime/type.go exactly (field order, types, and sizes).

type _namedTypeData struct {
	underlyingType *_type
	methodList     _list // []*_funcData
}

// _list holds a list in type data: its first element and its length. Type
// data never grows a list, so it has no capacity.
type _list struct {
	data unsafe.Pointer
	len  int
}

func (d *_namedTypeData) methods() []*_funcData {
	return unsafe.Slice((**_funcData)(d.methodList.data), d.methodList.len)
}

type _funcData struct {
	id      uint32
	funcPtr unsafe.Pointer
	sig     unsafe.Pointer // the signature, tagged in bit 0 with a pointer receiver
	name    string
}

type _signatureTypeData struct {
	receiverType  *_type
	parameterList _list // []*_type
	returnList    _list // []*_type
}

func (d *_signatureTypeData) parameterTypes() []*_type {
	return unsafe.Slice((**_type)(d.parameterList.data), d.parameterList.len)
}

func (d *_signatureTypeData) returnTypes() []*_type {
	return unsafe.Slice((**_type)(d.returnList.data), d.returnList.len)
}

type _arrayTypeData struct {
	length      uintptr
	elementType *_type
}

type _structTypeData struct {
	fieldList _list // []_structFieldData
	pkgPath   string
}

func (d *_structTypeData) fields() []_structFieldData {
	return unsafe.Slice((*_structFieldData)(d.fieldList.data), d.fieldList.len)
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
	methodList _list // []*_interfaceMethodData
}

func (d *_interfaceData) methods() []*_interfaceMethodData {
	return unsafe.Slice((**_interfaceMethodData)(d.methodList.data), d.methodList.len)
}

type _interfaceMethodData struct {
	id        uint32
	signature *_signatureTypeData
	name      string
}
