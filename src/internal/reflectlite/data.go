package reflectlite

import "unsafe"

// All structures below must match the corresponding definitions in
// runtime/type.go exactly (field order, types, and sizes).

const methodFlagPointerRecv uint16 = 1

type _namedTypeData struct {
	underlyingType     *_type
	dispatchList       _list          // []_methodDispatch (sorted ascending by id)
	metaData           unsafe.Pointer // *_methodMeta (parallel to dispatchList)
	directDispatchData unsafe.Pointer // *_methodDispatch (parallel to dispatchList)
}

// _list holds a list in type data: its first element and its length. Type
// data never grows a list, so it has no capacity.
type _list struct {
	data unsafe.Pointer
	len  int
}

func (d *_namedTypeData) dispatch() []_methodDispatch {
	return unsafe.Slice((*_methodDispatch)(d.dispatchList.data), d.dispatchList.len)
}

type _methodDispatch struct {
	id      uint16
	flags   uint16
	funcPtr unsafe.Pointer
}

func (m *_methodDispatch) pointerReceiver() bool {
	return m.flags&methodFlagPointerRecv != 0
}

type _methodMeta struct {
	sig  *_signatureTypeData
	name string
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
	methodList _list // []_interfaceMethodData (inline, sorted ascending by id)
}

func (d *_interfaceData) methods() []_interfaceMethodData {
	return unsafe.Slice((*_interfaceMethodData)(d.methodList.data), d.methodList.len)
}

type _interfaceMethodData struct {
	id        uint16
	signature *_signatureTypeData
	name      string
}
