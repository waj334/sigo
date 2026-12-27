package runtime

import "unsafe"

type kind uint8

const (
	Invalid kind = iota
	Bool
	Int
	Int8
	Int16
	Int32
	Int64
	Uint
	Uint8
	Uint16
	Uint32
	Uint64
	Uintptr
	Float32
	Float64
	Complex64
	Complex128
	Array
	Chan
	kindFunc // Func; not exported, so that runtime.Func is the function descriptor type
	Interface
	Map
	Pointer
	Slice
	String
	Struct
	UnsafePointer
)

const (
	typeFlagDirectIface   uint8 = 1 << 0
	typeFlagNonEmptyIface uint8 = 1 << 1
)

// _type is a type's descriptor. Its name is a pointer to the bytes and a
// 16-bit length, which keeps it to four words.
type _type struct {
	size     uintptr
	data     unsafe.Pointer
	nameData *byte
	nameLen  uint16
	kind     kind
	flags    uint8
}

// isDirect reports whether values of this type are stored directly in
// _interface.value rather than behind a heap/stack box pointer.
func (t *_type) isDirect() bool {
	return t.kind == Pointer || t.kind == UnsafePointer || t.flags&typeFlagDirectIface != 0
}

// isDirectScalar reports whether values of this type are non-pointer scalars
// stored directly in _interface.value.
func (t *_type) isDirectScalar() bool {
	return t.flags&typeFlagDirectIface != 0 && t.kind != Pointer && t.kind != UnsafePointer
}

// isNonEmptyIface reports whether this type is a non-empty interface whose
// second word holds a *_itab rather than a concrete *_type.
func (t *_type) isNonEmptyIface() bool {
	return t.flags&typeFlagNonEmptyIface != 0
}

// _itab is the header of a static (.rodata) or dynamic interface dispatch table.
// N method function pointers in canonical sorted order immediately follow at
// offset 2*sizeof(uintptr).
type _itab struct {
	inter *_type
	typ   *_type
}

// name is the type's name, empty for an unnamed type.
func (t *_type) name() string {
	return unsafe.String(t.nameData, t.nameLen)
}

const methodFlagPointerRecv uint16 = 1

type _namedTypeData struct {
	underlyingType     *_type
	dispatchList       _list          // []_methodDispatch (sorted ascending by id)
	metaData           unsafe.Pointer // *_methodMeta (parallel to dispatchList)
	directDispatchData unsafe.Pointer // *_methodDispatch (parallel to dispatchList, for direct scalar T)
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

func (d *_namedTypeData) directDispatch() []_methodDispatch {
	return unsafe.Slice((*_methodDispatch)(d.directDispatchData), d.dispatchList.len)
}

func (d *_namedTypeData) meta() []_methodMeta {
	return unsafe.Slice((*_methodMeta)(d.metaData), d.dispatchList.len)
}

// _methodDispatch is the hot per-method entry read by interfaceLookUp and
// interfaceIsAssignable. Stored inline in a contiguous sorted array.
type _methodDispatch struct {
	id      uint16
	flags   uint16
	funcPtr unsafe.Pointer
}

// pointerReceiver reports whether the method has a pointer receiver.
func (m *_methodDispatch) pointerReceiver() bool {
	return m.flags&methodFlagPointerRecv != 0
}

// _methodMeta holds cold reflection metadata parallel to _methodDispatch.
type _methodMeta struct {
	sig  *_signatureTypeData
	name string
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
	fieldList _list  // []_structFieldData
	pkgPath   string // the package of the unexported fields
}

func (d *_structTypeData) fields() []_structFieldData {
	return unsafe.Slice((*_structFieldData)(d.fieldList.data), d.fieldList.len)
}

type _structFieldData struct {
	dataType *_type
	offset   uintptr
	// name is the field's name, followed by \x00 and its tag when it has
	// one: \x01 for an embedded field, \x02<package>\x02 for an unexported
	// field from a package other than the struct's (pkgPath), and the struct
	// tag.
	name string
}

// fieldName returns the field's name, without its tag.
func (f *_structFieldData) fieldName() string {
	for i := 0; i < len(f.name); i++ {
		if f.name[i] == 0 {
			return f.name[:i]
		}
	}
	return f.name
}

type _channelTypeData struct {
	elementType *_type
	direction   uint8
}

type _mapTypeData struct {
	keyType     *_type
	elementType *_type
}
