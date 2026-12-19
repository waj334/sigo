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

type _type struct {
	size uintptr
	data unsafe.Pointer
	name string
	kind kind
}

type _namedTypeData struct {
	underlyingType *_type
	methods        []*_funcData
}

type _funcData struct {
	id      uint32
	funcPtr unsafe.Pointer
	// sig points at the method's signature, which has no receiver, so methods
	// of the same shape share one. Bit 0 is set when the receiver is a
	// pointer. Read it through signature and pointerReceiver.
	sig  unsafe.Pointer
	name string
}

// signature returns the method's signature, without its receiver.
func (f *_funcData) signature() *_signatureTypeData {
	return (*_signatureTypeData)(unsafe.Pointer(uintptr(f.sig) &^ 1))
}

// pointerReceiver reports whether the method has a pointer receiver.
func (f *_funcData) pointerReceiver() bool {
	return uintptr(f.sig)&1 != 0
}

type _interfaceData struct {
	methods []*_interfaceMethodData
}

type _interfaceMethodData struct {
	id        uint32
	signature *_signatureTypeData
	name      string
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
	pkgPath string // the package of the unexported fields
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
