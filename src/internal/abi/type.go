package abi

import "unsafe"

// Kind represents the specific kind of type that a Type represents.
// The values must match runtime.kind exactly.
type Kind uint8

const (
	Invalid Kind = iota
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
	Func
	Interface
	Map
	Pointer
	Slice
	String
	Struct
	UnsafePointer
)

const (
	TypeFlagDirectIface   uint8 = 1 << 0
	TypeFlagNonEmptyIface uint8 = 1 << 1
)

// Itab mirrors runtime._itab: the header of a non-empty interface dispatch table.
type Itab struct {
	Inter *Type
	Typ   *Type
}

// Type is the runtime representation of a Go type.
// This struct is layout-compatible with runtime._type:
//
//	{size uintptr, data unsafe.Pointer, nameData *byte, nameLen uint16, kind uint8, flags uint8}
type Type struct {
	Size_    uintptr
	Data     unsafe.Pointer
	NameData *byte
	NameLen  uint16
	Kind_    Kind
	Flags    uint8
}

func (t *Type) Kind() Kind    { return t.Kind_ }
func (t *Type) Size() uintptr { return t.Size_ }
func (t *Type) Name() string  { return unsafe.String(t.NameData, t.NameLen) }

// IsDirectIface reports whether values of this type are stored directly in
// the interface value word.
func (t *Type) IsDirectIface() bool {
	return t.Kind_ == Pointer || t.Kind_ == UnsafePointer || t.Flags&TypeFlagDirectIface != 0
}

// IsDirectScalar reports whether values of this type are non-pointer scalars
// stored directly in the interface value word.
func (t *Type) IsDirectScalar() bool {
	return t.Flags&TypeFlagDirectIface != 0 && t.Kind_ != Pointer && t.Kind_ != UnsafePointer
}

// IsNonEmptyIface reports whether this type is a non-empty interface whose
// second word holds a *Itab rather than a concrete *Type.
func (t *Type) IsNonEmptyIface() bool {
	return t.Flags&TypeFlagNonEmptyIface != 0
}

// _namedTypeData mirrors runtime._namedTypeData.
type _namedTypeData struct {
	underlyingType     *Type
	dispatchList       _list
	metaData           unsafe.Pointer
	directDispatchData unsafe.Pointer
}

// _list mirrors runtime._list: a list in type data, its first element and
// its length.
type _list struct {
	data unsafe.Pointer
	len  int
}

// Underlying returns the underlying unnamed *Type if t is a named type,
// or t itself if unnamed.
func (t *Type) Underlying() *Type {
	if len(t.Name()) > 0 && t.Data != nil {
		return (*_namedTypeData)(t.Data).underlyingType
	}
	return t
}

// Elem returns the element type for Pointer, Slice, Array, Chan, or Map types.
func (t *Type) Elem() *Type {
	u := t.Underlying()
	if u == nil || u.Data == nil {
		return nil
	}
	switch u.Kind_ {
	case Pointer, Slice:
		return (*Type)(u.Data)
	case Array:
		return (*_arrayTypeData)(u.Data).elementType
	case Map:
		return (*_mapTypeData)(u.Data).elementType
	case Chan:
		return (*_chanTypeData)(u.Data).elementType
	}
	return nil
}

type _chanTypeData struct {
	elementType *Type
	direction   uint8
}

// FieldAlign returns the alignment in bytes for a value of this type
// when used as a struct field.
func (t *Type) FieldAlign() int {
	s := int(t.Size_)
	if s == 0 {
		return 1
	}
	maxAlign := int(unsafe.Sizeof(uintptr(0)))
	if s >= maxAlign {
		return maxAlign
	}
	// Largest power of 2 that fits in s.
	a := 1
	for a*2 <= s {
		a *= 2
	}
	return a
}

// iface matches the runtime interface layout: {value, valueT}.
type iface struct {
	value  unsafe.Pointer
	valueT *Type
}

// TypeOf returns the *Type for the dynamic type of the interface value v.
func TypeOf(v any) *Type {
	eface := *(*iface)(unsafe.Pointer(&v))
	return eface.valueT
}

// TypeFor returns the *Type for the type argument T.
func TypeFor[T any]() *Type {
	var zero T
	return TypeOf(zero)
}

// ---------- Array ----------

// _arrayTypeData mirrors runtime._arrayTypeData.
type _arrayTypeData struct {
	length      uintptr
	elementType *Type
}

// ArrayType holds array type metadata.
type ArrayType struct {
	Elem *Type
	Len  uintptr
}

// ArrayType returns the array-specific type information.
func (t *Type) ArrayType() *ArrayType {
	u := t.Underlying()
	d := (*_arrayTypeData)(u.Data)
	return &ArrayType{
		Elem: d.elementType,
		Len:  uintptr(d.length),
	}
}

// ---------- Struct ----------

// _structFieldData mirrors runtime._structFieldData.
type _structFieldData struct {
	dataType *Type
	offset   uintptr
	name     string // the name, then \x00 and the encoded tag if any
}

// _structTypeData mirrors runtime._structTypeData.
type _structTypeData struct {
	fieldList _list // []_structFieldData
	pkgPath   string
}

func (d *_structTypeData) fields() []_structFieldData {
	return unsafe.Slice((*_structFieldData)(d.fieldList.data), d.fieldList.len)
}

// SplitFieldName splits a struct field record's name string into the
// field's name and its encoded tag.
func SplitFieldName(s string) (name, tag string) {
	for i := 0; i < len(s); i++ {
		if s[i] == 0 {
			return s[:i], s[i+1:]
		}
	}
	return s, ""
}

// StructField describes a single struct field.
type StructField struct {
	Name     string
	Tag      string
	Typ      *Type
	Offset   uintptr
	Embedded bool
}

// StructType holds struct type metadata.
type StructType struct {
	Fields []StructField
}

// StructType returns the struct-specific type information.
//
//go:noinline
func (t *Type) StructType() *StructType {
	u := t.Underlying()
	if u.Data == nil {
		return &StructType{}
	}
	d := (*_structTypeData)(u.Data)
	fields := make([]StructField, len(d.fields()))
	for i := range d.fields() {
		name, tag := SplitFieldName(d.fields()[i].name)
		embedded := false
		if len(tag) > 0 && (tag[0] == 0 || tag[0] == 1) {
			embedded = true
			tag = tag[1:]
		}
		if len(tag) > 0 && tag[0] == 2 {
			end := 1
			for end < len(tag) && tag[end] != 2 {
				end++
			}
			if end < len(tag) {
				tag = tag[end+1:]
			}
		}
		fields[i] = StructField{
			Name:     name,
			Tag:      tag,
			Typ:      d.fields()[i].dataType,
			Offset:   d.fields()[i].offset,
			Embedded: embedded,
		}
	}
	return &StructType{Fields: fields}
}

// HasStructFields reports whether a struct type has at least one field without
// dereferencing the field descriptor array or package path.
//
//go:noinline
func (t *Type) HasStructFields() bool {
	u := t.Underlying()
	if u == nil || u.Kind_ != Struct || u.Data == nil {
		return false
	}
	return (*_structTypeData)(u.Data).fieldList.len > 0
}

// ---------- Chan ----------

// ChanType holds channel type metadata.
type ChanType struct {
	Elem *Type
	Dir  uint8
}

// ChanType returns the channel-specific type information.
func (t *Type) ChanType() *ChanType {
	u := t.Underlying()
	if u == nil || u.Data == nil {
		return &ChanType{}
	}
	d := (*_chanTypeData)(u.Data)
	return &ChanType{
		Elem: d.elementType,
		Dir:  d.direction,
	}
}

// ---------- Func & Interface ----------

type _signatureTypeData struct {
	receiverType  *Type
	parameterList _list // []*Type
	returnList    _list // []*Type
}

func (d *_signatureTypeData) parameterTypes() []*Type {
	return unsafe.Slice((**Type)(d.parameterList.data), d.parameterList.len)
}

func (d *_signatureTypeData) returnTypes() []*Type {
	return unsafe.Slice((**Type)(d.returnList.data), d.returnList.len)
}

// FuncType holds function signature metadata.
type FuncType struct {
	Recv *Type
	In   []*Type
	Out  []*Type
}

// FuncType returns the function-specific type information.
func (t *Type) FuncType() *FuncType {
	u := t.Underlying()
	if u == nil || u.Data == nil {
		return &FuncType{}
	}
	d := (*_signatureTypeData)(u.Data)
	return &FuncType{
		Recv: d.receiverType,
		In:   d.parameterTypes(),
		Out:  d.returnTypes(),
	}
}

const methodFlagPointerRecv uint16 = 1

type _methodDispatch struct {
	id      uint16
	flags   uint16
	funcPtr unsafe.Pointer
}

type _methodMeta struct {
	sig  *_signatureTypeData
	name string
}

type _namedTypeDataFull struct {
	underlyingType     *Type
	dispatchList       _list          // []_methodDispatch (sorted ascending by id)
	metaData           unsafe.Pointer // *_methodMeta (parallel to dispatchList)
	directDispatchData unsafe.Pointer // *_methodDispatch (parallel to dispatchList)
}

func (d *_namedTypeDataFull) dispatch() []_methodDispatch {
	return unsafe.Slice((*_methodDispatch)(d.dispatchList.data), d.dispatchList.len)
}

func (d *_namedTypeDataFull) meta() []_methodMeta {
	return unsafe.Slice((*_methodMeta)(d.metaData), d.dispatchList.len)
}

// Method describes a concrete method on a named type. Sig has no Recv.
type Method struct {
	ID          uint32
	Name        string
	PkgPath     string
	Exported    bool
	PointerRecv bool // the method has a pointer receiver
	FuncPtr     unsafe.Pointer
	Sig         FuncType
}

func splitMethodId(raw string) (name, pkgPath string, exported bool) {
	if len(raw) == 0 {
		return "", "", false
	}
	for i := len(raw) - 1; i >= 0; i-- {
		if raw[i] == '.' {
			return raw[i+1:], raw[:i], false
		}
	}
	return raw, "", true
}

// Methods returns the concrete methods attached to a named type (or pointer to named type).
//
//go:noinline
func (t *Type) Methods() []Method {
	base := t
	if base.Kind_ == Pointer && base.Data != nil {
		base = (*Type)(base.Data)
	}
	if len(base.Name()) == 0 || base.Data == nil {
		return nil
	}
	nd := (*_namedTypeDataFull)(base.Data)
	disp := nd.dispatch()
	var meta []_methodMeta
	if nd.metaData != nil {
		meta = nd.meta()
	}
	out := make([]Method, len(disp))
	for i := range disp {
		d := &disp[i]
		var sig FuncType
		var name, pkgPath string
		var exported bool
		if i < len(meta) {
			m := &meta[i]
			if m.sig != nil {
				sig = FuncType{
					In:  m.sig.parameterTypes(),
					Out: m.sig.returnTypes(),
				}
			}
			name, pkgPath, exported = splitMethodId(m.name)
		}
		out[i] = Method{
			ID:          uint32(d.id),
			Name:        name,
			PkgPath:     pkgPath,
			Exported:    exported,
			PointerRecv: d.flags&methodFlagPointerRecv != 0,
			FuncPtr:     d.funcPtr,
			Sig:         sig,
		}
	}
	return out
}

// HasValueReceiverMethod reports whether the named type (or pointer to named
// type) has a value-receiver method matching id, reading only the hot dispatch
// table without touching cold _methodMeta reflection data.
//
//go:noinline
func (t *Type) HasValueReceiverMethod(id uint32) bool {
	base := t
	if base.Kind_ == Pointer && base.Data != nil {
		base = (*Type)(base.Data)
	}
	if len(base.Name()) == 0 || base.Kind_ == Interface || base.Data == nil {
		return false
	}
	disp := (*_namedTypeDataFull)(base.Data).dispatch()
	lo, hi := 0, len(disp)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if uint32(disp[mid].id) < id {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo >= len(disp) || uint32(disp[lo].id) != id {
		return false
	}
	return disp[lo].flags&methodFlagPointerRecv == 0
}

type _interfaceMethodData struct {
	id        uint16
	signature *_signatureTypeData
	name      string
}

type _interfaceData struct {
	methodList _list // []_interfaceMethodData (inline, sorted ascending by id)
}

func (d *_interfaceData) methods() []_interfaceMethodData {
	return unsafe.Slice((*_interfaceMethodData)(d.methodList.data), d.methodList.len)
}

// InterfaceMethod describes a method in an interface type.
type InterfaceMethod struct {
	ID       uint32
	Name     string
	PkgPath  string
	Exported bool
	Sig      FuncType
}

// InterfaceMethods returns the method set of an interface type.
//
//go:noinline
func (t *Type) InterfaceMethods() []InterfaceMethod {
	u := t.Underlying()
	if u == nil || u.Data == nil {
		return nil
	}
	d := (*_interfaceData)(u.Data)
	ms := d.methods()
	out := make([]InterfaceMethod, len(ms))
	for i := range ms {
		m := &ms[i]
		var sig FuncType
		if m.signature != nil {
			sig = FuncType{
				Recv: m.signature.receiverType,
				In:   m.signature.parameterTypes(),
				Out:  m.signature.returnTypes(),
			}
		}
		name, pkgPath, exported := splitMethodId(m.name)
		out[i] = InterfaceMethod{
			ID:       uint32(m.id),
			Name:     name,
			PkgPath:  pkgPath,
			Exported: exported,
			Sig:      sig,
		}
	}
	return out
}

// FirstInterfaceMethodID returns the dense method ID of the first method in an
// interface type without reading method signatures or names.
//
//go:noinline
func (t *Type) FirstInterfaceMethodID() (uint32, bool) {
	u := t.Underlying()
	if u == nil || u.Kind_ != Interface || u.Data == nil {
		return 0, false
	}
	ms := (*_interfaceData)(u.Data).methods()
	if len(ms) == 0 {
		return 0, false
	}
	return uint32(ms[0].id), true
}

// ---------- Map ----------

// _mapTypeData mirrors runtime._mapTypeData.
type _mapTypeData struct {
	keyType     *Type
	elementType *Type
}

// MapType holds map type metadata.
type MapType struct {
	Key    *Type
	Elem   *Type
	Hasher func(unsafe.Pointer, uintptr) uintptr
}

// MapType returns the map-specific type information.
func (t *Type) MapType() *MapType {
	u := t.Underlying()
	d := (*_mapTypeData)(u.Data)
	return &MapType{
		Key:    d.keyType,
		Elem:   d.elementType,
		Hasher: makeHasher(d.keyType),
	}
}

// ---------- Hasher ----------

const (
	fnvBasis uint64 = 0xcbf29ce484222325
	fnvPrime uint64 = 0x100000001b3
)

// _string mirrors the runtime string layout.
type _string struct {
	data unsafe.Pointer
	len  int
}

func computeFnvSeeded(ptr unsafe.Pointer, size uintptr, seed uintptr) uintptr {
	hash := fnvBasis ^ uint64(seed)
	for i := uintptr(0); i < size; i++ {
		b := *(*byte)(unsafe.Add(ptr, i))
		hash = hash * fnvPrime
		hash = hash ^ uint64(b)
	}
	return uintptr(hash)
}

func makeHasher(keyType *Type) func(unsafe.Pointer, uintptr) uintptr {
	switch keyType.Kind() {
	case String:
		return func(p unsafe.Pointer, seed uintptr) uintptr {
			s := (*_string)(p)
			return computeFnvSeeded(s.data, uintptr(s.len), seed)
		}
	case Array:
		d := (*_arrayTypeData)(keyType.Data)
		size := uintptr(d.elementType.Size_) * uintptr(d.length)
		return func(p unsafe.Pointer, seed uintptr) uintptr {
			return computeFnvSeeded(p, size, seed)
		}
	default:
		size := keyType.Size_
		return func(p unsafe.Pointer, seed uintptr) uintptr {
			return computeFnvSeeded(p, size, seed)
		}
	}
}
