package reflectlite

import "unsafe"

const (
	typeFlagDirectIface   uint8 = 1 << 0
	typeFlagNonEmptyIface uint8 = 1 << 1
)

// _type matches the runtime's type descriptor layout exactly.
// Field order must match runtime._type: {size, data, nameData, nameLen, kind, flags}.
type _type struct {
	size     uintptr
	data     unsafe.Pointer
	nameData *byte
	nameLen  uint16
	kind     uint8
	flags    uint8
}

func (t *_type) isDirect() bool {
	return Kind(t.kind) == Pointer || Kind(t.kind) == UnsafePointer || t.flags&typeFlagDirectIface != 0
}

func (t *_type) isNonEmptyIface() bool {
	return t.flags&typeFlagNonEmptyIface != 0
}

func (t *_type) name() string { return unsafe.String(t.nameData, t.nameLen) }

// toType extracts the underlying *_type from a Type interface value.
func toType(t Type) *_type {
	eface := (*_interface)(unsafe.Pointer(&t))
	return (*_type)(eface.value)
}

func (t *_type) Name() string {
	if len(t.name()) > 0 {
		return t.name()
	}
	return ""
}

func (t *_type) PkgPath() string {
	return ""
}

func (t *_type) Size() uintptr {
	return t.size
}

func (t *_type) Kind() Kind {
	return Kind(t.kind)
}

func (t *_type) Implements(u Type) bool {
	if u == nil {
		panic("reflect: nil type passed to Type.Implements")
	}
	if u.Kind() != Interface {
		panic("reflect: non-interface type passed to Type.Implements")
	}
	return typeImplements(t, toType(u))
}

// typeImplements reports whether type t implements interface type u.
// This mirrors the logic in runtime.interfaceIsAssignable.
func typeImplements(t *_type, u *_type) bool {
	interfaceInfo := interfaceTypeData(u)

	destMethods := interfaceInfo.methods()
	// Empty interface -- everything implements it.
	if len(destMethods) == 0 {
		return true
	}

	if Kind(t.kind) == Interface {
		srcMethods := interfaceTypeData(t).methods()
		j := 0
		for i := range destMethods {
			wantID := destMethods[i].id
			for j < len(srcMethods) && srcMethods[j].id < wantID {
				j++
			}
			if j >= len(srcMethods) || srcMethods[j].id != wantID {
				return false
			}
			j++
		}
		return true
	}

	// Collect the sorted dispatch entries of t.
	var tmethods []_methodDispatch

	// If t is a pointer, follow through to the named type.
	src := t
	if Kind(src.kind) == Pointer {
		src = (*_type)(src.data)
	}

	if !(Kind(t.kind) == Pointer && Kind(src.kind) == Interface) && len(src.name()) > 0 && Kind(src.kind) != Interface {
		namedType := (*_namedTypeData)(src.data)
		tmethods = namedType.dispatch()
	} else {
		// Unnamed non-interface types and pointers to interfaces have no methods.
		return false
	}

	// Both destMethods and tmethods are sorted ascending by id.
	j := 0
	for i := range destMethods {
		wantID := destMethods[i].id
		for j < len(tmethods) && tmethods[j].id < wantID {
			j++
		}
		if j >= len(tmethods) || tmethods[j].id != wantID || (Kind(t.kind) != Pointer && tmethods[j].pointerReceiver()) {
			return false
		}
		j++
	}
	return true
}

// interfaceTypeData handles both named interfaces (such as net.Error) and
// unnamed interfaces. Named descriptors wrap their underlying method table.
//
//go:noinline
func interfaceTypeData(t *_type) *_interfaceData {
	for len(t.name()) > 0 {
		t = (*_namedTypeData)(t.data).underlyingType
	}
	return (*_interfaceData)(t.data)
}

// typesEqual reports whether two runtime type descriptors represent the same
// Go type, handling unnamed composite descriptors emitted separately across
// functions or packages.
//
//go:noinline
func typesEqual(a, b *_type) bool {
	if a == b {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	if len(a.name()) > 0 || len(b.name()) > 0 {
		return len(a.name()) > 0 && a.name() == b.name() && a.kind == b.kind
	}
	if a.kind != b.kind {
		return false
	}
	switch Kind(a.kind) {
	case Bool, Int, Int8, Int16, Int32, Int64,
		Uint, Uint8, Uint16, Uint32, Uint64, Uintptr,
		Float32, Float64, Complex64, Complex128, String, UnsafePointer:
		return true
	case Pointer, Slice:
		return typesEqual((*_type)(a.data), (*_type)(b.data))
	case Array:
		aa := (*_arrayTypeData)(a.data)
		ba := (*_arrayTypeData)(b.data)
		return aa.length == ba.length && typesEqual(aa.elementType, ba.elementType)
	case Map:
		am := (*_mapTypeData)(a.data)
		bm := (*_mapTypeData)(b.data)
		return typesEqual(am.keyType, bm.keyType) && typesEqual(am.elementType, bm.elementType)
	case Chan:
		ac := (*_channelTypeData)(a.data)
		bc := (*_channelTypeData)(b.data)
		return ac.direction == bc.direction && typesEqual(ac.elementType, bc.elementType)
	case Func:
		as := (*_signatureTypeData)(a.data)
		bs := (*_signatureTypeData)(b.data)
		if as == nil || bs == nil {
			return as == bs
		}
		if len(as.parameterTypes()) != len(bs.parameterTypes()) || len(as.returnTypes()) != len(bs.returnTypes()) {
			return false
		}
		for i := range as.parameterTypes() {
			if !typesEqual(as.parameterTypes()[i], bs.parameterTypes()[i]) {
				return false
			}
		}
		for i := range as.returnTypes() {
			if !typesEqual(as.returnTypes()[i], bs.returnTypes()[i]) {
				return false
			}
		}
		return true
	case Interface:
		ai := interfaceTypeData(a)
		bi := interfaceTypeData(b)
		if len(ai.methods()) != len(bi.methods()) {
			return false
		}
		for i := range ai.methods() {
			if ai.methods()[i].id != bi.methods()[i].id {
				return false
			}
		}
		return true
	case Struct:
		as := (*_structTypeData)(a.data)
		bs := (*_structTypeData)(b.data)
		if len(as.fields()) != len(bs.fields()) || as.pkgPath != bs.pkgPath {
			return false
		}
		for i := range as.fields() {
			af := &as.fields()[i]
			bf := &bs.fields()[i]
			if af.name != bf.name || af.offset != bf.offset || !typesEqual(af.dataType, bf.dataType) {
				return false
			}
		}
		return true
	}
	return false
}

func (t *_type) AssignableTo(u Type) bool {
	if u == nil {
		panic("reflect: nil type passed to Type.AssignableTo")
	}
	utype := toType(u)
	if typesEqual(t, utype) {
		return true
	}
	if u.Kind() == Interface {
		return typeImplements(t, utype)
	}
	return false
}

//go:noinline
func (t *_type) Comparable() bool {
	// Named composite descriptors carry _namedTypeData rather than their
	// array/struct layout. Follow the underlying descriptor before inspecting
	// elements or fields (notably for errors.Is targets such as os's timeout).
	if (Kind(t.kind) == Array || Kind(t.kind) == Struct) && len(t.name()) > 0 {
		return (*_namedTypeData)(t.data).underlyingType.Comparable()
	}
	switch Kind(t.kind) {
	case Slice, Map, Func:
		return false
	case Array:
		tt := (*_arrayTypeData)(t.data)
		return tt.elementType.Comparable()
	case Struct:
		tt := (*_structTypeData)(t.data)
		for _, f := range tt.fields() {
			if !f.dataType.Comparable() {
				return false
			}
		}
		return true
	default:
		return true
	}
}

func (t *_type) String() string {
	if len(t.name()) > 0 {
		return t.name()
	}
	switch Kind(t.kind) {
	case Invalid:
		return "invalid"
	case Bool:
		return "bool"
	case Int:
		return "int"
	case Int8:
		return "int8"
	case Int16:
		return "int16"
	case Int32:
		return "int32"
	case Int64:
		return "int64"
	case Uint:
		return "uint"
	case Uint8:
		return "uint8"
	case Uint16:
		return "uint16"
	case Uint32:
		return "uint32"
	case Uint64:
		return "uint64"
	case Uintptr:
		return "uintptr"
	case Float32:
		return "float32"
	case Float64:
		return "float64"
	case Complex64:
		return "complex64"
	case Complex128:
		return "complex128"
	case Array:
		tt := (*_arrayTypeData)(t.data)
		return "[" + itoa(int(tt.length)) + "]" + tt.elementType.String()
	case Chan:
		tt := (*_channelTypeData)(t.data)
		switch tt.direction {
		case 1: // RecvDir
			return "<-chan " + tt.elementType.String()
		case 2: // SendDir
			return "chan<- " + tt.elementType.String()
		default:
			return "chan " + tt.elementType.String()
		}
	case Func:
		return "func(...)"
	case Interface:
		return "interface {}"
	case Map:
		tt := (*_mapTypeData)(t.data)
		return "map[" + tt.keyType.String() + "]" + tt.elementType.String()
	case Pointer:
		elem := (*_type)(t.data)
		return "*" + elem.String()
	case Slice:
		elem := (*_type)(t.data)
		return "[]" + elem.String()
	case String:
		return "string"
	case Struct:
		return "struct { ... }"
	case UnsafePointer:
		return "unsafe.Pointer"
	}
	return "unknown"
}

func (t *_type) Elem() Type {
	switch Kind(t.kind) {
	case Array:
		tt := (*_arrayTypeData)(t.data)
		return tt.elementType
	case Chan:
		tt := (*_channelTypeData)(t.data)
		return tt.elementType
	case Map:
		tt := (*_mapTypeData)(t.data)
		return tt.elementType
	case Pointer:
		return (*_type)(t.data)
	case Slice:
		return (*_type)(t.data)
	}
	panic("reflect: Elem of invalid type " + t.String())
}

// itoa converts a non-negative int to its decimal string representation.
func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
