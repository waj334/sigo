package runtime

type Error interface {
	error
	RuntimeError()
}

type TypeAssertError struct {
	interfaceType *_type
	concrete      *_type
	asserted      *_type
	missingMethod string
}

func (*TypeAssertError) RuntimeError() {}

func runtimeUintToStr(u uintptr) string {
	if u == 0 {
		return "0"
	}
	var buf [24]byte
	i := len(buf)
	for u > 0 {
		i--
		buf[i] = byte('0' + u%10)
		u /= 10
	}
	return string(buf[i:])
}

func runtimeTypeName(t *_type) string {
	if t == nil {
		return "nil"
	}
	if len(t.name()) > 0 {
		s := t.name()
		for i := 0; i+7 <= len(s); i++ {
			if s[i:i+7] == "$local_" {
				j := i + 7
				for j < len(s) && s[j] >= '0' && s[j] <= '9' {
					j++
				}
				s = s[:i] + s[j:]
				i--
			}
		}
		if len(s) > 10 && s[:10] == "zlangtest." {
			s = "main." + s[10:]
		} else if len(s) > 10 && s[:10] == "zlangtest/" {
			s = s[10:]
		}
		lastSlash := -1
		for i := 0; i < len(s); i++ {
			if s[i] == '.' || s[i] == '[' {
				break
			}
			if s[i] == '/' {
				lastSlash = i
			}
		}
		if lastSlash >= 0 {
			s = s[lastSlash+1:]
		}
		return s
	}
	switch t.kind {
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
	case String:
		return "string"
	case UnsafePointer:
		return "unsafe.Pointer"
	case Pointer:
		if t.data == nil {
			return "*invalid"
		}
		return "*" + runtimeTypeName((*_type)(t.data))
	case Slice:
		return "[]" + runtimeTypeName((*_type)(t.data))
	case Array:
		ad := (*_arrayTypeData)(t.data)
		return "[" + runtimeUintToStr(uintptr(ad.length)) + "]" + runtimeTypeName(ad.elementType)
	case Map:
		md := (*_mapTypeData)(t.data)
		return "map[" + runtimeTypeName(md.keyType) + "]" + runtimeTypeName(md.elementType)
	case Chan:
		cd := (*_channelTypeData)(t.data)
		switch cd.direction {
		case 1:
			return "chan<- " + runtimeTypeName(cd.elementType)
		case 2:
			return "<-chan " + runtimeTypeName(cd.elementType)
		default:
			return "chan " + runtimeTypeName(cd.elementType)
		}
	case Struct:
		return "struct { ... }"
	case Interface:
		if len(interfaceMethods(t)) == 0 {
			return "interface {}"
		}
		return "interface { ... }"
	case kindFunc:
		return "func()"
	default:
		return "unknown"
	}
}

func runtimeTypePkgPath(name string) string {
	for i := 0; i < len(name); i++ {
		if name[i] == '.' {
			return name[:i]
		}
	}
	return ""
}

func (e *TypeAssertError) Error() string {
	inter := "interface"
	if e.interfaceType != nil {
		inter = runtimeTypeName(e.interfaceType)
	}
	as := runtimeTypeName(e.asserted)
	if e.concrete == nil {
		return "interface conversion: " + inter + " is nil, not " + as
	}
	cs := runtimeTypeName(e.concrete)
	if len(e.missingMethod) == 0 {
		msg := "interface conversion: " + inter + " is " + cs + ", not " + as
		if cs == as && e.concrete != e.asserted {
			if len(e.concrete.name()) > 0 && e.concrete.name() != e.asserted.name() && runtimeTypePkgPath(e.concrete.name()) == runtimeTypePkgPath(e.asserted.name()) {
				msg += " (types from different scopes)"
			} else {
				msg += " (types from different packages)"
			}
		}
		return msg
	}

	return "interface conversion: " + cs + " is not " +
		as + ": missing method " + e.missingMethod
}

// plainError represents a runtime error described a string without
// the prefix "runtime error: " after invoking errorString.Error().
// See Issue #14965.
type plainError string

func (e plainError) RuntimeError() {}

func (e plainError) Error() string {
	return string(e)
}

// cgoErrno represents a non-zero C errno value returned by a 2-value C call.
type cgoErrno int32

func (e cgoErrno) Error() string {
	n := int(e)
	if n == 0 {
		return "errno 0"
	}
	var buf [20]byte
	i := len(buf)
	neg := n < 0
	u := uint(n)
	if neg {
		u = uint(-n)
	}
	for u > 0 {
		i--
		buf[i] = byte('0' + u%10)
		u /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return "errno " + string(buf[i:])
}

func cgoErrnoError(code int32) error {
	if code == 0 {
		return nil
	}
	return cgoErrno(code)
}
