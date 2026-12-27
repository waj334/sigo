package runtime

import (
	"unsafe"
)

type _interface struct {
	value  unsafe.Pointer
	valueT *_type
}

//go:inline
func interfaceMake(value unsafe.Pointer, valueType *_type) _interface {
	return _interface{
		value:  value,
		valueT: valueType,
	}
}

func interfaceAssert(X _interface, T *_type, hasOk bool) (result unsafe.Pointer, load bool, ok bool) {
	err := interfaceIsAssignable(X.valueT, T)
	if err != nil {
		if hasOk {
			return nil, false, false
		}
		panic(err)
	}

	// No load is necessary if the value is a pointer type — the interface
	// value slot holds the pointer directly rather than a pointer-to-value.
	// This covers *T, unsafe.Pointer, and any type stored by reference
	// (i.e. types whose size exceeds pointer size and were heap-allocated
	// when the interface was constructed).
	if T.kind == Pointer || T.kind == UnsafePointer {
		return X.value, false, true
	}

	return X.value, true, true
}

func interfaceValue(X _interface) unsafe.Pointer {
	return X.value
}

//go:inline
func interfaceIsNil(X _interface) bool {
	return X.valueT == nil
}

func interfaceCompare(X _interface, Y _interface) bool {
	return interfaceCompareTo(X, Y.valueT, Y.value)
}

func interfaceCompareTo(X _interface, otherType *_type, otherValue unsafe.Pointer) bool {
	// Nil comparison
	if X.valueT == nil && otherType == nil {
		return true
	}
	if X.valueT == nil || otherType == nil {
		return false
	}

	// Interfaces are equal if their types are the same and their values are the same
	if runtimeTypesEqual(X.valueT, otherType) {
		switch X.valueT.kind {
		case Bool:
			return *(*bool)(X.value) == *(*bool)(otherValue)
		case Int:
			return *(*int)(X.value) == *(*int)(otherValue)
		case Int8:
			return *(*int8)(X.value) == *(*int8)(otherValue)
		case Int16:
			return *(*int16)(X.value) == *(*int16)(otherValue)
		case Int32:
			return *(*int32)(X.value) == *(*int32)(otherValue)
		case Int64:
			return *(*int64)(X.value) == *(*int64)(otherValue)
		case Uint:
			return *(*uint)(X.value) == *(*uint)(otherValue)
		case Uint8:
			return *(*uint8)(X.value) == *(*uint8)(otherValue)
		case Uint16:
			return *(*uint16)(X.value) == *(*uint16)(otherValue)
		case Uint32:
			return *(*uint32)(X.value) == *(*uint32)(otherValue)
		case Uint64:
			return *(*uint64)(X.value) == *(*uint64)(otherValue)
		case Uintptr:
			return *(*uintptr)(X.value) == *(*uintptr)(otherValue)
		case Float32:
			return *(*float32)(X.value) == *(*float32)(otherValue)
		case Float64:
			return *(*float64)(X.value) == *(*float64)(otherValue)
		case Complex64:
			return *(*complex64)(X.value) == *(*complex64)(otherValue)
		case Complex128:
			return *(*complex128)(X.value) == *(*complex128)(otherValue)
		case String:
			return *(*string)(X.value) == *(*string)(otherValue)
		case Pointer, UnsafePointer:
			// The interface value slot holds the pointer directly.
			return X.value == otherValue
		case Chan:
			// _channel is boxed; two channels are equal iff they share state.
			return (*_channel)(X.value).state == (*_channel)(otherValue).state
		case Interface:
			// Boxed _interface; recurse.
			x := *(*_interface)(X.value)
			y := *(*_interface)(otherValue)
			return interfaceCompareTo(x, y.valueT, y.value)
		case Array:
			ad := arrayTypeData(X.valueT)
			elemSize := ad.elementType.size
			for i := uintptr(0); i < uintptr(ad.length); i++ {
				off := i * elemSize
				if !fieldEqualRoot(ad.elementType,
					unsafe.Add(X.value, off), unsafe.Add(otherValue, off), X.valueT) {
					return false
				}
			}
			return true
		case Struct:
			sd := structTypeData(X.valueT)
			for i := range sd.fields() {
				f := &sd.fields()[i]
				if f.fieldName() == "_" {
					continue
				}
				if !fieldEqualRoot(f.dataType,
					unsafe.Add(X.value, f.offset), unsafe.Add(otherValue, f.offset), X.valueT) {
					return false
				}
			}
			return true
		case Map, Slice, kindFunc:
			panic(errorString("comparing uncomparable type " + runtimeTypeName(X.valueT)))
		}
	}
	return false
}

// fieldEqual compares two typed values whose addresses point at storage of T,
// regardless of T's kind. Unlike interfaceCompareTo, pointer-kind values here
// are stored at *(a) / *(b) rather than being a / b themselves — because they
// sit inside an enclosing array or struct rather than the interface's value
// slot.
func fieldEqual(T *_type, a, b unsafe.Pointer) bool {
	return fieldEqualRoot(T, a, b, T)
}

func fieldEqualRoot(T *_type, a, b unsafe.Pointer, rootT *_type) bool {
	switch T.kind {
	case Bool:
		return *(*bool)(a) == *(*bool)(b)
	case Int:
		return *(*int)(a) == *(*int)(b)
	case Int8:
		return *(*int8)(a) == *(*int8)(b)
	case Int16:
		return *(*int16)(a) == *(*int16)(b)
	case Int32:
		return *(*int32)(a) == *(*int32)(b)
	case Int64:
		return *(*int64)(a) == *(*int64)(b)
	case Uint:
		return *(*uint)(a) == *(*uint)(b)
	case Uint8:
		return *(*uint8)(a) == *(*uint8)(b)
	case Uint16:
		return *(*uint16)(a) == *(*uint16)(b)
	case Uint32:
		return *(*uint32)(a) == *(*uint32)(b)
	case Uint64:
		return *(*uint64)(a) == *(*uint64)(b)
	case Uintptr:
		return *(*uintptr)(a) == *(*uintptr)(b)
	case Float32:
		return *(*float32)(a) == *(*float32)(b)
	case Float64:
		return *(*float64)(a) == *(*float64)(b)
	case Complex64:
		return *(*complex64)(a) == *(*complex64)(b)
	case Complex128:
		return *(*complex128)(a) == *(*complex128)(b)
	case String:
		return *(*string)(a) == *(*string)(b)
	case Pointer, UnsafePointer:
		return *(*unsafe.Pointer)(a) == *(*unsafe.Pointer)(b)
	case Chan:
		return (*(*_channel)(a)).state == (*(*_channel)(b)).state
	case Interface:
		x := *(*_interface)(a)
		y := *(*_interface)(b)
		return interfaceCompareTo(x, y.valueT, y.value)
	case Array:
		ad := arrayTypeData(T)
		elemSize := ad.elementType.size
		for i := uintptr(0); i < uintptr(ad.length); i++ {
			off := i * elemSize
			if !fieldEqualRoot(ad.elementType,
				unsafe.Add(a, off), unsafe.Add(b, off), rootT) {
				return false
			}
		}
		return true
	case Struct:
		sd := structTypeData(T)
		for i := range sd.fields() {
			f := &sd.fields()[i]
			if f.fieldName() == "_" {
				continue
			}
			if !fieldEqualRoot(f.dataType,
				unsafe.Add(a, f.offset), unsafe.Add(b, f.offset), rootT) {
				return false
			}
		}
		return true
	case Map, Slice, kindFunc:
		panic(errorString("comparing uncomparable type " + runtimeTypeName(rootT)))
	}
	return false
}

func arrayTypeData(T *_type) *_arrayTypeData {
	if len(T.name()) > 0 {
		return (*_arrayTypeData)(((*_namedTypeData)(T.data)).underlyingType.data)
	}
	return (*_arrayTypeData)(T.data)
}

func structTypeData(T *_type) *_structTypeData {
	if len(T.name()) > 0 {
		return (*_structTypeData)(((*_namedTypeData)(T.data)).underlyingType.data)
	}
	return (*_structTypeData)(T.data)
}

//go:noinline
func interfacePanicNil() {
	panicmem()
}

//go:noinline
func interfacePanicMissing() {
	panic("no concrete implementation found")
}

func interfaceLookUp(i _interface, id uint16) (receiver, result unsafe.Pointer) {
	T := i.valueT
	if T == nil {
		interfacePanicNil()
	}

	isPtr := T.kind == Pointer
	if isPtr {
		T = (*_type)(T.data)
	}

	entries := (*_namedTypeData)(T.data).dispatch()
	n := len(entries)

	var found *_methodDispatch
	if n <= 6 {
		// Small table fast path: sequential scan over contiguous 8-byte entries
		// avoids binary-search branch mispredictions.
		for k := 0; k < n; k++ {
			e := &entries[k]
			if e.id == id {
				found = e
				break
			}
		}
	} else {
		// Sorted binary search: O(log M) worst-case lookup.
		lo, hi := 0, n
		for lo < hi {
			mid := int(uint(lo+hi) >> 1)
			midID := entries[mid].id
			if midID < id {
				lo = mid + 1
			} else if midID > id {
				hi = mid
			} else {
				found = &entries[mid]
				break
			}
		}
	}

	if found == nil {
		interfacePanicMissing()
	}
	if isPtr && i.value == nil && !found.pointerReceiver() {
		interfacePanicNil()
	}
	return i.value, found.funcPtr
}

// interfaceMethods returns the method list of an Interface-kind _type. It
// handles two layouts emitted by sigoc:
//
//   - Literal interfaces: T.data points at _interfaceData directly.
//   - Named interfaces (e.g. io.WriterTo): T.data points at _namedTypeData,
//     whose underlyingType is the *_type for the unnamed interface — and
//     that _type's data is the actual _interfaceData.
//
// Without this, the named-interface case lets the runtime read the
// _namedTypeData's underlyingType pointer as if it were the methods slice
// header, which makes every named interface look empty (matching the `any`
// fast path) and causes every interface assertion to spuriously succeed.
//
// TODO(compiler): TypeInfo.cxx's NamedType case wraps interfaces in a
// _namedTypeData when the underlying type is an InterfaceType. It would be
// cleaner to set _type.data to the underlying interface's _interfaceData
// directly so this dereference isn't needed.
func interfaceMethods(T *_type) []_interfaceMethodData {
	if T.kind != Interface {
		return nil
	}
	if len(T.name()) > 0 {
		// Named interface: data is _namedTypeData; follow underlyingType
		// to its _interfaceData.
		named := (*_namedTypeData)(T.data)
		if named.underlyingType == nil {
			return nil
		}
		return (*_interfaceData)(named.underlyingType.data).methods()
	}
	return (*_interfaceData)(T.data).methods()
}

func shortMethodName(s string) string {
	for i := len(s) - 1; i >= 0; i-- {
		if s[i] == '.' {
			return s[i+1:]
		}
	}
	return s
}

func interfaceIsAssignable(src *_type, dest *_type) error {
	// A nil interface value never satisfies any type assertion, not even `any`.
	if src == nil {
		return &TypeAssertError{
			interfaceType: nil,
			concrete:      nil,
			asserted:      dest,
			missingMethod: "",
		}
	}

	// Fast path: empty interface (`any`) accepts any non-nil dynamic type.
	if dest.kind == Interface {
		if len(interfaceMethods(dest)) == 0 {
			return nil
		}
	}

	// For pointer types, the methods live on the pointee's named-type data
	// (this matches what interfaceLookUp does at the dispatch site).
	srcForName := src
	if src.kind == Pointer {
		srcForName = (*_type)(src.data)
	}

	if src.kind == Interface && dest.kind == Interface {
		// Interface→interface assertion: both tables are sorted ascending by id,
		// so subset verification is a single O(N + M) merge scan.
		srcMethods := interfaceMethods(src)
		destMethods := interfaceMethods(dest)
		j := 0
		for i := range destMethods {
			wantID := destMethods[i].id
			for j < len(srcMethods) && srcMethods[j].id < wantID {
				j++
			}
			if j >= len(srcMethods) || srcMethods[j].id != wantID {
				return &TypeAssertError{
					interfaceType: src,
					concrete:      nil,
					asserted:      dest,
					missingMethod: shortMethodName(destMethods[i].name),
				}
			}
			j++
		}
	} else if dest.kind == Interface {
		// Concrete source (named or unnamed) against a non-empty interface destination.
		// Both dispatchList and destMethods are sorted ascending by id.
		var srcMethods []_methodDispatch
		if !(src.kind == Pointer && srcForName.kind == Interface) && len(srcForName.name()) > 0 && srcForName.kind != Interface && srcForName.data != nil {
			srcMethods = ((*_namedTypeData)(srcForName.data)).dispatch()
		}
		destMethods := interfaceMethods(dest)
		j := 0
		for i := range destMethods {
			wantID := destMethods[i].id
			for j < len(srcMethods) && srcMethods[j].id < wantID {
				j++
			}
			if j >= len(srcMethods) || srcMethods[j].id != wantID || (src.kind != Pointer && srcMethods[j].pointerReceiver()) {
				return &TypeAssertError{
					interfaceType: nil,
					concrete:      src,
					asserted:      dest,
					missingMethod: shortMethodName(destMethods[i].name),
				}
			}
			j++
		}
	} else if !runtimeTypesEqual(src, dest) {
		return &TypeAssertError{
			interfaceType: nil,
			concrete:      src,
			asserted:      dest,
			missingMethod: "",
		}
	}
	return nil
}

func runtimeTypesEqual(a, b *_type) bool {
	if a == b {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	if (a.name() == "runtime._func" && b.kind == kindFunc && len(b.name()) == 0) ||
		(b.name() == "runtime._func" && a.kind == kindFunc && len(a.name()) == 0) {
		return true
	}
	if len(a.name()) > 0 || len(b.name()) > 0 {
		return len(a.name()) > 0 && a.name() == b.name() && a.kind == b.kind
	}
	if a.kind != b.kind {
		return false
	}
	switch a.kind {
	case Bool, Int, Int8, Int16, Int32, Int64,
		Uint, Uint8, Uint16, Uint32, Uint64, Uintptr,
		Float32, Float64, Complex64, Complex128, String, UnsafePointer:
		return true
	case Pointer, Slice:
		return runtimeTypesEqual((*_type)(a.data), (*_type)(b.data))
	case Array:
		aa := (*_arrayTypeData)(a.data)
		ba := (*_arrayTypeData)(b.data)
		return aa.length == ba.length && runtimeTypesEqual(aa.elementType, ba.elementType)
	case Map:
		am := (*_mapTypeData)(a.data)
		bm := (*_mapTypeData)(b.data)
		return runtimeTypesEqual(am.keyType, bm.keyType) && runtimeTypesEqual(am.elementType, bm.elementType)
	case Chan:
		ac := (*_channelTypeData)(a.data)
		bc := (*_channelTypeData)(b.data)
		return ac.direction == bc.direction && runtimeTypesEqual(ac.elementType, bc.elementType)
	case kindFunc:
		as := (*_signatureTypeData)(a.data)
		bs := (*_signatureTypeData)(b.data)
		if as == nil || bs == nil {
			return as == bs
		}
		if len(as.parameterTypes()) != len(bs.parameterTypes()) || len(as.returnTypes()) != len(bs.returnTypes()) {
			return false
		}
		for i := range as.parameterTypes() {
			if !runtimeTypesEqual(as.parameterTypes()[i], bs.parameterTypes()[i]) {
				return false
			}
		}
		for i := range as.returnTypes() {
			if !runtimeTypesEqual(as.returnTypes()[i], bs.returnTypes()[i]) {
				return false
			}
		}
		return true
	case Struct:
		as := (*_structTypeData)(a.data)
		bs := (*_structTypeData)(b.data)
		if as == nil || bs == nil {
			return as == bs
		}
		if len(as.fields()) != len(bs.fields()) || as.pkgPath != bs.pkgPath {
			return false
		}
		for i := range as.fields() {
			af := as.fields()[i]
			bf := bs.fields()[i]
			if af.name != bf.name || !runtimeTypesEqual(af.dataType, bf.dataType) {
				return false
			}
		}
		return true
	case Interface:
		am := interfaceMethods(a)
		bm := interfaceMethods(b)
		if len(am) != len(bm) {
			return false
		}
		for i := range am {
			if am[i].id != bm[i].id {
				return false
			}
		}
		return true
	}
	return false
}
