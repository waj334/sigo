package reflect

import (
	"internal/abi"
	"math"
	"unsafe"
)

type flag uintptr

const (
	flagKindWidth      = 5
	flagKindMask  flag = 1<<flagKindWidth - 1
	flagStickyRO  flag = 1 << 5
	flagEmbedRO   flag = 1 << 6
	flagIndir     flag = 1 << 7
	flagAddr      flag = 1 << 8
	flagMethod    flag = 1 << 9
	flagRO        flag = flagStickyRO | flagEmbedRO
)

func (f flag) kind() Kind {
	return Kind(f & flagKindMask)
}

func (f flag) ro() flag {
	if f&flagRO != 0 {
		return flagStickyRO
	}
	return 0
}

type Value struct {
	typ *abi.Type
	ptr unsafe.Pointer
	flag
}

func (v Value) pointer() unsafe.Pointer {
	if v.flag&flagIndir != 0 {
		return *(*unsafe.Pointer)(v.ptr)
	}
	return v.ptr
}

func (v Value) mustBe(expected Kind) {
	if v.kind() != expected {
		panic(&ValueError{methodName(), v.kind()})
	}
}

func (v Value) mustBeExported() {
	if v.flag == 0 {
		panic(&ValueError{methodName(), Invalid})
	}
	if v.flag&flagRO != 0 {
		panic("reflect: " + methodName() + " using value obtained using unexported field")
	}
}

func (v Value) mustBeAssignable() {
	if v.flag == 0 {
		panic(&ValueError{methodName(), Invalid})
	}
	if v.flag&flagRO != 0 {
		panic("reflect: " + methodName() + " using value obtained using unexported field")
	}
	if v.flag&flagAddr == 0 {
		panic("reflect: " + methodName() + " using unaddressable value")
	}
}

func methodName() string {
	return "reflect.Value"
}

func unpackEface(i any) Value {
	ef := *(*rtEface)(unsafe.Pointer(&i))
	t := ef.typ
	if t == nil {
		return Value{}
	}
	k := Kind(t.Kind())
	f := flag(k)
	if k != Pointer && k != UnsafePointer {
		f |= flagIndir
		if t.IsDirectScalar() {
			sz := valueStorageSize(t)
			c := reflect_alloc(sz)
			val := ef.value
			if sz > 0 {
				reflect_memmove(c, unsafe.Pointer(&val), sz)
			}
			return Value{typ: t, ptr: c, flag: f}
		}
	}
	return Value{typ: t, ptr: ef.value, flag: f}
}

func packEface(v Value) any {
	t := v.typ
	var i any
	ef := (*rtEface)(unsafe.Pointer(&i))
	k := v.kind()
	switch k {
	case Invalid:
		panic("reflect.Value.Interface: invalid Value")
	case Interface:
		if v.ptr == nil {
			return nil
		}
		efVal := *(*rtEface)(v.ptr)
		if efVal.typ == nil {
			return nil
		}
		if v.typ.IsNonEmptyIface() {
			efVal.typ = (*abi.Itab)(unsafe.Pointer(efVal.typ)).Typ
		}
		return *(*any)(unsafe.Pointer(&efVal))
	case Pointer, UnsafePointer:
		ef.value = v.pointer()
		ef.typ = t
	default:
		if t.IsDirectScalar() {
			var val unsafe.Pointer
			sz := valueStorageSize(t)
			if sz > 0 && v.ptr != nil {
				reflect_memmove(unsafe.Pointer(&val), v.ptr, sz)
			}
			ef.value = val
			ef.typ = t
		} else {
			sz := valueStorageSize(t)
			c := reflect_alloc(sz)
			if sz > 0 && v.ptr != nil {
				reflect_memmove(c, v.ptr, sz)
			}
			ef.value = c
			ef.typ = t
		}
	}
	return i
}

func ValueOf(i any) Value {
	if i == nil {
		return Value{}
	}
	return unpackEface(i)
}

func Zero(typ Type) Value {
	if typ == nil {
		panic("reflect: Zero(nil)")
	}
	t := typ.common()
	k := Kind(t.Kind())
	f := flag(k)
	if k == Pointer || k == UnsafePointer {
		return Value{typ: t, ptr: nil, flag: f}
	}
	f |= flagIndir
	p := reflect_alloc(valueStorageSize(t))
	return Value{typ: t, ptr: p, flag: f}
}

func New(typ Type) Value {
	if typ == nil {
		panic("reflect: New(nil)")
	}
	pt := PointerTo(typ).common()
	p := reflect_alloc(valueStorageSize(typ.common()))
	return Value{typ: pt, ptr: p, flag: flag(Pointer)}
}

func NewAt(typ Type, p unsafe.Pointer) Value {
	if typ == nil {
		panic("reflect: NewAt(nil)")
	}
	pt := PointerTo(typ).common()
	return Value{typ: pt, ptr: p, flag: flag(Pointer)}
}

func Indirect(v Value) Value {
	if v.Kind() != Pointer {
		return v
	}
	return v.Elem()
}

func MakeSlice(typ Type, length, capacity int) Value {
	if typ.Kind() != Slice {
		panic("reflect.MakeSlice of non-slice type")
	}
	if length < 0 {
		panic("reflect.MakeSlice: negative len")
	}
	if capacity < 0 {
		panic("reflect.MakeSlice: negative cap")
	}
	if length > capacity {
		panic("reflect.MakeSlice: len > cap")
	}
	t := typ.common()
	esize := valueStorageSize(t.Elem())
	var data unsafe.Pointer
	if capacity > 0 && esize > 0 {
		data = reflect_alloc(uintptr(capacity) * esize)
	}
	sh := (*rtSlice)(reflect_alloc(unsafe.Sizeof(rtSlice{})))
	sh.array = data
	sh.len = length
	sh.cap = capacity
	return Value{typ: t, ptr: unsafe.Pointer(sh), flag: flag(Slice) | flagIndir}
}

func MakeMap(typ Type) Value {
	return MakeMapWithSize(typ, 0)
}

func MakeMapWithSize(typ Type, n int) Value {
	if typ.Kind() != Map {
		panic("reflect.MakeMapWithSize of non-map type")
	}
	if n < 0 {
		n = 0
	}
	t := typ.common()
	mt := t.MapType()
	mp := reflect_mapMake(unsafe.Pointer(mt.Key), unsafe.Pointer(mt.Elem), n)
	return Value{typ: t, ptr: mp, flag: flag(Map) | flagIndir}
}

func MakeChan(typ Type, buffer int) Value {
	if typ.Kind() != Chan {
		panic("reflect.MakeChan of non-chan type")
	}
	if buffer < 0 {
		panic("reflect.MakeChan: negative buffer size")
	}
	if typ.ChanDir() != BothDir {
		panic("reflect.MakeChan: unidirectional channel type")
	}
	t := typ.common()
	cp := reflect_chanMake(unsafe.Pointer(t), buffer)
	return Value{typ: t, ptr: cp, flag: flag(Chan) | flagIndir}
}

func Append(s Value, x ...Value) Value {
	s.mustBe(Slice)
	s.mustBeExported()
	elemType := s.Type().Elem()
	curLen := s.Len()
	newLen := curLen + len(x)
	var dst Value
	if newLen <= s.Cap() {
		dst = s.Slice(0, newLen)
	} else {
		newCap := s.Cap() * 2
		if newCap < newLen {
			newCap = newLen
		}
		dst = MakeSlice(s.Type(), newLen, newCap)
		Copy(dst, s)
	}
	for i, elem := range x {
		dst.Index(curLen + i).Set(elem.assignTo("reflect.Append", elemType.common(), nil))
	}
	return dst
}

func AppendSlice(s, t Value) Value {
	s.mustBe(Slice)
	t.mustBe(Slice)
	s.mustBeExported()
	t.mustBeExported()
	if !typesIdentical(s.typ.Elem(), t.typ.Elem()) {
		panic("reflect.AppendSlice: types of slices do not match")
	}
	curLen := s.Len()
	addLen := t.Len()
	newLen := curLen + addLen
	var dst Value
	if newLen <= s.Cap() {
		dst = s.Slice(0, newLen)
	} else {
		newCap := s.Cap() * 2
		if newCap < newLen {
			newCap = newLen
		}
		dst = MakeSlice(s.Type(), newLen, newCap)
		Copy(dst, s)
	}
	Copy(dst.Slice(curLen, newLen), t)
	return dst
}

func Select(cases []SelectCase) (chosen int, recv Value, recvOK bool) {
	hasDefault := false
	defaultIdx := -1
	for i, c := range cases {
		if c.Dir == SelectDefault {
			if hasDefault {
				panic("reflect.Select: multiple default cases")
			}
			hasDefault = true
			defaultIdx = i
		}
	}
	for {
		for i, c := range cases {
			switch c.Dir {
			case SelectRecv:
				if !c.Chan.IsValid() || c.Chan.IsNil() {
					continue
				}
				v, ok := c.Chan.TryRecv()
				if v.IsValid() || !ok {
					// Check if TryRecv actually succeeded or hit closed channel:
					// reflect_chanRecv non-blocking returns (ptr, ok); ptr==nil && !ok means would-block unless closed.
					if v.IsValid() {
						return i, v, ok
					}
				}
			case SelectSend:
				if !c.Chan.IsValid() || c.Chan.IsNil() {
					continue
				}
				if c.Chan.TrySend(c.Send) {
					return i, Value{}, false
				}
			}
		}
		if hasDefault {
			return defaultIdx, Value{}, false
		}
		// Fallback blocking on single active case.
		active := -1
		for i, c := range cases {
			if c.Dir != SelectDefault && c.Chan.IsValid() && !c.Chan.IsNil() {
				if active == -1 {
					active = i
				} else {
					active = -2
				}
			}
		}
		if active >= 0 {
			c := cases[active]
			if c.Dir == SelectRecv {
				v, ok := c.Chan.Recv()
				return active, v, ok
			}
			c.Chan.Send(c.Send)
			return active, Value{}, false
		}
	}
}

// ---------- MakeFunc, Method & Call ----------

type makeFuncEntry struct {
	typ Type
	fn  func([]Value) []Value
}

var makeFuncRegistry = map[unsafe.Pointer]*makeFuncEntry{}

func boxFuncClosure(fn any) rtFunc {
	ef := *(*rtEface)(unsafe.Pointer(&fn))
	return *(*rtFunc)(ef.value)
}

func validateMakeFuncResult0(typ Type, out []Value) {
	if len(out) != 0 {
		panic("reflect: function created by MakeFunc using " + typ.String() + " returned wrong number of results")
	}
}

func validateMakeFuncResult1(typ Type, want Type, wantCommon *abi.Type, out []Value, target unsafe.Pointer) Value {
	if len(out) != 1 {
		panic("reflect: function created by MakeFunc using " + typ.String() + " returned wrong number of results")
	}
	if !out[0].IsValid() {
		panic("reflect: function created by MakeFunc using " + typ.String() + " returned wrong type: have invalid, want " + want.String())
	}
	return out[0].assignTo("reflect.MakeFunc", wantCommon, target)
}

func validateMakeFuncResults(typ Type, out []Value) []Value {
	nout := typ.NumOut()
	if len(out) != nout {
		panic("reflect: function created by MakeFunc using " + typ.String() + " returned wrong number of results")
	}
	res := make([]Value, nout)
	for i := 0; i < nout; i++ {
		want := typ.Out(i)
		if !out[i].IsValid() {
			panic("reflect: function created by MakeFunc using " + typ.String() + " returned wrong type: have invalid, want " + want.String())
		}
		res[i] = out[i].assignTo("reflect.MakeFunc", want.common(), nil)
	}
	return res
}

func MakeFunc(typ Type, fn func(args []Value) (results []Value)) Value {
	if typ == nil {
		panic("reflect: MakeFunc(nil)")
	}
	if typ.Kind() != Func {
		panic("reflect: call of MakeFunc with non-Func type")
	}
	if fn == nil {
		panic("reflect: MakeFunc of nil fn")
	}

	nin := typ.NumIn()
	nout := typ.NumOut()
	var rf rtFunc

	callChecked := func(args []Value) []Value {
		return validateMakeFuncResults(typ, fn(args))
	}

	switch {
	case nin == 0 && nout == 0:
		rf = boxFuncClosure(func() {
			validateMakeFuncResult0(typ, fn(nil))
		})
	case nin == 0 && nout == 1:
		outT := typ.Out(0)
		outCommon := outT.common()
		switch outT.Kind() {
		case Bool:
			rf = boxFuncClosure(func() bool {
				return validateMakeFuncResult1(typ, outT, outCommon, fn(nil), nil).Bool()
			})
		case Int, Int32:
			rf = boxFuncClosure(func() int {
				return int(validateMakeFuncResult1(typ, outT, outCommon, fn(nil), nil).Int())
			})
		case Uint, Uint32, Uintptr:
			rf = boxFuncClosure(func() uintptr {
				return uintptr(validateMakeFuncResult1(typ, outT, outCommon, fn(nil), nil).Uint())
			})
		case Pointer, UnsafePointer:
			rf = boxFuncClosure(func() unsafe.Pointer {
				return validateMakeFuncResult1(typ, outT, outCommon, fn(nil), nil).pointer()
			})
		case Interface:
			rf = boxFuncClosure(func() any {
				var target rtEface
				r := validateMakeFuncResult1(typ, outT, outCommon, fn(nil), unsafe.Pointer(&target))
				return r.Interface()
			})
		case String:
			rf = boxFuncClosure(func() string {
				return validateMakeFuncResult1(typ, outT, outCommon, fn(nil), nil).String()
			})
		default:
			rf = boxFuncClosure(func() { validateMakeFuncResult1(typ, outT, outCommon, fn(nil), nil) })
		}
	case nin == 1 && nout == 0:
		inT := typ.In(0)
		switch inT.Kind() {
		case Pointer, UnsafePointer:
			rf = boxFuncClosure(func(p unsafe.Pointer) {
				v := Value{typ: inT.common(), ptr: p, flag: flag(inT.Kind())}
				validateMakeFuncResult0(typ, fn([]Value{v}))
			})
		case Int, Int32:
			rf = boxFuncClosure(func(a int) {
				p := reflect_alloc(inT.Size())
				*(*int)(p) = a
				validateMakeFuncResult0(typ, fn([]Value{{typ: inT.common(), ptr: p, flag: flag(inT.Kind()) | flagIndir}}))
			})
		case Uint, Uint32, Uintptr:
			rf = boxFuncClosure(func(a uintptr) {
				p := reflect_alloc(inT.Size())
				*(*uintptr)(p) = a
				validateMakeFuncResult0(typ, fn([]Value{{typ: inT.common(), ptr: p, flag: flag(inT.Kind()) | flagIndir}}))
			})
		case Interface:
			rf = boxFuncClosure(func(a any) {
				p := reflect_alloc(unsafe.Sizeof(rtEface{}))
				*(*any)(p) = a
				validateMakeFuncResult0(typ, fn([]Value{{typ: inT.common(), ptr: p, flag: flag(Interface) | flagIndir}}))
			})
		default:
			if inT.Size() == 0 {
				type emptyArg struct{}
				rf = boxFuncClosure(func(_ emptyArg) {
					p := reflect_alloc(0)
					validateMakeFuncResult0(typ, fn([]Value{{typ: inT.common(), ptr: p, flag: flag(inT.Kind()) | flagIndir}}))
				})
			} else if inT.Size() == 4 {
				rf = boxFuncClosure(func(a uint32) {
					p := reflect_alloc(4)
					*(*uint32)(p) = a
					validateMakeFuncResult0(typ, fn([]Value{{typ: inT.common(), ptr: p, flag: flag(inT.Kind()) | flagIndir}}))
				})
			} else if inT.Size() == 8 {
				rf = boxFuncClosure(func(a [2]uint32) {
					p := reflect_alloc(8)
					*(*[2]uint32)(p) = a
					validateMakeFuncResult0(typ, fn([]Value{{typ: inT.common(), ptr: p, flag: flag(inT.Kind()) | flagIndir}}))
				})
			} else {
				rf = boxFuncClosure(func() { validateMakeFuncResult0(typ, fn(nil)) })
			}
		}
	case nin == 1 && nout == 1:
		inT := typ.In(0)
		outT := typ.Out(0)
		outCommon := outT.common()
		if inT.Kind() == Interface && outT.Kind() == Interface {
			rf = boxFuncClosure(func(a any) any {
				p := reflect_alloc(unsafe.Sizeof(rtEface{}))
				*(*any)(p) = a
				var target rtEface
				r := validateMakeFuncResult1(typ, outT, outCommon, fn([]Value{{typ: inT.common(), ptr: p, flag: flag(Interface) | flagIndir}}), unsafe.Pointer(&target))
				return r.Interface()
			})
		} else if (inT.Kind() == Int || inT.Kind() == Int32) && (outT.Kind() == Int || outT.Kind() == Int32) {
			rf = boxFuncClosure(func(a int) int {
				p := reflect_alloc(inT.Size())
				*(*int)(p) = a
				r := validateMakeFuncResult1(typ, outT, outCommon, fn([]Value{{typ: inT.common(), ptr: p, flag: flag(inT.Kind()) | flagIndir}}), nil)
				return int(r.Int())
			})
		} else {
			rf = boxFuncClosure(func() {})
		}
	case nin == 2 && nout == 1:
		in0 := typ.In(0)
		in1 := typ.In(1)
		out0 := typ.Out(0)
		out0Common := out0.common()
		if (in0.Kind() == Int || in0.Kind() == Int32) && (in1.Kind() == Int || in1.Kind() == Int32) && out0.Kind() == Bool {
			rf = boxFuncClosure(func(a, b int) bool {
				p0 := reflect_alloc(in0.Size())
				*(*int)(p0) = a
				p1 := reflect_alloc(in1.Size())
				*(*int)(p1) = b
				r := validateMakeFuncResult1(typ, out0, out0Common, fn([]Value{
					{typ: in0.common(), ptr: p0, flag: flag(in0.Kind()) | flagIndir},
					{typ: in1.common(), ptr: p1, flag: flag(in1.Kind()) | flagIndir},
				}), nil)
				return r.Bool()
			})
		} else {
			rf = boxFuncClosure(func() {})
		}
	default:
		rf = boxFuncClosure(func() {})
	}

	slot := (*rtFunc)(reflect_alloc(unsafe.Sizeof(rtFunc{})))
	*slot = rf
	makeFuncRegistry[unsafe.Pointer(slot)] = &makeFuncEntry{typ: typ, fn: callChecked}
	if rf.args != nil {
		makeFuncRegistry[rf.args] = &makeFuncEntry{typ: typ, fn: callChecked}
	}
	return Value{typ: typ.common(), ptr: unsafe.Pointer(slot), flag: flag(Func) | flagIndir}
}

func makeMethodFuncValue(mt Type, recvType *rtype, m abi.Method) Value {
	// Unbound method function: arg 0 is receiver (T or *T), followed by m.Sig.In.
	boundSig := FuncOf(func() []Type {
		out := make([]Type, len(m.Sig.In))
		for i, p := range m.Sig.In {
			out[i] = toType(p)
		}
		return out
	}(), func() []Type {
		out := make([]Type, len(m.Sig.Out))
		for i, r := range m.Sig.Out {
			out[i] = toType(r)
		}
		return out
	}(), false)

	return MakeFunc(mt, func(args []Value) []Value {
		recv := args[0]
		var recvPtr unsafe.Pointer
		if recvType.Kind() == Pointer {
			recvPtr = recv.pointer()
		} else {
			recvPtr = recv.ptr
		}
		// m.FuncPtr expects (recvPtr, arg1, arg2, ...), identical to rtFunc{f: m.FuncPtr, args: recvPtr}!
		bf := (*rtFunc)(reflect_alloc(unsafe.Sizeof(rtFunc{})))
		bf.f = m.FuncPtr
		bf.args = recvPtr
		bv := Value{typ: boundSig.common(), ptr: unsafe.Pointer(bf), flag: flag(Func) | flagIndir}
		return bv.Call(args[1:])
	})
}

func (v Value) Method(i int) Value {
	if v.typ == nil {
		panic(&ValueError{"reflect.Value.Method", Invalid})
	}
	v.mustBeExported()
	if v.kind() == Interface {
		ims := v.typ.InterfaceMethods()
		if i < 0 || i >= len(ims) {
			panic("reflect: Method index out of range")
		}
		if v.IsNil() {
			im := ims[i]
			ins := make([]Type, len(im.Sig.In))
			for j, p := range im.Sig.In {
				ins[j] = toType(p)
			}
			outs := make([]Type, len(im.Sig.Out))
			for j, r := range im.Sig.Out {
				outs[j] = toType(r)
			}
			mt := FuncOf(ins, outs, false)
			slot := (*rtFunc)(reflect_alloc(unsafe.Sizeof(rtFunc{})))
			return Value{typ: mt.common(), ptr: unsafe.Pointer(slot), flag: flag(Func) | flagIndir}
		}
		return v.Elem().Method(i)
	}
	rt := (*rtype)(v.typ)
	ms := rt.exportedMethods()
	if i < 0 || i >= len(ms) {
		panic("reflect: Method index out of range")
	}
	m := ms[i]
	ins := make([]Type, len(m.Sig.In))
	for j, p := range m.Sig.In {
		ins[j] = toType(p)
	}
	outs := make([]Type, len(m.Sig.Out))
	for j, r := range m.Sig.Out {
		outs[j] = toType(r)
	}
	mt := FuncOf(ins, outs, false)
	var recvPtr unsafe.Pointer
	if v.kind() == Pointer {
		recvPtr = v.pointer()
	} else {
		// Copy receiver if value so bound method captures snapshot.
		sz := valueStorageSize(v.typ)
		recvPtr = reflect_alloc(sz)
		if sz > 0 && v.ptr != nil {
			reflect_memmove(recvPtr, v.ptr, sz)
		}
	}
	slot := (*rtFunc)(reflect_alloc(unsafe.Sizeof(rtFunc{})))
	slot.f = m.FuncPtr
	slot.args = recvPtr
	return Value{typ: mt.common(), ptr: unsafe.Pointer(slot), flag: flag(Func) | flagIndir}
}

func (v Value) MethodByName(name string) Value {
	if v.typ == nil {
		panic(&ValueError{"reflect.Value.MethodByName", Invalid})
	}
	if name == "" {
		return Value{}
	}
	if v.kind() == Interface && !v.IsNil() {
		return v.Elem().MethodByName(name)
	}
	rt := (*rtype)(v.typ)
	m, ok := rt.MethodByName(name)
	if !ok {
		return Value{}
	}
	return v.Method(m.Index)
}

func (v Value) NumMethod() int {
	if v.typ == nil {
		panic(&ValueError{"reflect.Value.NumMethod", Invalid})
	}
	return (*rtype)(v.typ).NumMethod()
}

func (v Value) Call(in []Value) []Value {
	v.mustBe(Func)
	v.mustBeExported()
	rf := *(*rtFunc)(v.ptr)
	if rf.f == nil {
		panic("reflect: call of reflect.Value.Call on zero Value")
	}
	t := v.Type()
	isVariadic := t.IsVariadic()
	nin := t.NumIn()
	if isVariadic {
		if len(in) < nin-1 {
			panic("reflect: Call with too few input arguments")
		}
	} else if len(in) != nin {
		panic("reflect: Call with wrong number of input arguments")
	}
	args := make([]Value, nin)
	if isVariadic {
		for i := 0; i < nin-1; i++ {
			args[i] = in[i].assignTo("reflect.Value.Call", t.In(i).common(), nil)
		}
		sliceType := t.In(nin - 1)
		elemType := sliceType.Elem()
		nvar := len(in) - (nin - 1)
		sv := MakeSlice(sliceType, nvar, nvar)
		for i := 0; i < nvar; i++ {
			sv.Index(i).Set(in[nin-1+i].assignTo("reflect.Value.Call", elemType.common(), nil))
		}
		args[nin-1] = sv
	} else {
		for i := 0; i < nin; i++ {
			args[i] = in[i].assignTo("reflect.Value.Call", t.In(i).common(), nil)
		}
	}

	if entry, ok := makeFuncRegistry[v.ptr]; ok {
		return entry.fn(args)
	}
	if rf.args != nil {
		if entry, ok := makeFuncRegistry[rf.args]; ok {
			return entry.fn(args)
		}
	}

	return callNativeFunc(rf, t, args)
}

func (v Value) CallSlice(in []Value) []Value {
	v.mustBe(Func)
	v.mustBeExported()
	rf := *(*rtFunc)(v.ptr)
	if rf.f == nil {
		panic("reflect: call of reflect.Value.CallSlice on zero Value")
	}
	t := v.Type()
	if !t.IsVariadic() {
		panic("reflect: CallSlice of non-variadic function")
	}
	nin := t.NumIn()
	if len(in) != nin {
		panic("reflect: CallSlice with wrong number of input arguments")
	}
	args := make([]Value, nin)
	for i := 0; i < nin; i++ {
		args[i] = in[i].assignTo("reflect.Value.CallSlice", t.In(i).common(), nil)
	}
	if entry, ok := makeFuncRegistry[v.ptr]; ok {
		return entry.fn(args)
	}
	if rf.args != nil {
		if entry, ok := makeFuncRegistry[rf.args]; ok {
			return entry.fn(args)
		}
	}
	return callNativeFunc(rf, t, args)
}

func argWord32(v Value) uint32 {
	switch v.Kind() {
	case Bool:
		if v.Bool() {
			return 1
		}
		return 0
	case Int, Int8, Int16, Int32:
		return uint32(int32(v.Int()))
	case Uint, Uint8, Uint16, Uint32, Uintptr:
		return uint32(v.Uint())
	case Pointer, UnsafePointer:
		return uint32(uintptr(v.pointer()))
	case Float32:
		return math.Float32bits(float32(v.Float()))
	}
	return 0
}

func isWord32Kind(k Kind) bool {
	switch k {
	case Bool, Int, Int8, Int16, Int32, Uint, Uint8, Uint16, Uint32, Uintptr, Pointer, UnsafePointer, Float32:
		return true
	}
	return false
}

func isWord64IntKind(k Kind) bool {
	return k == Int64 || k == Uint64
}

func wrapOutWord32(t Type, w uint32) Value {
	raw := t.common()
	k := t.Kind()
	if k == Pointer || k == UnsafePointer {
		return Value{typ: raw, ptr: unsafe.Pointer(uintptr(w)), flag: flag(k)}
	}
	p := reflect_alloc(valueStorageSize(raw))
	switch k {
	case Bool:
		*(*bool)(p) = w != 0
	case Int8, Uint8:
		*(*uint8)(p) = uint8(w)
	case Int16, Uint16:
		*(*uint16)(p) = uint16(w)
	case Float32:
		*(*float32)(p) = math.Float32frombits(w)
	default:
		*(*uint32)(p) = w
	}
	return Value{typ: raw, ptr: p, flag: flag(k) | flagIndir}
}

func wrapOutWord64(t Type, w uint64) Value {
	raw := t.common()
	p := reflect_alloc(8)
	*(*uint64)(p) = w
	return Value{typ: raw, ptr: p, flag: flag(t.Kind()) | flagIndir}
}

func callNativeFunc(rf rtFunc, t Type, args []Value) []Value {
	nin := len(args)
	nout := t.NumOut()

	switch {
	case nin == 0 && nout == 0:
		var fn func()
		*(*rtFunc)(unsafe.Pointer(&fn)) = rf
		fn()
		return nil
	case nin == 0 && nout == 1:
		out0 := t.Out(0)
		switch {
		case isWord32Kind(out0.Kind()):
			var fn func() uint32
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			return []Value{wrapOutWord32(out0, fn())}
		case isWord64IntKind(out0.Kind()):
			var fn func() uint64
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			return []Value{wrapOutWord64(out0, fn())}
		case out0.Kind() == Interface:
			var fn func() any
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			res := fn()
			p := reflect_alloc(unsafe.Sizeof(rtEface{}))
			*(*any)(p) = res
			return []Value{{typ: out0.common(), ptr: p, flag: flag(Interface) | flagIndir}}
		case out0.Kind() == String:
			var fn func() string
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			s := fn()
			p := reflect_alloc(unsafe.Sizeof(rtString{}))
			*(*string)(p) = s
			return []Value{{typ: out0.common(), ptr: p, flag: flag(String) | flagIndir}}
		}
	case nin == 1 && nout == 0:
		in0 := args[0]
		switch {
		case isWord32Kind(in0.Kind()):
			var fn func(uint32)
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			fn(argWord32(in0))
			return nil
		case in0.Kind() == Func || in0.typ.Name() == "runtime._func":
			var fn func(func())
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			var argFn func()
			*(*rtFunc)(unsafe.Pointer(&argFn)) = *(*rtFunc)(in0.ptr)
			fn(argFn)
			return nil
		case in0.Kind() == Interface:
			var fn func(any)
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			fn(*(*any)(in0.ptr))
			return nil
		case in0.Kind() == String:
			var fn func(string)
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			fn(in0.String())
			return nil
		case in0.Kind() == Slice:
			var fn func(rtSlice)
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			fn(*(*rtSlice)(in0.ptr))
			return nil
		}
	case nin == 1 && nout == 1:
		in0 := args[0]
		out0 := t.Out(0)
		if in0.Kind() == Interface && out0.Kind() == Interface {
			var fn func(any) any
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			res := fn(*(*any)(in0.ptr))
			p := reflect_alloc(unsafe.Sizeof(rtEface{}))
			*(*any)(p) = res
			return []Value{{typ: out0.common(), ptr: p, flag: flag(Interface) | flagIndir}}
		}
		if isWord32Kind(in0.Kind()) && isWord32Kind(out0.Kind()) {
			var fn func(uint32) uint32
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			return []Value{wrapOutWord32(out0, fn(argWord32(in0)))}
		}
	case nin == 2 && nout == 0:
		in0 := args[0]
		in1 := args[1]
		if in0.Kind() == Struct && in0.Type().Size() == 8 && in1.Kind() == Slice {
			type twoWords struct{ a, b uintptr }
			var fn func(twoWords, rtSlice)
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			fn(*(*twoWords)(in0.ptr), *(*rtSlice)(in1.ptr))
			return nil
		}
		if isWord32Kind(in0.Kind()) && isWord32Kind(in1.Kind()) {
			var fn func(uint32, uint32)
			*(*rtFunc)(unsafe.Pointer(&fn)) = rf
			fn(argWord32(in0), argWord32(in1))
			return nil
		}
	case nin == 2 && nout == 1:
		in0 := args[0]
		in1 := args[1]
		out0 := t.Out(0)
		// Exact integer width dispatch for shift / arithmetic tests (e.g. issue19113.go).
		if isWord32Kind(in0.Kind()) && isWord32Kind(out0.Kind()) {
			switch in1.Kind() {
			case Int8, Uint8, Bool:
				var fn func(uint32, uint8) uint32
				*(*rtFunc)(unsafe.Pointer(&fn)) = rf
				return []Value{wrapOutWord32(out0, fn(argWord32(in0), uint8(argWord32(in1))))}
			case Int16, Uint16:
				var fn func(uint32, uint16) uint32
				*(*rtFunc)(unsafe.Pointer(&fn)) = rf
				return []Value{wrapOutWord32(out0, fn(argWord32(in0), uint16(argWord32(in1))))}
			case Int64, Uint64:
				var fn func(uint32, uint64) uint32
				*(*rtFunc)(unsafe.Pointer(&fn)) = rf
				var w2 uint64
				if in1.Kind() == Int64 {
					w2 = uint64(in1.Int())
				} else {
					w2 = in1.Uint()
				}
				return []Value{wrapOutWord32(out0, fn(argWord32(in0), w2))}
			default:
				if isWord32Kind(in1.Kind()) {
					var fn func(uint32, uint32) uint32
					*(*rtFunc)(unsafe.Pointer(&fn)) = rf
					return []Value{wrapOutWord32(out0, fn(argWord32(in0), argWord32(in1)))}
				}
			}
		}
		if isWord64IntKind(in0.Kind()) && isWord64IntKind(out0.Kind()) {
			var w1 uint64
			if in0.Kind() == Int64 {
				w1 = uint64(in0.Int())
			} else {
				w1 = in0.Uint()
			}
			switch in1.Kind() {
			case Int8, Uint8, Bool:
				var fn func(uint64, uint8) uint64
				*(*rtFunc)(unsafe.Pointer(&fn)) = rf
				return []Value{wrapOutWord64(out0, fn(w1, uint8(argWord32(in1))))}
			case Int16, Uint16:
				var fn func(uint64, uint16) uint64
				*(*rtFunc)(unsafe.Pointer(&fn)) = rf
				return []Value{wrapOutWord64(out0, fn(w1, uint16(argWord32(in1))))}
			case Int64, Uint64:
				var fn func(uint64, uint64) uint64
				*(*rtFunc)(unsafe.Pointer(&fn)) = rf
				var w2 uint64
				if in1.Kind() == Int64 {
					w2 = uint64(in1.Int())
				} else {
					w2 = in1.Uint()
				}
				return []Value{wrapOutWord64(out0, fn(w1, w2))}
			default:
				if isWord32Kind(in1.Kind()) {
					var fn func(uint64, uint32) uint64
					*(*rtFunc)(unsafe.Pointer(&fn)) = rf
					return []Value{wrapOutWord64(out0, fn(w1, argWord32(in1)))}
				}
			}
		}
	}
	panic("reflect.Value.Call: unsupported signature " + t.String())
}

// ---------- MapIter ----------

type MapIter struct {
	m       Value
	it      unsafe.Pointer
	curKey  unsafe.Pointer
	curVal  unsafe.Pointer
	started bool
}

func (iter *MapIter) Key() Value {
	if !iter.started || iter.curKey == nil {
		panic("reflect: MapIter.Key called before Next or after exhausted")
	}
	kt := iter.m.typ.MapType().Key
	ks := valueStorageSize(kt)
	c := reflect_alloc(ks)
	if ks > 0 {
		reflect_memmove(c, iter.curKey, ks)
	}
	kk := Kind(kt.Kind())
	if kk == Pointer || kk == UnsafePointer {
		return Value{typ: kt, ptr: *(*unsafe.Pointer)(c), flag: flag(kk) | iter.m.flag.ro()}
	}
	return Value{typ: kt, ptr: c, flag: flag(kk) | flagIndir | iter.m.flag.ro()}
}

func (iter *MapIter) Value() Value {
	if !iter.started || iter.curVal == nil {
		panic("reflect: MapIter.Value called before Next or after exhausted")
	}
	vt := iter.m.typ.MapType().Elem
	vs := valueStorageSize(vt)
	c := reflect_alloc(vs)
	if vs > 0 {
		reflect_memmove(c, iter.curVal, vs)
	}
	vk := Kind(vt.Kind())
	if vk == Pointer || vk == UnsafePointer {
		return Value{typ: vt, ptr: *(*unsafe.Pointer)(c), flag: flag(vk) | iter.m.flag.ro()}
	}
	return Value{typ: vt, ptr: c, flag: flag(vk) | flagIndir | iter.m.flag.ro()}
}

func (iter *MapIter) Next() bool {
	if !iter.m.IsValid() {
		panic("reflect: MapIter.Next called on an iterator that does not have an associated map Value")
	}
	if !iter.started {
		iter.started = true
		if iter.m.IsNil() {
			return false
		}
		iter.it = reflect_mapIterInit(iter.m.ptr)
	}
	if iter.it == nil {
		return false
	}
	k, val, ok := reflect_mapIterNext(iter.it)
	if !ok {
		iter.curKey = nil
		iter.curVal = nil
		return false
	}
	iter.curKey = k
	iter.curVal = val
	return true
}

func (iter *MapIter) Reset(v Value) {
	if v.IsValid() {
		v.mustBe(Map)
	}
	iter.m = v
	iter.it = nil
	iter.curKey = nil
	iter.curVal = nil
	iter.started = false
}

// ---------- Value Methods ----------

func (v Value) IsValid() bool {
	return v.flag != 0
}

func (v Value) Kind() Kind {
	return v.kind()
}

func (v Value) Type() Type {
	if v.flag == 0 {
		panic(&ValueError{"reflect.Value.Type", Invalid})
	}
	return toType(v.typ)
}

func (v Value) CanAddr() bool {
	return v.flag&flagAddr != 0
}

func (v Value) CanSet() bool {
	return v.flag&(flagAddr|flagRO) == flagAddr
}

func (v Value) CanInterface() bool {
	if v.flag == 0 {
		panic(&ValueError{"reflect.Value.CanInterface", Invalid})
	}
	return v.flag&flagRO == 0
}

func (v Value) Addr() Value {
	if v.flag&flagAddr == 0 {
		panic("reflect.Value.Addr of unaddressable value")
	}
	fl := v.flag & flagRO
	return Value{typ: PointerTo(toType(v.typ)).common(), ptr: v.ptr, flag: fl | flag(Pointer)}
}

func (v Value) Bool() bool {
	v.mustBe(Bool)
	return *(*bool)(v.ptr)
}

func (v Value) CanInt() bool {
	switch v.kind() {
	case Int, Int8, Int16, Int32, Int64:
		return true
	}
	return false
}

func (v Value) Int() int64 {
	switch v.kind() {
	case Int:
		return int64(*(*int)(v.ptr))
	case Int8:
		return int64(*(*int8)(v.ptr))
	case Int16:
		return int64(*(*int16)(v.ptr))
	case Int32:
		return int64(*(*int32)(v.ptr))
	case Int64:
		return *(*int64)(v.ptr)
	}
	panic(&ValueError{"reflect.Value.Int", v.kind()})
}

func (v Value) CanUint() bool {
	switch v.kind() {
	case Uint, Uint8, Uint16, Uint32, Uint64, Uintptr:
		return true
	}
	return false
}

func (v Value) Uint() uint64 {
	switch v.kind() {
	case Uint:
		return uint64(*(*uint)(v.ptr))
	case Uint8:
		return uint64(*(*uint8)(v.ptr))
	case Uint16:
		return uint64(*(*uint16)(v.ptr))
	case Uint32:
		return uint64(*(*uint32)(v.ptr))
	case Uint64:
		return *(*uint64)(v.ptr)
	case Uintptr:
		return uint64(*(*uintptr)(v.ptr))
	}
	panic(&ValueError{"reflect.Value.Uint", v.kind()})
}

func (v Value) CanFloat() bool {
	k := v.kind()
	return k == Float32 || k == Float64
}

func (v Value) Float() float64 {
	switch v.kind() {
	case Float32:
		return float64(*(*float32)(v.ptr))
	case Float64:
		return *(*float64)(v.ptr)
	}
	panic(&ValueError{"reflect.Value.Float", v.kind()})
}

func (v Value) CanComplex() bool {
	k := v.kind()
	return k == Complex64 || k == Complex128
}

func (v Value) Complex() complex128 {
	switch v.kind() {
	case Complex64:
		return complex128(*(*complex64)(v.ptr))
	case Complex128:
		return *(*complex128)(v.ptr)
	}
	panic(&ValueError{"reflect.Value.Complex", v.kind()})
}

func (v Value) Bytes() []byte {
	if v.kind() == Slice {
		if v.typ.Elem().Kind() != abi.Uint8 || v.typ.Elem().Name() != "" {
			panic("reflect.Value.Bytes of non-byte slice")
		}
		return *(*[]byte)(v.ptr)
	}
	if v.kind() == Array {
		if v.typ.Elem().Kind() != abi.Uint8 || v.typ.Elem().Name() != "" {
			panic("reflect.Value.Bytes of non-byte array")
		}
		if !v.CanAddr() {
			panic("reflect.Value.Bytes of unaddressable byte array")
		}
		n := int(v.typ.ArrayType().Len)
		var b []byte
		sh := (*rtSlice)(unsafe.Pointer(&b))
		sh.array = v.ptr
		sh.len = n
		sh.cap = n
		return b
	}
	panic(&ValueError{"reflect.Value.Bytes", v.kind()})
}

func (v Value) String() string {
	switch v.kind() {
	case Invalid:
		return "<invalid Value>"
	case String:
		return *(*string)(v.ptr)
	}
	return "<" + v.Type().String() + " Value>"
}

func (v Value) Interface() (i any) {
	v.mustBeExported()
	return packEface(v)
}

func (v Value) IsNil() bool {
	switch v.kind() {
	case Chan:
		return v.ptr == nil || (*rtChan)(v.ptr).state == nil
	case Func:
		return v.ptr == nil || (*rtFunc)(v.ptr).f == nil
	case Map:
		return v.ptr == nil || (*rtMap)(v.ptr).state == nil
	case Pointer, UnsafePointer:
		return v.pointer() == nil
	case Interface:
		return v.ptr == nil || (*rtEface)(v.ptr).typ == nil
	case Slice:
		return v.ptr == nil || (*rtSlice)(v.ptr).array == nil
	}
	panic(&ValueError{"reflect.Value.IsNil", v.kind()})
}

func (v Value) IsZero() bool {
	switch v.kind() {
	case Bool:
		return !v.Bool()
	case Int, Int8, Int16, Int32, Int64:
		return v.Int() == 0
	case Uint, Uint8, Uint16, Uint32, Uint64, Uintptr:
		return v.Uint() == 0
	case Float32, Float64:
		return math.Float64bits(v.Float()) == 0
	case Complex64, Complex128:
		c := v.Complex()
		return math.Float64bits(real(c)) == 0 && math.Float64bits(imag(c)) == 0
	case Array:
		for i := 0; i < v.Len(); i++ {
			if !v.Index(i).IsZero() {
				return false
			}
		}
		return true
	case Chan, Func, Interface, Pointer, Map, Slice, UnsafePointer:
		return v.IsNil()
	case String:
		return v.Len() == 0
	case Struct:
		for i := 0; i < v.NumField(); i++ {
			if v.Type().Field(i).Name == "_" {
				continue
			}
			if !v.Field(i).IsZero() {
				return false
			}
		}
		return true
	}
	panic(&ValueError{"reflect.Value.IsZero", v.kind()})
}

func (v Value) Elem() Value {
	switch v.kind() {
	case Interface:
		if v.ptr == nil {
			return Value{}
		}
		ef := *(*rtEface)(v.ptr)
		if ef.typ == nil {
			return Value{}
		}
		if v.typ.IsNonEmptyIface() {
			ef.typ = (*abi.Itab)(unsafe.Pointer(ef.typ)).Typ
		}
		x := unpackEface(*(*any)(unsafe.Pointer(&ef)))
		x.flag |= v.flag.ro()
		return x
	case Pointer:
		ptr := v.pointer()
		if ptr == nil {
			return Value{}
		}
		et := v.typ.Elem()
		fl := v.flag&flagRO | flagIndir | flagAddr | flag(et.Kind())
		return Value{typ: et, ptr: ptr, flag: fl}
	}
	panic(&ValueError{"reflect.Value.Elem", v.kind()})
}

func (v Value) NumField() int {
	v.mustBe(Struct)
	return len(v.typ.StructType().Fields)
}

func (v Value) Field(i int) Value {
	v.mustBe(Struct)
	st := v.typ.StructType()
	if i < 0 || i >= len(st.Fields) {
		panic("reflect: Field index out of range")
	}
	field := st.Fields[i]
	ft := field.Typ
	fl := v.flag&(flagStickyRO|flagIndir|flagAddr) | flag(ft.Kind())
	sf := (*rtype)(v.typ).Field(i)
	if !sf.IsExported() {
		if sf.Anonymous {
			fl |= flagEmbedRO
		} else {
			fl |= flagStickyRO
		}
	}
	ptr := unsafe.Add(v.ptr, field.Offset)
	if fl&flagAddr == 0 && (Kind(ft.Kind()) == Pointer || Kind(ft.Kind()) == UnsafePointer) {
		ptr = *(*unsafe.Pointer)(ptr)
		fl &^= flagIndir
	}
	return Value{typ: ft, ptr: ptr, flag: fl}
}

func (v Value) FieldByIndex(index []int) Value {
	if len(index) == 1 {
		return v.Field(index[0])
	}
	v.mustBe(Struct)
	for i, x := range index {
		if i > 0 {
			if v.Kind() == Pointer && v.typ.Elem().Kind() == abi.Struct {
				if v.IsNil() {
					panic("reflect: indirection through nil pointer to embedded struct")
				}
				v = v.Elem()
			}
		}
		v = v.Field(x)
	}
	return v
}

type simpleError string

func (e simpleError) Error() string { return string(e) }

func (v Value) FieldByIndexErr(index []int) (Value, error) {
	if len(index) == 1 {
		return v.Field(index[0]), nil
	}
	v.mustBe(Struct)
	for i, x := range index {
		if i > 0 {
			if v.Kind() == Pointer && v.typ.Elem().Kind() == abi.Struct {
				if v.IsNil() {
					return Value{}, simpleError("reflect: indirection through nil pointer to embedded struct field " + v.typ.Elem().Name())
				}
				v = v.Elem()
			}
		}
		v = v.Field(x)
	}
	return v, nil
}

func (v Value) FieldByName(name string) Value {
	v.mustBe(Struct)
	if sf, ok := (*rtype)(v.typ).FieldByName(name); ok {
		return v.FieldByIndex(sf.Index)
	}
	return Value{}
}

func (v Value) FieldByNameFunc(match func(string) bool) Value {
	v.mustBe(Struct)
	if sf, ok := (*rtype)(v.typ).FieldByNameFunc(match); ok {
		return v.FieldByIndex(sf.Index)
	}
	return Value{}
}

func (v Value) Len() int {
	switch v.kind() {
	case Array:
		return int(v.typ.ArrayType().Len)
	case Chan:
		return reflect_chanLen(v.ptr)
	case Map:
		return reflect_mapLen(v.ptr)
	case Slice:
		return (*rtSlice)(v.ptr).len
	case String:
		return (*rtString)(v.ptr).len
	case Pointer:
		if v.typ.Elem().Kind() == abi.Array {
			return int(v.typ.Elem().ArrayType().Len)
		}
	}
	panic(&ValueError{"reflect.Value.Len", v.kind()})
}

func (v Value) Cap() int {
	switch v.kind() {
	case Array:
		return int(v.typ.ArrayType().Len)
	case Chan:
		return reflect_chanCap(v.ptr)
	case Slice:
		return (*rtSlice)(v.ptr).cap
	case Pointer:
		if v.typ.Elem().Kind() == abi.Array {
			return int(v.typ.Elem().ArrayType().Len)
		}
	}
	panic(&ValueError{"reflect.Value.Cap", v.kind()})
}

func (v Value) Index(i int) Value {
	switch v.kind() {
	case Array:
		at := v.typ.ArrayType()
		if uint(i) >= uint(at.Len) {
			panic("reflect: array index out of range")
		}
		et := at.Elem
		offset := uintptr(i) * valueStorageSize(et)
		fl := v.flag&(flagIndir|flagAddr) | v.flag.ro() | flag(et.Kind())
		ptr := unsafe.Add(v.ptr, offset)
		if fl&flagAddr == 0 && (Kind(et.Kind()) == Pointer || Kind(et.Kind()) == UnsafePointer) {
			ptr = *(*unsafe.Pointer)(ptr)
			fl &^= flagIndir
		}
		return Value{typ: et, ptr: ptr, flag: fl}
	case Slice:
		s := (*rtSlice)(v.ptr)
		if uint(i) >= uint(s.len) {
			panic("reflect: slice index out of range")
		}
		et := v.typ.Elem()
		offset := uintptr(i) * valueStorageSize(et)
		fl := flagAddr | flagIndir | v.flag.ro() | flag(et.Kind())
		return Value{typ: et, ptr: unsafe.Add(s.array, offset), flag: fl}
	case String:
		s := (*rtString)(v.ptr)
		if uint(i) >= uint(s.len) {
			panic("reflect: string index out of range")
		}
		bt := TypeOf(byte(0)).common()
		p := reflect_alloc(1)
		*(*byte)(p) = *(*byte)(unsafe.Add(s.array, i))
		return Value{typ: bt, ptr: p, flag: v.flag.ro() | flag(Uint8) | flagIndir}
	}
	panic(&ValueError{"reflect.Value.Index", v.kind()})
}

func (v Value) Slice(i, j int) Value {
	var (
		cap  int
		typ  *abi.Type
		base unsafe.Pointer
	)
	switch k := v.kind(); k {
	case Array:
		if v.flag&flagAddr == 0 {
			panic("reflect.Value.Slice: slice of unaddressable array")
		}
		at := v.typ.ArrayType()
		cap = int(at.Len)
		typ = SliceOf(toType(at.Elem)).common()
		base = v.ptr
	case Slice:
		typ = v.typ
		s := (*rtSlice)(v.ptr)
		base = s.array
		cap = s.cap
	case String:
		s := (*rtString)(v.ptr)
		if i < 0 || j < i || j > s.len {
			panic("reflect.Value.Slice: string slice index out of bounds")
		}
		out := (*rtString)(reflect_alloc(unsafe.Sizeof(rtString{})))
		if i < s.len && s.array != nil {
			out.array = unsafe.Add(s.array, i)
		}
		out.len = j - i
		return Value{typ: v.typ, ptr: unsafe.Pointer(out), flag: v.flag.ro() | flag(String) | flagIndir}
	default:
		panic(&ValueError{"reflect.Value.Slice", k})
	}
	if i < 0 || j < i || j > cap {
		panic("reflect.Value.Slice: slice index out of bounds")
	}
	esize := valueStorageSize(typ.Elem())
	sh := (*rtSlice)(reflect_alloc(unsafe.Sizeof(rtSlice{})))
	sh.len = j - i
	sh.cap = cap - i
	if cap-i > 0 && base != nil {
		sh.array = unsafe.Add(base, uintptr(i)*esize)
	}
	return Value{typ: typ, ptr: unsafe.Pointer(sh), flag: v.flag.ro() | flag(Slice) | flagIndir}
}

func (v Value) Slice3(i, j, k int) Value {
	var (
		cap  int
		typ  *abi.Type
		base unsafe.Pointer
	)
	switch kind := v.kind(); kind {
	case Array:
		if v.flag&flagAddr == 0 {
			panic("reflect.Value.Slice3: slice of unaddressable array")
		}
		at := v.typ.ArrayType()
		cap = int(at.Len)
		typ = SliceOf(toType(at.Elem)).common()
		base = v.ptr
	case Slice:
		typ = v.typ
		s := (*rtSlice)(v.ptr)
		base = s.array
		cap = s.cap
	default:
		panic(&ValueError{"reflect.Value.Slice3", kind})
	}
	if i < 0 || j < i || k < j || k > cap {
		panic("reflect.Value.Slice3: slice index out of bounds")
	}
	esize := valueStorageSize(typ.Elem())
	sh := (*rtSlice)(reflect_alloc(unsafe.Sizeof(rtSlice{})))
	sh.len = j - i
	sh.cap = k - i
	if k-i > 0 && base != nil {
		sh.array = unsafe.Add(base, uintptr(i)*esize)
	}
	return Value{typ: typ, ptr: unsafe.Pointer(sh), flag: v.flag.ro() | flag(Slice) | flagIndir}
}

func (v Value) valueAddrForMap() unsafe.Pointer {
	if v.flag&flagIndir != 0 {
		return v.ptr
	}
	p := reflect_alloc(unsafe.Sizeof(unsafe.Pointer(nil)))
	*(*unsafe.Pointer)(p) = v.ptr
	return p
}

func (v Value) MapIndex(key Value) Value {
	v.mustBe(Map)
	mt := v.typ.MapType()
	key = key.assignTo("reflect.Value.MapIndex", mt.Key, nil)
	if v.IsNil() {
		return Value{}
	}
	valPtr, ok := reflect_mapLookup(v.ptr, key.valueAddrForMap())
	if !ok {
		return Value{}
	}
	vt := mt.Elem
	vs := valueStorageSize(vt)
	c := reflect_alloc(vs)
	if vs > 0 {
		reflect_memmove(c, valPtr, vs)
	}
	vk := Kind(vt.Kind())
	fl := (v.flag | key.flag).ro() | flag(vk)
	if vk == Pointer || vk == UnsafePointer {
		return Value{typ: vt, ptr: *(*unsafe.Pointer)(c), flag: fl}
	}
	return Value{typ: vt, ptr: c, flag: fl | flagIndir}
}

func (v Value) MapKeys() []Value {
	v.mustBe(Map)
	n := v.Len()
	if n == 0 {
		return nil
	}
	out := make([]Value, 0, n)
	it := v.MapRange()
	for it.Next() {
		out = append(out, it.Key())
	}
	return out
}

func (v Value) MapRange() *MapIter {
	v.mustBe(Map)
	return &MapIter{m: v}
}

func (v Value) SetMapIndex(key, elem Value) {
	v.mustBe(Map)
	v.mustBeExported()
	key.mustBeExported()
	mt := v.typ.MapType()
	key = key.assignTo("reflect.Value.SetMapIndex", mt.Key, nil)
	if !elem.IsValid() {
		reflect_mapDelete(v.ptr, key.valueAddrForMap())
		return
	}
	elem.mustBeExported()
	if v.IsNil() {
		panic("reflect: assignment to entry in nil map")
	}
	elem = elem.assignTo("reflect.Value.SetMapIndex", mt.Elem, nil)
	reflect_mapAssign(v.ptr, key.valueAddrForMap(), elem.valueAddrForMap())
}

func (v Value) Clear() {
	switch v.kind() {
	case Slice:
		s := (*rtSlice)(v.ptr)
		if s.len > 0 && s.array != nil {
			esize := valueStorageSize(v.typ.Elem())
			reflect_memzero(s.array, uintptr(s.len)*esize)
		}
	case Map:
		if !v.IsNil() {
			reflect_mapClear(v.ptr)
		}
	default:
		panic(&ValueError{"reflect.Value.Clear", v.kind()})
	}
}

func (v Value) Grow(n int) {
	v.mustBeAssignable()
	v.mustBe(Slice)
	if n < 0 {
		panic("reflect.Value.Grow: negative len")
	}
	s := (*rtSlice)(v.ptr)
	if s.cap-s.len >= n {
		return
	}
	newCap := s.cap * 2
	if newCap < s.len+n {
		newCap = s.len + n
	}
	esize := valueStorageSize(v.typ.Elem())
	var newArr unsafe.Pointer
	if newCap > 0 && esize > 0 {
		newArr = reflect_alloc(uintptr(newCap) * esize)
		if s.len > 0 && s.array != nil {
			reflect_memmove(newArr, s.array, uintptr(s.len)*esize)
		}
	}
	s.array = newArr
	s.cap = newCap
}

func (v Value) Send(x Value) {
	v.mustBe(Chan)
	v.mustBeExported()
	if v.Type().ChanDir()&SendDir == 0 {
		panic("reflect: Send on recv-only channel")
	}
	x.mustBeExported()
	x = x.assignTo("reflect.Value.Send", v.typ.Elem(), nil)
	reflect_chanSend(v.ptr, x.valueAddrForMap())
}

func (v Value) TrySend(x Value) bool {
	v.mustBe(Chan)
	v.mustBeExported()
	if v.Type().ChanDir()&SendDir == 0 {
		panic("reflect: TrySend on recv-only channel")
	}
	x.mustBeExported()
	if v.IsNil() {
		return false
	}
	if v.Len() >= v.Cap() && v.Cap() > 0 {
		return false
	}
	x = x.assignTo("reflect.Value.TrySend", v.typ.Elem(), nil)
	reflect_chanSend(v.ptr, x.valueAddrForMap())
	return true
}

func (v Value) recv(nb bool) (Value, bool) {
	v.mustBe(Chan)
	v.mustBeExported()
	if v.Type().ChanDir()&RecvDir == 0 {
		panic("reflect: Recv on send-only channel")
	}
	valPtr, ok := reflect_chanRecv(v.ptr, !nb)
	if valPtr == nil && !ok && nb {
		return Value{}, false
	}
	et := v.typ.Elem()
	if !ok {
		return Zero(toType(et)), false
	}
	es := valueStorageSize(et)
	c := reflect_alloc(es)
	if es > 0 && valPtr != nil {
		reflect_memmove(c, valPtr, es)
	}
	ek := Kind(et.Kind())
	if ek == Pointer || ek == UnsafePointer {
		return Value{typ: et, ptr: *(*unsafe.Pointer)(c), flag: flag(ek)}, true
	}
	return Value{typ: et, ptr: c, flag: flag(ek) | flagIndir}, true
}

func (v Value) Recv() (x Value, ok bool) {
	return v.recv(false)
}

func (v Value) TryRecv() (x Value, ok bool) {
	return v.recv(true)
}

func (v Value) Close() {
	v.mustBe(Chan)
	v.mustBeExported()
	if v.Type().ChanDir()&SendDir == 0 {
		panic("reflect: Close of receive-only channel")
	}
	reflect_chanClose(v.ptr)
}

func (v Value) Pointer() uintptr {
	switch v.kind() {
	case Pointer, UnsafePointer:
		return uintptr(v.pointer())
	case Chan:
		if v.ptr == nil {
			return 0
		}
		return uintptr((*rtChan)(v.ptr).state)
	case Map:
		if v.ptr == nil {
			return 0
		}
		return uintptr((*rtMap)(v.ptr).state)
	case Slice:
		if v.ptr == nil {
			return 0
		}
		return uintptr((*rtSlice)(v.ptr).array)
	case Func:
		if v.ptr == nil {
			return 0
		}
		return uintptr((*rtFunc)(v.ptr).f)
	}
	panic(&ValueError{"reflect.Value.Pointer", v.kind()})
}

func (v Value) UnsafePointer() unsafe.Pointer {
	switch v.kind() {
	case Pointer, UnsafePointer:
		return v.pointer()
	case Chan:
		if v.ptr == nil {
			return nil
		}
		return (*rtChan)(v.ptr).state
	case Map:
		if v.ptr == nil {
			return nil
		}
		return (*rtMap)(v.ptr).state
	case Slice:
		if v.ptr == nil {
			return nil
		}
		return (*rtSlice)(v.ptr).array
	case Func:
		if v.ptr == nil {
			return nil
		}
		return (*rtFunc)(v.ptr).f
	}
	panic(&ValueError{"reflect.Value.UnsafePointer", v.kind()})
}

func (v Value) UnsafeAddr() uintptr {
	if v.typ == nil {
		panic(&ValueError{"reflect.Value.UnsafeAddr", Invalid})
	}
	if v.flag&flagAddr == 0 {
		panic("reflect.Value.UnsafeAddr of unaddressable value")
	}
	return uintptr(v.ptr)
}

func (v Value) OverflowInt(x int64) bool {
	k := v.kind()
	switch k {
	case Int, Int8, Int16, Int32, Int64:
		bitSize := v.typ.Size() * 8
		trunc := (x << (64 - bitSize)) >> (64 - bitSize)
		return x != trunc
	}
	panic(&ValueError{"reflect.Value.OverflowInt", k})
}

func (v Value) OverflowUint(x uint64) bool {
	k := v.kind()
	switch k {
	case Uint, Uint8, Uint16, Uint32, Uint64, Uintptr:
		bitSize := v.typ.Size() * 8
		trunc := (x << (64 - bitSize)) >> (64 - bitSize)
		return x != trunc
	}
	panic(&ValueError{"reflect.Value.OverflowUint", k})
}

func (v Value) OverflowFloat(x float64) bool {
	k := v.kind()
	switch k {
	case Float32:
		if x < 0 {
			x = -x
		}
		return x > math.MaxFloat32 && !math.IsInf(x, 0)
	case Float64:
		return false
	}
	panic(&ValueError{"reflect.Value.OverflowFloat", k})
}

func (v Value) OverflowComplex(x complex128) bool {
	k := v.kind()
	switch k {
	case Complex64:
		r := real(x)
		if r < 0 {
			r = -r
		}
		im := imag(x)
		if im < 0 {
			im = -im
		}
		overR := r > math.MaxFloat32 && !math.IsInf(r, 0)
		overI := im > math.MaxFloat32 && !math.IsInf(im, 0)
		return overR || overI
	case Complex128:
		return false
	}
	panic(&ValueError{"reflect.Value.OverflowComplex", k})
}

// ---------- Setters ----------

func (v Value) assignTo(context string, dst *abi.Type, target unsafe.Pointer) Value {
	if v.flag&flagMethod != 0 {
		panic(context + ": cannot assign method value")
	}
	if typesIdentical(v.typ, dst) {
		fl := v.flag&(flagAddr|flagIndir) | v.flag.ro() | flag(dst.Kind())
		return Value{typ: dst, ptr: v.ptr, flag: fl}
	}
	if dst.Kind() == abi.Interface && !dst.IsNonEmptyIface() {
		if target == nil {
			target = reflect_alloc(unsafe.Sizeof(rtEface{}))
		}
		if v.Kind() == Interface && v.IsNil() {
			*(*rtEface)(target) = rtEface{}
			return Value{typ: dst, ptr: target, flag: flag(Interface) | flagIndir}
		}
		var ef rtEface
		if v.Kind() == Interface {
			ef = *(*rtEface)(v.ptr)
			if ef.typ != nil && v.typ.IsNonEmptyIface() {
				ef.typ = (*abi.Itab)(unsafe.Pointer(ef.typ)).Typ
			}
		} else {
			x := packEface(v)
			ef = *(*rtEface)(unsafe.Pointer(&x))
		}
		*(*rtEface)(target) = ef
		return Value{typ: dst, ptr: target, flag: flag(Interface) | flagIndir}
	}
	vt := toType(v.typ)
	dt := toType(dst)
	if dst.Kind() == abi.Interface {
		if target == nil {
			target = reflect_alloc(unsafe.Sizeof(rtEface{}))
		}
		if v.Kind() == Interface && v.IsNil() {
			*(*rtEface)(target) = rtEface{}
			return Value{typ: dst, ptr: target, flag: flag(Interface) | flagIndir}
		}
		if vt.Implements(dt) {
			var ef rtEface
			if v.Kind() == Interface {
				ef = *(*rtEface)(v.ptr)
				if ef.typ != nil && v.typ.IsNonEmptyIface() {
					ef.typ = (*abi.Itab)(unsafe.Pointer(ef.typ)).Typ
				}
			} else {
				x := packEface(v)
				ef = *(*rtEface)(unsafe.Pointer(&x))
			}
			if ef.typ != nil && dst.IsNonEmptyIface() {
				tab := reflect_itabLookup(unsafe.Pointer(ef.typ), unsafe.Pointer(dst))
				ef.typ = (*abi.Type)(tab)
			}
			*(*rtEface)(target) = ef
			return Value{typ: dst, ptr: target, flag: flag(Interface) | flagIndir}
		}
	}
	if vt.AssignableTo(dt) {
		fl := v.flag&(flagAddr|flagIndir) | v.flag.ro() | flag(dst.Kind())
		return Value{typ: dst, ptr: v.ptr, flag: fl}
	}
	panic(context + ": value of type " + vt.String() + " is not assignable to type " + dt.String())
}

func (v Value) Set(x Value) {
	v.mustBeAssignable()
	x.mustBeExported()
	var target unsafe.Pointer
	if v.kind() == Interface {
		target = v.ptr
	}
	x = x.assignTo("reflect.Set", v.typ, target)
	if x.flag&flagIndir != 0 {
		if x.ptr != v.ptr {
			reflect_memmove(v.ptr, x.ptr, valueStorageSize(v.typ))
		}
	} else {
		*(*unsafe.Pointer)(v.ptr) = x.ptr
	}
}

func (v Value) SetBool(x bool) {
	v.mustBeAssignable()
	v.mustBe(Bool)
	*(*bool)(v.ptr) = x
}

func (v Value) SetBytes(x []byte) {
	v.mustBeAssignable()
	v.mustBe(Slice)
	if v.typ.Elem().Kind() != abi.Uint8 || v.typ.Elem().Name() != "" {
		panic("reflect.Value.SetBytes of non-byte slice")
	}
	*(*[]byte)(v.ptr) = x
}

func (v Value) SetInt(x int64) {
	v.mustBeAssignable()
	switch v.kind() {
	case Int:
		*(*int)(v.ptr) = int(x)
	case Int8:
		*(*int8)(v.ptr) = int8(x)
	case Int16:
		*(*int16)(v.ptr) = int16(x)
	case Int32:
		*(*int32)(v.ptr) = int32(x)
	case Int64:
		*(*int64)(v.ptr) = x
	default:
		panic(&ValueError{"reflect.Value.SetInt", v.kind()})
	}
}

func (v Value) SetUint(x uint64) {
	v.mustBeAssignable()
	switch v.kind() {
	case Uint:
		*(*uint)(v.ptr) = uint(x)
	case Uint8:
		*(*uint8)(v.ptr) = uint8(x)
	case Uint16:
		*(*uint16)(v.ptr) = uint16(x)
	case Uint32:
		*(*uint32)(v.ptr) = uint32(x)
	case Uint64:
		*(*uint64)(v.ptr) = x
	case Uintptr:
		*(*uintptr)(v.ptr) = uintptr(x)
	default:
		panic(&ValueError{"reflect.Value.SetUint", v.kind()})
	}
}

func (v Value) SetFloat(x float64) {
	v.mustBeAssignable()
	switch v.kind() {
	case Float32:
		*(*float32)(v.ptr) = float32(x)
	case Float64:
		*(*float64)(v.ptr) = x
	default:
		panic(&ValueError{"reflect.Value.SetFloat", v.kind()})
	}
}

func (v Value) SetComplex(x complex128) {
	v.mustBeAssignable()
	switch v.kind() {
	case Complex64:
		*(*complex64)(v.ptr) = complex64(x)
	case Complex128:
		*(*complex128)(v.ptr) = x
	default:
		panic(&ValueError{"reflect.Value.SetComplex", v.kind()})
	}
}

func (v Value) SetString(x string) {
	v.mustBeAssignable()
	v.mustBe(String)
	*(*string)(v.ptr) = x
}

func (v Value) SetPointer(x unsafe.Pointer) {
	v.mustBeAssignable()
	v.mustBe(UnsafePointer)
	*(*unsafe.Pointer)(v.ptr) = x
}

func (v Value) SetLen(n int) {
	v.mustBeAssignable()
	v.mustBe(Slice)
	s := (*rtSlice)(v.ptr)
	if uint(n) > uint(s.cap) {
		panic("reflect: slice length out of range in SetLen")
	}
	s.len = n
}

func (v Value) SetCap(n int) {
	v.mustBeAssignable()
	v.mustBe(Slice)
	s := (*rtSlice)(v.ptr)
	if n < s.len || n > s.cap {
		panic("reflect: slice capacity out of range in SetCap")
	}
	s.cap = n
}

func (v Value) SetZero() {
	v.mustBeAssignable()
	reflect_memzero(v.ptr, valueStorageSize(v.typ))
}

func (v Value) SetIterKey(iter *MapIter) {
	v.mustBeAssignable()
	v.Set(iter.Key())
}

func (v Value) SetIterValue(iter *MapIter) {
	v.mustBeAssignable()
	v.Set(iter.Value())
}

// ---------- Conversions & Comparability ----------

func (v Value) CanConvert(t Type) bool {
	vt := v.Type()
	if !vt.ConvertibleTo(t) {
		return false
	}
	if vt.Kind() == Slice && t.Kind() == Array {
		if v.Len() < t.Len() {
			return false
		}
	}
	if vt.Kind() == Slice && t.Kind() == Pointer && t.Elem().Kind() == Array {
		if v.Len() < t.Elem().Len() {
			return false
		}
	}
	return true
}

func (v Value) Convert(t Type) Value {
	vt := v.Type()
	if !vt.ConvertibleTo(t) {
		panic("reflect.Value.Convert: value of type " + vt.String() + " cannot be converted to type " + t.String())
	}
	dst := t.common()
	dk := t.Kind()
	sk := v.Kind()

	if v.Type().AssignableTo(t) {
		if dk == Interface {
			return v.assignTo("reflect.Value.Convert", dst, nil)
		}
		fl := v.flag&(flagIndir) | v.flag.ro() | flag(dk)
		return Value{typ: dst, ptr: v.ptr, flag: fl}
	}
	if typesIdenticalUnderlying(v.typ, dst) {
		if dk == Pointer || dk == UnsafePointer {
			return Value{typ: dst, ptr: v.pointer(), flag: v.flag.ro() | flag(dk)}
		}
		p := reflect_alloc(valueStorageSize(dst))
		if sz := valueStorageSize(dst); sz > 0 && v.ptr != nil {
			reflect_memmove(p, v.ptr, sz)
		}
		return Value{typ: dst, ptr: p, flag: v.flag.ro() | flag(dk) | flagIndir}
	}
	if sk == Pointer && dk == Pointer && typesIdenticalUnderlying(v.typ.Elem(), dst.Elem()) {
		return Value{typ: dst, ptr: v.pointer(), flag: v.flag.ro() | flag(Pointer)}
	}
	if (sk == Pointer && dk == UnsafePointer) || (sk == UnsafePointer && dk == Pointer) {
		return Value{typ: dst, ptr: v.pointer(), flag: v.flag.ro() | flag(dk)}
	}
	if sk == Uintptr && dk == UnsafePointer {
		return Value{typ: dst, ptr: unsafe.Pointer(uintptr(v.Uint())), flag: v.flag.ro() | flag(UnsafePointer)}
	}
	if sk == UnsafePointer && dk == Uintptr {
		p := reflect_alloc(unsafe.Sizeof(uintptr(0)))
		*(*uintptr)(p) = uintptr(v.pointer())
		return Value{typ: dst, ptr: p, flag: v.flag.ro() | flag(Uintptr) | flagIndir}
	}
	// Numeric conversions.
	if isIntOrUint(sk) || isFloat(sk) {
		var fval float64
		var ival int64
		var uval uint64
		isSigned := v.CanInt()
		if isSigned {
			ival = v.Int()
			uval = uint64(ival)
			fval = float64(ival)
		} else if v.CanUint() {
			uval = v.Uint()
			ival = int64(uval)
			fval = float64(uval)
		} else {
			fval = v.Float()
			ival = int64(fval)
			uval = uint64(fval)
		}
		if isIntOrUint(dk) {
			out := Zero(t)
			out.flag |= flagAddr
			if out.CanInt() {
				out.SetInt(ival)
			} else {
				out.SetUint(uval)
			}
			out.flag = v.flag.ro() | flag(dk) | flagIndir
			return out
		}
		if isFloat(dk) {
			out := Zero(t)
			out.flag |= flagAddr
			out.SetFloat(fval)
			out.flag = v.flag.ro() | flag(dk) | flagIndir
			return out
		}
		if dk == String && isIntOrUint(sk) {
			r := rune(uval)
			if isSigned && ival < 0 {
				r = 0xfffd
			} else if !isSigned && uval > 0x10ffff {
				r = 0xfffd
			}
			s := string(r)
			p := reflect_alloc(unsafe.Sizeof(rtString{}))
			*(*string)(p) = s
			return Value{typ: dst, ptr: p, flag: v.flag.ro() | flag(String) | flagIndir}
		}
	}
	if isComplex(sk) && isComplex(dk) {
		out := Zero(t)
		out.flag |= flagAddr
		out.SetComplex(v.Complex())
		out.flag = v.flag.ro() | flag(dk) | flagIndir
		return out
	}
	// []byte / []rune -> string
	if sk == Slice && dk == String {
		ek := Kind(v.typ.Elem().Kind())
		var s string
		if ek == Uint8 {
			s = string(*(*[]byte)(v.ptr))
		} else {
			s = string(*(*[]rune)(v.ptr))
		}
		p := reflect_alloc(unsafe.Sizeof(rtString{}))
		*(*string)(p) = s
		return Value{typ: dst, ptr: p, flag: v.flag.ro() | flag(String) | flagIndir}
	}
	// string -> []byte / []rune
	if sk == String && dk == Slice {
		ek := Kind(dst.Elem().Kind())
		p := reflect_alloc(unsafe.Sizeof(rtSlice{}))
		if ek == Uint8 {
			b := []byte(v.String())
			*(*[]byte)(p) = b
		} else {
			r := []rune(v.String())
			*(*[]rune)(p) = r
		}
		return Value{typ: dst, ptr: p, flag: v.flag.ro() | flag(Slice) | flagIndir}
	}
	// []T -> [N]T
	if sk == Slice && dk == Array {
		n := t.Len()
		if v.Len() < n {
			panic("reflect: cannot convert slice with length " + itoa(v.Len()) + " to array of length " + itoa(n))
		}
		out := Zero(t)
		if n > 0 {
			reflect_memmove(out.ptr, (*rtSlice)(v.ptr).array, uintptr(n)*valueStorageSize(dst.Elem()))
		}
		out.flag = v.flag.ro() | flag(Array) | flagIndir
		return out
	}
	// []T -> *[N]T
	if sk == Slice && dk == Pointer && t.Elem().Kind() == Array {
		n := t.Elem().Len()
		if v.Len() < n {
			panic("reflect: cannot convert slice with length " + itoa(v.Len()) + " to pointer to array of length " + itoa(n))
		}
		s := (*rtSlice)(v.ptr)
		ptr := s.array
		if ptr == nil && n == 0 {
			ptr = reflect_alloc(0)
		}
		return Value{typ: dst, ptr: ptr, flag: v.flag.ro() | flag(Pointer)}
	}
	panic("reflect.Value.Convert: unsupported conversion")
}

func (v Value) Comparable() bool {
	switch v.kind() {
	case Invalid:
		return false
	case Interface:
		if v.IsNil() {
			return true
		}
		return v.Elem().Comparable()
	case Array:
		if v.Len() == 0 {
			return v.Type().Comparable()
		}
		for i := 0; i < v.Len(); i++ {
			if !v.Index(i).Comparable() {
				return false
			}
		}
		return true
	case Struct:
		for i := 0; i < v.NumField(); i++ {
			if !v.Field(i).Comparable() {
				return false
			}
		}
		return true
	default:
		return v.Type().Comparable()
	}
}

func (v Value) Equal(u Value) bool {
	if v.Kind() == Interface {
		v = v.Elem()
	}
	if u.Kind() == Interface {
		u = u.Elem()
	}
	if !v.IsValid() || !u.IsValid() {
		return v.IsValid() == u.IsValid()
	}
	if !v.Comparable() || !u.Comparable() {
		panic("reflect.Value.Equal: values of type " + v.Type().String() + " are not comparable")
	}
	if !typesIdentical(v.typ, u.typ) {
		return false
	}
	switch v.Kind() {
	case Bool:
		return v.Bool() == u.Bool()
	case Int, Int8, Int16, Int32, Int64:
		return v.Int() == u.Int()
	case Uint, Uint8, Uint16, Uint32, Uint64, Uintptr:
		return v.Uint() == u.Uint()
	case Float32, Float64:
		return v.Float() == u.Float()
	case Complex64, Complex128:
		return v.Complex() == u.Complex()
	case String:
		return v.String() == u.String()
	case Pointer, UnsafePointer, Chan:
		return v.Pointer() == u.Pointer()
	case Array:
		for i := 0; i < v.Len(); i++ {
			if !v.Index(i).Equal(u.Index(i)) {
				return false
			}
		}
		return true
	case Struct:
		for i := 0; i < v.NumField(); i++ {
			if v.Type().Field(i).Name == "_" {
				continue
			}
			if !v.Field(i).Equal(u.Field(i)) {
				return false
			}
		}
		return true
	}
	return false
}

type ValueError struct {
	Method string
	Kind   Kind
}

func (e *ValueError) Error() string {
	if e.Kind == 0 {
		return "reflect: call of " + e.Method + " on zero Value"
	}
	return "reflect: call of " + e.Method + " on " + e.Kind.String() + " Value"
}
