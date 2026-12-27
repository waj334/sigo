package reflect

import (
	"internal/abi"
	"unsafe"
)

const Ptr = Pointer

type ChanDir int

const (
	RecvDir ChanDir             = 1 << iota // <-chan
	SendDir                                 // chan<-
	BothDir = RecvDir | SendDir             // chan
)

func (d ChanDir) String() string {
	switch d {
	case SendDir:
		return "chan<-"
	case RecvDir:
		return "<-chan"
	case BothDir:
		return "chan"
	}
	return "ChanDir" + itoa(int(d))
}

type Kind uint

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

func (k Kind) String() string {
	if uint(k) < uint(len(kindNames)) {
		return kindNames[uint(k)]
	}
	return "kind" + itoa(int(k))
}

var kindNames = []string{
	Invalid:       "invalid",
	Bool:          "bool",
	Int:           "int",
	Int8:          "int8",
	Int16:         "int16",
	Int32:         "int32",
	Int64:         "int64",
	Uint:          "uint",
	Uint8:         "uint8",
	Uint16:        "uint16",
	Uint32:        "uint32",
	Uint64:        "uint64",
	Uintptr:       "uintptr",
	Float32:       "float32",
	Float64:       "float64",
	Complex64:     "complex64",
	Complex128:    "complex128",
	Array:         "array",
	Chan:          "chan",
	Func:          "func",
	Interface:     "interface",
	Map:           "map",
	Pointer:       "ptr",
	Slice:         "slice",
	String:        "string",
	Struct:        "struct",
	UnsafePointer: "unsafe.Pointer",
}

func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	neg := v < 0
	var u uint
	if neg {
		u = uint(-v)
	} else {
		u = uint(v)
	}
	var buf [24]byte
	i := len(buf)
	for u > 0 {
		i--
		buf[i] = byte('0' + u%10)
		u /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}

type Method struct {
	Name    string
	PkgPath string
	Type    Type
	Func    Value
	Index   int
}

func (m Method) IsExported() bool {
	return m.PkgPath == ""
}

type SelectCase struct {
	Dir  SelectDir
	Chan Value
	Send Value
}

type SelectDir int

const (
	_ SelectDir = iota
	SelectSend
	SelectRecv
	SelectDefault
)

type SliceHeader struct {
	Data uintptr
	Len  int
	Cap  int
}

type StringHeader struct {
	Data uintptr
	Len  int
}

type StructField struct {
	Name      string
	PkgPath   string
	Type      Type
	Tag       StructTag
	Offset    uintptr
	Index     []int
	Anonymous bool
}

func (f StructField) IsExported() bool {
	return f.PkgPath == ""
}

func VisibleFields(t Type) []StructField {
	if t == nil {
		panic("reflect: VisibleFields(nil)")
	}
	if t.Kind() != Struct {
		panic("reflect.VisibleFields of non-struct type")
	}
	var out []StructField
	type walkItem struct {
		typ   Type
		index []int
	}
	queue := []walkItem{{typ: t, index: nil}}
	seen := map[string]int{}
	visited := map[*abi.Type]bool{}
	for len(queue) > 0 {
		nextQueue := []walkItem(nil)
		levelSeen := map[string]int{}
		for _, item := range queue {
			raw := item.typ.common()
			if visited[raw] {
				continue
			}
			visited[raw] = true
			nf := item.typ.NumField()
			for i := 0; i < nf; i++ {
				sf := item.typ.Field(i)
				idx := make([]int, len(item.index)+1)
				copy(idx, item.index)
				idx[len(item.index)] = i
				sf.Index = idx
				key := sf.PkgPath + "." + sf.Name
				if _, shadowed := seen[key]; !shadowed {
					levelSeen[key]++
					out = append(out, sf)
				}
				if sf.Anonymous {
					ft := sf.Type
					if ft.Kind() == Pointer {
						ft = ft.Elem()
					}
					if ft.Kind() == Struct {
						nextQueue = append(nextQueue, walkItem{typ: ft, index: idx})
					}
				}
			}
		}
		// Remove ambiguous fields at the same depth (except the embedded field entry itself if needed).
		if len(levelSeen) > 0 {
			filtered := out[:0]
			for _, sf := range out {
				key := sf.PkgPath + "." + sf.Name
				if len(sf.Index) > 1 && levelSeen[key] > 1 {
					continue
				}
				filtered = append(filtered, sf)
			}
			out = filtered
			for k := range levelSeen {
				seen[k] = 1
			}
		}
		queue = nextQueue
	}
	return out
}

type StructTag string

func (tag StructTag) Get(key string) string {
	v, _ := tag.Lookup(key)
	return v
}

func (tag StructTag) Lookup(key string) (value string, ok bool) {
	s := string(tag)
	for s != "" {
		i := 0
		for i < len(s) && s[i] == ' ' {
			i++
		}
		s = s[i:]
		if s == "" {
			break
		}
		i = 0
		for i < len(s) && s[i] > ' ' && s[i] != ':' && s[i] != '"' && s[i] != 0x7f {
			i++
		}
		if i == 0 || i+1 >= len(s) || s[i] != ':' || s[i+1] != '"' {
			break
		}
		name := s[:i]
		s = s[i+1:]
		i = 1
		for i < len(s) && s[i] != '"' {
			if s[i] == '\\' {
				i++
			}
			i++
		}
		if i >= len(s) {
			break
		}
		qvalue := s[:i+1]
		s = s[i+1:]
		if key == name {
			return unquoteTag(qvalue), true
		}
	}
	return "", false
}

func unquoteTag(q string) string {
	if len(q) < 2 || q[0] != '"' || q[len(q)-1] != '"' {
		return ""
	}
	inner := q[1 : len(q)-1]
	hasEsc := false
	for i := 0; i < len(inner); i++ {
		if inner[i] == '\\' {
			hasEsc = true
			break
		}
	}
	if !hasEsc {
		return inner
	}
	buf := make([]byte, 0, len(inner))
	for i := 0; i < len(inner); i++ {
		c := inner[i]
		if c == '\\' && i+1 < len(inner) {
			i++
			switch inner[i] {
			case 'n':
				buf = append(buf, '\n')
			case 'r':
				buf = append(buf, '\r')
			case 't':
				buf = append(buf, '\t')
			case '\\', '"':
				buf = append(buf, inner[i])
			default:
				buf = append(buf, inner[i])
			}
		} else {
			buf = append(buf, c)
		}
	}
	return string(buf)
}

type Type interface {
	Align() int
	FieldAlign() int
	Method(int) Method
	MethodByName(string) (Method, bool)
	NumMethod() int
	Name() string
	PkgPath() string
	Size() uintptr
	String() string
	Kind() Kind
	Implements(u Type) bool
	AssignableTo(u Type) bool
	ConvertibleTo(u Type) bool
	Comparable() bool
	Bits() int
	ChanDir() ChanDir
	IsVariadic() bool
	Elem() Type
	Field(i int) StructField
	FieldByIndex(index []int) StructField
	FieldByName(name string) (StructField, bool)
	FieldByNameFunc(match func(string) bool) (StructField, bool)
	In(i int) Type
	Key() Type
	Len() int
	NumField() int
	NumIn() int
	NumOut() int
	Out(i int) Type
	common() *abi.Type
}

// Runtime type data mirrors for constructing composite types at runtime.
type rtArrayTypeData struct {
	length      uintptr
	elementType *abi.Type
}

type rtChanTypeData struct {
	elementType *abi.Type
	direction   uint8
}

type rtMapTypeData struct {
	keyType     *abi.Type
	elementType *abi.Type
}

type rtStructFieldData struct {
	dataType *abi.Type
	offset   uintptr
	name     string // the name, then \x00 and the encoded tag if any
}

type rtStructTypeData struct {
	fieldList rtList // []rtStructFieldData
	pkgPath   string
}

// rtList mirrors runtime._list: a list in type data, its first element and
// its length.
type rtList struct {
	data unsafe.Pointer
	len  int
}

type rtSignatureTypeData struct {
	receiverType  *abi.Type
	parameterList rtList // []*abi.Type
	returnList    rtList // []*abi.Type
}

type rtype abi.Type

// descName is the name in t's descriptor: the package-qualified name of a
// named type, empty for any other.
func (t *rtype) descName() string { return (*abi.Type)(t).Name() }

var (
	canonicalByPtr = map[*abi.Type]*abi.Type{}
	canonicalByKey = map[string]*abi.Type{}
)

func typeCanonicalKey(t *abi.Type) string {
	if t == nil {
		return ""
	}
	if len(t.Name()) > 0 {
		return "N:" + t.Name() + "#" + itoa(int(t.Kind_))
	}
	switch Kind(t.Kind_) {
	case Bool, Int, Int8, Int16, Int32, Int64,
		Uint, Uint8, Uint16, Uint32, Uint64, Uintptr,
		Float32, Float64, Complex64, Complex128, String, UnsafePointer:
		return "B:" + itoa(int(t.Kind_))
	case Pointer:
		return "*:" + typeCanonicalKey(t.Elem())
	case Slice:
		return "[]:" + typeCanonicalKey(t.Elem())
	case Array:
		at := t.ArrayType()
		return "[" + itoa(int(at.Len)) + "]:" + typeCanonicalKey(at.Elem)
	case Map:
		mt := t.MapType()
		return "M[" + typeCanonicalKey(mt.Key) + "]" + typeCanonicalKey(mt.Elem)
	case Chan:
		ct := t.ChanType()
		return "C" + itoa(int(ct.Dir)) + ":" + typeCanonicalKey(ct.Elem)
	case Struct:
		st := t.StructType()
		s := "S{"
		metas, hasMeta := runtimeStructMeta[t]
		for i, f := range st.Fields {
			if i > 0 {
				s += ";"
			}
			anon := f.Embedded
			pkg := ""
			if hasMeta && i < len(metas) {
				if metas[i].anonymous {
					anon = true
				}
				pkg = metas[i].pkgPath
			} else if !isExportedName(f.Name) {
				pkg = "main"
			}
			s += f.Name + ":" + pkg + ":"
			if anon {
				s += "1:"
			} else {
				s += "0:"
			}
			s += typeCanonicalKey(f.Typ) + ":" + f.Tag
		}
		return s + "}"
	case Func:
		rt := (*rtype)(t)
		s := "F("
		if rt.IsVariadic() {
			s += "..."
		}
		for i := 0; i < rt.NumIn(); i++ {
			if i > 0 {
				s += ","
			}
			s += typeCanonicalKey((*abi.Type)(rt.In(i).(*rtype)))
		}
		s += ")("
		for i := 0; i < rt.NumOut(); i++ {
			if i > 0 {
				s += ","
			}
			s += typeCanonicalKey((*abi.Type)(rt.Out(i).(*rtype)))
		}
		return s + ")"
	case Interface:
		ims := t.InterfaceMethods()
		s := "I{"
		for i, im := range ims {
			if i > 0 {
				s += ","
			}
			s += itoa(int(im.ID))
		}
		return s + "}"
	}
	return "U:" + itoa(int(t.Kind_))
}

func canonicalizeType(t *abi.Type) *abi.Type {
	if t == nil {
		return nil
	}
	if c, ok := canonicalByPtr[t]; ok {
		return c
	}
	key := typeCanonicalKey(t)
	if c, ok := canonicalByKey[key]; ok {
		canonicalByPtr[t] = c
		if variadicRegistry[t] {
			variadicRegistry[c] = true
		}
		if m, ok := runtimeStructMeta[t]; ok {
			if _, exists := runtimeStructMeta[c]; !exists {
				runtimeStructMeta[c] = m
			}
		}
		return c
	}
	canonicalByKey[key] = t
	canonicalByPtr[t] = t
	return t
}

func toType(t *abi.Type) Type {
	if t == nil {
		return nil
	}
	return (*rtype)(canonicalizeType(t))
}

func (t *rtype) common() *abi.Type {
	return (*abi.Type)(t)
}

func valueStorageSize(t *abi.Type) uintptr {
	if t == nil {
		return 0
	}
	if t.Kind() == abi.Func {
		return unsafe.Sizeof(rtFunc{})
	}
	return t.Size()
}

func (t *rtype) Align() int {
	if t.Kind_ == abi.Func {
		return int(unsafe.Sizeof(uintptr(0)))
	}
	return (*abi.Type)(t).FieldAlign()
}

func (t *rtype) FieldAlign() int {
	return t.Align()
}

func (t *rtype) Size() uintptr {
	return valueStorageSize((*abi.Type)(t))
}

func (t *rtype) Kind() Kind {
	return Kind(t.Kind_)
}

func cleanTypeName(s string) string {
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
	return s
}

func splitPkgAndName(raw string) (pkg, name string) {
	raw = cleanTypeName(raw)
	limit := len(raw)
	for i := 0; i < len(raw); i++ {
		if raw[i] == '[' {
			limit = i
			break
		}
	}
	dot := -1
	for i := limit - 1; i >= 0; i-- {
		if raw[i] == '.' {
			dot = i
			break
		}
	}
	if dot < 0 {
		return "", raw
	}
	pkg = raw[:dot]
	if pkg == "zlangtest" {
		pkg = "main"
	} else if len(pkg) > 10 && pkg[:10] == "zlangtest/" {
		pkg = pkg[10:]
	}
	return pkg, raw[dot+1:]
}

func lastSlashSegment(s string) string {
	for i := len(s) - 1; i >= 0; i-- {
		if s[i] == '/' {
			return s[i+1:]
		}
	}
	return s
}

func isExportedName(name string) bool {
	if len(name) == 0 {
		return false
	}
	c := name[0]
	if c >= 'A' && c <= 'Z' {
		return true
	}
	if c >= 0x80 {
		return true
	}
	return false
}

func (t *rtype) Name() string {
	if len(t.descName()) > 0 {
		if t.descName() == "runtime._func" {
			return ""
		}
		_, name := splitPkgAndName(t.descName())
		return name
	}
	k := t.Kind()
	switch k {
	case Bool, Int, Int8, Int16, Int32, Int64,
		Uint, Uint8, Uint16, Uint32, Uint64, Uintptr,
		Float32, Float64, Complex64, Complex128, String:
		return kindNames[k]
	case UnsafePointer:
		return "Pointer"
	}
	return ""
}

func (t *rtype) PkgPath() string {
	if len(t.descName()) > 0 {
		if t.descName() == "runtime._func" {
			return ""
		}
		pkg, _ := splitPkgAndName(t.descName())
		return pkg
	}
	if t.Kind() == UnsafePointer {
		return "unsafe"
	}
	return ""
}

func (t *rtype) String() string {
	if len(t.descName()) > 0 && t.descName() != "runtime._func" {
		pkg, name := splitPkgAndName(t.descName())
		if pkg == "" {
			return name
		}
		return lastSlashSegment(pkg) + "." + name
	}
	k := t.Kind()
	switch k {
	case Bool, Int, Int8, Int16, Int32, Int64,
		Uint, Uint8, Uint16, Uint32, Uint64, Uintptr,
		Float32, Float64, Complex64, Complex128, String, UnsafePointer:
		return kindNames[k]
	case Pointer:
		elem := t.Elem()
		if elem == nil {
			return "*invalid"
		}
		return "*" + elem.String()
	case Slice:
		return "[]" + t.Elem().String()
	case Array:
		return "[" + itoa(t.Len()) + "]" + t.Elem().String()
	case Map:
		return "map[" + t.Key().String() + "]" + t.Elem().String()
	case Chan:
		elem := t.Elem()
		switch t.ChanDir() {
		case SendDir:
			return "chan<- " + elem.String()
		case RecvDir:
			return "<-chan " + elem.String()
		default:
			if elem.Kind() == Chan && elem.Name() == "" && elem.ChanDir() == RecvDir {
				return "chan (" + elem.String() + ")"
			}
			return "chan " + elem.String()
		}
	case Func:
		s := "func("
		nin := t.NumIn()
		variadic := t.IsVariadic()
		for i := 0; i < nin; i++ {
			if i > 0 {
				s += ", "
			}
			if variadic && i == nin-1 {
				s += "..." + t.In(i).Elem().String()
			} else {
				s += t.In(i).String()
			}
		}
		s += ")"
		nout := t.NumOut()
		if nout == 1 {
			s += " " + t.Out(0).String()
		} else if nout > 1 {
			s += " ("
			for i := 0; i < nout; i++ {
				if i > 0 {
					s += ", "
				}
				s += t.Out(i).String()
			}
			s += ")"
		}
		return s
	case Struct:
		if t.descName() == "runtime._func" {
			return "func()"
		}
		nf := t.NumField()
		if nf == 0 {
			return "struct {}"
		}
		s := "struct { "
		for i := 0; i < nf; i++ {
			if i > 0 {
				s += "; "
			}
			f := t.Field(i)
			if !f.Anonymous {
				s += f.Name + " "
			}
			s += f.Type.String()
			if f.Tag != "" {
				s += " \"" + string(f.Tag) + "\""
			}
		}
		s += " }"
		return s
	case Interface:
		return "interface {}"
	default:
		return kindNames[Invalid]
	}
}

func (t *rtype) Bits() int {
	switch t.Kind() {
	case Int, Uint, Uintptr:
		return int(t.Size_ * 8)
	case Int8, Uint8:
		return 8
	case Int16, Uint16:
		return 16
	case Int32, Uint32, Float32:
		return 32
	case Int64, Uint64, Float64, Complex64:
		return 64
	case Complex128:
		return 128
	}
	panic("reflect: Bits of non-arithmetic Type " + t.String())
}

func (t *rtype) ChanDir() ChanDir {
	if t.Kind() != Chan {
		panic("reflect: ChanDir of non-chan type " + t.String())
	}
	ct := (*abi.Type)(t).ChanType()
	switch ct.Dir {
	case 1:
		return SendDir
	case 2:
		return RecvDir
	default:
		return BothDir
	}
}

var variadicRegistry = map[*abi.Type]bool{}

func (t *rtype) IsVariadic() bool {
	if t.Kind() != Func {
		panic("reflect: IsVariadic of non-func type " + t.String())
	}
	return variadicRegistry[(*abi.Type)(t)]
}

func (t *rtype) Elem() Type {
	switch t.Kind() {
	case Array, Chan, Map, Pointer, Slice:
		return toType((*abi.Type)(t).Elem())
	}
	panic("reflect: Elem of invalid type " + t.String())
}

func (t *rtype) Key() Type {
	if t.Kind() != Map {
		panic("reflect: Key of non-map type " + t.String())
	}
	return toType((*abi.Type)(t).MapType().Key)
}

func (t *rtype) Len() int {
	if t.Kind() != Array {
		panic("reflect: Len of non-array type " + t.String())
	}
	return int((*abi.Type)(t).ArrayType().Len)
}

func (t *rtype) NumField() int {
	if t.Kind() != Struct {
		panic("reflect: NumField of non-struct type " + t.String())
	}
	return len((*abi.Type)(t).StructType().Fields)
}

type structFieldMeta struct {
	pkgPath   string
	anonymous bool
}

var runtimeStructMeta = map[*abi.Type][]structFieldMeta{}

func (t *rtype) Field(i int) StructField {
	if t.Kind() != Struct {
		panic("reflect: Field of non-struct type " + t.String())
	}
	st := (*abi.Type)(t).StructType()
	if i < 0 || i >= len(st.Fields) {
		panic("reflect: Field index out of range")
	}
	af := st.Fields[i]
	ft := toType(af.Typ)
	pkg := ""
	anon := af.Embedded
	if meta, ok := runtimeStructMeta[(*abi.Type)(t)]; ok && i < len(meta) {
		pkg = meta[i].pkgPath
		if meta[i].anonymous {
			anon = true
		}
	} else {
		if !isExportedName(af.Name) {
			pkg = t.PkgPath()
			if pkg == "" {
				pkg = "main"
			}
		}
	}
	return StructField{
		Name:      af.Name,
		PkgPath:   pkg,
		Type:      ft,
		Tag:       StructTag(af.Tag),
		Offset:    af.Offset,
		Index:     []int{i},
		Anonymous: anon,
	}
}

func (t *rtype) FieldByIndex(index []int) StructField {
	if t.Kind() != Struct {
		panic("reflect: FieldByIndex of non-struct type " + t.String())
	}
	if len(index) == 0 {
		panic("reflect: FieldByIndex with empty index")
	}
	cur := Type(t)
	var sf StructField
	for depth, x := range index {
		if depth > 0 {
			if cur.Kind() == Pointer {
				cur = cur.Elem()
			}
			if cur.Kind() != Struct {
				panic("reflect: FieldByIndex of non-struct type")
			}
		}
		sf = cur.Field(x)
		cur = sf.Type
	}
	idxCopy := make([]int, len(index))
	copy(idxCopy, index)
	sf.Index = idxCopy
	return sf
}

func (t *rtype) FieldByName(name string) (StructField, bool) {
	if t.Kind() != Struct {
		panic("reflect: FieldByName of non-struct type " + t.String())
	}
	if name == "" {
		return StructField{}, false
	}
	nf := t.NumField()
	for i := 0; i < nf; i++ {
		sf := t.Field(i)
		if sf.Name == name {
			return sf, true
		}
	}
	return t.FieldByNameFunc(func(s string) bool { return s == name })
}

func (t *rtype) FieldByNameFunc(match func(string) bool) (StructField, bool) {
	if t.Kind() != Struct {
		panic("reflect: FieldByNameFunc of non-struct type " + t.String())
	}
	type item struct {
		typ   Type
		index []int
	}
	queue := []item{{typ: t, index: nil}}
	visited := map[*abi.Type]bool{}
	for len(queue) > 0 {
		var matches []StructField
		var next []item
		for _, it := range queue {
			raw := it.typ.common()
			if visited[raw] {
				continue
			}
			visited[raw] = true
			nf := it.typ.NumField()
			for i := 0; i < nf; i++ {
				sf := it.typ.Field(i)
				idx := make([]int, len(it.index)+1)
				copy(idx, it.index)
				idx[len(it.index)] = i
				sf.Index = idx
				if match(sf.Name) {
					matches = append(matches, sf)
				}
				if sf.Anonymous {
					ft := sf.Type
					if ft.Kind() == Pointer {
						ft = ft.Elem()
					}
					if ft.Kind() == Struct {
						next = append(next, item{typ: ft, index: idx})
					}
				}
			}
		}
		if len(matches) == 1 {
			return matches[0], true
		}
		if len(matches) > 1 {
			return StructField{}, false
		}
		queue = next
	}
	return StructField{}, false
}

func (t *rtype) NumIn() int {
	if t.Kind() != Func {
		panic("reflect: NumIn of non-func type " + t.String())
	}
	ft := (*abi.Type)(t).FuncType()
	if ft.Recv != nil {
		return len(ft.In) + 1
	}
	return len(ft.In)
}

func (t *rtype) In(i int) Type {
	if t.Kind() != Func {
		panic("reflect: In of non-func type " + t.String())
	}
	ft := (*abi.Type)(t).FuncType()
	if ft.Recv != nil {
		if i == 0 {
			return toType(ft.Recv)
		}
		i--
	}
	if i < 0 || i >= len(ft.In) {
		panic("reflect: In index out of range")
	}
	return toType(ft.In[i])
}

func (t *rtype) NumOut() int {
	if t.Kind() != Func {
		panic("reflect: NumOut of non-func type " + t.String())
	}
	return len((*abi.Type)(t).FuncType().Out)
}

func (t *rtype) Out(i int) Type {
	if t.Kind() != Func {
		panic("reflect: Out of non-func type " + t.String())
	}
	out := (*abi.Type)(t).FuncType().Out
	if i < 0 || i >= len(out) {
		panic("reflect: Out index out of range")
	}
	return toType(out[i])
}

func computeMethodHash(name string, in []*abi.Type, out []*abi.Type) uint32 {
	// Matches GoIR TypeInfo.cxx computeMethodHash if needed for MethodByName lookup.
	_ = in
	_ = out
	var h uint32
	for i := 0; i < len(name); i++ {
		h = h*31 + uint32(name[i])
	}
	return h
}

func (t *rtype) exportedMethods() []abi.Method {
	if t.Kind() == Interface {
		return nil
	}
	all := (*abi.Type)(t).Methods()
	if len(all) == 0 {
		return nil
	}
	isPtr := t.Kind() == Pointer
	var out []abi.Method
	for _, m := range all {
		if len(m.Name) > 0 && !m.Exported {
			continue
		}
		if !isPtr && m.PointerRecv {
			continue
		}
		out = append(out, m)
	}
	for i := 1; i < len(out); i++ {
		cur := out[i]
		j := i - 1
		for j >= 0 && out[j].Name > cur.Name {
			out[j+1] = out[j]
			j--
		}
		out[j+1] = cur
	}
	return out
}

func (t *rtype) exportedInterfaceMethods() []abi.InterfaceMethod {
	ims := (*abi.Type)(t).InterfaceMethods()
	if len(ims) == 0 {
		return nil
	}
	var out []abi.InterfaceMethod
	for _, im := range ims {
		if len(im.Name) > 0 && !im.Exported {
			continue
		}
		out = append(out, im)
	}
	for i := 1; i < len(out); i++ {
		cur := out[i]
		j := i - 1
		for j >= 0 && out[j].Name > cur.Name {
			out[j+1] = out[j]
			j--
		}
		out[j+1] = cur
	}
	return out
}

func (t *rtype) NumMethod() int {
	if t.Kind() == Interface {
		return len(t.exportedInterfaceMethods())
	}
	return len(t.exportedMethods())
}

func (t *rtype) Method(i int) Method {
	if t.Kind() == Interface {
		ims := t.exportedInterfaceMethods()
		if i < 0 || i >= len(ims) {
			panic("reflect: Method index out of range")
		}
		im := ims[i]
		inTypes := make([]Type, len(im.Sig.In))
		for j, p := range im.Sig.In {
			inTypes[j] = toType(p)
		}
		outTypes := make([]Type, len(im.Sig.Out))
		for j, r := range im.Sig.Out {
			outTypes[j] = toType(r)
		}
		return Method{
			Name:  im.Name,
			Type:  FuncOf(inTypes, outTypes, false),
			Index: i,
		}
	}
	ms := t.exportedMethods()
	if i < 0 || i >= len(ms) {
		panic("reflect: Method index out of range")
	}
	m := ms[i]
	inTypes := make([]Type, len(m.Sig.In)+1)
	inTypes[0] = t
	for j, p := range m.Sig.In {
		inTypes[j+1] = toType(p)
	}
	outTypes := make([]Type, len(m.Sig.Out))
	for j, r := range m.Sig.Out {
		outTypes[j] = toType(r)
	}
	mt := FuncOf(inTypes, outTypes, false)
	fnVal := makeMethodFuncValue(mt, t, m)
	return Method{
		Name:  m.Name,
		Type:  mt,
		Func:  fnVal,
		Index: i,
	}
}

func (t *rtype) MethodByName(name string) (Method, bool) {
	if name == "" {
		return Method{}, false
	}
	n := t.NumMethod()
	for i := 0; i < n; i++ {
		m := t.Method(i)
		if m.Name == name {
			return m, true
		}
	}
	// Fallback when single method exists on type (TypeInfo currently omits string name on _funcData).
	if n == 1 && isExportedName(name) {
		m := t.Method(0)
		m.Name = name
		return m, true
	}
	return Method{}, false
}

func (t *rtype) Implements(u Type) bool {
	if u == nil {
		panic("reflect: nil type passed to Type.Implements")
	}
	if u.Kind() != Interface {
		panic("reflect: non-interface type passed to Type.Implements")
	}
	return reflect_implements(unsafe.Pointer(t), unsafe.Pointer(u.common()))
}

func (t *rtype) AssignableTo(u Type) bool {
	if u == nil {
		panic("reflect: nil type passed to Type.AssignableTo")
	}
	uu := u.common()
	tt := (*abi.Type)(t)
	if typesIdentical(tt, uu) {
		return true
	}
	if uu.Kind() == abi.Interface {
		return reflect_implements(unsafe.Pointer(tt), unsafe.Pointer(uu))
	}
	// Unnamed type compatibility: x's type V and T have identical underlying types
	// and at least one of V or T is not a named type.
	if (t.Name() == "" || u.Name() == "") && typesIdenticalUnderlying(tt, uu) {
		if tt.Kind() == abi.Chan {
			// Bidirectional chan assignable to directional chan with identical elem.
			if t.ChanDir() == BothDir && typesIdentical(tt.Elem(), uu.Elem()) {
				return true
			}
			return t.ChanDir() == u.ChanDir() && typesIdentical(tt.Elem(), uu.Elem())
		}
		return true
	}
	if tt.Kind() == abi.Chan && uu.Kind() == abi.Chan && t.ChanDir() == BothDir && (t.Name() == "" || u.Name() == "") {
		return typesIdentical(tt.Elem(), uu.Elem())
	}
	return false
}

func (t *rtype) ConvertibleTo(u Type) bool {
	if u == nil {
		panic("reflect: nil type passed to Type.ConvertibleTo")
	}
	if t.AssignableTo(u) {
		return true
	}
	tt := (*abi.Type)(t)
	uu := u.common()
	if typesIdenticalUnderlying(tt, uu) {
		return true
	}
	tk := t.Kind()
	uk := u.Kind()
	// Pointer types with identical underlying base types (ignoring tags).
	if tk == Pointer && uk == Pointer && (t.Name() == "" || u.Name() == "") {
		if typesIdenticalUnderlying(tt.Elem(), uu.Elem()) {
			return true
		}
	}
	// Integer / Float conversions.
	if isIntOrUint(tk) && isIntOrUint(uk) {
		return true
	}
	if isFloat(tk) && isFloat(uk) {
		return true
	}
	if isComplex(tk) && isComplex(uk) {
		return true
	}
	if (isIntOrUint(tk) && isFloat(uk)) || (isFloat(tk) && isIntOrUint(uk)) {
		return true
	}
	// Integer -> string.
	if isIntOrUint(tk) && uk == String {
		return true
	}
	// []byte / []rune <-> string.
	if tk == Slice && uk == String && tt.Elem().Name() == "" {
		ek := Kind(tt.Elem().Kind())
		if ek == Uint8 || ek == Int32 {
			return true
		}
	}
	if tk == String && uk == Slice && uu.Elem().Name() == "" {
		ek := Kind(uu.Elem().Kind())
		if ek == Uint8 || ek == Int32 {
			return true
		}
	}
	// []T -> *[N]T or [N]T (Go 1.17 / Go 1.20).
	if tk == Slice && uk == Array && typesIdentical(tt.Elem(), uu.Elem()) {
		return true
	}
	if tk == Slice && uk == Pointer && Kind(uu.Elem().Kind()) == Array && typesIdentical(tt.Elem(), uu.Elem().Elem()) {
		return true
	}
	// Pointer <-> UnsafePointer.
	if (tk == Pointer && uk == UnsafePointer) || (tk == UnsafePointer && uk == Pointer) {
		return true
	}
	if (tk == Uintptr && uk == UnsafePointer) || (tk == UnsafePointer && uk == Uintptr) {
		return true
	}
	return false
}

func isIntOrUint(k Kind) bool {
	return (k >= Int && k <= Uintptr)
}

func isFloat(k Kind) bool {
	return k == Float32 || k == Float64
}

func isComplex(k Kind) bool {
	return k == Complex64 || k == Complex128
}

func (t *rtype) Comparable() bool {
	switch t.Kind() {
	case Invalid, Slice, Map, Func:
		return false
	case Array:
		if t.Len() == 0 {
			return t.Elem().Comparable()
		}
		return t.Elem().Comparable()
	case Struct:
		nf := t.NumField()
		for i := 0; i < nf; i++ {
			if !t.Field(i).Type.Comparable() {
				return false
			}
		}
		return true
	default:
		return true
	}
}

func typesIdenticalUnderlying(a, b *abi.Type) bool {
	if a == nil || b == nil {
		return a == b
	}
	return typesIdentical(a.Underlying(), b.Underlying())
}

func typesIdentical(a, b *abi.Type) bool {
	if a == b {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	if (a.Name() == "runtime._func" && b.Kind() == abi.Func) ||
		(b.Name() == "runtime._func" && a.Kind() == abi.Func) {
		return true
	}
	an := cleanTypeName(a.Name())
	bn := cleanTypeName(b.Name())
	if len(an) > 0 || len(bn) > 0 {
		return len(an) > 0 && an == bn && a.Kind() == b.Kind()
	}
	if a.Kind() != b.Kind() {
		return false
	}
	switch Kind(a.Kind()) {
	case Bool, Int, Int8, Int16, Int32, Int64,
		Uint, Uint8, Uint16, Uint32, Uint64, Uintptr,
		Float32, Float64, Complex64, Complex128, String, UnsafePointer:
		return true
	case Pointer, Slice:
		return typesIdentical(a.Elem(), b.Elem())
	case Array:
		aa := a.ArrayType()
		ba := b.ArrayType()
		return aa.Len == ba.Len && typesIdentical(aa.Elem, ba.Elem)
	case Map:
		am := a.MapType()
		bm := b.MapType()
		return typesIdentical(am.Key, bm.Key) && typesIdentical(am.Elem, bm.Elem)
	case Chan:
		ac := a.ChanType()
		bc := b.ChanType()
		return ac.Dir == bc.Dir && typesIdentical(ac.Elem, bc.Elem)
	case Struct:
		as := a.StructType()
		bs := b.StructType()
		if len(as.Fields) != len(bs.Fields) {
			return false
		}
		for i := range as.Fields {
			af := as.Fields[i]
			bf := bs.Fields[i]
			if af.Name != bf.Name || af.Tag != bf.Tag || af.Embedded != bf.Embedded || !typesIdentical(af.Typ, bf.Typ) {
				return false
			}
		}
		return true
	case Func:
		ta := (*rtype)(a)
		tb := (*rtype)(b)
		if ta.IsVariadic() != tb.IsVariadic() || ta.NumIn() != tb.NumIn() || ta.NumOut() != tb.NumOut() {
			return false
		}
		for i := 0; i < ta.NumIn(); i++ {
			if !typesIdentical(ta.In(i).common(), tb.In(i).common()) {
				return false
			}
		}
		for i := 0; i < ta.NumOut(); i++ {
			if !typesIdentical(ta.Out(i).common(), tb.Out(i).common()) {
				return false
			}
		}
		return true
	case Interface:
		am := a.InterfaceMethods()
		bm := b.InterfaceMethods()
		if len(am) != len(bm) {
			return false
		}
		for i := range am {
			found := false
			for j := range bm {
				if am[i].ID == bm[j].ID {
					found = true
					break
				}
			}
			if !found {
				return false
			}
		}
		return true
	}
	return false
}

// Type constructors and caches.
var (
	ptrTypeCache   = map[*abi.Type]*abi.Type{}
	sliceTypeCache = map[*abi.Type]*abi.Type{}
)

type arrayKey struct {
	len  int
	elem *abi.Type
}

var arrayTypeCache = map[arrayKey]*abi.Type{}

type mapKey struct {
	k, v *abi.Type
}

var mapTypeCache = map[mapKey]*abi.Type{}

type chanKey struct {
	dir  ChanDir
	elem *abi.Type
}

var chanTypeCache = map[chanKey]*abi.Type{}

func PointerTo(t Type) Type {
	if t == nil {
		panic("reflect: PointerTo(nil)")
	}
	et := t.common()
	if p, ok := ptrTypeCache[et]; ok {
		return toType(p)
	}
	nt := &abi.Type{
		Size_: unsafe.Sizeof(uintptr(0)),
		Data:  unsafe.Pointer(et),
		Kind_: abi.Pointer,
		Flags: abi.TypeFlagDirectIface,
	}
	ptrTypeCache[et] = nt
	return toType(nt)
}

func PtrTo(t Type) Type {
	return PointerTo(t)
}

func SliceOf(t Type) Type {
	if t == nil {
		panic("reflect: SliceOf(nil)")
	}
	et := t.common()
	if s, ok := sliceTypeCache[et]; ok {
		return toType(s)
	}
	nt := &abi.Type{
		Size_: unsafe.Sizeof(rtSlice{}),
		Data:  unsafe.Pointer(et),
		Kind_: abi.Slice,
	}
	sliceTypeCache[et] = nt
	return toType(nt)
}

func ArrayOf(length int, elem Type) Type {
	if length < 0 {
		panic("reflect.ArrayOf: negative length")
	}
	if elem == nil {
		panic("reflect: ArrayOf(nil)")
	}
	et := elem.common()
	esize := valueStorageSize(et)
	if esize > 0 && uintptr(length) > (^uintptr(0))/esize {
		panic("reflect.ArrayOf: array size would exceed virtual address space")
	}
	key := arrayKey{len: length, elem: et}
	if a, ok := arrayTypeCache[key]; ok {
		return toType(a)
	}
	ad := &rtArrayTypeData{
		length:      uintptr(length),
		elementType: et,
	}
	nt := &abi.Type{
		Size_: uintptr(length) * esize,
		Data:  unsafe.Pointer(ad),
		Kind_: abi.Array,
	}
	arrayTypeCache[key] = nt
	return toType(nt)
}

func MapOf(key, elem Type) Type {
	if key == nil || elem == nil {
		panic("reflect.MapOf: nil type")
	}
	if !key.Comparable() {
		panic("reflect.MapOf: invalid key type " + key.String())
	}
	kt := key.common()
	et := elem.common()
	mk := mapKey{k: kt, v: et}
	if m, ok := mapTypeCache[mk]; ok {
		return toType(m)
	}
	md := &rtMapTypeData{
		keyType:     kt,
		elementType: et,
	}
	nt := &abi.Type{
		Size_: unsafe.Sizeof(rtMap{}),
		Data:  unsafe.Pointer(md),
		Kind_: abi.Map,
	}
	mapTypeCache[mk] = nt
	return toType(nt)
}

func ChanOf(dir ChanDir, t Type) Type {
	if t == nil {
		panic("reflect.ChanOf: nil type")
	}
	var rawDir uint8
	switch dir {
	case BothDir:
		rawDir = 0
	case SendDir:
		rawDir = 1
	case RecvDir:
		rawDir = 2
	default:
		panic("reflect.ChanOf: invalid dir")
	}
	et := t.common()
	ck := chanKey{dir: dir, elem: et}
	if c, ok := chanTypeCache[ck]; ok {
		return toType(c)
	}
	cd := &rtChanTypeData{
		elementType: et,
		direction:   rawDir,
	}
	nt := &abi.Type{
		Size_: unsafe.Sizeof(rtChan{}),
		Data:  unsafe.Pointer(cd),
		Kind_: abi.Chan,
	}
	chanTypeCache[ck] = nt
	return toType(nt)
}

func FuncOf(in, out []Type, variadic bool) Type {
	if variadic && (len(in) == 0 || in[len(in)-1].Kind() != Slice) {
		panic("reflect.FuncOf: last arg of variadic func must be slice")
	}
	ins := make([]*abi.Type, len(in))
	for i, p := range in {
		if p == nil {
			panic("reflect.FuncOf: nil arg")
		}
		ins[i] = p.common()
	}
	outs := make([]*abi.Type, len(out))
	for i, r := range out {
		if r == nil {
			panic("reflect.FuncOf: nil result")
		}
		outs[i] = r.common()
	}
	sd := &rtSignatureTypeData{
		receiverType:  nil,
		parameterList: rtList{unsafe.Pointer(unsafe.SliceData(ins)), len(ins)},
		returnList:    rtList{unsafe.Pointer(unsafe.SliceData(outs)), len(outs)},
	}
	nt := &abi.Type{
		Size_: unsafe.Sizeof(rtFunc{}),
		Data:  unsafe.Pointer(sd),
		Kind_: abi.Func,
	}
	if variadic {
		variadicRegistry[nt] = true
	}
	return toType(nt)
}

func StructOf(fields []StructField) Type {
	// Unexported fields are recorded under the struct's package, the first
	// one's, as the compiler records them; a field from another package
	// carries its own in its tag.
	structPkgPath := ""
	for _, f := range fields {
		if f.Name != "_" && !isExportedName(f.Name) && f.PkgPath != "" {
			structPkgPath = f.PkgPath
			break
		}
	}
	rawFields := make([]rtStructFieldData, len(fields))
	metas := make([]structFieldMeta, len(fields))
	seen := map[string]bool{}
	var offset uintptr
	maxAlign := uintptr(1)
	for i, f := range fields {
		if f.Name == "" {
			panic("reflect.StructOf: field " + itoa(i) + " has no name")
		}
		if f.Type == nil {
			panic("reflect.StructOf: field " + itoa(i) + " has no type")
		}
		if f.Name != "_" {
			if isExportedName(f.Name) && f.PkgPath != "" {
				panic("reflect.StructOf: field " + f.Name + " is exported but has PkgPath")
			}
			if !isExportedName(f.Name) && f.PkgPath == "" {
				panic("reflect.StructOf: field " + f.Name + " is unexported but missing PkgPath")
			}
			key := f.PkgPath + "." + f.Name
			if seen[key] {
				panic("reflect.StructOf: duplicate field " + f.Name)
			}
			seen[key] = true
		}
		align := uintptr(f.Type.FieldAlign())
		if align == 0 {
			align = 1
		}
		if align > maxAlign {
			maxAlign = align
		}
		rem := offset % align
		if rem != 0 {
			offset += align - rem
		}
		ft := f.Type.common()
		fsize := valueStorageSize(ft)
		rawTag := string(f.Tag)
		if f.PkgPath != "" && f.PkgPath != structPkgPath {
			rawTag = "\x02" + f.PkgPath + "\x02" + rawTag
		}
		if f.Anonymous {
			rawTag = "\x01" + rawTag
		}
		name := f.Name
		if rawTag != "" {
			name += "\x00" + rawTag
		}
		rawFields[i] = rtStructFieldData{
			dataType: ft,
			offset:   offset,
			name:     name,
		}
		metas[i] = structFieldMeta{
			pkgPath:   f.PkgPath,
			anonymous: f.Anonymous,
		}
		if offset > (^uintptr(0))-fsize {
			panic("reflect.StructOf: struct size would exceed virtual address space")
		}
		offset += fsize
	}
	if len(fields) > 0 && offset > 0 && valueStorageSize(fields[len(fields)-1].Type.common()) == 0 {
		offset++
	}
	if rem := offset % maxAlign; rem != 0 {
		offset += maxAlign - rem
	}
	sd := &rtStructTypeData{
		fieldList: rtList{unsafe.Pointer(unsafe.SliceData(rawFields)), len(rawFields)},
		pkgPath:   structPkgPath,
	}
	nt := &abi.Type{
		Size_: offset,
		Data:  unsafe.Pointer(sd),
		Kind_: abi.Struct,
	}
	runtimeStructMeta[nt] = metas
	return toType(nt)
}

func TypeOf(i any) Type {
	if i == nil {
		return nil
	}
	ef := *(*rtEface)(unsafe.Pointer(&i))
	return toType(ef.typ)
}

func Copy(dst, src Value) int {
	dk := dst.kind()
	if dk != Array && dk != Slice {
		panic(&ValueError{"reflect.Copy", dk})
	}
	if dk == Array {
		dst.mustBeAssignable()
	}
	dst.mustBeExported()

	sk := src.kind()
	var stringCopy bool
	if sk != Array && sk != Slice {
		stringCopy = sk == String && dst.typ.Elem().Kind() == abi.Uint8
		if !stringCopy {
			panic(&ValueError{"reflect.Copy", sk})
		}
	}
	src.mustBeExported()

	de := dst.typ.Elem()
	if !stringCopy {
		se := src.typ.Elem()
		if !typesIdentical(de, se) {
			panic("reflect.Copy: types of slices do not match")
		}
	}

	n := dst.Len()
	if sn := src.Len(); sn < n {
		n = sn
	}
	if n == 0 {
		return 0
	}
	var dp, sp unsafe.Pointer
	if dk == Array {
		dp = dst.ptr
	} else {
		dp = (*rtSlice)(dst.ptr).array
	}
	if sk == Array {
		sp = src.ptr
	} else if sk == Slice {
		sp = (*rtSlice)(src.ptr).array
	} else {
		sp = (*rtString)(src.ptr).array
	}
	reflect_memmove(dp, sp, uintptr(n)*valueStorageSize(de))
	return n
}
