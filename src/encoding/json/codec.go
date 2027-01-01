package json

import (
	"encoding"
	"reflect"
	"sync"
	"sync/atomic"
	"unicode"
	"unicode/utf8"
	"unsafe"
)

// rtKind matches SiGo's runtime._type.kind (and reflect.Kind) numbering.
type rtKind uint8

const (
	kindInvalid rtKind = iota
	kindBool
	kindInt
	kindInt8
	kindInt16
	kindInt32
	kindInt64
	kindUint
	kindUint8
	kindUint16
	kindUint32
	kindUint64
	kindUintptr
	kindFloat32
	kindFloat64
	kindComplex64
	kindComplex128
	kindArray
	kindChan
	kindFunc
	kindInterface
	kindMap
	kindPointer
	kindSlice
	kindString
	kindStruct
	kindUnsafePointer
)

// rtType mirrors SiGo's runtime._type descriptor layout.
type rtType struct {
	size     uintptr
	data     unsafe.Pointer
	nameData *byte
	nameLen  uint16
	kind     rtKind
	flags    uint8
}

const (
	rtTypeFlagDirectIface   uint8 = 1 << 0
	rtTypeFlagNonEmptyIface uint8 = 1 << 1
)

func (t *rtType) name() string { return unsafe.String(t.nameData, t.nameLen) }

func (t *rtType) underlying() *rtType {
	if len(t.name()) > 0 && t.data != nil {
		return (*rtNamedTypeData)(t.data).underlyingType
	}
	return t
}

func (t *rtType) elem() *rtType {
	u := t.underlying()
	if u == nil || u.data == nil {
		return nil
	}
	switch u.kind {
	case kindPointer, kindSlice:
		return (*rtType)(u.data)
	case kindArray:
		return (*rtArrayTypeData)(u.data).elementType
	case kindMap:
		return (*rtMapTypeData)(u.data).elementType
	case kindChan:
		return (*rtChanTypeData)(u.data).elementType
	}
	return nil
}

//go:noinline
func (t *rtType) hasInterfaceMethods() bool {
	u := t.underlying()
	if u == nil || u.data == nil {
		return false
	}
	return (*rtInterfaceData)(u.data).methodList.len > 0
}

func rtTypeOf(v any) *rtType {
	return (*rtIface)(unsafe.Pointer(&v)).typ
}

// Runtime layout mirrors matching SiGo's compiler and runtime ABI.
type rtIface struct {
	value unsafe.Pointer
	typ   *rtType
}

type rtItab struct {
	inter *rtType
	typ   *rtType
}

type rtNamedTypeData struct {
	underlyingType *rtType
	methodList     rtList
}

// rtList mirrors runtime._list: a list in type data, its first element and
// its length.
type rtList struct {
	data unsafe.Pointer
	len  int
}

type rtInterfaceData struct {
	methodList rtList
}

type rtChanTypeData struct {
	elementType *rtType
	direction   uint8
}

type rtSlice struct {
	array unsafe.Pointer
	len   int
	cap   int
}

type rtString struct {
	array unsafe.Pointer
	len   int
}

type rtMap struct {
	state     unsafe.Pointer
	keyType   *rtType
	valueType *rtType
}

type rtStructFieldData struct {
	dataType *rtType
	offset   uintptr
	name     string // the name, then \x00 and the encoded tag if any
}

type rtStructTypeData struct {
	fieldList rtList // []rtStructFieldData
	pkgPath   string
}

func (d *rtStructTypeData) fields() []rtStructFieldData {
	return unsafe.Slice((*rtStructFieldData)(d.fieldList.data), d.fieldList.len)
}

type rtArrayTypeData struct {
	length      uintptr
	elementType *rtType
}

type rtMapTypeData struct {
	keyType     *rtType
	elementType *rtType
}

//sigo:extern reflect_alloc runtime.reflect_alloc
func reflect_alloc(size uintptr) unsafe.Pointer

//sigo:extern reflect_memmove runtime.reflect_memmove
func reflect_memmove(dst, src unsafe.Pointer, n uintptr)

//sigo:extern reflect_memzero runtime.reflect_memzero
func reflect_memzero(dst unsafe.Pointer, n uintptr)

//sigo:extern reflect_mapMake runtime.reflect_mapMake
func reflect_mapMake(keyType, valType unsafe.Pointer, capacity int) unsafe.Pointer

//sigo:extern reflect_mapLen runtime.reflect_mapLen
func reflect_mapLen(m unsafe.Pointer) int

//sigo:extern reflect_mapAssign runtime.reflect_mapAssign
func reflect_mapAssign(m, key, val unsafe.Pointer)

//sigo:extern reflect_mapIterInit runtime.reflect_mapIterInit
func reflect_mapIterInit(m unsafe.Pointer) unsafe.Pointer

//sigo:extern reflect_mapIterNext runtime.reflect_mapIterNext
func reflect_mapIterNext(it unsafe.Pointer) (unsafe.Pointer, unsafe.Pointer, bool)

//sigo:extern reflect_implements runtime.reflect_implements
func reflect_implements(valT, ifaceT unsafe.Pointer) bool

//sigo:extern reflect_itabLookup runtime.reflect_itabLookup
func reflect_itabLookup(concreteT, interT unsafe.Pointer) unsafe.Pointer

func makeNonEmptyIface(ptr unsafe.Pointer, concreteT, ifaceT *rtType) rtIface {
	tab := reflect_itabLookup(unsafe.Pointer(concreteT), unsafe.Pointer(ifaceT))
	val := ptr
	if concreteT.kind != kindPointer && concreteT.kind != kindUnsafePointer && concreteT.flags&rtTypeFlagDirectIface != 0 {
		var word uintptr
		switch concreteT.size {
		case 1:
			word = uintptr(*(*uint8)(ptr))
		case 2:
			word = uintptr(*(*uint16)(ptr))
		case 4:
			word = uintptr(*(*uint32)(ptr))
		case 8:
			if unsafe.Sizeof(uintptr(0)) == 8 {
				word = uintptr(*(*uint64)(ptr))
			}
		}
		val = unsafe.Pointer(word)
	}
	return rtIface{value: val, typ: (*rtType)(tab)}
}

type isZeroer interface {
	IsZero() bool
}

type codecFlags uint32

const (
	cFlagValMarshaler       codecFlags = 1 << iota // T implements json.Marshaler
	cFlagPtrMarshaler                              // *T implements json.Marshaler
	cFlagValTextAppender                           // T implements encoding.TextAppender
	cFlagPtrTextAppender                           // *T implements encoding.TextAppender
	cFlagValTextMarshaler                          // T implements encoding.TextMarshaler
	cFlagPtrTextMarshaler                          // *T implements encoding.TextMarshaler
	cFlagValUnmarshaler                            // T implements json.Unmarshaler
	cFlagPtrUnmarshaler                            // *T implements json.Unmarshaler
	cFlagValTextUnmarshaler                        // T implements encoding.TextUnmarshaler
	cFlagPtrTextUnmarshaler                        // *T implements encoding.TextUnmarshaler
	cFlagValIsZeroer                               // T implements IsZero() bool
	cFlagPtrIsZeroer                               // *T implements IsZero() bool
	cFlagByteSlice                                 // []uint8 encoded as base64 string
	cFlagRawMessage                                // json.RawMessage
	cFlagJSONNumber                                // json.Number
	cFlagEmptyInterface                            // any / interface{}
	cFlagMapStringAny                              // unnamed map[string]any
	cFlagMapStringStr                              // unnamed map[string]string
)

type embedStep struct {
	offset   uintptr
	indirect bool    // field at offset is a *Struct pointer
	elemType *rtType // pointed-to struct type when indirect == true
}

type fieldCodec struct {
	name         string
	quotedHeader string // `"name":` (HTML-escaped)
	quotedRawHdr string // `"name":` (non-HTML-escaped)
	nameHash     uint32
	offset       uintptr
	path         []embedStep // non-nil only for multi-level promoted fields
	codec        *typeCodec
	omitEmpty    bool
	omitZero     bool
	stringWrap   bool
}

type hashSlot struct {
	hash     uint32
	fieldIdx int16 // -1 means empty slot
}

type structCodec struct {
	typeName string
	fields   []fieldCodec
	hashMask uint32
	hashTab  []hashSlot
}

type typeCodec struct {
	typ       *rtType
	ptrType   *rtType
	kind      rtKind
	size      uintptr
	flags     codecFlags
	elemCodec *typeCodec
	keyCodec  *typeCodec
	arrayLen  int
	st        *structCodec
}

// Lock-free open-addressed read snapshot keyed by *rtType pointer address.
type codecCacheEntry struct {
	key *rtType
	val *typeCodec
}

type codecCacheSnap struct {
	mask    uint32
	count   int
	entries []codecCacheEntry
}

func (s *codecCacheSnap) lookup(t *rtType) *typeCodec {
	if s == nil || len(s.entries) == 0 {
		return nil
	}
	h := ptrHash(t)
	idx := h & s.mask
	for {
		e := s.entries[idx]
		if e.key == t {
			return e.val
		}
		if e.key == nil {
			return nil
		}
		idx = (idx + 1) & s.mask
	}
}

func ptrHash(t *rtType) uint32 {
	x := uint64(uintptr(unsafe.Pointer(t)))
	x ^= x >> 16
	x *= 0x7feb352d
	x ^= x >> 15
	return uint32(x)
}

var (
	codecSnap      atomic.Pointer[codecCacheSnap]
	codecBuildMu   sync.Mutex
	inProgress     map[*rtType]*typeCodec
	pendingPublish []*typeCodec

	ifaceInitOnce      sync.Once
	marshalerIfaceT    *rtType
	unmarshalerIfaceT  *rtType
	textAppenderIfaceT *rtType
	textMarshalIfaceT  *rtType
	textUnmarshIfaceT  *rtType
	isZeroerIfaceT     *rtType
	rawMessageExactT   *rtType
	jsonNumberExactT   *rtType
	stringMapAnyExactT *rtType
	stringMapStrExactT *rtType
)

func ensureKnownTypes() {
	ifaceInitOnce.Do(func() {
		marshalerIfaceT = rtTypeOf((*Marshaler)(nil)).elem()
		unmarshalerIfaceT = rtTypeOf((*Unmarshaler)(nil)).elem()
		textAppenderIfaceT = rtTypeOf((*encoding.TextAppender)(nil)).elem()
		textMarshalIfaceT = rtTypeOf((*encoding.TextMarshaler)(nil)).elem()
		textUnmarshIfaceT = rtTypeOf((*encoding.TextUnmarshaler)(nil)).elem()
		isZeroerIfaceT = rtTypeOf((*isZeroer)(nil)).elem()
		rawMessageExactT = rtTypeOf((*RawMessage)(nil)).elem()
		jsonNumberExactT = rtTypeOf((*Number)(nil)).elem()
		stringMapAnyExactT = rtTypeOf((*map[string]any)(nil)).elem()
		stringMapStrExactT = rtTypeOf((*map[string]string)(nil)).elem()
	})
}

// Warmup precompiles and caches the JSON codec metadata for T (and *T) so the
// first Marshal or Unmarshal call on real-time paths performs zero metadata
// allocations.
func Warmup[T any]() {
	ensureKnownTypes()
	ptrT := rtTypeOf((*T)(nil))
	if ptrT != nil {
		_ = getCodec(ptrT)
		if elem := ptrT.elem(); elem != nil {
			_ = getCodec(elem)
		}
	}
}

func abiToReflectType(t *rtType) reflect.Type {
	if t == nil {
		return nil
	}
	var box any
	*(*rtIface)(unsafe.Pointer(&box)) = rtIface{value: nil, typ: t}
	return reflect.TypeOf(box)
}

func makePtrAbiType(elem *rtType) *rtType {
	return &rtType{
		size: unsafe.Sizeof(uintptr(0)),
		data: unsafe.Pointer(elem),
		kind: kindPointer,
	}
}

func getCodec(t *rtType) *typeCodec {
	if t == nil {
		return nil
	}
	if snap := codecSnap.Load(); snap != nil {
		if c := snap.lookup(t); c != nil {
			return c
		}
	}
	ensureKnownTypes()

	codecBuildMu.Lock()
	if snap := codecSnap.Load(); snap != nil {
		if c := snap.lookup(t); c != nil {
			codecBuildMu.Unlock()
			return c
		}
	}
	if inProgress == nil {
		inProgress = make(map[*rtType]*typeCodec)
	}
	c := buildCodecLocked(t)
	if len(inProgress) == 0 && len(pendingPublish) > 0 {
		publishCodecsLocked(pendingPublish)
		pendingPublish = pendingPublish[:0]
	}
	codecBuildMu.Unlock()
	return c
}

func publishCodecsLocked(batch []*typeCodec) {
	old := codecSnap.Load()
	oldCount := 0
	if old != nil {
		oldCount = old.count
	}
	need := oldCount + len(batch)
	newCap := uint32(32)
	for int(newCap) < need*2 {
		newCap <<= 1
	}
	entries := make([]codecCacheEntry, newCap)
	mask := newCap - 1
	count := 0

	insert := func(k *rtType, v *typeCodec) {
		idx := ptrHash(k) & mask
		for {
			if entries[idx].key == nil {
				entries[idx] = codecCacheEntry{key: k, val: v}
				count++
				return
			}
			if entries[idx].key == k {
				return
			}
			idx = (idx + 1) & mask
		}
	}

	if old != nil {
		for _, e := range old.entries {
			if e.key != nil {
				insert(e.key, e.val)
			}
		}
	}
	for _, c := range batch {
		insert(c.typ, c)
	}
	codecSnap.Store(&codecCacheSnap{
		mask:    mask,
		count:   count,
		entries: entries,
	})
}

func buildCodecLocked(t *rtType) *typeCodec {
	if snap := codecSnap.Load(); snap != nil {
		if c := snap.lookup(t); c != nil {
			return c
		}
	}
	if c, ok := inProgress[t]; ok {
		return c
	}

	c := &typeCodec{
		typ:     t,
		ptrType: makePtrAbiType(t),
		kind:    t.kind,
		size:    t.size,
	}
	inProgress[t] = c

	if t == rawMessageExactT || (rawMessageExactT != nil && len(t.name()) > 0 && t.name() == rawMessageExactT.name() && t.kind == rawMessageExactT.kind) {
		c.flags |= cFlagRawMessage
	}
	if t == jsonNumberExactT || (jsonNumberExactT != nil && len(t.name()) > 0 && t.name() == jsonNumberExactT.name() && t.kind == jsonNumberExactT.kind) {
		c.flags |= cFlagJSONNumber
	}

	if t.kind != kindInterface {
		tPtr := unsafe.Pointer(t)
		pPtr := unsafe.Pointer(c.ptrType)
		if reflect_implements(tPtr, unsafe.Pointer(marshalerIfaceT)) {
			c.flags |= cFlagValMarshaler
		} else if t.kind != kindPointer && reflect_implements(pPtr, unsafe.Pointer(marshalerIfaceT)) {
			c.flags |= cFlagPtrMarshaler
		}
		if reflect_implements(tPtr, unsafe.Pointer(textAppenderIfaceT)) {
			c.flags |= cFlagValTextAppender
		} else if t.kind != kindPointer && reflect_implements(pPtr, unsafe.Pointer(textAppenderIfaceT)) {
			c.flags |= cFlagPtrTextAppender
		}
		if reflect_implements(tPtr, unsafe.Pointer(textMarshalIfaceT)) {
			c.flags |= cFlagValTextMarshaler
		} else if t.kind != kindPointer && reflect_implements(pPtr, unsafe.Pointer(textMarshalIfaceT)) {
			c.flags |= cFlagPtrTextMarshaler
		}
		if reflect_implements(tPtr, unsafe.Pointer(unmarshalerIfaceT)) {
			c.flags |= cFlagValUnmarshaler
		} else if t.kind != kindPointer && reflect_implements(pPtr, unsafe.Pointer(unmarshalerIfaceT)) {
			c.flags |= cFlagPtrUnmarshaler
		}
		if reflect_implements(tPtr, unsafe.Pointer(textUnmarshIfaceT)) {
			c.flags |= cFlagValTextUnmarshaler
		} else if t.kind != kindPointer && reflect_implements(pPtr, unsafe.Pointer(textUnmarshIfaceT)) {
			c.flags |= cFlagPtrTextUnmarshaler
		}
		if reflect_implements(tPtr, unsafe.Pointer(isZeroerIfaceT)) {
			c.flags |= cFlagValIsZeroer
		} else if t.kind != kindPointer && reflect_implements(pPtr, unsafe.Pointer(isZeroerIfaceT)) {
			c.flags |= cFlagPtrIsZeroer
		}
	}

	u := t.underlying()
	switch c.kind {
	case kindPointer:
		elem := t.elem()
		if elem != nil {
			c.elemCodec = buildCodecLocked(elem)
		}
	case kindSlice:
		elem := t.elem()
		if elem != nil {
			c.elemCodec = buildCodecLocked(elem)
			if elem.kind == kindUint8 &&
				(c.elemCodec.flags&(cFlagValMarshaler|cFlagPtrMarshaler|cFlagValTextMarshaler|cFlagPtrTextMarshaler|cFlagValTextAppender|cFlagPtrTextAppender)) == 0 {
				c.flags |= cFlagByteSlice
			}
		}
	case kindArray:
		if u != nil && u.data != nil {
			ad := (*rtArrayTypeData)(u.data)
			c.arrayLen = int(ad.length)
			if ad.elementType != nil {
				c.elemCodec = buildCodecLocked(ad.elementType)
			}
		}
	case kindMap:
		if u != nil && u.data != nil {
			md := (*rtMapTypeData)(u.data)
			if md.keyType != nil {
				c.keyCodec = buildCodecLocked(md.keyType)
			}
			if md.elementType != nil {
				c.elemCodec = buildCodecLocked(md.elementType)
			}
			if t.name() == "" && md.keyType != nil && md.keyType.kind == kindString && md.keyType.name() == "" && md.elementType != nil && md.elementType.name() == "" {
				if md.elementType.kind == kindString {
					c.flags |= cFlagMapStringStr
				} else if md.elementType.kind == kindInterface && !md.elementType.hasInterfaceMethods() {
					c.flags |= cFlagMapStringAny
				}
			}
		}
	case kindStruct:
		c.st = buildStructCodecLocked(t)
	case kindInterface:
		if !t.hasInterfaceMethods() {
			c.flags |= cFlagEmptyInterface
		}
	}

	delete(inProgress, t)
	pendingPublish = append(pendingPublish, c)
	return c
}

// splitFieldName splits a struct field record's name string into the
// field's name and its encoded tag.
func splitFieldName(s string) (name, tag string) {
	for i := 0; i < len(s); i++ {
		if s[i] == 0 {
			return s[:i], s[i+1:]
		}
	}
	return s, ""
}

func decodeRawFieldTag(raw string) (cleanTag string, embedded bool) {
	cleanTag = raw
	if len(cleanTag) > 0 && (cleanTag[0] == 0 || cleanTag[0] == 1) {
		embedded = true
		cleanTag = cleanTag[1:]
	}
	if len(cleanTag) > 0 && cleanTag[0] == 2 {
		end := 1
		for end < len(cleanTag) && cleanTag[end] != 2 {
			end++
		}
		if end < len(cleanTag) {
			cleanTag = cleanTag[end+1:]
		}
	}
	return cleanTag, embedded
}

func isExportedIdent(name string) bool {
	if name == "" {
		return false
	}
	r, _ := utf8.DecodeRuneInString(name)
	return unicode.IsUpper(r)
}

func (c *typeCodec) hasCustomMarshaler() bool {
	return (c.flags & (cFlagValMarshaler | cFlagPtrMarshaler | cFlagValTextAppender | cFlagPtrTextAppender | cFlagValTextMarshaler | cFlagPtrTextMarshaler)) != 0
}

func (c *typeCodec) hasCustomUnmarshaler() bool {
	return (c.flags & (cFlagValUnmarshaler | cFlagPtrUnmarshaler | cFlagValTextUnmarshaler | cFlagPtrTextUnmarshaler)) != 0
}

type structWalkNode struct {
	typ  *rtType
	path []embedStep
}

type candidateField struct {
	name       string
	tagged     bool
	depth      int
	order      int
	offset     uintptr
	path       []embedStep
	typ        *rtType
	omitEmpty  bool
	omitZero   bool
	stringWrap bool
}

func buildStructCodecLocked(root *rtType) *structCodec {
	sc := &structCodec{
		typeName: root.name(),
	}
	u := root.underlying()
	if u == nil || u.data == nil {
		return sc
	}

	queue := []structWalkNode{{typ: root, path: nil}}
	visited := make(map[*rtType]bool)
	var candidates []candidateField
	depth := 0
	orderSeq := 0

	for len(queue) > 0 {
		var nextQueue []structWalkNode
		for _, node := range queue {
			if visited[node.typ] {
				continue
			}
			visited[node.typ] = true

			nu := node.typ.underlying()
			if nu == nil || nu.data == nil {
				continue
			}
			sd := (*rtStructTypeData)(nu.data)
			for i := 0; i < len(sd.fields()); i++ {
				rf := sd.fields()[i]
				fieldName, rawTag := splitFieldName(rf.name)
				tagStr, isEmbedded := decodeRawFieldTag(rawTag)
				exported := isExportedIdent(fieldName)

				if !exported && !isEmbedded {
					continue
				}

				pt, hasJSONTag := parseStructTag(tagStr)
				if pt.ignore {
					continue
				}

				if isEmbedded && (!hasJSONTag || pt.name == "") {
					ft := rf.dataType
					indirect := false
					if ft != nil && ft.kind == kindPointer {
						ft = ft.elem()
						indirect = true
					}
					if ft != nil && ft.kind == kindStruct {
						fc := buildCodecLocked(rf.dataType)
						if !fc.hasCustomMarshaler() && !fc.hasCustomUnmarshaler() {
							nextPath := make([]embedStep, len(node.path)+1)
							copy(nextPath, node.path)
							nextPath[len(node.path)] = embedStep{
								offset:   rf.offset,
								indirect: indirect,
								elemType: ft,
							}
							nextQueue = append(nextQueue, structWalkNode{
								typ:  ft,
								path: nextPath,
							})
							continue
						}
					}
					if !exported {
						continue
					}
				}

				if !exported {
					continue
				}

				jsonName := fieldName
				tagged := false
				if hasJSONTag && pt.name != "" {
					jsonName = pt.name
					tagged = true
				}

				var fullPath []embedStep
				if len(node.path) > 0 {
					fullPath = make([]embedStep, len(node.path)+1)
					copy(fullPath, node.path)
					fullPath[len(node.path)] = embedStep{offset: rf.offset}
				}

				candidates = append(candidates, candidateField{
					name:       jsonName,
					tagged:     tagged,
					depth:      depth,
					order:      orderSeq,
					offset:     rf.offset,
					path:       fullPath,
					typ:        rf.dataType,
					omitEmpty:  pt.omitEmpty,
					omitZero:   pt.omitZero,
					stringWrap: pt.stringWrap,
				})
				orderSeq++
			}
		}
		queue = nextQueue
		depth++
	}

	var winners []candidateField
	for i := 0; i < len(candidates); i++ {
		ci := candidates[i]
		dominated := false
		ambiguous := false
		for j := 0; j < len(candidates); j++ {
			if i == j || candidates[j].name != ci.name {
				continue
			}
			cj := candidates[j]
			if cj.depth < ci.depth {
				dominated = true
				break
			}
			if cj.depth == ci.depth {
				if cj.tagged && !ci.tagged {
					dominated = true
					break
				}
				if cj.tagged == ci.tagged {
					ambiguous = true
				}
			}
		}
		if !dominated && !ambiguous {
			winners = append(winners, ci)
		}
	}

	for i := 1; i < len(winners); i++ {
		cur := winners[i]
		j := i - 1
		for j >= 0 && winners[j].order > cur.order {
			winners[j+1] = winners[j]
			j--
		}
		winners[j+1] = cur
	}

	sc.fields = make([]fieldCodec, len(winners))
	for i := 0; i < len(winners); i++ {
		w := winners[i]
		fc := buildCodecLocked(w.typ)

		var qHTML []byte
		qHTML = appendQuotedString(qHTML, w.name, true)
		qHTML = append(qHTML, ':')

		var qRaw []byte
		qRaw = appendQuotedString(qRaw, w.name, false)
		qRaw = append(qRaw, ':')

		sc.fields[i] = fieldCodec{
			name:         w.name,
			quotedHeader: string(qHTML),
			quotedRawHdr: string(qRaw),
			nameHash:     fnvHashStr(w.name),
			offset:       w.offset,
			path:         w.path,
			codec:        fc,
			omitEmpty:    w.omitEmpty,
			omitZero:     w.omitZero,
			stringWrap:   w.stringWrap,
		}
	}

	if len(sc.fields) > 8 {
		capPow2 := uint32(16)
		for int(capPow2) < len(sc.fields)*2 {
			capPow2 <<= 1
		}
		sc.hashMask = capPow2 - 1
		sc.hashTab = make([]hashSlot, capPow2)
		for i := range sc.hashTab {
			sc.hashTab[i].fieldIdx = -1
		}
		for i := range sc.fields {
			h := sc.fields[i].nameHash
			idx := h & sc.hashMask
			for sc.hashTab[idx].fieldIdx >= 0 {
				idx = (idx + 1) & sc.hashMask
			}
			sc.hashTab[idx] = hashSlot{hash: h, fieldIdx: int16(i)}
		}
	}

	return sc
}

func (sc *structCodec) lookupField(key []byte) *fieldCodec {
	if len(sc.hashTab) > 0 {
		h := fnvHashBytes(key)
		idx := h & sc.hashMask
		for {
			slot := sc.hashTab[idx]
			if slot.fieldIdx < 0 {
				break
			}
			if slot.hash == h {
				f := &sc.fields[slot.fieldIdx]
				if bytesEqualStr(key, f.name) {
					return f
				}
			}
			idx = (idx + 1) & sc.hashMask
		}
	} else {
		for i := 0; i < len(sc.fields); i++ {
			if bytesEqualStr(key, sc.fields[i].name) {
				return &sc.fields[i]
			}
		}
	}

	for i := 0; i < len(sc.fields); i++ {
		if equalFoldBytes(key, sc.fields[i].name) {
			return &sc.fields[i]
		}
	}
	return nil
}

func resolveFieldReadPtr(base unsafe.Pointer, f *fieldCodec) unsafe.Pointer {
	if f.path == nil {
		return unsafe.Add(base, f.offset)
	}
	cur := base
	for i := 0; i < len(f.path); i++ {
		step := f.path[i]
		cur = unsafe.Add(cur, step.offset)
		if step.indirect {
			cur = *(*unsafe.Pointer)(cur)
			if cur == nil {
				return nil
			}
		}
	}
	return cur
}

func resolveFieldWritePtr(base unsafe.Pointer, f *fieldCodec) unsafe.Pointer {
	if f.path == nil {
		return unsafe.Add(base, f.offset)
	}
	cur := base
	for i := 0; i < len(f.path); i++ {
		step := f.path[i]
		cur = unsafe.Add(cur, step.offset)
		if step.indirect {
			p := *(*unsafe.Pointer)(cur)
			if p == nil {
				p = reflect_alloc(step.elemType.size)
				*(*unsafe.Pointer)(cur) = p
			}
			cur = p
		}
	}
	return cur
}
