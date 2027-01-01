package json

import (
	"bytes"
	"encoding"
	"encoding/base64"
	"errors"
	"math"
	"strconv"
	"sync"
	"unsafe"
)

// emptySliceBacking provides a non-nil address for empty JSON arrays `[]`
// decoded into nil Go slices so `len(s) == 0 && s != nil`.
var emptySliceBacking byte

type decState struct {
	data            []byte
	immutableSrc    string
	hasImmutableSrc bool
	pos             int
	useNumber       bool
	disallowUnknown bool

	keyScratch    [256]byte
	keyOverflow   []byte
	strScratch    [512]byte
	strOverflow   []byte
	wrapScratch   [128]byte
	mapKeyScratch [64]byte
	mapValScratch [128]byte
	tmpMapStr     string
}

var (
	decPoolMu    sync.Mutex
	decPoolSlots [4]decState
	decPoolInUse [4]bool
	decPoolIdx   [4]*decState
)

func acquireDecState() (*decState, int) {
	decPoolMu.Lock()
	for i := 0; i < len(decPoolSlots); i++ {
		if !decPoolInUse[i] {
			decPoolInUse[i] = true
			if decPoolIdx[i] == nil {
				decPoolIdx[i] = &decPoolSlots[i]
			}
			d := decPoolIdx[i]
			decPoolMu.Unlock()
			d.reset()
			return d, i
		}
	}
	decPoolMu.Unlock()
	d := &decState{}
	d.reset()
	return d, -1
}

func releaseDecState(d *decState, slot int) {
	d.data = nil
	d.immutableSrc = ""
	d.hasImmutableSrc = false
	if slot >= 0 {
		decPoolMu.Lock()
		decPoolInUse[slot] = false
		decPoolMu.Unlock()
	}
}

func (d *decState) reset() {
	d.data = nil
	d.immutableSrc = ""
	d.hasImmutableSrc = false
	d.pos = 0
	d.useNumber = false
	d.disallowUnknown = false
}

func (d *decState) initBytes(data []byte) {
	d.data = data
	d.immutableSrc = ""
	d.hasImmutableSrc = false
	d.pos = 0
}

func (d *decState) initString(data string) {
	if len(data) > 0 {
		d.data = unsafe.Slice(unsafe.StringData(data), len(data))
	} else {
		d.data = nil
	}
	d.immutableSrc = data
	d.hasImmutableSrc = true
	d.pos = 0
}

// Unmarshal parses JSON-encoded data and stores the result in the value
// pointed to by v.
func Unmarshal(data []byte, v any) error {
	pos, err := validateTopLevelJSON(data)
	if err != nil {
		return err
	}
	ef := *(*rtIface)(unsafe.Pointer(&v))
	if ef.typ == nil {
		return &InvalidUnmarshalError{Type: nil}
	}
	if ef.typ.kind != kindPointer {
		return &InvalidUnmarshalError{Type: abiToReflectType(ef.typ)}
	}
	if ef.value == nil {
		return &InvalidUnmarshalError{Type: abiToReflectType(ef.typ)}
	}

	ptrCodec := getCodec(ef.typ)
	d, slot := acquireDecState()
	d.initBytes(data)
	d.pos = pos
	err = d.decodeIntoPtrTarget(ef.value, ptrCodec)
	releaseDecState(d, slot)
	return err
}

// UnmarshalPtr parses JSON-encoded data directly into *v without boxing v into
// an any interface.
func UnmarshalPtr[T any](data []byte, v *T) error {
	pos, err := validateTopLevelJSON(data)
	if err != nil {
		return err
	}
	ptrT := rtTypeOf((*T)(nil))
	if v == nil {
		return &InvalidUnmarshalError{Type: abiToReflectType(ptrT)}
	}

	ptrCodec := getCodec(ptrT)
	d, slot := acquireDecState()
	d.initBytes(data)
	d.pos = pos
	err = d.decodeIntoPtrTarget(unsafe.Pointer(v), ptrCodec)
	releaseDecState(d, slot)
	return err
}

// UnmarshalString parses JSON-encoded string data into v, slicing unescaped
// string values directly from data without per-string heap allocations.
func UnmarshalString(data string, v any) error {
	var raw []byte
	if len(data) > 0 {
		raw = unsafe.Slice(unsafe.StringData(data), len(data))
	}
	pos, err := validateTopLevelJSON(raw)
	if err != nil {
		return err
	}
	ef := *(*rtIface)(unsafe.Pointer(&v))
	if ef.typ == nil {
		return &InvalidUnmarshalError{Type: nil}
	}
	if ef.typ.kind != kindPointer {
		return &InvalidUnmarshalError{Type: abiToReflectType(ef.typ)}
	}
	if ef.value == nil {
		return &InvalidUnmarshalError{Type: abiToReflectType(ef.typ)}
	}

	ptrCodec := getCodec(ef.typ)
	d, slot := acquireDecState()
	d.initString(data)
	d.pos = pos
	err = d.decodeIntoPtrTarget(ef.value, ptrCodec)
	releaseDecState(d, slot)
	return err
}

// UnmarshalStringPtr parses immutable string JSON into *v without interface
// boxing and slices unescaped JSON strings directly out of data with zero
// string allocations.
func UnmarshalStringPtr[T any](data string, v *T) error {
	var raw []byte
	if len(data) > 0 {
		raw = unsafe.Slice(unsafe.StringData(data), len(data))
	}
	pos, err := validateTopLevelJSON(raw)
	if err != nil {
		return err
	}
	ptrT := rtTypeOf((*T)(nil))
	if v == nil {
		return &InvalidUnmarshalError{Type: abiToReflectType(ptrT)}
	}

	ptrCodec := getCodec(ptrT)
	d, slot := acquireDecState()
	d.initString(data)
	d.pos = pos
	err = d.decodeIntoPtrTarget(unsafe.Pointer(v), ptrCodec)
	releaseDecState(d, slot)
	return err
}

func validateTopLevelJSON(data []byte) (int, error) {
	pos := skipSpace(data, 0)
	if pos >= len(data) {
		return 0, newSyntaxError("unexpected end of JSON input", len(data))
	}
	end, errOff, ok := scanJSONValue(data, pos)
	if !ok {
		return 0, syntaxErrorAt(data, errOff)
	}
	if trail := skipSpace(data, end); trail != len(data) {
		return 0, newSyntaxError("invalid character "+describeInvalidByte(data[trail])+" after top-level value", trail)
	}
	return pos, nil
}

// decodeIntoPtrTarget decodes into elemPtr, where ptrCodec is *Elem.
func (d *decState) decodeIntoPtrTarget(elemPtr unsafe.Pointer, ptrCodec *typeCodec) error {
	if ptrCodec.elemCodec == nil {
		return &InvalidUnmarshalError{Type: abiToReflectType(ptrCodec.typ)}
	}
	return d.decodeValue(elemPtr, ptrCodec.elemCodec, false, "", "")
}

func (d *decState) isNullAhead() bool {
	p := d.pos
	return p+4 <= len(d.data) && d.data[p] == 'n' && d.data[p+1] == 'u' && d.data[p+2] == 'l' && d.data[p+3] == 'l'
}

func (d *decState) typeError(valDesc string, tc *typeCodec, structName, fieldName string) error {
	return &UnmarshalTypeError{
		Value:  valDesc,
		Type:   abiToReflectType(tc.typ),
		Offset: int64(d.pos + 1),
		Struct: structName,
		Field:  fieldName,
	}
}

func tokenKindLabel(c byte) string {
	switch c {
	case '{':
		return "object"
	case '[':
		return "array"
	case '"':
		return "string"
	case 't', 'f':
		return "bool"
	case 'n':
		return "null"
	default:
		return "number"
	}
}

// decodeValue decodes the well-formed JSON value at d.data[d.pos:] into ptr
// (address of a value described by tc).
func (d *decState) decodeValue(ptr unsafe.Pointer, tc *typeCodec, stringWrap bool, structName, fieldName string) error {
	d.pos = skipSpace(d.data, d.pos)

	// Unwrap `,string` outer quotes before delegating to scalar/pointer decoding.
	if stringWrap {
		if d.isNullAhead() {
			d.pos += 4
			if tc.kind == kindPointer {
				*(*unsafe.Pointer)(ptr) = nil
			}
			return nil
		}
		if d.data[d.pos] != '"' {
			return d.typeError(tokenKindLabel(d.data[d.pos]), tc, structName, fieldName)
		}
		strStart := d.pos
		strEnd, hasEsc, _, _ := scanStringLiteral(d.data, strStart)
		d.pos = strEnd

		var inner []byte
		if !hasEsc {
			inner = d.data[strStart+1 : strEnd-1]
		} else {
			var ok bool
			inner, ok = d.unescapeIntoStrScratch(d.data[strStart+1 : strEnd-1])
			if !ok {
				return newSyntaxError("invalid escaped string in ,string field", strStart)
			}
		}

		// Dereference/allocate pointer targets before parsing inner literal.
		targetPtr := ptr
		targetCodec := tc
		for targetCodec.kind == kindPointer {
			if len(inner) == 4 && bytesEqualStr(inner, "null") {
				*(*unsafe.Pointer)(targetPtr) = nil
				return nil
			}
			elemP := *(*unsafe.Pointer)(targetPtr)
			if elemP == nil {
				elemP = reflect_alloc(targetCodec.elemCodec.size)
				*(*unsafe.Pointer)(targetPtr) = elemP
			}
			targetPtr = elemP
			targetCodec = targetCodec.elemCodec
		}

		// Validate inner JSON token and decode with zero-allocation buffer swap.
		var innerBuf []byte
		if !hasEsc {
			innerBuf = inner
		} else if len(inner) <= len(d.wrapScratch) {
			n := copy(d.wrapScratch[:], inner)
			innerBuf = d.wrapScratch[:n]
		} else {
			innerBuf = make([]byte, len(inner))
			copy(innerBuf, inner)
		}
		inPos, err := validateTopLevelJSON(innerBuf)
		if err != nil {
			return d.typeError("string", targetCodec, structName, fieldName)
		}
		savedData, savedPos, savedImm, savedHasImm := d.data, d.pos, d.immutableSrc, d.hasImmutableSrc
		d.data = innerBuf
		d.pos = inPos
		if !hasEsc && d.hasImmutableSrc {
			d.immutableSrc = savedImm[strStart+1 : strEnd-1]
		} else {
			d.hasImmutableSrc = false
			d.immutableSrc = ""
		}
		err = d.decodeValue(targetPtr, targetCodec, false, structName, fieldName)
		d.data, d.pos, d.immutableSrc, d.hasImmutableSrc = savedData, savedPos, savedImm, savedHasImm
		return err
	}

	// Pointer indirection: JSON null clears pointer; non-null allocates if nil
	// unless *T itself has no elemCodec.
	if tc.kind == kindPointer {
		if d.isNullAhead() {
			d.pos += 4
			*(*unsafe.Pointer)(ptr) = nil
			return nil
		}
		dp := *(*unsafe.Pointer)(ptr)
		if dp == nil {
			dp = reflect_alloc(tc.elemCodec.size)
			*(*unsafe.Pointer)(ptr) = dp
		}
		return d.decodeValue(dp, tc.elemCodec, false, structName, fieldName)
	}

	// Fast path for json.RawMessage (copies verbatim, reusing existing slice cap!).
	if (tc.flags & cFlagRawMessage) != 0 {
		valStart := d.pos
		valEnd, _, _ := scanJSONValue(d.data, valStart)
		d.pos = valEnd
		raw := d.data[valStart:valEnd]
		sh := (*rtSlice)(ptr)
		if sh.cap >= len(raw) && sh.array != nil {
			dst := unsafe.Slice((*byte)(sh.array), sh.cap)[:len(raw)]
			copy(dst, raw)
			sh.len = len(raw)
		} else {
			dup := make([]byte, len(raw))
			copy(dup, raw)
			sh.array = unsafe.Pointer(unsafe.SliceData(dup))
			sh.len = len(dup)
			sh.cap = cap(dup)
		}
		return nil
	}

	// Custom json.Unmarshaler / encoding.TextUnmarshaler.
	if (tc.flags & (cFlagPtrUnmarshaler | cFlagValUnmarshaler)) != 0 {
		valStart := d.pos
		valEnd, _, _ := scanJSONValue(d.data, valStart)
		d.pos = valEnd
		raw := d.data[valStart:valEnd]
		var u Unmarshaler
		if (tc.flags & cFlagPtrUnmarshaler) != 0 {
			*(*rtIface)(unsafe.Pointer(&u)) = makeNonEmptyIface(ptr, tc.ptrType, unmarshalerIfaceT)
		} else {
			*(*rtIface)(unsafe.Pointer(&u)) = makeNonEmptyIface(ptr, tc.typ, unmarshalerIfaceT)
		}
		return u.UnmarshalJSON(raw)
	}

	if (tc.flags & (cFlagPtrTextUnmarshaler | cFlagValTextUnmarshaler)) != 0 {
		if d.isNullAhead() {
			d.pos += 4
			return nil
		}
		if d.data[d.pos] != '"' {
			return d.typeError(tokenKindLabel(d.data[d.pos]), tc, structName, fieldName)
		}
		strStart := d.pos
		strEnd, hasEsc, _, _ := scanStringLiteral(d.data, strStart)
		d.pos = strEnd
		var txt []byte
		if !hasEsc {
			txt = d.data[strStart+1 : strEnd-1]
		} else {
			var ok bool
			txt, ok = d.unescapeIntoStrScratch(d.data[strStart+1 : strEnd-1])
			if !ok {
				return syntaxErrorAt(d.data, strStart)
			}
		}
		var tu encoding.TextUnmarshaler
		if (tc.flags & cFlagPtrTextUnmarshaler) != 0 {
			*(*rtIface)(unsafe.Pointer(&tu)) = makeNonEmptyIface(ptr, tc.ptrType, textUnmarshIfaceT)
		} else {
			*(*rtIface)(unsafe.Pointer(&tu)) = makeNonEmptyIface(ptr, tc.typ, textUnmarshIfaceT)
		}
		return tu.UnmarshalText(txt)
	}

	// Fast path for json.Number.
	if (tc.flags & cFlagJSONNumber) != 0 {
		if d.isNullAhead() {
			d.pos += 4
			return nil
		}
		c := d.data[d.pos]
		if c == '"' {
			strStart := d.pos
			strEnd, hasEsc, _, _ := scanStringLiteral(d.data, strStart)
			d.pos = strEnd
			var s string
			if !hasEsc {
				s = d.sliceStringToken(strStart+1, strEnd-1)
			} else {
				unesc, ok := d.unescapeIntoStrScratch(d.data[strStart+1 : strEnd-1])
				if !ok {
					return syntaxErrorAt(d.data, strStart)
				}
				s = string(unesc)
			}
			if !isValidNumberString(s) {
				return errors.New("json: invalid number literal, trying to unmarshal " + string(d.data[strStart:strEnd]) + " into Number")
			}
			*(*string)(ptr) = s
			return nil
		}
		if c == '-' || (c >= '0' && c <= '9') {
			numStart := d.pos
			numEnd, _, _ := scanNumberLiteral(d.data, numStart)
			d.pos = numEnd
			*(*string)(ptr) = d.sliceStringToken(numStart, numEnd)
			return nil
		}
		return d.typeError(tokenKindLabel(c), tc, structName, fieldName)
	}

	switch tc.kind {
	case kindBool:
		if d.isNullAhead() {
			d.pos += 4
			return nil
		}
		if d.data[d.pos] == 't' {
			d.pos += 4
			*(*bool)(ptr) = true
			return nil
		}
		if d.data[d.pos] == 'f' {
			d.pos += 5
			*(*bool)(ptr) = false
			return nil
		}
		return d.typeError(tokenKindLabel(d.data[d.pos]), tc, structName, fieldName)

	case kindInt, kindInt8, kindInt16, kindInt32, kindInt64:
		if d.isNullAhead() {
			d.pos += 4
			return nil
		}
		c := d.data[d.pos]
		if c != '-' && (c < '0' || c > '9') {
			return d.typeError(tokenKindLabel(c), tc, structName, fieldName)
		}
		numStart := d.pos
		numEnd, _, _ := scanNumberLiteral(d.data, numStart)
		v, ok := parseSignedIntBytes(d.data[numStart:numEnd], intBitWidth(tc.kind))
		if !ok {
			err := d.typeError("number "+string(d.data[numStart:numEnd]), tc, structName, fieldName)
			d.pos = numEnd
			return err
		}
		d.pos = numEnd
		storeSignedInt(ptr, tc.kind, v)
		return nil

	case kindUint, kindUint8, kindUint16, kindUint32, kindUint64, kindUintptr:
		if d.isNullAhead() {
			d.pos += 4
			return nil
		}
		c := d.data[d.pos]
		if c != '-' && (c < '0' || c > '9') {
			return d.typeError(tokenKindLabel(c), tc, structName, fieldName)
		}
		numStart := d.pos
		numEnd, _, _ := scanNumberLiteral(d.data, numStart)
		v, ok := parseUnsignedIntBytes(d.data[numStart:numEnd], uintBitWidth(tc.kind))
		if !ok {
			err := d.typeError("number "+string(d.data[numStart:numEnd]), tc, structName, fieldName)
			d.pos = numEnd
			return err
		}
		d.pos = numEnd
		storeUnsignedInt(ptr, tc.kind, v)
		return nil

	case kindFloat32, kindFloat64:
		if d.isNullAhead() {
			d.pos += 4
			return nil
		}
		c := d.data[d.pos]
		if c != '-' && (c < '0' || c > '9') {
			return d.typeError(tokenKindLabel(c), tc, structName, fieldName)
		}
		numStart := d.pos
		numEnd, _, _ := scanNumberLiteral(d.data, numStart)
		tok := d.data[numStart:numEnd]
		bits := 64
		if tc.kind == kindFloat32 {
			bits = 32
		}
		// strconv.ParseFloat does not retain the transient string header.
		numView := unsafe.String(unsafe.SliceData(tok), len(tok))
		f, err := strconv.ParseFloat(numView, bits)
		if err != nil || math.IsInf(f, 0) || math.IsNaN(f) {
			uerr := d.typeError("number "+string(tok), tc, structName, fieldName)
			d.pos = numEnd
			return uerr
		}
		d.pos = numEnd
		if tc.kind == kindFloat32 {
			*(*float32)(ptr) = float32(f)
		} else {
			*(*float64)(ptr) = f
		}
		return nil

	case kindString:
		if d.isNullAhead() {
			d.pos += 4
			return nil
		}
		if d.data[d.pos] != '"' {
			return d.typeError(tokenKindLabel(d.data[d.pos]), tc, structName, fieldName)
		}
		strStart := d.pos
		strEnd, hasEsc, _, _ := scanStringLiteral(d.data, strStart)
		d.pos = strEnd
		if strEnd-strStart == 2 {
			*(*string)(ptr) = ""
			return nil
		}
		if !hasEsc {
			*(*string)(ptr) = d.sliceStringToken(strStart+1, strEnd-1)
			return nil
		}
		unesc, ok := d.unescapeIntoStrScratch(d.data[strStart+1 : strEnd-1])
		if !ok {
			return syntaxErrorAt(d.data, strStart)
		}
		*(*string)(ptr) = string(unesc)
		return nil

	case kindStruct:
		return d.decodeStruct(ptr, tc)

	case kindSlice:
		return d.decodeSlice(ptr, tc, structName, fieldName)

	case kindArray:
		return d.decodeArray(ptr, tc, structName, fieldName)

	case kindMap:
		return d.decodeMap(ptr, tc, structName, fieldName)

	case kindInterface:
		return d.decodeInterface(ptr, tc, structName, fieldName)

	default:
		return d.typeError(tokenKindLabel(d.data[d.pos]), tc, structName, fieldName)
	}
}

func (d *decState) sliceStringToken(start, end int) string {
	if start >= end {
		return ""
	}
	if d.hasImmutableSrc {
		return d.immutableSrc[start:end]
	}
	return string(d.data[start:end])
}

func (d *decState) unescapeIntoKeyScratch(inner []byte) ([]byte, bool) {
	if len(inner) <= len(d.keyScratch) {
		return unescapeJSONBytes(inner, d.keyScratch[:0])
	}
	return unescapeJSONBytes(inner, d.keyOverflow[:0])
}

func (d *decState) unescapeIntoStrScratch(inner []byte) ([]byte, bool) {
	if len(inner) <= len(d.strScratch) {
		return unescapeJSONBytes(inner, d.strScratch[:0])
	}
	out, ok := unescapeJSONBytes(inner, d.strOverflow[:0])
	d.strOverflow = out
	return out, ok
}

func (d *decState) decodeStruct(ptr unsafe.Pointer, tc *typeCodec) error {
	if d.isNullAhead() {
		d.pos += 4
		return nil
	}
	if d.data[d.pos] != '{' {
		return d.typeError(tokenKindLabel(d.data[d.pos]), tc, "", "")
	}
	sc := tc.st
	d.pos = skipSpace(d.data, d.pos+1)
	if d.data[d.pos] == '}' {
		d.pos++
		return nil
	}

	for {
		d.pos = skipSpace(d.data, d.pos)
		keyStart := d.pos
		keyEnd, hasEsc, _, _ := scanStringLiteral(d.data, keyStart)

		var keyBytes []byte
		if !hasEsc {
			keyBytes = d.data[keyStart+1 : keyEnd-1]
		} else {
			var ok bool
			keyBytes, ok = d.unescapeIntoKeyScratch(d.data[keyStart+1 : keyEnd-1])
			if !ok {
				return syntaxErrorAt(d.data, keyStart)
			}
		}

		d.pos = skipSpace(d.data, keyEnd)
		d.pos++ // skip ':'
		d.pos = skipSpace(d.data, d.pos)

		fc := sc.lookupField(keyBytes)
		if fc == nil {
			if d.disallowUnknown {
				return errors.New("json: unknown field \"" + string(keyBytes) + "\"")
			}
			valEnd, _, _ := scanJSONValue(d.data, d.pos)
			d.pos = valEnd
		} else {
			fp := resolveFieldWritePtr(ptr, fc)
			if err := d.decodeValue(fp, fc.codec, fc.stringWrap, sc.typeName, fc.name); err != nil {
				return err
			}
		}

		d.pos = skipSpace(d.data, d.pos)
		if d.data[d.pos] == '}' {
			d.pos++
			return nil
		}
		d.pos++ // skip ','
	}
}

func (d *decState) decodeSlice(ptr unsafe.Pointer, tc *typeCodec, structName, fieldName string) error {
	sh := (*rtSlice)(ptr)
	if d.isNullAhead() {
		d.pos += 4
		*sh = rtSlice{}
		return nil
	}

	// []byte accepts base64-encoded JSON string or JSON array of uint8 numbers.
	if (tc.flags&cFlagByteSlice) != 0 && d.data[d.pos] == '"' {
		strStart := d.pos
		strEnd, hasEsc, _, _ := scanStringLiteral(d.data, strStart)
		d.pos = strEnd
		var b64Src []byte
		if !hasEsc {
			b64Src = d.data[strStart+1 : strEnd-1]
		} else {
			var ok bool
			b64Src, ok = d.unescapeIntoStrScratch(d.data[strStart+1 : strEnd-1])
			if !ok {
				return syntaxErrorAt(d.data, strStart)
			}
		}

		maxDecoded := base64.StdEncoding.DecodedLen(len(b64Src))
		if sh.cap >= maxDecoded && (sh.array != nil || maxDecoded == 0) {
			var dst []byte
			if maxDecoded > 0 {
				dst = unsafe.Slice((*byte)(sh.array), sh.cap)[:maxDecoded]
			}
			n, err := base64.StdEncoding.Decode(dst, b64Src)
			if err != nil {
				return err
			}
			if sh.array == nil {
				sh.array = unsafe.Pointer(&emptySliceBacking)
			}
			sh.len = n
			return nil
		}
		buf := make([]byte, maxDecoded)
		n, err := base64.StdEncoding.Decode(buf, b64Src)
		if err != nil {
			return err
		}
		if maxDecoded == 0 {
			sh.array = unsafe.Pointer(&emptySliceBacking)
			sh.len = 0
			sh.cap = 0
			return nil
		}
		sh.array = unsafe.Pointer(unsafe.SliceData(buf))
		sh.len = n
		sh.cap = cap(buf)
		return nil
	}

	if d.data[d.pos] != '[' {
		return d.typeError(tokenKindLabel(d.data[d.pos]), tc, structName, fieldName)
	}
	d.pos = skipSpace(d.data, d.pos+1)
	if d.data[d.pos] == ']' {
		d.pos++
		if sh.array == nil {
			sh.array = unsafe.Pointer(&emptySliceBacking)
		}
		sh.len = 0
		return nil
	}

	elemCodec := tc.elemCodec
	elemSize := elemCodec.size
	idx := 0
	for {
		if idx >= sh.cap {
			newCap := sh.cap * 2
			if newCap < 4 {
				newCap = 4
			}
			var newData unsafe.Pointer
			if elemSize > 0 {
				newData = reflect_alloc(uintptr(newCap) * elemSize)
				if idx > 0 && sh.array != nil {
					reflect_memmove(newData, sh.array, uintptr(idx)*elemSize)
				}
			} else {
				newData = unsafe.Pointer(&emptySliceBacking)
			}
			sh.array = newData
			sh.cap = newCap
		}

		ep := unsafe.Add(sh.array, uintptr(idx)*elemSize)
		if idx < sh.len && elemSize > 0 {
			// Reset previously populated element before unmarshaling into reused slot.
			reflect_memzero(ep, elemSize)
		}
		if err := d.decodeValue(ep, elemCodec, false, structName, fieldName); err != nil {
			sh.len = idx
			return err
		}
		idx++

		d.pos = skipSpace(d.data, d.pos)
		if d.data[d.pos] == ']' {
			d.pos++
			sh.len = idx
			return nil
		}
		d.pos++ // skip ','
	}
}

func (d *decState) decodeArray(ptr unsafe.Pointer, tc *typeCodec, structName, fieldName string) error {
	if d.isNullAhead() {
		d.pos += 4
		return nil
	}
	if d.data[d.pos] != '[' {
		return d.typeError(tokenKindLabel(d.data[d.pos]), tc, structName, fieldName)
	}
	d.pos = skipSpace(d.data, d.pos+1)
	elemCodec := tc.elemCodec
	elemSize := elemCodec.size

	if d.data[d.pos] == ']' {
		d.pos++
		if tc.arrayLen > 0 && elemSize > 0 {
			reflect_memzero(ptr, uintptr(tc.arrayLen)*elemSize)
		}
		return nil
	}

	idx := 0
	for {
		if idx < tc.arrayLen {
			ep := unsafe.Add(ptr, uintptr(idx)*elemSize)
			if elemSize > 0 {
				reflect_memzero(ep, elemSize)
			}
			if err := d.decodeValue(ep, elemCodec, false, structName, fieldName); err != nil {
				return err
			}
		} else {
			// Discard excess JSON array elements per Go json semantics.
			valEnd, _, _ := scanJSONValue(d.data, d.pos)
			d.pos = valEnd
		}
		idx++

		d.pos = skipSpace(d.data, d.pos)
		if d.data[d.pos] == ']' {
			d.pos++
			if idx < tc.arrayLen && elemSize > 0 {
				reflect_memzero(unsafe.Add(ptr, uintptr(idx)*elemSize), uintptr(tc.arrayLen-idx)*elemSize)
			}
			return nil
		}
		d.pos++ // skip ','
	}
}

func (d *decState) decodeMap(ptr unsafe.Pointer, tc *typeCodec, structName, fieldName string) error {
	mp := (*rtMap)(ptr)
	if d.isNullAhead() {
		d.pos += 4
		*mp = rtMap{}
		return nil
	}
	if d.data[d.pos] != '{' {
		return d.typeError(tokenKindLabel(d.data[d.pos]), tc, structName, fieldName)
	}
	if tc.keyCodec == nil || tc.elemCodec == nil || !isSupportedDecodeMapKey(tc.keyCodec) {
		return d.typeError("object", tc, structName, fieldName)
	}

	// Fast native assignment for map[string]any and map[string]string.
	if (tc.flags & cFlagMapStringAny) != 0 {
		m := *(*map[string]any)(ptr)
		if m == nil {
			m = make(map[string]any)
			*(*map[string]any)(ptr) = m
		}
		return d.decodeObjectIntoMapAny(m)
	}
	if (tc.flags & cFlagMapStringStr) != 0 {
		m := *(*map[string]string)(ptr)
		if m == nil {
			m = make(map[string]string)
			*(*map[string]string)(ptr) = m
		}
		d.pos = skipSpace(d.data, d.pos+1)
		if d.data[d.pos] == '}' {
			d.pos++
			return nil
		}
		for {
			d.pos = skipSpace(d.data, d.pos)
			ks := d.pos
			ke, kEsc, _, _ := scanStringLiteral(d.data, ks)
			var keyStr string
			if !kEsc {
				keyStr = d.sliceStringToken(ks+1, ke-1)
			} else {
				kb, ok := d.unescapeIntoKeyScratch(d.data[ks+1 : ke-1])
				if !ok {
					return syntaxErrorAt(d.data, ks)
				}
				keyStr = string(kb)
			}
			d.pos = skipSpace(d.data, ke)
			d.pos++ // ':'
			d.pos = skipSpace(d.data, d.pos)
			d.tmpMapStr = ""
			if err := d.decodeValue(unsafe.Pointer(&d.tmpMapStr), tc.elemCodec, false, structName, fieldName); err != nil {
				return err
			}
			m[keyStr] = d.tmpMapStr
			d.tmpMapStr = ""
			d.pos = skipSpace(d.data, d.pos)
			if d.data[d.pos] == '}' {
				d.pos++
				return nil
			}
			d.pos++ // ','
		}
	}

	if mp.state == nil {
		created := reflect_mapMake(unsafe.Pointer(tc.keyCodec.typ), unsafe.Pointer(tc.elemCodec.typ), 0)
		*mp = *(*rtMap)(created)
	}

	d.pos = skipSpace(d.data, d.pos+1)
	if d.data[d.pos] == '}' {
		d.pos++
		return nil
	}

	var heapValPtr unsafe.Pointer
	if tc.elemCodec.size > uintptr(len(d.mapValScratch)) {
		heapValPtr = reflect_alloc(tc.elemCodec.size)
	}

	for {
		d.pos = skipSpace(d.data, d.pos)
		ks := d.pos
		ke, kEsc, _, _ := scanStringLiteral(d.data, ks)

		var keyBytes []byte
		if !kEsc {
			keyBytes = d.data[ks+1 : ke-1]
		} else {
			var ok bool
			keyBytes, ok = d.unescapeIntoKeyScratch(d.data[ks+1 : ke-1])
			if !ok {
				return syntaxErrorAt(d.data, ks)
			}
		}

		keyPtr, err := d.decodeMapKey(keyBytes, ks, ke, kEsc, tc.keyCodec, structName, fieldName)
		if err != nil {
			return err
		}

		d.pos = skipSpace(d.data, ke)
		d.pos++ // skip ':'
		d.pos = skipSpace(d.data, d.pos)

		valPtr := heapValPtr
		if valPtr == nil {
			valPtr = unsafe.Pointer(&d.mapValScratch[0])
		}
		if tc.elemCodec.size > 0 {
			reflect_memzero(valPtr, tc.elemCodec.size)
		}
		if err := d.decodeValue(valPtr, tc.elemCodec, false, structName, fieldName); err != nil {
			return err
		}
		reflect_mapAssign(ptr, keyPtr, valPtr)

		d.pos = skipSpace(d.data, d.pos)
		if d.data[d.pos] == '}' {
			d.pos++
			return nil
		}
		d.pos++ // skip ','
	}
}

func isSupportedDecodeMapKey(kc *typeCodec) bool {
	if (kc.flags & (cFlagPtrTextUnmarshaler | cFlagValTextUnmarshaler)) != 0 {
		return true
	}
	if kc.kind == kindPointer && kc.elemCodec != nil && (kc.elemCodec.flags&(cFlagPtrTextUnmarshaler|cFlagValTextUnmarshaler)) != 0 {
		return true
	}
	switch kc.kind {
	case kindString,
		kindInt, kindInt8, kindInt16, kindInt32, kindInt64,
		kindUint, kindUint8, kindUint16, kindUint32, kindUint64, kindUintptr:
		return true
	}
	return false
}

func (d *decState) decodeMapKey(keyBytes []byte, ks, ke int, kEsc bool, kc *typeCodec, structName, fieldName string) (unsafe.Pointer, error) {
	var kp unsafe.Pointer
	if kc.size <= uintptr(len(d.mapKeyScratch)) {
		kp = unsafe.Pointer(&d.mapKeyScratch[0])
		if kc.size > 0 {
			reflect_memzero(kp, kc.size)
		}
	} else {
		kp = reflect_alloc(kc.size)
	}

	if kc.kind == kindPointer && kc.elemCodec != nil && (kc.elemCodec.flags&(cFlagPtrTextUnmarshaler|cFlagValTextUnmarshaler)) != 0 {
		elemP := reflect_alloc(kc.elemCodec.size)
		var tu encoding.TextUnmarshaler
		concreteT := kc.elemCodec.typ
		if (kc.elemCodec.flags & cFlagPtrTextUnmarshaler) != 0 {
			concreteT = kc.typ
		}
		*(*rtIface)(unsafe.Pointer(&tu)) = makeNonEmptyIface(elemP, concreteT, textUnmarshIfaceT)
		if err := tu.UnmarshalText(keyBytes); err != nil {
			return nil, err
		}
		*(*unsafe.Pointer)(kp) = elemP
		return kp, nil
	}
	if (kc.flags & (cFlagPtrTextUnmarshaler | cFlagValTextUnmarshaler)) != 0 {
		var tu encoding.TextUnmarshaler
		if (kc.flags & cFlagPtrTextUnmarshaler) != 0 {
			*(*rtIface)(unsafe.Pointer(&tu)) = makeNonEmptyIface(kp, kc.ptrType, textUnmarshIfaceT)
		} else {
			*(*rtIface)(unsafe.Pointer(&tu)) = makeNonEmptyIface(kp, kc.typ, textUnmarshIfaceT)
		}
		if err := tu.UnmarshalText(keyBytes); err != nil {
			return nil, err
		}
		return kp, nil
	}

	switch kc.kind {
	case kindString:
		if !kEsc {
			*(*string)(kp) = d.sliceStringToken(ks+1, ke-1)
		} else {
			*(*string)(kp) = string(keyBytes)
		}
		return kp, nil
	case kindInt, kindInt8, kindInt16, kindInt32, kindInt64:
		v, ok := parseSignedIntBytes(keyBytes, intBitWidth(kc.kind))
		if !ok {
			return nil, d.typeError("number "+string(keyBytes), kc, structName, fieldName)
		}
		storeSignedInt(kp, kc.kind, v)
		return kp, nil
	case kindUint, kindUint8, kindUint16, kindUint32, kindUint64, kindUintptr:
		v, ok := parseUnsignedIntBytes(keyBytes, uintBitWidth(kc.kind))
		if !ok {
			return nil, d.typeError("number "+string(keyBytes), kc, structName, fieldName)
		}
		storeUnsignedInt(kp, kc.kind, v)
		return kp, nil
	default:
		return nil, d.typeError("string", kc, structName, fieldName)
	}
}

// decodeInterface decodes into an interface slot (supporting full untyped `any`
// as well as concrete values already occupying a non-empty interface).
func (d *decState) decodeInterface(ptr unsafe.Pointer, tc *typeCodec, structName, fieldName string) error {
	if d.isNullAhead() {
		d.pos += 4
		*(*rtIface)(ptr) = rtIface{}
		return nil
	}
	// If the interface currently holds a concrete pointer implementing Unmarshaler,
	// or is a non-empty interface:
	cur := *(*rtIface)(ptr)
	if (tc.flags & cFlagEmptyInterface) == 0 {
		if cur.typ != nil {
			concreteT := cur.typ
			if tc.typ.flags&rtTypeFlagNonEmptyIface != 0 {
				concreteT = (*rtItab)(unsafe.Pointer(cur.typ)).typ
			}
			if concreteT != nil && concreteT.kind == kindPointer && cur.value != nil {
				dyn := getCodec(concreteT)
				return d.decodeIntoPtrTarget(cur.value, dyn)
			}
		}
		return d.typeError(tokenKindLabel(d.data[d.pos]), tc, structName, fieldName)
	}

	v, err := d.decodeAnyValue()
	if err != nil {
		return err
	}
	*(*any)(ptr) = v
	return nil
}

func (d *decState) decodeAnyValue() (any, error) {
	d.pos = skipSpace(d.data, d.pos)
	c := d.data[d.pos]
	switch c {
	case 'n':
		d.pos += 4
		return nil, nil
	case 't':
		d.pos += 4
		return true, nil
	case 'f':
		d.pos += 5
		return false, nil
	case '"':
		strStart := d.pos
		strEnd, hasEsc, _, _ := scanStringLiteral(d.data, strStart)
		d.pos = strEnd
		if strEnd-strStart == 2 {
			return "", nil
		}
		if !hasEsc {
			return d.sliceStringToken(strStart+1, strEnd-1), nil
		}
		unesc, ok := d.unescapeIntoStrScratch(d.data[strStart+1 : strEnd-1])
		if !ok {
			return nil, syntaxErrorAt(d.data, strStart)
		}
		return string(unesc), nil
	case '[':
		d.pos = skipSpace(d.data, d.pos+1)
		if d.data[d.pos] == ']' {
			d.pos++
			return []any{}, nil
		}
		out := make([]any, 0, 4)
		for {
			elem, err := d.decodeAnyValue()
			if err != nil {
				return nil, err
			}
			out = append(out, elem)
			d.pos = skipSpace(d.data, d.pos)
			if d.data[d.pos] == ']' {
				d.pos++
				return out, nil
			}
			d.pos++ // skip ','
		}
	case '{':
		m := make(map[string]any)
		if err := d.decodeObjectIntoMapAny(m); err != nil {
			return nil, err
		}
		return m, nil
	default:
		numStart := d.pos
		numEnd, _, _ := scanNumberLiteral(d.data, numStart)
		d.pos = numEnd
		if d.useNumber {
			return Number(d.sliceStringToken(numStart, numEnd)), nil
		}
		tok := d.data[numStart:numEnd]
		numView := unsafe.String(unsafe.SliceData(tok), len(tok))
		f, err := strconv.ParseFloat(numView, 64)
		if err != nil || math.IsInf(f, 0) || math.IsNaN(f) {
			return nil, &UnmarshalTypeError{
				Value:  "number " + string(tok),
				Type:   abiToReflectType(rtTypeOf(float64(0))),
				Offset: int64(numEnd),
			}
		}
		return f, nil
	}
}

func (d *decState) decodeObjectIntoMapAny(m map[string]any) error {
	d.pos = skipSpace(d.data, d.pos+1)
	if d.data[d.pos] == '}' {
		d.pos++
		return nil
	}
	for {
		d.pos = skipSpace(d.data, d.pos)
		ks := d.pos
		ke, kEsc, _, _ := scanStringLiteral(d.data, ks)
		var key string
		if !kEsc {
			key = d.sliceStringToken(ks+1, ke-1)
		} else {
			kb, ok := d.unescapeIntoKeyScratch(d.data[ks+1 : ke-1])
			if !ok {
				return syntaxErrorAt(d.data, ks)
			}
			key = string(kb)
		}
		d.pos = skipSpace(d.data, ke)
		d.pos++ // skip ':'
		val, err := d.decodeAnyValue()
		if err != nil {
			return err
		}
		m[key] = val
		d.pos = skipSpace(d.data, d.pos)
		if d.data[d.pos] == '}' {
			d.pos++
			return nil
		}
		d.pos++ // skip ','
	}
}

// Pure byte-slice integer parsers with zero allocations and exact overflow bounds.

func intBitWidth(k rtKind) int {
	switch k {
	case kindInt8:
		return 8
	case kindInt16:
		return 16
	case kindInt32:
		return 32
	case kindInt64:
		return 64
	default:
		return int(unsafe.Sizeof(int(0)) * 8)
	}
}

func uintBitWidth(k rtKind) int {
	switch k {
	case kindUint8:
		return 8
	case kindUint16:
		return 16
	case kindUint32:
		return 32
	case kindUint64:
		return 64
	case kindUintptr:
		return int(unsafe.Sizeof(uintptr(0)) * 8)
	default:
		return int(unsafe.Sizeof(uint(0)) * 8)
	}
}

func parseSignedIntBytes(b []byte, bits int) (int64, bool) {
	if len(b) == 0 {
		return 0, false
	}
	neg := false
	i := 0
	if b[0] == '-' {
		neg = true
		i++
		if i >= len(b) {
			return 0, false
		}
	}
	// Reject fractional/exponent notation unless pure integer literal.
	if bytes.IndexByte(b[i:], '.') >= 0 || bytes.IndexByte(b[i:], 'e') >= 0 || bytes.IndexByte(b[i:], 'E') >= 0 {
		return 0, false
	}

	var maxMag uint64
	if bits == 64 {
		if neg {
			maxMag = uint64(1) << 63
		} else {
			maxMag = (uint64(1) << 63) - 1
		}
	} else {
		if neg {
			maxMag = uint64(1) << uint(bits-1)
		} else {
			maxMag = (uint64(1) << uint(bits-1)) - 1
		}
	}

	var acc uint64
	for ; i < len(b); i++ {
		c := b[i]
		if c < '0' || c > '9' {
			return 0, false
		}
		digit := uint64(c - '0')
		if acc > (maxMag-digit)/10 {
			return 0, false
		}
		acc = acc*10 + digit
	}
	if neg {
		if acc == (uint64(1) << 63) {
			return math.MinInt64, true
		}
		return -int64(acc), true
	}
	return int64(acc), true
}

func parseUnsignedIntBytes(b []byte, bits int) (uint64, bool) {
	if len(b) == 0 || b[0] == '-' {
		return 0, false
	}
	if bytes.IndexByte(b, '.') >= 0 || bytes.IndexByte(b, 'e') >= 0 || bytes.IndexByte(b, 'E') >= 0 {
		return 0, false
	}
	var maxVal uint64 = math.MaxUint64
	if bits < 64 {
		maxVal = (uint64(1) << uint(bits)) - 1
	}

	var acc uint64
	for i := 0; i < len(b); i++ {
		c := b[i]
		if c < '0' || c > '9' {
			return 0, false
		}
		digit := uint64(c - '0')
		if acc > (maxVal-digit)/10 {
			return 0, false
		}
		acc = acc*10 + digit
	}
	return acc, true
}

func storeSignedInt(ptr unsafe.Pointer, k rtKind, v int64) {
	switch k {
	case kindInt:
		*(*int)(ptr) = int(v)
	case kindInt8:
		*(*int8)(ptr) = int8(v)
	case kindInt16:
		*(*int16)(ptr) = int16(v)
	case kindInt32:
		*(*int32)(ptr) = int32(v)
	default:
		*(*int64)(ptr) = v
	}
}

func storeUnsignedInt(ptr unsafe.Pointer, k rtKind, v uint64) {
	switch k {
	case kindUint:
		*(*uint)(ptr) = uint(v)
	case kindUint8:
		*(*uint8)(ptr) = uint8(v)
	case kindUint16:
		*(*uint16)(ptr) = uint16(v)
	case kindUint32:
		*(*uint32)(ptr) = uint32(v)
	case kindUintptr:
		*(*uintptr)(ptr) = uintptr(v)
	default:
		*(*uint64)(ptr) = v
	}
}
