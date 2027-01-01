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

const cycleCheckStartDepth = 1000

type mapKV struct {
	keyStart int
	keyEnd   int
	valStart int
	valEnd   int
}

type encState struct {
	buf        []byte
	scratch    [512]byte
	textBuf    [128]byte
	mapArena   []byte
	mapEntries []mapKV
	escapeHTML bool
	depth      int
	ptrSeen    []unsafe.Pointer
	directWord unsafe.Pointer
}

func (e *encState) directDataPtr(val unsafe.Pointer, concreteT *rtType) unsafe.Pointer {
	if concreteT != nil && concreteT.kind != kindPointer && concreteT.kind != kindUnsafePointer && concreteT.flags&rtTypeFlagDirectIface != 0 {
		e.directWord = val
		return unsafe.Pointer(&e.directWord)
	}
	return val
}

var (
	encPoolMu    sync.Mutex
	encPoolSlots [4]encState
	encPoolInUse [4]bool
	encPoolIdx   [4]*encState
)

func acquireEncState() (*encState, int) {
	encPoolMu.Lock()
	for i := 0; i < len(encPoolSlots); i++ {
		if !encPoolInUse[i] {
			encPoolInUse[i] = true
			if encPoolIdx[i] == nil {
				encPoolIdx[i] = &encPoolSlots[i]
			}
			e := encPoolIdx[i]
			encPoolMu.Unlock()
			e.reset()
			return e, i
		}
	}
	encPoolMu.Unlock()
	e := &encState{}
	e.reset()
	return e, -1
}

func releaseEncState(e *encState, slot int) {
	e.ptrSeen = e.ptrSeen[:0]
	if slot >= 0 {
		encPoolMu.Lock()
		encPoolInUse[slot] = false
		encPoolMu.Unlock()
	}
}

func (e *encState) reset() {
	e.buf = e.scratch[:0]
	e.escapeHTML = true
	e.depth = 0
	if len(e.ptrSeen) > 0 {
		e.ptrSeen = e.ptrSeen[:0]
	}
}

func (e *encState) pushPtr(p unsafe.Pointer) bool {
	if p == nil {
		return true
	}
	if e.depth > cycleCheckStartDepth {
		for i := 0; i < len(e.ptrSeen); i++ {
			if e.ptrSeen[i] == p {
				return false
			}
		}
		e.ptrSeen = append(e.ptrSeen, p)
	}
	return true
}

func (e *encState) popPtr(pushed bool) {
	if pushed && e.depth > cycleCheckStartDepth && len(e.ptrSeen) > 0 {
		e.ptrSeen = e.ptrSeen[:len(e.ptrSeen)-1]
	}
}

// Marshal serializes v into a newly allocated JSON byte slice.
func Marshal(v any) ([]byte, error) {
	e, slot := acquireEncState()
	err := e.marshalAny(v)
	if err != nil {
		releaseEncState(e, slot)
		return nil, err
	}
	out := make([]byte, len(e.buf))
	copy(out, e.buf)
	releaseEncState(e, slot)
	return out, nil
}

// MarshalIndent serializes v and formats the output with prefix and indent.
func MarshalIndent(v any, prefix, indent string) ([]byte, error) {
	raw, err := Marshal(v)
	if err != nil {
		return nil, err
	}
	var dst bytes.Buffer
	dst.Grow(len(raw) + len(raw)/2)
	if err := Indent(&dst, raw, prefix, indent); err != nil {
		return nil, err
	}
	return dst.Bytes(), nil
}

// AppendMarshal appends the JSON encoding of v directly onto dst without
// allocating an intermediate output buffer when cap(dst) suffices.
func AppendMarshal(dst []byte, v any) ([]byte, error) {
	e, slot := acquireEncState()
	origLen := len(dst)
	e.buf = dst
	err := e.marshalAny(v)
	out := e.buf
	e.buf = nil
	releaseEncState(e, slot)
	if err != nil {
		return dst[:origLen], err
	}
	return out, nil
}

// MarshalAppend appends the JSON encoding of *v onto dst without interface
// boxing or output slice allocation when cap(dst) suffices.
func MarshalAppend[T any](dst []byte, v *T) ([]byte, error) {
	if v == nil {
		return appendStr(dst, "null"), nil
	}
	elemT := rtTypeOf((*T)(nil)).elem()
	tc := getCodec(elemT)

	e, slot := acquireEncState()
	origLen := len(dst)
	e.buf = dst
	err := e.encodeValue(unsafe.Pointer(v), tc, true, false)
	out := e.buf
	e.buf = nil
	releaseEncState(e, slot)
	if err != nil {
		return dst[:origLen], err
	}
	return out, nil
}

func (e *encState) marshalAny(v any) error {
	ef := *(*rtIface)(unsafe.Pointer(&v))
	if ef.typ == nil {
		e.buf = appendStr(e.buf, "null")
		return nil
	}
	tc := getCodec(ef.typ)
	if tc.kind == kindPointer {
		return e.encodeTopPointer(ef.value, tc, false)
	}
	if tc.kind == kindUnsafePointer {
		return &UnsupportedTypeError{Type: abiToReflectType(tc.typ)}
	}
	return e.encodeValue(e.directDataPtr(ef.value, ef.typ), tc, false, false)
}

// encodeTopPointer encodes a pointer value p (where p IS the *Elem address
// unpacked directly from an interface slot, rather than **Elem).
func (e *encState) encodeTopPointer(p unsafe.Pointer, ptrCodec *typeCodec, stringWrap bool) error {
	if (ptrCodec.flags & (cFlagValMarshaler | cFlagValTextAppender | cFlagValTextMarshaler)) != 0 {
		if p == nil {
			// Value-receiver marshaler on a nil *T pointer: Go's json outputs null
			// when pointer receiver is nil rather than dereferencing nil.
			if ptrCodec.elemCodec != nil && (ptrCodec.elemCodec.flags&(cFlagValMarshaler|cFlagValTextAppender|cFlagValTextMarshaler)) != 0 {
				e.buf = appendStr(e.buf, "null")
				return nil
			}
		}
		return e.encodeCustomPointer(p, ptrCodec, stringWrap)
	}
	if p == nil {
		e.buf = appendStr(e.buf, "null")
		return nil
	}
	if ptrCodec.elemCodec == nil {
		e.buf = appendStr(e.buf, "null")
		return nil
	}
	e.depth++
	if e.depth > maxNestingDepth {
		e.depth--
		return &UnsupportedValueError{Str: "exceeded max depth"}
	}
	hadCycleTrack := e.depth > cycleCheckStartDepth
	if !e.pushPtr(p) {
		e.depth--
		return &UnsupportedValueError{Str: "encountered a cycle via " + ptrCodec.typ.name()}
	}
	err := e.encodeValue(p, ptrCodec.elemCodec, true, stringWrap)
	e.popPtr(hadCycleTrack)
	e.depth--
	return err
}

func (e *encState) encodeCustomPointer(p unsafe.Pointer, ptrCodec *typeCodec, stringWrap bool) error {
	if (ptrCodec.flags & cFlagValMarshaler) != 0 {
		var m Marshaler
		*(*rtIface)(unsafe.Pointer(&m)) = makeNonEmptyIface(p, ptrCodec.typ, marshalerIfaceT)
		raw, err := m.MarshalJSON()
		if err != nil {
			return &MarshalerError{Type: abiToReflectType(ptrCodec.typ), Err: err, sourceFunc: "MarshalJSON"}
		}
		return e.appendValidatedRawJSON(raw, ptrCodec.typ, stringWrap)
	}
	if (ptrCodec.flags & cFlagValTextAppender) != 0 {
		var ta encoding.TextAppender
		*(*rtIface)(unsafe.Pointer(&ta)) = makeNonEmptyIface(p, ptrCodec.typ, textAppenderIfaceT)
		txt, err := ta.AppendText(e.textBuf[:0])
		if err != nil {
			return &MarshalerError{Type: abiToReflectType(ptrCodec.typ), Err: err, sourceFunc: "AppendText"}
		}
		e.buf = appendQuotedBytes(e.buf, txt, e.escapeHTML)
		return nil
	}
	var tm encoding.TextMarshaler
	*(*rtIface)(unsafe.Pointer(&tm)) = makeNonEmptyIface(p, ptrCodec.typ, textMarshalIfaceT)
	txt, err := tm.MarshalText()
	if err != nil {
		return &MarshalerError{Type: abiToReflectType(ptrCodec.typ), Err: err, sourceFunc: "MarshalText"}
	}
	e.buf = appendQuotedBytes(e.buf, txt, e.escapeHTML)
	return nil
}

// encodeValue encodes the Go value of type tc located at memory address ptr.
func (e *encState) encodeValue(ptr unsafe.Pointer, tc *typeCodec, canAddr bool, stringWrap bool) error {
	if ptr == nil {
		e.buf = appendStr(e.buf, "null")
		return nil
	}

	// Fast path for json.RawMessage without interface boxing.
	if (tc.flags & cFlagRawMessage) != 0 {
		sh := (*rtSlice)(ptr)
		if sh.array == nil {
			e.buf = appendStr(e.buf, "null")
			return nil
		}
		raw := unsafe.Slice((*byte)(sh.array), sh.len)
		return e.appendValidatedRawJSON(raw, tc.typ, false)
	}

	// Fast path for json.Number.
	if (tc.flags & cFlagJSONNumber) != 0 {
		numStr := *(*string)(ptr)
		if numStr == "" {
			numStr = "0"
		}
		if !isValidNumberString(numStr) {
			return errors.New("json: invalid number literal, trying to unmarshal \"" + numStr + "\" into Number")
		}
		if stringWrap {
			e.buf = appendByte(e.buf, '"')
			e.buf = appendStr(e.buf, numStr)
			e.buf = appendByte(e.buf, '"')
		} else {
			e.buf = appendStr(e.buf, numStr)
		}
		return nil
	}

	// Custom json.Marshaler / encoding.TextAppender / encoding.TextMarshaler.
	if tc.kind != kindPointer {
		if (tc.flags & cFlagValMarshaler) != 0 {
			var m Marshaler
			*(*rtIface)(unsafe.Pointer(&m)) = makeNonEmptyIface(ptr, tc.typ, marshalerIfaceT)
			raw, err := m.MarshalJSON()
			if err != nil {
				return &MarshalerError{Type: abiToReflectType(tc.typ), Err: err, sourceFunc: "MarshalJSON"}
			}
			return e.appendValidatedRawJSON(raw, tc.typ, false)
		}
		if canAddr && (tc.flags&cFlagPtrMarshaler) != 0 {
			var m Marshaler
			*(*rtIface)(unsafe.Pointer(&m)) = makeNonEmptyIface(ptr, tc.ptrType, marshalerIfaceT)
			raw, err := m.MarshalJSON()
			if err != nil {
				return &MarshalerError{Type: abiToReflectType(tc.ptrType), Err: err, sourceFunc: "MarshalJSON"}
			}
			return e.appendValidatedRawJSON(raw, tc.ptrType, false)
		}
		if (tc.flags & cFlagValTextAppender) != 0 {
			var ta encoding.TextAppender
			*(*rtIface)(unsafe.Pointer(&ta)) = makeNonEmptyIface(ptr, tc.typ, textAppenderIfaceT)
			txt, err := ta.AppendText(e.textBuf[:0])
			if err != nil {
				return &MarshalerError{Type: abiToReflectType(tc.typ), Err: err, sourceFunc: "AppendText"}
			}
			e.buf = appendQuotedBytes(e.buf, txt, e.escapeHTML)
			return nil
		}
		if canAddr && (tc.flags&cFlagPtrTextAppender) != 0 {
			var ta encoding.TextAppender
			*(*rtIface)(unsafe.Pointer(&ta)) = makeNonEmptyIface(ptr, tc.ptrType, textAppenderIfaceT)
			txt, err := ta.AppendText(e.textBuf[:0])
			if err != nil {
				return &MarshalerError{Type: abiToReflectType(tc.ptrType), Err: err, sourceFunc: "AppendText"}
			}
			e.buf = appendQuotedBytes(e.buf, txt, e.escapeHTML)
			return nil
		}
		if (tc.flags & cFlagValTextMarshaler) != 0 {
			var tm encoding.TextMarshaler
			*(*rtIface)(unsafe.Pointer(&tm)) = makeNonEmptyIface(ptr, tc.typ, textMarshalIfaceT)
			txt, err := tm.MarshalText()
			if err != nil {
				return &MarshalerError{Type: abiToReflectType(tc.typ), Err: err, sourceFunc: "MarshalText"}
			}
			e.buf = appendQuotedBytes(e.buf, txt, e.escapeHTML)
			return nil
		}
		if canAddr && (tc.flags&cFlagPtrTextMarshaler) != 0 {
			var tm encoding.TextMarshaler
			*(*rtIface)(unsafe.Pointer(&tm)) = makeNonEmptyIface(ptr, tc.ptrType, textMarshalIfaceT)
			txt, err := tm.MarshalText()
			if err != nil {
				return &MarshalerError{Type: abiToReflectType(tc.ptrType), Err: err, sourceFunc: "MarshalText"}
			}
			e.buf = appendQuotedBytes(e.buf, txt, e.escapeHTML)
			return nil
		}
	}

	switch tc.kind {
	case kindBool:
		b := *(*bool)(ptr)
		if stringWrap {
			e.buf = appendByte(e.buf, '"')
			e.buf = appendBoolBytes(e.buf, b)
			e.buf = appendByte(e.buf, '"')
		} else {
			e.buf = appendBoolBytes(e.buf, b)
		}
		return nil

	case kindInt, kindInt8, kindInt16, kindInt32, kindInt64:
		v := loadSignedInt(ptr, tc.kind)
		if stringWrap {
			e.buf = appendByte(e.buf, '"')
			e.buf = appendIntBytes(e.buf, v)
			e.buf = appendByte(e.buf, '"')
		} else {
			e.buf = appendIntBytes(e.buf, v)
		}
		return nil

	case kindUint, kindUint8, kindUint16, kindUint32, kindUint64, kindUintptr:
		v := loadUnsignedInt(ptr, tc.kind)
		if stringWrap {
			e.buf = appendByte(e.buf, '"')
			e.buf = appendUintBytes(e.buf, v)
			e.buf = appendByte(e.buf, '"')
		} else {
			e.buf = appendUintBytes(e.buf, v)
		}
		return nil

	case kindFloat32:
		f := float64(*(*float32)(ptr))
		return e.appendFloat(f, 32, stringWrap)

	case kindFloat64:
		f := *(*float64)(ptr)
		return e.appendFloat(f, 64, stringWrap)

	case kindString:
		s := *(*string)(ptr)
		if stringWrap {
			// Double-quote string when `,string` tag option is active.
			tmp := appendQuotedString(e.textBuf[:0], s, e.escapeHTML)
			e.buf = appendQuotedBytes(e.buf, tmp, e.escapeHTML)
		} else {
			e.buf = appendQuotedString(e.buf, s, e.escapeHTML)
		}
		return nil

	case kindPointer:
		deref := *(*unsafe.Pointer)(ptr)
		return e.encodeTopPointer(deref, tc, stringWrap)

	case kindInterface:
		iv := *(*rtIface)(ptr)
		if iv.typ == nil {
			e.buf = appendStr(e.buf, "null")
			return nil
		}
		concreteT := iv.typ
		if tc.typ.flags&rtTypeFlagNonEmptyIface != 0 {
			concreteT = (*rtItab)(unsafe.Pointer(iv.typ)).typ
		}
		dynCodec := getCodec(concreteT)
		if dynCodec.kind == kindPointer {
			return e.encodeTopPointer(iv.value, dynCodec, false)
		}
		if dynCodec.kind == kindUnsafePointer {
			return &UnsupportedTypeError{Type: abiToReflectType(dynCodec.typ)}
		}
		return e.encodeValue(e.directDataPtr(iv.value, concreteT), dynCodec, false, false)

	case kindStruct:
		return e.encodeStruct(ptr, tc.st, canAddr)

	case kindSlice:
		return e.encodeSlice(ptr, tc)

	case kindArray:
		return e.encodeArray(ptr, tc, canAddr)

	case kindMap:
		return e.encodeMap(ptr, tc)

	default:
		return &UnsupportedTypeError{Type: abiToReflectType(tc.typ)}
	}
}

func (e *encState) appendFloat(f float64, bits int, stringWrap bool) error {
	if math.IsInf(f, 0) || math.IsNaN(f) {
		return &UnsupportedValueError{Str: strconv.FormatFloat(f, 'g', -1, bits)}
	}
	if stringWrap {
		e.buf = appendByte(e.buf, '"')
	}

	// Zero-allocation exact shortest-decimal fast path (Clinger's exact range):
	// covers 0, integers, and exact fixed-point decimals in [1e-6, 1e15).
	if f == 0 {
		if math.Signbit(f) {
			e.buf = appendByte(e.buf, '-')
		}
		e.buf = appendByte(e.buf, '0')
		if stringWrap {
			e.buf = appendByte(e.buf, '"')
		}
		return nil
	}

	abs := math.Abs(f)
	if bits == 64 && abs >= 1e-6 && abs < 1e15 {
		scaleU := uint64(1)
		scaleF := 1.0
		for p := 0; p <= 14; p++ {
			prod := abs * scaleF
			if prod >= 1e15 {
				break
			}
			k := uint64(prod + 0.5)
			if float64(k)/scaleF == abs {
				if f < 0 {
					e.buf = appendByte(e.buf, '-')
				}
				e.buf = appendScaledDecimal(e.buf, k, scaleU, p)
				if stringWrap {
					e.buf = appendByte(e.buf, '"')
				}
				return nil
			}
			scaleU *= 10
			scaleF *= 10.0
		}
	} else if bits == 32 && float32(abs) >= 1e-6 && float32(abs) < 2e6 {
		f32 := float32(abs)
		scaleU := uint64(1)
		scaleF := 1.0
		for p := 0; p <= 6; p++ {
			prod := abs * scaleF
			if prod >= 2e6 {
				break
			}
			k := uint64(prod + 0.5)
			if float32(float64(k)/scaleF) == f32 {
				if f < 0 {
					e.buf = appendByte(e.buf, '-')
				}
				e.buf = appendScaledDecimal(e.buf, k, scaleU, p)
				if stringWrap {
					e.buf = appendByte(e.buf, '"')
				}
				return nil
			}
			scaleU *= 10
			scaleF *= 10.0
		}
	}

	fmtByte := byte('f')
	if abs != 0 {
		if bits == 64 && (abs < 1e-6 || abs >= 1e21) {
			fmtByte = 'e'
		} else if bits == 32 && (float32(abs) < 1e-6 || float32(abs) >= 1e21) {
			fmtByte = 'e'
		}
	}
	start := len(e.buf)
	e.buf = strconv.AppendFloat(e.buf, f, fmtByte, -1, bits)
	if fmtByte == 'e' {
		// Normalize '1e+07' -> '1e+7' and '1e-07' -> '1e-7' per Go json conventions.
		n := len(e.buf)
		if n-start >= 4 && e.buf[n-4] == 'e' && (e.buf[n-3] == '-' || e.buf[n-3] == '+') && e.buf[n-2] == '0' {
			e.buf[n-2] = e.buf[n-1]
			e.buf = e.buf[:n-1]
		}
	}
	if stringWrap {
		e.buf = appendByte(e.buf, '"')
	}
	return nil
}

func (e *encState) appendValidatedRawJSON(raw []byte, typ *rtType, stringWrap bool) error {
	if len(raw) == 0 {
		return &MarshalerError{
			Type:       abiToReflectType(typ),
			Err:        newSyntaxError("unexpected end of JSON input", 0),
			sourceFunc: "MarshalJSON",
		}
	}
	pos := skipSpace(raw, 0)
	if pos >= len(raw) {
		return &MarshalerError{
			Type:       abiToReflectType(typ),
			Err:        newSyntaxError("unexpected end of JSON input", len(raw)),
			sourceFunc: "MarshalJSON",
		}
	}
	end, errOff, ok := scanJSONValue(raw, pos)
	if !ok {
		return &MarshalerError{
			Type:       abiToReflectType(typ),
			Err:        syntaxErrorAt(raw, errOff),
			sourceFunc: "MarshalJSON",
		}
	}
	if trail := skipSpace(raw, end); trail != len(raw) {
		return &MarshalerError{
			Type:       abiToReflectType(typ),
			Err:        syntaxErrorAt(raw, trail),
			sourceFunc: "MarshalJSON",
		}
	}
	if stringWrap {
		e.buf = appendQuotedBytes(e.buf, raw[pos:end], e.escapeHTML)
		return nil
	}
	// Strip insignificant whitespace and apply HTML escaping if requested.
	if e.escapeHTML {
		e.buf = appendCompactedJSON(e.buf, raw[pos:end], true)
	} else {
		e.buf = appendCompactedJSON(e.buf, raw[pos:end], false)
	}
	return nil
}

func appendCompactedJSON(dst, src []byte, escapeHTML bool) []byte {
	inQuotes := false
	for i := 0; i < len(src); i++ {
		c := src[i]
		if !inQuotes {
			if isJSONSpace(c) {
				continue
			}
			if c == '"' {
				inQuotes = true
			}
			dst = appendByte(dst, c)
			continue
		}
		if c == '\\' && i+1 < len(src) {
			dst = append2Bytes(dst, c, src[i+1])
			i++
			continue
		}
		if c == '"' {
			inQuotes = false
			dst = appendByte(dst, '"')
			continue
		}
		if escapeHTML && (c == '<' || c == '>' || c == '&') {
			dst = append6Bytes(dst, '\\', 'u', '0', '0', hexDigits[c>>4], hexDigits[c&0xF])
			continue
		}
		if c == 0xE2 && i+2 < len(src) && src[i+1] == 0x80 && (src[i+2]&^1) == 0xA8 {
			dst = append6Bytes(dst, '\\', 'u', '2', '0', '2', hexDigits[src[i+2]&0xF])
			i += 2
			continue
		}
		dst = appendByte(dst, c)
	}
	return dst
}

func (e *encState) encodeStruct(ptr unsafe.Pointer, sc *structCodec, canAddr bool) error {
	e.buf = appendByte(e.buf, '{')
	wroteAny := false
	fields := sc.fields
	for i := 0; i < len(fields); i++ {
		f := &fields[i]
		fp := resolveFieldReadPtr(ptr, f)
		if fp == nil {
			continue
		}
		if f.omitEmpty && isEmptyValue(fp, f.codec) {
			continue
		}
		if f.omitZero && isZeroValue(fp, f.codec, canAddr) {
			continue
		}
		if wroteAny {
			e.buf = appendByte(e.buf, ',')
		}
		wroteAny = true
		if e.escapeHTML {
			e.buf = appendStr(e.buf, f.quotedHeader)
		} else {
			e.buf = appendStr(e.buf, f.quotedRawHdr)
		}
		if err := e.encodeValue(fp, f.codec, canAddr, f.stringWrap); err != nil {
			return err
		}
	}
	e.buf = appendByte(e.buf, '}')
	return nil
}

func (e *encState) encodeSlice(ptr unsafe.Pointer, tc *typeCodec) error {
	sh := (*rtSlice)(ptr)
	if sh.array == nil {
		e.buf = appendStr(e.buf, "null")
		return nil
	}
	if (tc.flags & cFlagByteSlice) != 0 {
		raw := unsafe.Slice((*byte)(sh.array), sh.len)
		e.buf = appendByte(e.buf, '"')
		e.buf = base64.StdEncoding.AppendEncode(e.buf, raw)
		e.buf = appendByte(e.buf, '"')
		return nil
	}
	e.depth++
	if e.depth > maxNestingDepth {
		e.depth--
		return &UnsupportedValueError{Str: "exceeded max depth"}
	}
	hadCycleTrack := e.depth > cycleCheckStartDepth
	if sh.len > 0 && !e.pushPtr(sh.array) {
		e.depth--
		return &UnsupportedValueError{Str: "encountered a cycle via " + tc.typ.name()}
	}

	e.buf = appendByte(e.buf, '[')
	elemCodec := tc.elemCodec
	elemSize := elemCodec.size
	base := sh.array
	for i := 0; i < sh.len; i++ {
		if i > 0 {
			e.buf = appendByte(e.buf, ',')
		}
		ep := unsafe.Add(base, uintptr(i)*elemSize)
		if err := e.encodeValue(ep, elemCodec, true, false); err != nil {
			e.popPtr(hadCycleTrack && sh.len > 0)
			e.depth--
			return err
		}
	}
	e.buf = appendByte(e.buf, ']')
	e.popPtr(hadCycleTrack && sh.len > 0)
	e.depth--
	return nil
}

func (e *encState) encodeArray(ptr unsafe.Pointer, tc *typeCodec, canAddr bool) error {
	e.depth++
	if e.depth > maxNestingDepth {
		e.depth--
		return &UnsupportedValueError{Str: "exceeded max depth"}
	}
	e.buf = appendByte(e.buf, '[')
	elemCodec := tc.elemCodec
	elemSize := elemCodec.size
	for i := 0; i < tc.arrayLen; i++ {
		if i > 0 {
			e.buf = appendByte(e.buf, ',')
		}
		ep := unsafe.Add(ptr, uintptr(i)*elemSize)
		if err := e.encodeValue(ep, elemCodec, canAddr, false); err != nil {
			e.depth--
			return err
		}
	}
	e.buf = appendByte(e.buf, ']')
	e.depth--
	return nil
}

func (e *encState) encodeMap(ptr unsafe.Pointer, tc *typeCodec) error {
	mp := (*rtMap)(ptr)
	if mp.state == nil {
		e.buf = appendStr(e.buf, "null")
		return nil
	}
	if tc.keyCodec == nil || tc.elemCodec == nil {
		return &UnsupportedTypeError{Type: abiToReflectType(tc.typ)}
	}
	if !isSupportedMapKeyCodec(tc.keyCodec) {
		return &UnsupportedTypeError{Type: abiToReflectType(tc.typ)}
	}

	e.depth++
	if e.depth > maxNestingDepth {
		e.depth--
		return &UnsupportedValueError{Str: "exceeded max depth"}
	}
	hadCycleTrack := e.depth > cycleCheckStartDepth
	if !e.pushPtr(mp.state) {
		e.depth--
		return &UnsupportedValueError{Str: "encountered a cycle via " + tc.typ.name()}
	}

	// Snapshot parent map arena offsets and e.buf mark so nested maps never alias e.buf!
	arenaBase := len(e.mapArena)
	entryBase := len(e.mapEntries)
	bufMark := len(e.buf)

	// Fast native range for map[string]string and map[string]any (avoids reflect_mapIterInit alloc).
	if (tc.flags & cFlagMapStringStr) != 0 {
		m := *(*map[string]string)(ptr)
		if len(m) == 0 {
			e.buf = append2Bytes(e.buf, '{', '}')
			e.popPtr(hadCycleTrack)
			e.depth--
			return nil
		}
		for k, v := range m {
			ks := len(e.mapArena)
			e.mapArena = appendStr(e.mapArena, k)
			ke := len(e.mapArena)
			vs := len(e.mapArena)
			e.mapArena = appendQuotedString(e.mapArena, v, e.escapeHTML)
			ve := len(e.mapArena)
			e.mapEntries = append(e.mapEntries, mapKV{keyStart: ks, keyEnd: ke, valStart: vs, valEnd: ve})
		}
	} else if (tc.flags & cFlagMapStringAny) != 0 {
		m := *(*map[string]any)(ptr)
		if len(m) == 0 {
			e.buf = append2Bytes(e.buf, '{', '}')
			e.popPtr(hadCycleTrack)
			e.depth--
			return nil
		}
		for k, v := range m {
			ks := len(e.mapArena)
			e.mapArena = appendStr(e.mapArena, k)
			ke := len(e.mapArena)

			if err := e.marshalAny(v); err != nil {
				e.buf = e.buf[:bufMark]
				e.mapArena = e.mapArena[:arenaBase]
				e.mapEntries = e.mapEntries[:entryBase]
				e.popPtr(hadCycleTrack)
				e.depth--
				return err
			}
			vs := len(e.mapArena)
			e.mapArena = appendBytes(e.mapArena, e.buf[bufMark:])
			ve := len(e.mapArena)
			e.buf = e.buf[:bufMark]
			e.mapEntries = append(e.mapEntries, mapKV{keyStart: ks, keyEnd: ke, valStart: vs, valEnd: ve})
		}
	} else {
		n := reflect_mapLen(ptr)
		if n == 0 {
			e.buf = append2Bytes(e.buf, '{', '}')
			e.popPtr(hadCycleTrack)
			e.depth--
			return nil
		}
		it := reflect_mapIterInit(ptr)
		for {
			kp, vp, ok := reflect_mapIterNext(it)
			if !ok {
				break
			}
			ks := len(e.mapArena)
			var err error
			e.mapArena, err = e.appendMapKeyText(e.mapArena, kp, tc.keyCodec)
			if err != nil {
				e.buf = e.buf[:bufMark]
				e.mapArena = e.mapArena[:arenaBase]
				e.mapEntries = e.mapEntries[:entryBase]
				e.popPtr(hadCycleTrack)
				e.depth--
				return err
			}
			ke := len(e.mapArena)

			if err := e.encodeValue(vp, tc.elemCodec, false, false); err != nil {
				e.buf = e.buf[:bufMark]
				e.mapArena = e.mapArena[:arenaBase]
				e.mapEntries = e.mapEntries[:entryBase]
				e.popPtr(hadCycleTrack)
				e.depth--
				return err
			}
			vs := len(e.mapArena)
			e.mapArena = appendBytes(e.mapArena, e.buf[bufMark:])
			ve := len(e.mapArena)
			e.buf = e.buf[:bufMark]
			e.mapEntries = append(e.mapEntries, mapKV{keyStart: ks, keyEnd: ke, valStart: vs, valEnd: ve})
		}
	}

	sub := e.mapEntries[entryBase:]
	sortMapEntries(sub, e.mapArena)

	e.buf = appendByte(e.buf, '{')
	for i := 0; i < len(sub); i++ {
		if i > 0 {
			e.buf = appendByte(e.buf, ',')
		}
		kv := sub[i]
		e.buf = appendQuotedBytes(e.buf, e.mapArena[kv.keyStart:kv.keyEnd], e.escapeHTML)
		e.buf = appendByte(e.buf, ':')
		e.buf = appendBytes(e.buf, e.mapArena[kv.valStart:kv.valEnd])
	}
	e.buf = appendByte(e.buf, '}')

	e.mapArena = e.mapArena[:arenaBase]
	e.mapEntries = e.mapEntries[:entryBase]
	e.popPtr(hadCycleTrack)
	e.depth--
	return nil
}

func sortMapEntries(sub []mapKV, arena []byte) {
	// Shell sort: O(N log^2 N), in-place, zero allocations, no closure capture.
	n := len(sub)
	for gap := n / 2; gap > 0; gap /= 2 {
		for i := gap; i < n; i++ {
			cur := sub[i]
			curKey := arena[cur.keyStart:cur.keyEnd]
			j := i
			for j >= gap && bytes.Compare(arena[sub[j-gap].keyStart:sub[j-gap].keyEnd], curKey) > 0 {
				sub[j] = sub[j-gap]
				j -= gap
			}
			sub[j] = cur
		}
	}
}

func isSupportedMapKeyCodec(kc *typeCodec) bool {
	if (kc.flags & (cFlagValTextAppender | cFlagValTextMarshaler)) != 0 {
		return true
	}
	if kc.kind == kindPointer && (kc.flags&(cFlagValTextAppender|cFlagValTextMarshaler)) != 0 {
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

func (e *encState) appendMapKeyText(dst []byte, kp unsafe.Pointer, kc *typeCodec) ([]byte, error) {
	if (kc.flags & cFlagValTextAppender) != 0 {
		valPtr := kp
		if kc.kind == kindPointer {
			valPtr = *(*unsafe.Pointer)(kp)
			if valPtr == nil {
				return dst, nil
			}
		}
		var ta encoding.TextAppender
		*(*rtIface)(unsafe.Pointer(&ta)) = makeNonEmptyIface(valPtr, kc.typ, textAppenderIfaceT)
		return ta.AppendText(dst)
	}
	if (kc.flags & cFlagValTextMarshaler) != 0 {
		valPtr := kp
		if kc.kind == kindPointer {
			valPtr = *(*unsafe.Pointer)(kp)
			if valPtr == nil {
				return dst, nil
			}
		}
		var tm encoding.TextMarshaler
		*(*rtIface)(unsafe.Pointer(&tm)) = makeNonEmptyIface(valPtr, kc.typ, textMarshalIfaceT)
		txt, err := tm.MarshalText()
		if err != nil {
			return dst, &MarshalerError{Type: abiToReflectType(kc.typ), Err: err, sourceFunc: "MarshalText"}
		}
		return append(dst, txt...), nil
	}
	switch kc.kind {
	case kindString:
		return appendStr(dst, *(*string)(kp)), nil
	case kindInt, kindInt8, kindInt16, kindInt32, kindInt64:
		return appendIntBytes(dst, loadSignedInt(kp, kc.kind)), nil
	case kindUint, kindUint8, kindUint16, kindUint32, kindUint64, kindUintptr:
		return appendUintBytes(dst, loadUnsignedInt(kp, kc.kind)), nil
	default:
		return dst, &UnsupportedTypeError{Type: abiToReflectType(kc.typ)}
	}
}

func loadSignedInt(ptr unsafe.Pointer, k rtKind) int64 {
	switch k {
	case kindInt:
		return int64(*(*int)(ptr))
	case kindInt8:
		return int64(*(*int8)(ptr))
	case kindInt16:
		return int64(*(*int16)(ptr))
	case kindInt32:
		return int64(*(*int32)(ptr))
	default:
		return *(*int64)(ptr)
	}
}

func loadUnsignedInt(ptr unsafe.Pointer, k rtKind) uint64 {
	switch k {
	case kindUint:
		return uint64(*(*uint)(ptr))
	case kindUint8:
		return uint64(*(*uint8)(ptr))
	case kindUint16:
		return uint64(*(*uint16)(ptr))
	case kindUint32:
		return uint64(*(*uint32)(ptr))
	case kindUintptr:
		return uint64(*(*uintptr)(ptr))
	default:
		return *(*uint64)(ptr)
	}
}

func isEmptyValue(ptr unsafe.Pointer, tc *typeCodec) bool {
	switch tc.kind {
	case kindBool:
		return !*(*bool)(ptr)
	case kindInt, kindInt8, kindInt16, kindInt32, kindInt64:
		return loadSignedInt(ptr, tc.kind) == 0
	case kindUint, kindUint8, kindUint16, kindUint32, kindUint64, kindUintptr:
		return loadUnsignedInt(ptr, tc.kind) == 0
	case kindFloat32:
		return *(*float32)(ptr) == 0
	case kindFloat64:
		return *(*float64)(ptr) == 0
	case kindString:
		return (*rtString)(ptr).len == 0
	case kindSlice:
		return (*rtSlice)(ptr).len == 0
	case kindMap:
		return reflect_mapLen(ptr) == 0
	case kindPointer:
		return *(*unsafe.Pointer)(ptr) == nil
	case kindInterface:
		return (*rtIface)(ptr).typ == nil
	case kindArray:
		return tc.arrayLen == 0
	default:
		return false
	}
}

func isZeroValue(ptr unsafe.Pointer, tc *typeCodec, canAddr bool) bool {
	if tc.kind == kindPointer {
		dp := *(*unsafe.Pointer)(ptr)
		if dp == nil {
			return true
		}
		if (tc.flags & cFlagValIsZeroer) != 0 {
			var z isZeroer
			*(*rtIface)(unsafe.Pointer(&z)) = makeNonEmptyIface(dp, tc.typ, isZeroerIfaceT)
			return z.IsZero()
		}
		return false
	}
	if (tc.flags & cFlagValIsZeroer) != 0 {
		var z isZeroer
		*(*rtIface)(unsafe.Pointer(&z)) = makeNonEmptyIface(ptr, tc.typ, isZeroerIfaceT)
		return z.IsZero()
	}
	if canAddr && (tc.flags&cFlagPtrIsZeroer) != 0 {
		var z isZeroer
		*(*rtIface)(unsafe.Pointer(&z)) = makeNonEmptyIface(ptr, tc.ptrType, isZeroerIfaceT)
		return z.IsZero()
	}

	switch tc.kind {
	case kindBool:
		return !*(*bool)(ptr)
	case kindInt, kindInt8, kindInt16, kindInt32, kindInt64:
		return loadSignedInt(ptr, tc.kind) == 0
	case kindUint, kindUint8, kindUint16, kindUint32, kindUint64, kindUintptr:
		return loadUnsignedInt(ptr, tc.kind) == 0
	case kindFloat32:
		return *(*float32)(ptr) == 0
	case kindFloat64:
		return *(*float64)(ptr) == 0
	case kindString:
		return (*rtString)(ptr).len == 0
	case kindSlice:
		return (*rtSlice)(ptr).array == nil
	case kindMap:
		return (*rtMap)(ptr).state == nil
	case kindInterface:
		return (*rtIface)(ptr).typ == nil
	case kindArray:
		elemSize := tc.elemCodec.size
		for i := 0; i < tc.arrayLen; i++ {
			if !isZeroValue(unsafe.Add(ptr, uintptr(i)*elemSize), tc.elemCodec, canAddr) {
				return false
			}
		}
		return true
	case kindStruct:
		u := tc.typ.underlying()
		if u == nil || u.data == nil {
			return true
		}
		sd := (*rtStructTypeData)(u.data)
		for i := 0; i < len(sd.fields()); i++ {
			rf := sd.fields()[i]
			fc := getCodec(rf.dataType)
			if !isZeroValue(unsafe.Add(ptr, rf.offset), fc, canAddr) {
				return false
			}
		}
		return true
	default:
		return memAllZero(ptr, tc.size)
	}
}

func memAllZero(ptr unsafe.Pointer, n uintptr) bool {
	for i := uintptr(0); i < n; i++ {
		if *(*byte)(unsafe.Add(ptr, i)) != 0 {
			return false
		}
	}
	return true
}

func isValidNumberString(s string) bool {
	if len(s) == 0 {
		return false
	}
	b := unsafe.Slice(unsafe.StringData(s), len(s))
	end, _, ok := scanNumberLiteral(b, 0)
	return ok && end == len(b)
}
