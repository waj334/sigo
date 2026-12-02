package json

import (
	"bytes"
	"io"
	"math"
	"strconv"
	"unsafe"
)

// StreamEncoder writes JSON values to a concrete io.Writer W with zero
// interface dispatch and zero per-Encode heap allocations.
type StreamEncoder[W io.Writer] struct {
	w          W
	err        error
	escapeHTML bool
	hasInit    bool
	indentBuf  bytes.Buffer
	indentPref string
	indentStr  string
	buf        []byte
	defaultBuf [512]byte
	state      encState
}

// Init initializes s in place over w and an optional caller-supplied scratch
// buffer (falling back to s's 512-byte inline buffer when buf is empty).
func (s *StreamEncoder[W]) Init(w W, buf []byte) {
	s.w = w
	s.err = nil
	s.escapeHTML = true
	s.indentPref = ""
	s.indentStr = ""
	if len(buf) > 0 {
		s.buf = buf[:0]
	} else {
		s.buf = s.defaultBuf[:0]
	}
	s.state.reset()
	s.hasInit = true
}

func (s *StreamEncoder[W]) ensureInit() {
	if !s.hasInit {
		s.escapeHTML = true
		if cap(s.buf) == 0 {
			s.buf = s.defaultBuf[:0]
		}
		s.state.reset()
		s.hasInit = true
	}
}

// SetEscapeHTML configures whether '<', '>', and '&' are escaped in strings.
func (s *StreamEncoder[W]) SetEscapeHTML(on bool) {
	s.ensureInit()
	s.escapeHTML = on
}

// SetIndent configures indentation applied to each encoded value.
func (s *StreamEncoder[W]) SetIndent(prefix, indent string) {
	s.ensureInit()
	s.indentPref = prefix
	s.indentStr = indent
}

// Encode serializes v followed by a newline directly to the underlying writer.
func (s *StreamEncoder[W]) Encode(v any) error {
	s.ensureInit()
	if s.err != nil {
		return s.err
	}
	s.state.buf = s.buf[:0]
	s.state.escapeHTML = s.escapeHTML
	s.state.depth = 0
	if len(s.state.ptrSeen) > 0 {
		s.state.ptrSeen = s.state.ptrSeen[:0]
	}

	if err := s.state.marshalAny(v); err != nil {
		s.buf = s.state.buf[:0]
		return err
	}
	return s.flushEncodedState()
}

// EncodePtr serializes *v to enc without boxing v into an any interface.
func EncodePtr[T any, W io.Writer](enc *StreamEncoder[W], v *T) error {
	enc.ensureInit()
	if enc.err != nil {
		return enc.err
	}
	enc.state.buf = enc.buf[:0]
	enc.state.escapeHTML = enc.escapeHTML
	enc.state.depth = 0
	if len(enc.state.ptrSeen) > 0 {
		enc.state.ptrSeen = enc.state.ptrSeen[:0]
	}

	if v == nil {
		enc.state.buf = append(enc.state.buf, "null"...)
	} else {
		elemT := rtTypeOf((*T)(nil)).elem()
		tc := getCodec(elemT)
		if err := enc.state.encodeValue(unsafe.Pointer(v), tc, true, false); err != nil {
			enc.buf = enc.state.buf[:0]
			return err
		}
	}
	return enc.flushEncodedState()
}

func (s *StreamEncoder[W]) flushEncodedState() error {
	if s.indentPref != "" || s.indentStr != "" {
		s.indentBuf.Reset()
		if err := Indent(&s.indentBuf, s.state.buf, s.indentPref, s.indentStr); err != nil {
			s.buf = s.state.buf[:0]
			return err
		}
		s.indentBuf.WriteByte('\n')
		if _, err := s.w.Write(s.indentBuf.Bytes()); err != nil {
			s.err = err
			s.buf = s.state.buf[:0]
			return err
		}
		s.buf = s.state.buf[:0]
		return nil
	}

	s.state.buf = appendByte(s.state.buf, '\n')
	_, err := s.w.Write(s.state.buf)
	s.buf = s.state.buf[:0]
	if err != nil {
		s.err = err
	}
	return err
}

// Encoder writes JSON values to an io.Writer stream.
type Encoder struct {
	inner StreamEncoder[io.Writer]
}

// NewEncoder constructs a standard Encoder writing to w.
func NewEncoder(w io.Writer) *Encoder {
	e := &Encoder{}
	e.inner.Init(w, nil)
	return e
}

func (enc *Encoder) Encode(v any) error              { return enc.inner.Encode(v) }
func (enc *Encoder) SetEscapeHTML(on bool)           { enc.inner.SetEscapeHTML(on) }
func (enc *Encoder) SetIndent(prefix, indent string) { enc.inner.SetIndent(prefix, indent) }

// Token frame state constants for StreamDecoder.Token / NextRawToken / More.
const (
	tokFrameTopValue uint8 = iota
	tokFrameArrayElem
	tokFrameArrayAfter
	tokFrameObjKey
	tokFrameObjColon
	tokFrameObjVal
	tokFrameObjAfter
)

// StreamDecoder reads and decodes JSON values from a concrete io.Reader R with
// zero interface dispatch and zero steady-state heap allocations.
type StreamDecoder[R io.Reader] struct {
	r               R
	readErr         error
	hasInit         bool
	useNumber       bool
	disallowUnknown bool

	buf        []byte
	defaultBuf [1024]byte
	scanPos    int
	dataLen    int
	baseOffset int64

	tokStack    [64]uint8
	tokOverflow []uint8
	tokDepth    int

	state      decState
	bufferedRd bytes.Reader
}

// Init initializes d in place over r and an optional caller-supplied buffer.
func (d *StreamDecoder[R]) Init(r R, buf []byte) {
	d.r = r
	d.readErr = nil
	d.useNumber = false
	d.disallowUnknown = false
	if len(buf) > 0 {
		d.buf = buf
	} else {
		d.buf = d.defaultBuf[:]
	}
	d.scanPos = 0
	d.dataLen = 0
	d.baseOffset = 0
	d.tokDepth = 0
	if len(d.tokOverflow) > 0 {
		d.tokOverflow = d.tokOverflow[:0]
	}
	d.state.reset()
	d.hasInit = true
}

func (d *StreamDecoder[R]) ensureInit() {
	if !d.hasInit {
		if len(d.buf) == 0 {
			d.buf = d.defaultBuf[:]
		}
		d.state.reset()
		d.hasInit = true
	}
}

// UseNumber causes Decode/Token into untyped `any` to produce Number instead of float64.
func (d *StreamDecoder[R]) UseNumber() {
	d.ensureInit()
	d.useNumber = true
}

// DisallowUnknownFields causes Decode into structs to reject unknown JSON keys.
func (d *StreamDecoder[R]) DisallowUnknownFields() {
	d.ensureInit()
	d.disallowUnknown = true
}

// InputOffset returns the current input byte stream offset.
func (d *StreamDecoder[R]) InputOffset() int64 {
	return d.baseOffset + int64(d.scanPos)
}

// Buffered returns an io.Reader over unread bytes currently buffered in d.
func (d *StreamDecoder[R]) Buffered() io.Reader {
	d.ensureInit()
	d.bufferedRd.Reset(d.buf[d.scanPos:d.dataLen])
	return &d.bufferedRd
}

func (d *StreamDecoder[R]) topFrame() uint8 {
	if d.tokDepth == 0 {
		return tokFrameTopValue
	}
	idx := d.tokDepth - 1
	if idx < len(d.tokStack) {
		return d.tokStack[idx]
	}
	return d.tokOverflow[idx-len(d.tokStack)]
}

func (d *StreamDecoder[R]) setTopFrame(v uint8) {
	if d.tokDepth == 0 {
		return
	}
	idx := d.tokDepth - 1
	if idx < len(d.tokStack) {
		d.tokStack[idx] = v
		return
	}
	d.tokOverflow[idx-len(d.tokStack)] = v
}

func (d *StreamDecoder[R]) pushFrame(v uint8) bool {
	if d.tokDepth >= maxNestingDepth {
		return false
	}
	if d.tokDepth < len(d.tokStack) {
		d.tokStack[d.tokDepth] = v
	} else {
		overIdx := d.tokDepth - len(d.tokStack)
		if overIdx < len(d.tokOverflow) {
			d.tokOverflow[overIdx] = v
		} else {
			d.tokOverflow = append(d.tokOverflow, v)
		}
	}
	d.tokDepth++
	return true
}

func (d *StreamDecoder[R]) popFrame() {
	if d.tokDepth > 0 {
		d.tokDepth--
	}
}

func (d *StreamDecoder[R]) fillMore() error {
	if d.readErr != nil {
		return d.readErr
	}
	if d.scanPos > 0 {
		rem := d.dataLen - d.scanPos
		if rem > 0 {
			copy(d.buf[:rem], d.buf[d.scanPos:d.dataLen])
		}
		d.baseOffset += int64(d.scanPos)
		d.dataLen = rem
		d.scanPos = 0
	}
	if d.dataLen == len(d.buf) {
		newCap := len(d.buf) * 2
		if newCap < 512 {
			newCap = 512
		}
		grown := make([]byte, newCap)
		copy(grown, d.buf[:d.dataLen])
		d.buf = grown
	}

	for {
		n, err := d.r.Read(d.buf[d.dataLen:])
		if n > 0 {
			d.dataLen += n
			if err != nil {
				d.readErr = err
			}
			return nil
		}
		if err != nil {
			d.readErr = err
			return err
		}
	}
}

func (d *StreamDecoder[R]) skipWhitespaceStream() (byte, error) {
	for {
		for d.scanPos < d.dataLen {
			c := d.buf[d.scanPos]
			if !isJSONSpace(c) {
				return c, nil
			}
			d.scanPos++
		}
		if err := d.fillMore(); err != nil {
			return 0, err
		}
	}
}

// More reports whether another element exists in the array or object currently
// being parsed (or another top-level value in the stream).
func (d *StreamDecoder[R]) More() bool {
	d.ensureInit()
	c, err := d.skipWhitespaceStream()
	if err != nil {
		return false
	}
	return c != ']' && c != '}'
}

// Decode reads the next JSON-encoded value from the stream into v.
func (d *StreamDecoder[R]) Decode(v any) error {
	d.ensureInit()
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

	valSlice, err := d.readCompleteValueSlice()
	if err != nil {
		return err
	}

	ptrCodec := getCodec(ef.typ)
	d.state.initBytes(valSlice)
	d.state.useNumber = d.useNumber
	d.state.disallowUnknown = d.disallowUnknown
	return d.state.decodeIntoPtrTarget(ef.value, ptrCodec)
}

// DecodePtr reads the next JSON-encoded value from dec directly into *v without
// boxing v into an any interface.
func DecodePtr[T any, R io.Reader](dec *StreamDecoder[R], v *T) error {
	dec.ensureInit()
	ptrT := rtTypeOf((*T)(nil))
	if v == nil {
		return &InvalidUnmarshalError{Type: abiToReflectType(ptrT)}
	}

	valSlice, err := dec.readCompleteValueSlice()
	if err != nil {
		return err
	}

	ptrCodec := getCodec(ptrT)
	dec.state.initBytes(valSlice)
	dec.state.useNumber = dec.useNumber
	dec.state.disallowUnknown = dec.disallowUnknown
	return dec.state.decodeIntoPtrTarget(unsafe.Pointer(v), ptrCodec)
}

func (d *StreamDecoder[R]) prepareNextValueInFrame() error {
	c, err := d.skipWhitespaceStream()
	if err != nil {
		if err == io.EOF && d.tokDepth > 0 {
			return io.ErrUnexpectedEOF
		}
		return err
	}

	frame := d.topFrame()
	switch frame {
	case tokFrameArrayAfter:
		if c == ',' {
			d.scanPos++
			d.setTopFrame(tokFrameArrayElem)
			if _, err := d.skipWhitespaceStream(); err != nil {
				if err == io.EOF {
					return io.ErrUnexpectedEOF
				}
				return err
			}
		} else if c == ']' {
			return newSyntaxError("invalid character ']' looking for beginning of value", int(d.InputOffset()))
		} else {
			return newSyntaxError("invalid character "+describeInvalidByte(c)+" after array element", int(d.InputOffset()))
		}
	case tokFrameObjColon:
		if c != ':' {
			return newSyntaxError("invalid character "+describeInvalidByte(c)+" after object key", int(d.InputOffset()))
		}
		d.scanPos++
		d.setTopFrame(tokFrameObjVal)
		if _, err := d.skipWhitespaceStream(); err != nil {
			if err == io.EOF {
				return io.ErrUnexpectedEOF
			}
			return err
		}
	case tokFrameObjAfter:
		if c == ',' {
			d.scanPos++
			d.setTopFrame(tokFrameObjKey)
			if _, err := d.skipWhitespaceStream(); err != nil {
				if err == io.EOF {
					return io.ErrUnexpectedEOF
				}
				return err
			}
		} else {
			return newSyntaxError("invalid character "+describeInvalidByte(c)+" after object key:value pair", int(d.InputOffset()))
		}
	}
	return nil
}

func (d *StreamDecoder[R]) advanceFrameAfterValue() {
	switch d.topFrame() {
	case tokFrameArrayElem:
		d.setTopFrame(tokFrameArrayAfter)
	case tokFrameObjKey:
		d.setTopFrame(tokFrameObjColon)
	case tokFrameObjVal:
		d.setTopFrame(tokFrameObjAfter)
	}
}

func (d *StreamDecoder[R]) readCompleteValueSlice() ([]byte, error) {
	if err := d.prepareNextValueInFrame(); err != nil {
		return nil, err
	}
	if d.topFrame() == tokFrameObjKey && d.buf[d.scanPos] != '"' {
		return nil, newSyntaxError("invalid character "+describeInvalidByte(d.buf[d.scanPos])+" looking for beginning of object key string", int(d.InputOffset()))
	}

	for {
		window := d.buf[d.scanPos:d.dataLen]
		if len(window) > 0 {
			first := window[0]
			isTopNumber := first == '-' || (first >= '0' && first <= '9')
			end, errOff, ok := scanJSONValue(window, 0)
			if ok {
				// A top-level number reaching the exact end of the buffered bytes
				// may have additional digits pending from the reader unless EOF/error
				// has already been observed.
				if isTopNumber && end == len(window) && d.readErr == nil {
					if ferr := d.fillMore(); ferr == nil {
						continue
					}
					window = d.buf[d.scanPos:d.dataLen]
					end, errOff, ok = scanJSONValue(window, 0)
					if !ok {
						return nil, syntaxErrorAt(window, errOff)
					}
				}
				val := window[:end]
				d.scanPos += end
				d.advanceFrameAfterValue()
				return val, nil
			}
			// Syntax failure before the end of currently buffered bytes is terminal;
			// failure at len(window) needs more bytes from r if available.
			if errOff < len(window) && !couldNeedMoreBytes(window, errOff) {
				return nil, newSyntaxError("invalid character "+describeInvalidByte(window[errOff])+" in JSON input", int(d.baseOffset)+d.scanPos+errOff)
			}
		}

		if d.readErr != nil {
			if d.readErr == io.EOF {
				return nil, io.ErrUnexpectedEOF
			}
			return nil, d.readErr
		}
		if ferr := d.fillMore(); ferr != nil && ferr != io.EOF {
			return nil, ferr
		}
	}
}

// couldNeedMoreBytes reports whether a scanner stop at errOff might merely be a
// truncated literal (such as "tru", "fals", "nul", "1.", "1e+") awaiting more
// bytes from the underlying io.Reader.
func couldNeedMoreBytes(window []byte, errOff int) bool {
	if errOff >= len(window) {
		return true
	}
	rem := len(window) - errOff
	if rem > 5 {
		return false
	}
	c := window[errOff]
	switch c {
	case 't':
		return isPrefixOfLiteral(window[errOff:], "true")
	case 'f':
		return isPrefixOfLiteral(window[errOff:], "false")
	case 'n':
		return isPrefixOfLiteral(window[errOff:], "null")
	}
	return false
}

func isPrefixOfLiteral(part []byte, full string) bool {
	if len(part) > len(full) {
		return false
	}
	for i := 0; i < len(part); i++ {
		if part[i] != full[i] {
			return false
		}
	}
	return true
}

// NextRawToken reads the next structural delimiter or primitive JSON token as a
// zero-allocation RawToken borrowing from d's internal buffer.
func (d *StreamDecoder[R]) NextRawToken() (RawToken, error) {
	d.ensureInit()
	c, err := d.skipWhitespaceStream()
	if err != nil {
		if err == io.EOF && d.tokDepth > 0 {
			return RawToken{}, io.ErrUnexpectedEOF
		}
		return RawToken{}, err
	}

	frame := d.topFrame()
	switch frame {
	case tokFrameArrayElem:
		if c == ']' {
			off := d.InputOffset()
			raw := d.buf[d.scanPos : d.scanPos+1]
			d.scanPos++
			d.popFrame()
			d.advanceFrameAfterValue()
			return RawToken{Kind: TokenArrayEnd, Raw: raw, Offset: off}, nil
		}
	case tokFrameArrayAfter:
		if c == ']' {
			off := d.InputOffset()
			raw := d.buf[d.scanPos : d.scanPos+1]
			d.scanPos++
			d.popFrame()
			d.advanceFrameAfterValue()
			return RawToken{Kind: TokenArrayEnd, Raw: raw, Offset: off}, nil
		}
		if c != ',' {
			return RawToken{}, newSyntaxError("invalid character "+describeInvalidByte(c)+" after array element", int(d.InputOffset()))
		}
		d.scanPos++
		d.setTopFrame(tokFrameArrayElem)
		c, err = d.skipWhitespaceStream()
		if err != nil {
			if err == io.EOF {
				return RawToken{}, io.ErrUnexpectedEOF
			}
			return RawToken{}, err
		}
	case tokFrameObjKey:
		if c == '}' {
			off := d.InputOffset()
			raw := d.buf[d.scanPos : d.scanPos+1]
			d.scanPos++
			d.popFrame()
			d.advanceFrameAfterValue()
			return RawToken{Kind: TokenObjectEnd, Raw: raw, Offset: off}, nil
		}
		if c != '"' {
			return RawToken{}, newSyntaxError("invalid character "+describeInvalidByte(c)+" looking for beginning of object key string", int(d.InputOffset()))
		}
	case tokFrameObjAfter:
		if c == '}' {
			off := d.InputOffset()
			raw := d.buf[d.scanPos : d.scanPos+1]
			d.scanPos++
			d.popFrame()
			d.advanceFrameAfterValue()
			return RawToken{Kind: TokenObjectEnd, Raw: raw, Offset: off}, nil
		}
		if c != ',' {
			return RawToken{}, newSyntaxError("invalid character "+describeInvalidByte(c)+" after object key:value pair", int(d.InputOffset()))
		}
		d.scanPos++
		d.setTopFrame(tokFrameObjKey)
		c, err = d.skipWhitespaceStream()
		if err != nil {
			if err == io.EOF {
				return RawToken{}, io.ErrUnexpectedEOF
			}
			return RawToken{}, err
		}
		if c != '"' {
			return RawToken{}, newSyntaxError("invalid character "+describeInvalidByte(c)+" looking for beginning of object key string", int(d.InputOffset()))
		}
	case tokFrameObjColon:
		if c != ':' {
			return RawToken{}, newSyntaxError("invalid character "+describeInvalidByte(c)+" after object key", int(d.InputOffset()))
		}
		d.scanPos++
		d.setTopFrame(tokFrameObjVal)
		c, err = d.skipWhitespaceStream()
		if err != nil {
			if err == io.EOF {
				return RawToken{}, io.ErrUnexpectedEOF
			}
			return RawToken{}, err
		}
	}

	off := d.InputOffset()
	switch c {
	case '{':
		if !d.pushFrame(tokFrameObjKey) {
			return RawToken{}, newSyntaxError("exceeded max depth", int(off))
		}
		raw := d.buf[d.scanPos : d.scanPos+1]
		d.scanPos++
		return RawToken{Kind: TokenObjectStart, Raw: raw, Offset: off}, nil
	case '[':
		if !d.pushFrame(tokFrameArrayElem) {
			return RawToken{}, newSyntaxError("exceeded max depth", int(off))
		}
		raw := d.buf[d.scanPos : d.scanPos+1]
		d.scanPos++
		return RawToken{Kind: TokenArrayStart, Raw: raw, Offset: off}, nil
	case '}', ']':
		return RawToken{}, newSyntaxError("invalid character "+describeInvalidByte(c)+" looking for beginning of value", int(off))
	}

	// Read scalar literal (string, number, bool, null).
	lit, err := d.readScalarTokenSlice()
	if err != nil {
		return RawToken{}, err
	}
	d.advanceFrameAfterValue()

	switch lit[0] {
	case 'n':
		return RawToken{Kind: TokenNull, Raw: lit, Offset: off}, nil
	case 't':
		return RawToken{Kind: TokenBool, Raw: lit, Bool: true, Offset: off}, nil
	case 'f':
		return RawToken{Kind: TokenBool, Raw: lit, Bool: false, Offset: off}, nil
	case '"':
		_, hasEsc, _, _ := scanStringLiteral(lit, 0)
		var unesc []byte
		if !hasEsc {
			unesc = lit[1 : len(lit)-1]
		} else {
			var ok bool
			unesc, ok = d.state.unescapeIntoStrScratch(lit[1 : len(lit)-1])
			if !ok {
				return RawToken{}, newSyntaxError("invalid escaped string", int(off))
			}
		}
		return RawToken{Kind: TokenString, Raw: lit, Unescaped: unesc, Offset: off}, nil
	default:
		return RawToken{Kind: TokenNumber, Raw: lit, Offset: off}, nil
	}
}

func (d *StreamDecoder[R]) readScalarTokenSlice() ([]byte, error) {
	for {
		window := d.buf[d.scanPos:d.dataLen]
		if len(window) > 0 {
			first := window[0]
			isNum := first == '-' || (first >= '0' && first <= '9')
			end, errOff, ok := scanJSONValue(window, 0)
			if ok {
				if isNum && end == len(window) && d.readErr == nil {
					if ferr := d.fillMore(); ferr == nil {
						continue
					}
					window = d.buf[d.scanPos:d.dataLen]
					end, errOff, ok = scanJSONValue(window, 0)
					if !ok {
						return nil, syntaxErrorAt(window, errOff)
					}
				}
				lit := window[:end]
				d.scanPos += end
				return lit, nil
			}
			if errOff < len(window) && !couldNeedMoreBytes(window, errOff) {
				return nil, newSyntaxError("invalid character "+describeInvalidByte(window[errOff])+" in JSON input", int(d.baseOffset)+d.scanPos+errOff)
			}
		}
		if d.readErr != nil {
			if d.readErr == io.EOF {
				return nil, io.ErrUnexpectedEOF
			}
			return nil, d.readErr
		}
		if ferr := d.fillMore(); ferr != nil && ferr != io.EOF {
			return nil, ferr
		}
	}
}

// Token returns the next standard Go JSON token in the input stream.
func (d *StreamDecoder[R]) Token() (Token, error) {
	rt, err := d.NextRawToken()
	if err != nil {
		return nil, err
	}
	switch rt.Kind {
	case TokenObjectStart:
		return Delim('{'), nil
	case TokenObjectEnd:
		return Delim('}'), nil
	case TokenArrayStart:
		return Delim('['), nil
	case TokenArrayEnd:
		return Delim(']'), nil
	case TokenNull:
		return nil, nil
	case TokenBool:
		return rt.Bool, nil
	case TokenString:
		return string(rt.Unescaped), nil
	case TokenNumber:
		if d.useNumber {
			return Number(string(rt.Raw)), nil
		}
		numView := unsafe.String(unsafe.SliceData(rt.Raw), len(rt.Raw))
		f, perr := strconv.ParseFloat(numView, 64)
		if perr != nil || math.IsInf(f, 0) || math.IsNaN(f) {
			return nil, &UnmarshalTypeError{
				Value:  "number " + string(rt.Raw),
				Type:   abiToReflectType(rtTypeOf(float64(0))),
				Offset: rt.Offset + int64(len(rt.Raw)),
			}
		}
		return f, nil
	default:
		return nil, newSyntaxError("invalid JSON token", int(rt.Offset))
	}
}

// Decoder reads and decodes JSON values from an io.Reader stream.
type Decoder struct {
	inner StreamDecoder[io.Reader]
}

// NewDecoder constructs a standard Decoder reading from r.
func NewDecoder(r io.Reader) *Decoder {
	d := &Decoder{}
	d.inner.Init(r, nil)
	return d
}

func (dec *Decoder) Decode(v any) error              { return dec.inner.Decode(v) }
func (dec *Decoder) Buffered() io.Reader             { return dec.inner.Buffered() }
func (dec *Decoder) DisallowUnknownFields()          { dec.inner.DisallowUnknownFields() }
func (dec *Decoder) More() bool                      { return dec.inner.More() }
func (dec *Decoder) Token() (Token, error)           { return dec.inner.Token() }
func (dec *Decoder) NextRawToken() (RawToken, error) { return dec.inner.NextRawToken() }
func (dec *Decoder) UseNumber()                      { dec.inner.UseNumber() }
func (dec *Decoder) InputOffset() int64              { return dec.inner.InputOffset() }
