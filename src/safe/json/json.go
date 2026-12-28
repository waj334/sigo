//sigo:safe
package json

import (
	"mem"
	"safe/bytes"
	"safe/errors"
	"safe/io"
	"safe/strconv"
)

// --------------------------------------------------------------------------
// Zero-allocation streaming JSON pull-parser
// --------------------------------------------------------------------------

// TokenKind classifies a JSON token yielded by Parser.Next.
type TokenKind uint8

const (
	TokEOF TokenKind = iota
	TokObjectStart
	TokObjectEnd
	TokArrayStart
	TokArrayEnd
	TokString
	TokNumber
	TokBool
	TokNull
)

// Token represents one lexed JSON token whose Raw slice borrows directly from
// the input buffer (for TokString, Raw holds the unquoted interior bytes).
type Token struct {
	Kind TokenKind
	Raw  mem.RefSlice[byte]
}

// EqualString reports whether t.Raw equals the UTF-8 bytes of s.
//
//sigo:ro
func (t *Token) EqualString(s string) bool {
	return bytes.Equal(t.Raw, bytes.FromString(s))
}

// Int64 parses a TokNumber token as a base-10 int64.
//
//sigo:ro
func (t *Token) Int64() (int64, errors.Err) {
	if t.Kind != TokNumber {
		return 0, errors.ErrSyntax
	}
	return strconv.ParseInt(t.Raw, 10, 64)
}

// Bool parses a TokBool token.
//
//sigo:ro
func (t *Token) Bool() (bool, errors.Err) {
	if t.Kind != TokBool {
		return false, errors.ErrSyntax
	}
	return strconv.ParseBool(t.Raw)
}

// Parser is a zero-allocation streaming pull-parser over a borrowed
// mem.RefSlice[byte]. All returned tokens borrow directly from input.
type Parser struct {
	src mem.RefSlice[byte]
	pos int
}

// NewParser creates a streaming JSON Parser over input.
//
//sigo:inline
//sigo:lifetime input
func NewParser(input mem.RefSlice[byte]) Parser {
	return Parser{src: input}
}

func isJSONSpace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r'
}

func (p *Parser) skipWSAndDelims() {
	n := p.src.Len()
	for p.pos < n {
		c := p.src.At(p.pos)
		if isJSONSpace(c) || c == ',' || c == ':' {
			p.pos++
			continue
		}
		break
	}
}

// Next returns the next JSON token, or TokEOF when the input is exhausted.
//
//sigo:lifetime p
func (p *Parser) Next() (Token, errors.Err) {
	p.skipWSAndDelims()
	n := p.src.Len()
	if p.pos >= n {
		return Token{Kind: TokEOF, Raw: p.src.Sub(n, n)}, errors.OK
	}

	c := p.src.At(p.pos)
	switch c {
	case '{':
		start := p.pos
		p.pos++
		return Token{Kind: TokObjectStart, Raw: p.src.Sub(start, p.pos)}, errors.OK
	case '}':
		start := p.pos
		p.pos++
		return Token{Kind: TokObjectEnd, Raw: p.src.Sub(start, p.pos)}, errors.OK
	case '[':
		start := p.pos
		p.pos++
		return Token{Kind: TokArrayStart, Raw: p.src.Sub(start, p.pos)}, errors.OK
	case ']':
		start := p.pos
		p.pos++
		return Token{Kind: TokArrayEnd, Raw: p.src.Sub(start, p.pos)}, errors.OK
	case '"':
		p.pos++ // skip opening quote
		start := p.pos
		for p.pos < n {
			ch := p.src.At(p.pos)
			if ch == '\\' {
				p.pos += 2
				if p.pos > n {
					return Token{}, errors.ErrUnexpectedEOF
				}
				continue
			}
			if ch == '"' {
				raw := p.src.Sub(start, p.pos)
				p.pos++ // skip closing quote
				return Token{Kind: TokString, Raw: raw}, errors.OK
			}
			p.pos++
		}
		return Token{}, errors.ErrUnexpectedEOF
	case 't':
		if p.pos+4 <= n && bytes.Equal(p.src.Sub(p.pos, p.pos+4), bytes.FromString("true")) {
			raw := p.src.Sub(p.pos, p.pos+4)
			p.pos += 4
			return Token{Kind: TokBool, Raw: raw}, errors.OK
		}
		return Token{}, errors.ErrSyntax
	case 'f':
		if p.pos+5 <= n && bytes.Equal(p.src.Sub(p.pos, p.pos+5), bytes.FromString("false")) {
			raw := p.src.Sub(p.pos, p.pos+5)
			p.pos += 5
			return Token{Kind: TokBool, Raw: raw}, errors.OK
		}
		return Token{}, errors.ErrSyntax
	case 'n':
		if p.pos+4 <= n && bytes.Equal(p.src.Sub(p.pos, p.pos+4), bytes.FromString("null")) {
			raw := p.src.Sub(p.pos, p.pos+4)
			p.pos += 4
			return Token{Kind: TokNull, Raw: raw}, errors.OK
		}
		return Token{}, errors.ErrSyntax
	default:
		if c == '-' || (c >= '0' && c <= '9') {
			start := p.pos
			p.pos++
			for p.pos < n {
				ch := p.src.At(p.pos)
				if (ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-' {
					p.pos++
					continue
				}
				break
			}
			return Token{Kind: TokNumber, Raw: p.src.Sub(start, p.pos)}, errors.OK
		}
		return Token{}, errors.ErrSyntax
	}
}

// --------------------------------------------------------------------------
// Zero-allocation streaming JSON Encoder[W io.Writer]
// --------------------------------------------------------------------------

// Encoder writes compact JSON directly into any generic safe/io.Writer with
// zero heap allocation and automatic comma/colon tracking.
type Encoder[W io.Writer] struct {
	dst       W
	err       errors.Err
	needComma [16]bool
	depth     int
	expectVal bool
}

// NewEncoder creates a JSON Encoder targeting dst.
//
//sigo:inline
func NewEncoder[W io.Writer](dst W) Encoder[W] {
	return Encoder[W]{dst: dst}
}

// Err returns the first encoding error encountered, or errors.OK.
//
//sigo:ro
func (e *Encoder[W]) Err() errors.Err { return e.err }

func (e *Encoder[W]) writeRaw(s mem.RefSlice[byte]) {
	if e.err.Failed() || s.Len() == 0 {
		return
	}
	_, err := io.WriteAll(e.dst, s)
	if err.Failed() {
		e.err = err
	}
}

func (e *Encoder[W]) writeByte(b byte) {
	var buf [1]byte
	buf[0] = b
	e.writeRaw(mem.BorrowSlice(buf[:]))
}

func (e *Encoder[W]) beforeValue() {
	if e.expectVal {
		e.expectVal = false
		return
	}
	if e.depth > 0 && e.depth <= len(e.needComma) {
		if e.needComma[e.depth-1] {
			e.writeByte(',')
		}
		e.needComma[e.depth-1] = true
	}
}

func (e *Encoder[W]) BeginObject() {
	e.beforeValue()
	if e.depth >= len(e.needComma) {
		e.err = errors.ErrOverflow
		return
	}
	e.writeByte('{')
	e.needComma[e.depth] = false
	e.depth++
}

func (e *Encoder[W]) EndObject() {
	if e.depth == 0 {
		e.err = errors.ErrSyntax
		return
	}
	e.depth--
	e.writeByte('}')
}

func (e *Encoder[W]) BeginArray() {
	e.beforeValue()
	if e.depth >= len(e.needComma) {
		e.err = errors.ErrOverflow
		return
	}
	e.writeByte('[')
	e.needComma[e.depth] = false
	e.depth++
}

func (e *Encoder[W]) EndArray() {
	if e.depth == 0 {
		e.err = errors.ErrSyntax
		return
	}
	e.depth--
	e.writeByte(']')
}

func (e *Encoder[W]) writeQuoted(s mem.RefSlice[byte]) {
	e.writeByte('"')
	n := s.Len()
	for i := 0; i < n; i++ {
		c := s.At(i)
		switch c {
		case '"':
			e.writeRaw(bytes.FromString(`\"`))
		case '\\':
			e.writeRaw(bytes.FromString(`\\`))
		case '\n':
			e.writeRaw(bytes.FromString(`\n`))
		case '\r':
			e.writeRaw(bytes.FromString(`\r`))
		case '\t':
			e.writeRaw(bytes.FromString(`\t`))
		default:
			e.writeByte(c)
		}
	}
	e.writeByte('"')
}

// Key writes an object member key followed by ':'.
func (e *Encoder[W]) Key(name string) {
	e.beforeValue()
	e.writeQuoted(bytes.FromString(name))
	e.writeByte(':')
	e.expectVal = true
}

func (e *Encoder[W]) String(s string) {
	e.beforeValue()
	e.writeQuoted(bytes.FromString(s))
}

func (e *Encoder[W]) Bytes(b mem.RefSlice[byte]) {
	e.beforeValue()
	e.writeQuoted(b)
}

func (e *Encoder[W]) Int(v int64) {
	e.beforeValue()
	var buf [24]byte
	n, err := strconv.FormatInt(mem.BorrowSliceMut(buf[:]), v, 10)
	if err.Failed() {
		e.err = err
		return
	}
	e.writeRaw(mem.BorrowSlice(buf[:n]))
}

func (e *Encoder[W]) Uint(v uint64) {
	e.beforeValue()
	var buf [24]byte
	n, err := strconv.FormatUint(mem.BorrowSliceMut(buf[:]), v, 10)
	if err.Failed() {
		e.err = err
		return
	}
	e.writeRaw(mem.BorrowSlice(buf[:n]))
}

func (e *Encoder[W]) Bool(b bool) {
	e.beforeValue()
	if b {
		e.writeRaw(bytes.FromString("true"))
	} else {
		e.writeRaw(bytes.FromString("false"))
	}
}

func (e *Encoder[W]) Null() {
	e.beforeValue()
	e.writeRaw(bytes.FromString("null"))
}
