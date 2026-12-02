package json

import (
	"bytes"
	"unicode/utf8"
)

const (
	maxNestingDepth = 10000
	hexDigits       = "0123456789abcdef"
)

func isJSONSpace(c byte) bool {
	return c == ' ' || c == '\t' || c == '\r' || c == '\n'
}

func skipSpace(data []byte, pos int) int {
	for pos < len(data) {
		c := data[pos]
		if c != ' ' && c != '\t' && c != '\r' && c != '\n' {
			break
		}
		pos++
	}
	return pos
}

func skipSpaceStr(data string, pos int) int {
	for pos < len(data) {
		c := data[pos]
		if c != ' ' && c != '\t' && c != '\r' && c != '\n' {
			break
		}
		pos++
	}
	return pos
}

// Valid reports whether data is a complete, syntactically valid RFC 8259 JSON
// value with zero heap allocations for nesting depths up to 64.
func Valid(data []byte) bool {
	pos := skipSpace(data, 0)
	if pos >= len(data) {
		return false
	}
	end, errPos, ok := scanJSONValue(data, pos)
	_ = errPos
	if !ok {
		return false
	}
	end = skipSpace(data, end)
	return end == len(data)
}

// scanJSONValue scans a single complete JSON value starting at data[pos] (where
// leading whitespace has already been skipped). Uses a register-resident 64-bit
// container stack for depths <= 64 so zero heap allocations occur.
func scanJSONValue(data []byte, pos int) (endPos int, errOffset int, ok bool) {
	const (
		containerObj = 0
		containerArr = 1

		expectValue = 0
		afterValue  = 1
	)

	var stackBits uint64
	var overflow []uint64
	depth := 0
	mode := expectValue

	for {
		pos = skipSpace(data, pos)
		if pos >= len(data) {
			return 0, pos, false
		}

		if mode == expectValue {
			switch data[pos] {
			case '{':
				if depth >= maxNestingDepth {
					return 0, pos, false
				}
				pos = skipSpace(data, pos+1)
				if pos >= len(data) {
					return 0, pos, false
				}
				if data[pos] == '}' {
					pos++
					if depth == 0 {
						return pos, 0, true
					}
					mode = afterValue
					continue
				}
				// Push object container (bit = 0) and scan first member key:value.
				if depth < 64 {
					stackBits &^= uint64(1) << uint(depth)
				} else {
					wordIdx := (depth - 64) >> 6
					bitIdx := uint((depth - 64) & 63)
					for len(overflow) <= wordIdx {
						overflow = append(overflow, 0)
					}
					overflow[wordIdx] &^= uint64(1) << bitIdx
				}
				depth++
				if data[pos] != '"' {
					return 0, pos, false
				}
				strEnd, _, errOff, strOK := scanStringLiteral(data, pos)
				if !strOK {
					return 0, errOff, false
				}
				pos = skipSpace(data, strEnd)
				if pos >= len(data) || data[pos] != ':' {
					return 0, pos, false
				}
				pos++
				mode = expectValue
				continue

			case '[':
				if depth >= maxNestingDepth {
					return 0, pos, false
				}
				pos = skipSpace(data, pos+1)
				if pos >= len(data) {
					return 0, pos, false
				}
				if data[pos] == ']' {
					pos++
					if depth == 0 {
						return pos, 0, true
					}
					mode = afterValue
					continue
				}
				// Push array container (bit = 1).
				if depth < 64 {
					stackBits |= uint64(1) << uint(depth)
				} else {
					wordIdx := (depth - 64) >> 6
					bitIdx := uint((depth - 64) & 63)
					for len(overflow) <= wordIdx {
						overflow = append(overflow, 0)
					}
					overflow[wordIdx] |= uint64(1) << bitIdx
				}
				depth++
				mode = expectValue
				continue

			case '"':
				strEnd, _, errOff, strOK := scanStringLiteral(data, pos)
				if !strOK {
					return 0, errOff, false
				}
				pos = strEnd

			case '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
				numEnd, errOff, numOK := scanNumberLiteral(data, pos)
				if !numOK {
					return 0, errOff, false
				}
				pos = numEnd

			case 't':
				if pos+4 > len(data) || data[pos+1] != 'r' || data[pos+2] != 'u' || data[pos+3] != 'e' {
					return 0, pos, false
				}
				pos += 4

			case 'f':
				if pos+5 > len(data) || data[pos+1] != 'a' || data[pos+2] != 'l' || data[pos+3] != 's' || data[pos+4] != 'e' {
					return 0, pos, false
				}
				pos += 5

			case 'n':
				if pos+4 > len(data) || data[pos+1] != 'u' || data[pos+2] != 'l' || data[pos+3] != 'l' {
					return 0, pos, false
				}
				pos += 4

			default:
				return 0, pos, false
			}

			if depth == 0 {
				return pos, 0, true
			}
			mode = afterValue
			continue
		}

		// mode == afterValue inside enclosing container at depth-1.
		topDepth := depth - 1
		var isArray bool
		if topDepth < 64 {
			isArray = ((stackBits >> uint(topDepth)) & 1) == containerArr
		} else {
			wordIdx := (topDepth - 64) >> 6
			bitIdx := uint((topDepth - 64) & 63)
			isArray = ((overflow[wordIdx] >> bitIdx) & 1) == containerArr
		}

		c := data[pos]
		if isArray {
			if c == ',' {
				pos++
				mode = expectValue
				continue
			}
			if c == ']' {
				pos++
				depth--
				if depth == 0 {
					return pos, 0, true
				}
				continue
			}
			return 0, pos, false
		}

		// Enclosing object: expect ',' followed by "key": or closing '}'.
		if c == ',' {
			pos = skipSpace(data, pos+1)
			if pos >= len(data) || data[pos] != '"' {
				return 0, pos, false
			}
			strEnd, _, errOff, strOK := scanStringLiteral(data, pos)
			if !strOK {
				return 0, errOff, false
			}
			pos = skipSpace(data, strEnd)
			if pos >= len(data) || data[pos] != ':' {
				return 0, pos, false
			}
			pos++
			mode = expectValue
			continue
		}
		if c == '}' {
			pos++
			depth--
			if depth == 0 {
				return pos, 0, true
			}
			continue
		}
		return 0, pos, false
	}
}

// scanStringLiteral validates a double-quoted JSON string starting at
// data[quotePos] == '"', returning the index immediately after the closing '"'
// and whether the string contained any backslash escapes or non-UTF8 bytes.
func scanStringLiteral(data []byte, quotePos int) (endPos int, hasEscape bool, errOffset int, ok bool) {
	i := quotePos + 1
	for i < len(data) {
		c := data[i]
		if c == '"' {
			return i + 1, hasEscape, 0, true
		}
		if c == '\\' {
			hasEscape = true
			i++
			if i >= len(data) {
				return 0, true, i, false
			}
			switch data[i] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
				i++
			case 'u':
				if i+4 >= len(data) {
					return 0, true, len(data), false
				}
				for k := 1; k <= 4; k++ {
					hc := data[i+k]
					if !isHexChar(hc) {
						return 0, true, i + k, false
					}
				}
				i += 5
			default:
				return 0, true, i, false
			}
			continue
		}
		if c < 0x20 {
			// RFC 8259 §7: unescaped control characters U+0000..U+001F are invalid.
			return 0, hasEscape, i, false
		}
		if c < utf8.RuneSelf {
			i++
			continue
		}
		r, width := utf8.DecodeRune(data[i:])
		if r == utf8.RuneError && width == 1 {
			// Invalid raw UTF-8 is coerced to U+FFFD during unquoting in Go's json.
			hasEscape = true
		}
		i += width
	}
	return 0, hasEscape, len(data), false
}

// scanNumberLiteral validates an RFC 8259 JSON number starting at data[pos].
func scanNumberLiteral(data []byte, pos int) (endPos int, errOffset int, ok bool) {
	i := pos
	if i < len(data) && data[i] == '-' {
		i++
	}
	if i >= len(data) {
		return 0, i, false
	}
	if data[i] == '0' {
		i++
		// Leading zero may not be followed immediately by another digit.
		if i < len(data) && data[i] >= '0' && data[i] <= '9' {
			return 0, i, false
		}
	} else if data[i] >= '1' && data[i] <= '9' {
		i++
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			i++
		}
	} else {
		return 0, i, false
	}

	// Optional fractional part.
	if i < len(data) && data[i] == '.' {
		i++
		if i >= len(data) || data[i] < '0' || data[i] > '9' {
			return 0, i, false
		}
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			i++
		}
	}

	// Optional exponent part.
	if i < len(data) && (data[i] == 'e' || data[i] == 'E') {
		i++
		if i < len(data) && (data[i] == '+' || data[i] == '-') {
			i++
		}
		if i >= len(data) || data[i] < '0' || data[i] > '9' {
			return 0, i, false
		}
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			i++
		}
	}
	return i, 0, true
}

func isSurrogateRune(r rune) bool {
	return r >= 0xD800 && r <= 0xDFFF
}

func isHexChar(c byte) bool {
	return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')
}

func parseHex4(b []byte) (rune, bool) {
	if len(b) < 4 {
		return 0, false
	}
	var v rune
	for i := 0; i < 4; i++ {
		c := b[i]
		v <<= 4
		switch {
		case c >= '0' && c <= '9':
			v |= rune(c - '0')
		case c >= 'a' && c <= 'f':
			v |= rune(c - 'a' + 10)
		case c >= 'A' && c <= 'F':
			v |= rune(c - 'A' + 10)
		default:
			return 0, false
		}
	}
	return v, true
}

func growByteSlice(b []byte, minLen int) []byte {
	newCap := cap(b) * 2
	if newCap < minLen {
		newCap = minLen
	}
	if newCap < 64 {
		newCap = 64
	}
	nb := make([]byte, len(b), newCap)
	copy(nb, b)
	return nb
}

func appendByte(b []byte, c byte) []byte {
	n := len(b)
	if n < cap(b) {
		b = b[:n+1]
		b[n] = c
		return b
	}
	b = growByteSlice(b, n+1)
	b = b[:n+1]
	b[n] = c
	return b
}

func append2Bytes(b []byte, c0, c1 byte) []byte {
	n := len(b)
	if n+2 <= cap(b) {
		b = b[:n+2]
		b[n] = c0
		b[n+1] = c1
		return b
	}
	b = growByteSlice(b, n+2)
	b = b[:n+2]
	b[n] = c0
	b[n+1] = c1
	return b
}

func append3Bytes(b []byte, c0, c1, c2 byte) []byte {
	n := len(b)
	if n+3 <= cap(b) {
		b = b[:n+3]
		b[n] = c0
		b[n+1] = c1
		b[n+2] = c2
		return b
	}
	b = growByteSlice(b, n+3)
	b = b[:n+3]
	b[n] = c0
	b[n+1] = c1
	b[n+2] = c2
	return b
}

func append4Bytes(b []byte, c0, c1, c2, c3 byte) []byte {
	n := len(b)
	if n+4 <= cap(b) {
		b = b[:n+4]
		b[n] = c0
		b[n+1] = c1
		b[n+2] = c2
		b[n+3] = c3
		return b
	}
	b = growByteSlice(b, n+4)
	b = b[:n+4]
	b[n] = c0
	b[n+1] = c1
	b[n+2] = c2
	b[n+3] = c3
	return b
}

func append6Bytes(b []byte, c0, c1, c2, c3, c4, c5 byte) []byte {
	n := len(b)
	if n+6 <= cap(b) {
		b = b[:n+6]
		b[n] = c0
		b[n+1] = c1
		b[n+2] = c2
		b[n+3] = c3
		b[n+4] = c4
		b[n+5] = c5
		return b
	}
	b = growByteSlice(b, n+6)
	b = b[:n+6]
	b[n] = c0
	b[n+1] = c1
	b[n+2] = c2
	b[n+3] = c3
	b[n+4] = c4
	b[n+5] = c5
	return b
}

func appendStr(b []byte, s string) []byte {
	n := len(b)
	sn := len(s)
	if n+sn <= cap(b) {
		b = b[:n+sn]
		copy(b[n:], s)
		return b
	}
	b = growByteSlice(b, n+sn)
	b = b[:n+sn]
	copy(b[n:], s)
	return b
}

func appendBytes(b, src []byte) []byte {
	n := len(b)
	sn := len(src)
	if n+sn <= cap(b) {
		b = b[:n+sn]
		copy(b[n:], src)
		return b
	}
	b = growByteSlice(b, n+sn)
	b = b[:n+sn]
	copy(b[n:], src)
	return b
}

func appendBoolBytes(dst []byte, v bool) []byte {
	if v {
		return appendStr(dst, "true")
	}
	return appendStr(dst, "false")
}

func uintDecimalLen(u uint64) int {
	n := 1
	for u >= 10000 {
		u /= 10000
		n += 4
	}
	if u >= 100 {
		if u >= 1000 {
			return n + 3
		}
		return n + 2
	}
	if u >= 10 {
		return n + 1
	}
	return n
}

func appendUintBytes(dst []byte, u uint64) []byte {
	nd := uintDecimalLen(u)
	start := len(dst)
	end := start + nd
	if end > cap(dst) {
		dst = growByteSlice(dst, end)
	}
	dst = dst[:end]
	for i := end - 1; i >= start; i-- {
		q := u / 10
		dst[i] = byte('0' + (u - q*10))
		u = q
	}
	return dst
}

func appendIntBytes(dst []byte, v int64) []byte {
	var u uint64
	if v < 0 {
		dst = appendByte(dst, '-')
		u = uint64(0) - uint64(v)
	} else {
		u = uint64(v)
	}
	return appendUintBytes(dst, u)
}

func appendScaledDecimal(dst []byte, k, scale uint64, fracDigits int) []byte {
	if fracDigits == 0 {
		return appendUintBytes(dst, k)
	}
	intPart := k / scale
	fracPart := k - intPart*scale
	dst = appendUintBytes(dst, intPart)
	dst = appendByte(dst, '.')
	start := len(dst)
	end := start + fracDigits
	if end > cap(dst) {
		dst = growByteSlice(dst, end)
	}
	dst = dst[:end]
	for i := end - 1; i >= start; i-- {
		q := fracPart / 10
		dst[i] = byte('0' + (fracPart - q*10))
		fracPart = q
	}
	return dst
}

// appendUTF8Rune appends rune r in UTF-8 directly onto dst without stack-array
// or variadic slice escapes.
func appendUTF8Rune(dst []byte, r rune) []byte {
	ui := uint32(r)
	switch {
	case ui <= 0x7F:
		return appendByte(dst, byte(ui))
	case ui <= 0x7FF:
		return append2Bytes(dst, byte(0xC0|(ui>>6)), byte(0x80|(ui&0x3F)))
	case ui > utf8.MaxRune || (ui >= 0xD800 && ui <= 0xDFFF):
		return append3Bytes(dst, 0xEF, 0xBF, 0xBD)
	case ui <= 0xFFFF:
		return append3Bytes(dst, byte(0xE0|(ui>>12)), byte(0x80|((ui>>6)&0x3F)), byte(0x80|(ui&0x3F)))
	default:
		return append4Bytes(dst,
			byte(0xF0|(ui>>18)),
			byte(0x80|((ui>>12)&0x3F)),
			byte(0x80|((ui>>6)&0x3F)),
			byte(0x80|(ui&0x3F)),
		)
	}
}

// unescapeJSONBytes decodes the interior bytes of a validated JSON string
// literal (excluding the outer quotes) onto dst.
func unescapeJSONBytes(inner []byte, dst []byte) ([]byte, bool) {
	i := 0
	for i < len(inner) {
		c := inner[i]
		if c == '\\' {
			i++
			if i >= len(inner) {
				return dst, false
			}
			switch inner[i] {
			case '"', '\\', '/':
				dst = appendByte(dst, inner[i])
				i++
			case 'b':
				dst = appendByte(dst, '\b')
				i++
			case 'f':
				dst = appendByte(dst, '\f')
				i++
			case 'n':
				dst = appendByte(dst, '\n')
				i++
			case 'r':
				dst = appendByte(dst, '\r')
				i++
			case 't':
				dst = appendByte(dst, '\t')
				i++
			case 'u':
				if i+5 > len(inner) {
					return dst, false
				}
				r1, ok := parseHex4(inner[i+1 : i+5])
				if !ok {
					return dst, false
				}
				i += 5
				if isSurrogateRune(r1) {
					if r1 < 0xDC00 && i+6 <= len(inner) && inner[i] == '\\' && inner[i+1] == 'u' {
						if r2, ok2 := parseHex4(inner[i+2 : i+6]); ok2 && r2 >= 0xDC00 && r2 <= 0xDFFF {
							combined := (((r1 - 0xD800) << 10) | (r2 - 0xDC00)) + 0x10000
							dst = appendUTF8Rune(dst, combined)
							i += 6
							continue
						}
					}
					dst = append3Bytes(dst, 0xEF, 0xBF, 0xBD)
					continue
				}
				dst = appendUTF8Rune(dst, r1)
			default:
				return dst, false
			}
			continue
		}
		if c < 0x20 {
			return dst, false
		}
		if c < utf8.RuneSelf {
			dst = appendByte(dst, c)
			i++
			continue
		}
		r, width := utf8.DecodeRune(inner[i:])
		if r == utf8.RuneError && width == 1 {
			dst = append3Bytes(dst, 0xEF, 0xBF, 0xBD)
			i++
			continue
		}
		dst = appendBytes(dst, inner[i:i+width])
		i += width
	}
	return dst, true
}

// appendQuotedString appends s as a JSON-quoted string onto dst without heap
// allocations when cap(dst) suffices.
func appendQuotedString(dst []byte, s string, escapeHTML bool) []byte {
	dst = appendByte(dst, '"')
	start := 0
	for i := 0; i < len(s); {
		c := s[i]
		if c < utf8.RuneSelf {
			if c >= 0x20 && c != '"' && c != '\\' && (!escapeHTML || (c != '<' && c != '>' && c != '&')) {
				i++
				continue
			}
			if start < i {
				dst = appendStr(dst, s[start:i])
			}
			dst = appendEscapedASCII(dst, c)
			i++
			start = i
			continue
		}
		r, width := utf8.DecodeRuneInString(s[i:])
		if r == utf8.RuneError && width == 1 {
			if start < i {
				dst = appendStr(dst, s[start:i])
			}
			dst = appendStr(dst, `\ufffd`)
			i++
			start = i
			continue
		}
		// Escape U+2028 and U+2029 for JS subset safety.
		if r == '\u2028' || r == '\u2029' {
			if start < i {
				dst = appendStr(dst, s[start:i])
			}
			dst = append6Bytes(dst, '\\', 'u', '2', '0', '2', hexDigits[r&0xF])
			i += width
			start = i
			continue
		}
		i += width
	}
	if start < len(s) {
		dst = appendStr(dst, s[start:])
	}
	return appendByte(dst, '"')
}

// appendQuotedBytes is identical to appendQuotedString for a byte slice input.
func appendQuotedBytes(dst []byte, s []byte, escapeHTML bool) []byte {
	dst = appendByte(dst, '"')
	start := 0
	for i := 0; i < len(s); {
		c := s[i]
		if c < utf8.RuneSelf {
			if c >= 0x20 && c != '"' && c != '\\' && (!escapeHTML || (c != '<' && c != '>' && c != '&')) {
				i++
				continue
			}
			if start < i {
				dst = appendBytes(dst, s[start:i])
			}
			dst = appendEscapedASCII(dst, c)
			i++
			start = i
			continue
		}
		r, width := utf8.DecodeRune(s[i:])
		if r == utf8.RuneError && width == 1 {
			if start < i {
				dst = appendBytes(dst, s[start:i])
			}
			dst = appendStr(dst, `\ufffd`)
			i++
			start = i
			continue
		}
		if r == '\u2028' || r == '\u2029' {
			if start < i {
				dst = appendBytes(dst, s[start:i])
			}
			dst = append6Bytes(dst, '\\', 'u', '2', '0', '2', hexDigits[r&0xF])
			i += width
			start = i
			continue
		}
		i += width
	}
	if start < len(s) {
		dst = appendBytes(dst, s[start:])
	}
	return appendByte(dst, '"')
}

func appendEscapedASCII(dst []byte, c byte) []byte {
	switch c {
	case '"':
		return append2Bytes(dst, '\\', '"')
	case '\\':
		return append2Bytes(dst, '\\', '\\')
	case '\b':
		return append2Bytes(dst, '\\', 'b')
	case '\f':
		return append2Bytes(dst, '\\', 'f')
	case '\n':
		return append2Bytes(dst, '\\', 'n')
	case '\r':
		return append2Bytes(dst, '\\', 'r')
	case '\t':
		return append2Bytes(dst, '\\', 't')
	default:
		return append6Bytes(dst, '\\', 'u', '0', '0', hexDigits[c>>4], hexDigits[c&0xF])
	}
}

// HTMLEscape appends src onto dst with '<', '>', '&', U+2028, and U+2029
// inside JSON string literals converted to \uXXXX escapes.
func HTMLEscape(dst *bytes.Buffer, src []byte) {
	dst.Grow(len(src))
	out := dst.AvailableBuffer()
	out = appendHTMLEscapedJSON(out, src)
	dst.Write(out)
}

func appendHTMLEscapedJSON(dst, src []byte) []byte {
	inQuotes := false
	start := 0
	for i := 0; i < len(src); i++ {
		c := src[i]
		if !inQuotes {
			if c == '"' {
				inQuotes = true
			}
			continue
		}
		if c == '\\' && i+1 < len(src) {
			i++
			continue
		}
		if c == '"' {
			inQuotes = false
			continue
		}
		if c == '<' || c == '>' || c == '&' {
			if start < i {
				dst = appendBytes(dst, src[start:i])
			}
			dst = append6Bytes(dst, '\\', 'u', '0', '0', hexDigits[c>>4], hexDigits[c&0xF])
			start = i + 1
			continue
		}
		if c == 0xE2 && i+2 < len(src) && src[i+1] == 0x80 && (src[i+2]&^1) == 0xA8 {
			if start < i {
				dst = appendBytes(dst, src[start:i])
			}
			dst = append6Bytes(dst, '\\', 'u', '2', '0', '2', hexDigits[src[i+2]&0xF])
			start = i + 3
			i += 2
		}
	}
	if start < len(src) {
		dst = appendBytes(dst, src[start:])
	}
	return dst
}

// Compact appends to dst the JSON-encoded src with insignificant whitespace
// stripped, returning a *SyntaxError if src is invalid.
func Compact(dst *bytes.Buffer, src []byte) error {
	return Indent(dst, src, "", "")
}

// Indent appends to dst an indented form of the JSON-encoded src. When both
// prefix and indent are empty, insignificant whitespace is stripped (Compact).
func Indent(dst *bytes.Buffer, src []byte, prefix, indent string) error {
	pos := skipSpace(src, 0)
	if pos >= len(src) {
		return newSyntaxError("unexpected end of JSON input", len(src))
	}
	end, errOff, ok := scanJSONValue(src, pos)
	if !ok {
		return syntaxErrorAt(src, errOff)
	}
	if trail := skipSpace(src, end); trail != len(src) {
		return newSyntaxError("invalid character "+describeInvalidByte(src[trail])+" after top-level value", trail)
	}

	origLen := dst.Len()
	doIndent := len(prefix) > 0 || len(indent) > 0
	out := dst.AvailableBuffer()
	depth := 0
	needIndent := false

	i := pos
	for i < end {
		c := src[i]
		if isJSONSpace(c) {
			i++
			continue
		}
		if needIndent {
			needIndent = false
			if c != '}' && c != ']' {
				out = appendNewlineIndent(out, prefix, indent, depth)
			}
		}
		switch c {
		case '{', '[':
			out = appendByte(out, c)
			depth++
			if doIndent {
				needIndent = true
			}
			i++
		case '}', ']':
			depth--
			if doIndent {
				// Only indent closing delimiter if the container was non-empty.
				prev := out[len(out)-1]
				if prev != '{' && prev != '[' {
					out = appendNewlineIndent(out, prefix, indent, depth)
				}
			}
			out = appendByte(out, c)
			i++
		case ',':
			out = appendByte(out, ',')
			if doIndent {
				out = appendNewlineIndent(out, prefix, indent, depth)
			}
			i++
		case ':':
			out = appendByte(out, ':')
			if doIndent {
				out = appendByte(out, ' ')
			}
			i++
		case '"':
			strEnd, _, _, _ := scanStringLiteral(src, i)
			out = appendHTMLEscapedJSON(out, src[i:strEnd])
			i = strEnd
		default:
			start := i
			i++
			for i < end {
				nc := src[i]
				if isJSONSpace(nc) || nc == ',' || nc == ':' || nc == '}' || nc == ']' || nc == '{' || nc == '[' || nc == '"' {
					break
				}
				i++
			}
			out = appendBytes(out, src[start:i])
		}
	}
	if _, err := dst.Write(out); err != nil {
		dst.Truncate(origLen)
		return err
	}
	return nil
}

func appendNewlineIndent(dst []byte, prefix, indent string, depth int) []byte {
	dst = appendByte(dst, '\n')
	dst = appendStr(dst, prefix)
	for i := 0; i < depth; i++ {
		dst = appendStr(dst, indent)
	}
	return dst
}

func syntaxErrorAt(data []byte, off int) *SyntaxError {
	if off >= len(data) {
		return newSyntaxError("unexpected end of JSON input", len(data))
	}
	return newSyntaxError("invalid character "+describeInvalidByte(data[off])+" in JSON input", off)
}
