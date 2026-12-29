package fmt

/*
#include <stdio.h>
#include <stdint.h>
#include <string.h>

// All scalar values cross the Go/C boundary by pointer. This avoids depending
// on the caller and Clang agreeing about the ABI locations of 64-bit and
// floating-point arguments. memcpy also avoids alignment and aliasing issues.
static int32_t fmt_int(void *buf, int32_t sz, void *f, const void *vp) {
    int32_t v;
    memcpy(&v, vp, sizeof(v));
    return (int32_t)snprintf((char*)buf, (size_t)sz, (const char*)f, v);
}

static int32_t fmt_uint(void *buf, int32_t sz, void *f, const void *vp) {
    uint32_t v;
    memcpy(&v, vp, sizeof(v));
    return (int32_t)snprintf((char*)buf, (size_t)sz, (const char*)f, v);
}

static int32_t fmt_long(void *buf, int32_t sz, void *f, const void *vp) {
    int64_t v;
    memcpy(&v, vp, sizeof(v));
    return (int32_t)snprintf((char*)buf, (size_t)sz, (const char*)f, v);
}

static int32_t fmt_ulong(void *buf, int32_t sz, void *f, const void *vp) {
    uint64_t v;
    memcpy(&v, vp, sizeof(v));
    return (int32_t)snprintf((char*)buf, (size_t)sz, (const char*)f, v);
}

static int32_t fmt_double(void *buf, int32_t sz, void *f, const void *vp) {
    double v;
    memcpy(&v, vp, sizeof(v));
    return (int32_t)snprintf((char*)buf, (size_t)sz, (const char*)f, v);
}

static int32_t fmt_ptr(void *buf, int32_t sz, void *f, const void *vp) {
    void *v;
    memcpy(&v, vp, sizeof(v));
    return (int32_t)snprintf((char*)buf, (size_t)sz, (const char*)f, v);
}
*/
import "C"

import (
	"internal/abi"
	"internal/strconv"
	"io"
	"unsafe"
)

type formatter struct {
	w   io.Writer
	n   int
	err error
}

func (f *formatter) write(b []byte) {
	if f.err != nil {
		return
	}
	n, err := f.w.Write(b)
	f.n += n
	if err != nil {
		f.err = err
	}
}

func (f *formatter) writeString(s string) {
	if f.err != nil {
		return
	}
	f.write([]byte(s))
}

func (f *formatter) writeByte(b byte) {
	if f.err != nil {
		return
	}
	var buf [1]byte
	buf[0] = b
	f.write(buf[:])
}

func parseArgIndex(s string, pos int, numArgs int) (idx int, newPos int, valid bool, present bool) {
	if pos >= len(s) || s[pos] != '[' {
		return 0, pos, false, false
	}
	j := pos + 1
	if j >= len(s) || s[j] < '0' || s[j] > '9' {
		return 0, pos, false, false
	}
	val := 0
	for j < len(s) && s[j] >= '0' && s[j] <= '9' {
		val = val*10 + int(s[j]-'0')
		if val > 1000000 {
			return 0, pos, false, false
		}
		j++
	}
	if j >= len(s) || s[j] != ']' {
		return 0, pos, false, false
	}
	if val < 1 || val > numArgs {
		return 0, j + 1, false, true
	}
	return val - 1, j + 1, true, true
}

// format parses a Go format string and writes formatted output.
func (f *formatter) format(format string, a []any) {
	argIdx := 0
	reordered := false
	i := 0
	for i < len(format) {
		// Find next '%' or end
		start := i
		for i < len(format) && format[i] != '%' {
			i++
		}
		// Write literal segment
		if i > start {
			f.writeString(format[start:i])
		}
		if i >= len(format) {
			break
		}

		// Skip '%'
		i++
		if i >= len(format) {
			f.writeString("%!(NOVERB)")
			break
		}

		// Handle %%
		if format[i] == '%' {
			f.writeByte('%')
			i++
			continue
		}

		// Parse flags
		flagStart := i
		for i < len(format) {
			c := format[i]
			if c == '-' || c == '+' || c == ' ' || c == '0' || c == '#' {
				i++
			} else {
				break
			}
		}
		flags := format[flagStart:i]

		badIndex := false

		// Optional [n] before '*' width
		if idx, next, valid, present := parseArgIndex(format, i, len(a)); present && next < len(format) && format[next] == '*' {
			reordered = true
			i = next
			if valid {
				argIdx = idx
			} else {
				badIndex = true
			}
		}

		// Parse width
		width := 0
		hasWidth := false
		if i < len(format) && format[i] == '*' {
			// Width from argument
			if !badIndex && argIdx < len(a) {
				if w, ok := a[argIdx].(int); ok {
					width = w
					hasWidth = true
				}
				argIdx++
			}
			i++
		} else {
			for i < len(format) && format[i] >= '0' && format[i] <= '9' {
				width = width*10 + int(format[i]-'0')
				hasWidth = true
				i++
			}
		}

		// Parse precision
		prec := 0
		hasPrec := false
		if i < len(format) && format[i] == '.' {
			i++
			hasPrec = true
			if idx, next, valid, present := parseArgIndex(format, i, len(a)); present && next < len(format) && format[next] == '*' {
				reordered = true
				i = next
				if valid {
					argIdx = idx
				} else {
					badIndex = true
				}
			}
			if i < len(format) && format[i] == '*' {
				// Precision from argument
				if !badIndex && argIdx < len(a) {
					if p, ok := a[argIdx].(int); ok {
						prec = p
					}
					argIdx++
				}
				i++
			} else {
				for i < len(format) && format[i] >= '0' && format[i] <= '9' {
					prec = prec*10 + int(format[i]-'0')
					i++
				}
			}
		}

		// Optional [n] immediately before verb
		if idx, next, valid, present := parseArgIndex(format, i, len(a)); present {
			reordered = true
			i = next
			if valid {
				argIdx = idx
			} else {
				badIndex = true
			}
		}

		if i >= len(format) {
			f.writeString("%!(NOVERB)")
			break
		}

		verb := format[i]
		i++

		if badIndex {
			f.writeString("%!")
			f.writeByte(verb)
			f.writeString("(BADINDEX)")
			continue
		}

		// Consume argument
		if argIdx < len(a) {
			f.formatArg(verb, flags, width, prec, hasWidth, hasPrec, a[argIdx])
			argIdx++
		} else {
			f.writeString("%!(MISSING)")
		}
	}

	// Extra arguments
	if !reordered && argIdx < len(a) {
		f.writeString("%!(EXTRA")
		for argIdx < len(a) {
			f.writeByte(' ')
			f.formatArg('v', "", 0, 0, false, false, a[argIdx])
			argIdx++
		}
		f.writeByte(')')
	}
}

// isNumericVerb reports whether verb is formatted by the C printf path, which
// already applies width, precision and the padding flags itself.
func isNumericVerb(verb byte) bool {
	switch verb {
	case 'd', 'x', 'X', 'o', 'f', 'e', 'E', 'g', 'G':
		return true
	}
	return false
}

// runeCount counts the UTF-8 encoded runes in b.
func runeCount(b []byte) int {
	n := 0
	for _, c := range b {
		if c&0xC0 != 0x80 {
			n++
		}
	}
	return n
}

// truncateRunes returns the prefix of b holding at most n runes.
func truncateRunes(b []byte, n int) []byte {
	count := 0
	for i, c := range b {
		if c&0xC0 != 0x80 {
			if count == n {
				return b[:i]
			}
			count++
		}
	}
	return b
}

// formatArg formats a single argument with the given verb, applying width and
// string precision for verbs the C printf path does not handle.
func (f *formatter) formatArg(verb byte, flags string, width, prec int, hasWidth, hasPrec bool, arg any) {
	if formatter, ok := arg.(Formatter); ok {
		// The value formats itself, including width, precision and flags.
		formatter.Format(&fmtState{f: f, flags: flags, width: width, prec: prec, hasWidth: hasWidth, hasPrec: hasPrec}, rune(verb))
		return
	}
	truncate := hasPrec && verb == 's'
	if isNumericVerb(verb) || (!hasWidth && !truncate) {
		f.formatArgUnpadded(verb, flags, width, prec, hasWidth, hasPrec, arg)
		return
	}

	// Capture the output.
	var buf byteBuffer
	w, n := f.w, f.n
	f.w = &buf
	f.formatArgUnpadded(verb, flags, width, prec, hasWidth, hasPrec, arg)
	f.w, f.n = w, n

	out := buf.buf
	if truncate && prec >= 0 {
		out = truncateRunes(out, prec)
	}

	left := containsByte(flags, '-')
	if width < 0 {
		// A negative width from '*' means left justification.
		left = true
		width = -width
	}

	pad := width - runeCount(out)
	if pad <= 0 {
		f.write(out)
		return
	}

	padByte := byte(' ')
	if containsByte(flags, '0') && !left {
		padByte = '0'
	}
	padding := make([]byte, pad)
	for i := range padding {
		padding[i] = padByte
	}

	if left {
		f.write(out)
		f.write(padding)
	} else {
		f.write(padding)
		f.write(out)
	}
}

// formatArgUnpadded formats a single argument with the given verb.
func (f *formatter) formatArgUnpadded(verb byte, flags string, width, prec int, hasWidth, hasPrec bool, arg any) {
	if arg == nil {
		if verb == 'v' || verb == 'T' {
			f.writeString("<nil>")
		} else {
			f.writeString("%!")
			f.writeByte(verb)
			f.writeString("(<nil>)")
		}
		return
	}

	switch verb {
	case 'T':
		f.writeTypeName(abi.TypeOf(arg))
	case 's', 'w':
		f.formatString(arg)
	case 'q':
		f.formatQuoted(arg)
	case 'd':
		f.formatInt(verb, flags, width, prec, hasWidth, hasPrec, arg)
	case 'x', 'X', 'o':
		f.formatInt(verb, flags, width, prec, hasWidth, hasPrec, arg)
	case 'b':
		f.formatBinary(arg)
	case 'f', 'e', 'E', 'g', 'G':
		f.formatFloat(verb, flags, width, prec, hasWidth, hasPrec, arg)
	case 'c':
		f.formatChar(arg)
	case 'p':
		f.formatPointer(arg)
	case 't':
		f.formatBool(arg)
	case 'v':
		f.formatDefault(flags, width, prec, hasWidth, hasPrec, arg)
	default:
		f.writeString("%!")
		f.writeByte(verb)
		f.writeByte('(')
		f.formatDefault("", 0, 0, false, false, arg)
		f.writeByte(')')
	}
}

func cleanDisplayTypeName(name string) string {
	for i := 0; i+7 <= len(name); i++ {
		if name[i:i+7] == "$local_" {
			j := i + 7
			for j < len(name) && name[j] >= '0' && name[j] <= '9' {
				j++
			}
			name = name[:i] + name[j:]
			i--
		}
	}
	for i := 0; i+10 <= len(name); i++ {
		if name[i:i+10] == "zlangtest." && (i == 0 || name[i-1] == '[' || name[i-1] == ',' || name[i-1] == ' ' || name[i-1] == '*' || name[i-1] == '(') {
			name = name[:i] + "main." + name[i+10:]
		}
	}
	for i := 0; i < len(name); i++ {
		if name[i] == '/' {
			start := i
			for start > 0 {
				c := name[start-1]
				if c == '[' || c == ',' || c == ' ' || c == '*' || c == '(' || c == ';' || c == ']' {
					break
				}
				start--
			}
			name = name[:start] + name[i+1:]
			i = start - 1
		}
	}
	return name
}

func (f *formatter) writeTypeName(t *abi.Type) {
	if t == nil {
		f.writeString("<nil>")
		return
	}
	if name := t.Name(); len(name) > 0 && name != "runtime._func" {
		f.writeString(cleanDisplayTypeName(name))
		return
	}
	switch t.Kind() {
	case abi.Bool:
		f.writeString("bool")
	case abi.Int:
		f.writeString("int")
	case abi.Int8:
		f.writeString("int8")
	case abi.Int16:
		f.writeString("int16")
	case abi.Int32:
		f.writeString("int32")
	case abi.Int64:
		f.writeString("int64")
	case abi.Uint:
		f.writeString("uint")
	case abi.Uint8:
		f.writeString("uint8")
	case abi.Uint16:
		f.writeString("uint16")
	case abi.Uint32:
		f.writeString("uint32")
	case abi.Uint64:
		f.writeString("uint64")
	case abi.Uintptr:
		f.writeString("uintptr")
	case abi.Float32:
		f.writeString("float32")
	case abi.Float64:
		f.writeString("float64")
	case abi.Complex64:
		f.writeString("complex64")
	case abi.Complex128:
		f.writeString("complex128")
	case abi.String:
		f.writeString("string")
	case abi.UnsafePointer:
		f.writeString("unsafe.Pointer")
	case abi.Pointer:
		f.writeByte('*')
		f.writeTypeName(t.Elem())
	case abi.Slice:
		f.writeString("[]")
		f.writeTypeName(t.Elem())
	case abi.Array:
		at := t.ArrayType()
		f.writeByte('[')
		var buf [20]byte
		n := writeUintToBytes(buf[:], uint(at.Len))
		f.write(buf[:n])
		f.writeByte(']')
		f.writeTypeName(at.Elem)
	case abi.Map:
		mt := t.MapType()
		f.writeString("map[")
		f.writeTypeName(mt.Key)
		f.writeByte(']')
		f.writeTypeName(mt.Elem)
	case abi.Chan:
		f.writeString("chan ")
		f.writeTypeName(t.Elem())
	case abi.Interface:
		f.writeString("interface {}")
	case abi.Struct:
		st := t.StructType()
		if len(st.Fields) == 0 {
			f.writeString("struct {}")
		} else {
			f.writeString("struct { ... }")
		}
	case abi.Func:
		f.writeString("func()")
	default:
		f.writeString("unknown")
	}
}

// formatString handles %s verb.
func (f *formatter) formatString(arg any) {
	switch v := arg.(type) {
	case string:
		f.writeString(v)
	case []byte:
		f.write(v)
	case error:
		if isNilValueReceiver(arg, 0) {
			f.writeString("<nil>")
			return
		}
		f.writeString(v.Error())
	case Stringer:
		if isNilValueReceiver(arg, 1) {
			f.writeString("<nil>")
			return
		}
		f.writeString(v.String())
	default:
		iface := unpackIface(arg)
		if iface.typ != nil && iface.typ.Kind() == abi.String {
			f.writeString(*(*string)(iface.value))
			return
		}
		if iface.typ != nil && iface.typ.Kind() == abi.Slice {
			if elem := iface.typ.Elem(); elem != nil && elem.Kind() == abi.Uint8 {
				s := *(*rawSlice)(iface.value)
				f.write(unsafe.Slice((*byte)(s.array), s.len))
				return
			}
		}
		f.writeString("%!s(BADTYPE)")
	}
}

// formatQuoted handles %q verb.
func (f *formatter) formatQuoted(arg any) {
	switch v := arg.(type) {
	case string:
		f.writeQuotedString(v)
	case []byte:
		f.writeQuotedBytes(v)
	case error:
		if isNilValueReceiver(arg, 0) {
			f.writeString("%!q(<nil>)")
			return
		}
		f.writeQuotedString(v.Error())
	case Stringer:
		if isNilValueReceiver(arg, 1) {
			f.writeString("%!q(<nil>)")
			return
		}
		f.writeQuotedString(v.String())
	case int:
		f.writeQuotedRune(rune(v))
	case int8:
		f.writeQuotedRune(rune(v))
	case int16:
		f.writeQuotedRune(rune(v))
	case int32:
		f.writeQuotedRune(rune(v))
	case int64:
		f.writeQuotedRune(rune(v))
	case uint:
		f.writeQuotedRune(rune(v))
	case uint8:
		f.writeQuotedRune(rune(v))
	case uint16:
		f.writeQuotedRune(rune(v))
	case uint32:
		f.writeQuotedRune(rune(v))
	case uint64:
		f.writeQuotedRune(rune(v))
	case uintptr:
		f.writeQuotedRune(rune(v))
	default:
		iface := unpackIface(arg)
		if iface.typ != nil && iface.typ.Kind() == abi.String {
			f.writeQuotedString(*(*string)(iface.value))
			return
		}
		if iface.typ != nil && iface.typ.Kind() == abi.Slice {
			if elem := iface.typ.Elem(); elem != nil && elem.Kind() == abi.Uint8 {
				s := *(*rawSlice)(iface.value)
				f.writeQuotedBytes(unsafe.Slice((*byte)(s.array), s.len))
				return
			}
		}
		if v, ok := underlyingInteger(arg); ok {
			f.formatQuoted(v)
			return
		}
		f.writeString("%!q(BADTYPE)")
	}
}

func (f *formatter) writeQuotedString(s string) {
	f.writeQuotedBytes([]byte(s))
}

func (f *formatter) writeQuotedBytes(b []byte) {
	const hex = "0123456789abcdef"
	f.writeByte('"')
	for i := 0; i < len(b); {
		c := b[i]
		if c < 0x80 {
			switch c {
			case '\\':
				f.writeString(`\\`)
			case '"':
				f.writeString(`\"`)
			case '\a':
				f.writeString(`\a`)
			case '\b':
				f.writeString(`\b`)
			case '\f':
				f.writeString(`\f`)
			case '\n':
				f.writeString(`\n`)
			case '\r':
				f.writeString(`\r`)
			case '\t':
				f.writeString(`\t`)
			case '\v':
				f.writeString(`\v`)
			default:
				if c >= 0x20 && c < 0x7f {
					f.writeByte(c)
				} else {
					f.writeString(`\x`)
					f.writeByte(hex[c>>4])
					f.writeByte(hex[c&0xf])
				}
			}
			i++
			continue
		}
		r, size := decodeUTF8(b[i:])
		if size == 1 && r == 0xFFFD {
			f.writeString(`\x`)
			f.writeByte(hex[c>>4])
			f.writeByte(hex[c&0xf])
			i++
			continue
		}
		f.write(b[i : i+size])
		i += size
	}
	f.writeByte('"')
}

func (f *formatter) writeQuotedRune(r rune) {
	const hex = "0123456789abcdef"
	if r < 0 || r > 0x10FFFF || (r >= 0xD800 && r <= 0xDFFF) {
		r = 0xFFFD
	}
	f.writeByte('\'')
	switch r {
	case '\\':
		f.writeString(`\\`)
	case '\'':
		f.writeString(`\'`)
	case '\a':
		f.writeString(`\a`)
	case '\b':
		f.writeString(`\b`)
	case '\f':
		f.writeString(`\f`)
	case '\n':
		f.writeString(`\n`)
	case '\r':
		f.writeString(`\r`)
	case '\t':
		f.writeString(`\t`)
	case '\v':
		f.writeString(`\v`)
	default:
		if r >= 0x20 && r < 0x7f {
			f.writeByte(byte(r))
		} else if r < 0x80 {
			f.writeString(`\x`)
			f.writeByte(hex[byte(r)>>4])
			f.writeByte(hex[byte(r)&0xf])
		} else {
			var buf [4]byte
			n := encodeRune(buf[:], r)
			f.write(buf[:n])
		}
	}
	f.writeByte('\'')
}

func decodeUTF8(b []byte) (rune, int) {
	if len(b) == 0 {
		return 0xFFFD, 0
	}
	c0 := b[0]
	if c0 < 0x80 {
		return rune(c0), 1
	}
	if c0&0xE0 == 0xC0 && len(b) >= 2 && b[1]&0xC0 == 0x80 {
		r := rune(c0&0x1F)<<6 | rune(b[1]&0x3F)
		if r >= 0x80 {
			return r, 2
		}
	} else if c0&0xF0 == 0xE0 && len(b) >= 3 && b[1]&0xC0 == 0x80 && b[2]&0xC0 == 0x80 {
		r := rune(c0&0x0F)<<12 | rune(b[1]&0x3F)<<6 | rune(b[2]&0x3F)
		if r >= 0x800 && (r < 0xD800 || r > 0xDFFF) {
			return r, 3
		}
	} else if c0&0xF8 == 0xF0 && len(b) >= 4 && b[1]&0xC0 == 0x80 && b[2]&0xC0 == 0x80 && b[3]&0xC0 == 0x80 {
		r := rune(c0&0x07)<<18 | rune(b[1]&0x3F)<<12 | rune(b[2]&0x3F)<<6 | rune(b[3]&0x3F)
		if r >= 0x10000 && r <= 0x10FFFF {
			return r, 4
		}
	}
	return 0xFFFD, 1
}

// formatBool handles %t verb.
func (f *formatter) formatBool(arg any) {
	switch v := arg.(type) {
	case bool:
		if v {
			f.writeString("true")
		} else {
			f.writeString("false")
		}
	default:
		iface := unpackIface(arg)
		if iface.typ != nil && iface.typ.Kind() == abi.Bool {
			if *(*bool)(iface.dataPtr()) {
				f.writeString("true")
			} else {
				f.writeString("false")
			}
			return
		}
		f.writeString("%!t(BADTYPE)")
	}
}

// formatChar handles %c verb.
func (f *formatter) formatChar(arg any) {
	var r int
	switch v := arg.(type) {
	case int:
		r = v
	case int8:
		r = int(v)
	case int16:
		r = int(v)
	case int32:
		r = int(v)
	case int64:
		r = int(v)
	case uint:
		r = int(v)
	case uint8:
		r = int(v)
	case uint16:
		r = int(v)
	case uint32:
		r = int(v)
	case uint64:
		r = int(v)
	case uintptr:
		r = int(v)
	default:
		if v, ok := underlyingInteger(arg); ok {
			f.formatChar(v)
			return
		}
		f.writeString("%!c(BADTYPE)")
		return
	}

	if r < 128 {
		f.writeByte(byte(r))
	} else {
		// UTF-8 encode
		var buf [4]byte
		n := encodeRune(buf[:], rune(r))
		f.write(buf[:n])
	}
}

// formatPointer handles %p verb.
func (f *formatter) formatPointer(arg any) {
	switch v := arg.(type) {
	case uintptr:
		f.writeHexPtr(unsafe.Pointer(v))
		return
	}
	iface := unpackIface(arg)
	if iface.typ == nil {
		f.writeString("0x0")
		return
	}
	switch iface.typ.Kind() {
	case abi.Pointer, abi.UnsafePointer:
		f.writeHexPtr(iface.value)
	case abi.Slice:
		s := *(*rawSlice)(iface.value)
		f.writeHexPtr(s.array)
	case abi.Map:
		m := *(*rawMap)(iface.value)
		f.writeHexPtr(unsafe.Pointer(m.state))
	case abi.Chan:
		f.writeHexPtr(*(*unsafe.Pointer)(iface.value))
	case abi.Func:
		f.writeHexPtr(*(*unsafe.Pointer)(iface.value))
	default:
		f.writeString("%!p(BADTYPE)")
	}
}

func (f *formatter) writeHexPtr(ptr unsafe.Pointer) {
	const hex = "0123456789abcdef"
	v := uint64(uintptr(ptr))
	if v == 0 {
		f.writeString("0x0")
		return
	}
	var buf [18]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = hex[v&0xf]
		v >>= 4
	}
	i--
	buf[i] = 'x'
	i--
	buf[i] = '0'
	f.write(buf[i:])
}

// formatBinary handles %b verb (pure Go, since C snprintf may not support %b).
func (f *formatter) formatBinary(arg any) {
	var val uint64
	neg := false
	switch v := arg.(type) {
	case int:
		if v < 0 {
			neg = true
			val = uint64(-v)
		} else {
			val = uint64(v)
		}
	case int8:
		if v < 0 {
			neg = true
			val = uint64(-int64(v))
		} else {
			val = uint64(v)
		}
	case int16:
		if v < 0 {
			neg = true
			val = uint64(-int64(v))
		} else {
			val = uint64(v)
		}
	case int32:
		if v < 0 {
			neg = true
			val = uint64(-int64(v))
		} else {
			val = uint64(v)
		}
	case int64:
		if v < 0 {
			neg = true
			val = uint64(-v)
		} else {
			val = uint64(v)
		}
	case uint:
		val = uint64(v)
	case uint8:
		val = uint64(v)
	case uint16:
		val = uint64(v)
	case uint32:
		val = uint64(v)
	case uint64:
		val = v
	case uintptr:
		val = uint64(v)
	default:
		if v, ok := underlyingInteger(arg); ok {
			f.formatBinary(v)
			return
		}
		f.writeString("%!b(BADTYPE)")
		return
	}

	if neg {
		f.writeByte('-')
	}
	if val == 0 {
		f.writeByte('0')
		return
	}

	var buf [64]byte
	i := len(buf)
	for val > 0 {
		i--
		buf[i] = '0' + byte(val&1)
		val >>= 1
	}
	f.write(buf[i:])
}

type rawIface struct {
	value unsafe.Pointer
	typ   *abi.Type
}

type rawSlice struct {
	array unsafe.Pointer
	len   int
	cap   int
}

type rawMap struct {
	state     unsafe.Pointer
	keyType   *abi.Type
	valueType *abi.Type
}

//sigo:extern fmtMapLen runtime.reflect_mapLen
func fmtMapLen(m unsafe.Pointer) int

//sigo:extern fmtMapIterInit runtime.reflect_mapIterInit
func fmtMapIterInit(m unsafe.Pointer) unsafe.Pointer

//sigo:extern fmtMapIterNext runtime.reflect_mapIterNext
func fmtMapIterNext(it unsafe.Pointer) (unsafe.Pointer, unsafe.Pointer, bool)

func unpackIface(arg any) rawIface {
	return *(*rawIface)(unsafe.Pointer(&arg))
}

func (r *rawIface) dataPtr() unsafe.Pointer {
	if r.typ != nil && r.typ.IsDirectScalar() {
		return unsafe.Pointer(&r.value)
	}
	return r.value
}

// isNilValueReceiver reports whether arg holds a nil pointer whose concrete
// method (0: error.Error, 1: Stringer.String, 2: GoStringer.GoString) has a
// value receiver, which would dereference nil if invoked.
func isNilValueReceiver(arg any, which int) bool {
	iface := unpackIface(arg)
	if iface.typ == nil || iface.typ.Kind() != abi.Pointer || iface.value != nil {
		return false
	}
	var ifaceType *abi.Type
	switch which {
	case 0:
		ifaceType = abi.TypeFor[*error]().Elem()
	case 1:
		ifaceType = abi.TypeFor[*Stringer]().Elem()
	case 2:
		ifaceType = abi.TypeFor[*GoStringer]().Elem()
	default:
		return false
	}
	if ifaceType == nil {
		return false
	}
	imethods := ifaceType.InterfaceMethods()
	if len(imethods) == 0 {
		return false
	}
	targetID := imethods[0].ID
	for _, m := range iface.typ.Methods() {
		if m.ID == targetID {
			return !m.PointerRecv
		}
	}
	return false
}

// formatDefault handles %v verb (including %+v and %#v).
func (f *formatter) formatDefault(flags string, width, prec int, hasWidth, hasPrec bool, arg any) {
	if arg == nil {
		f.writeString("<nil>")
		return
	}
	sharp := containsByte(flags, '#')
	if sharp {
		if gs, ok := arg.(GoStringer); ok {
			if isNilValueReceiver(arg, 2) {
				f.writeString("<nil>")
				return
			}
			f.writeString(gs.GoString())
			return
		}
		iface := unpackIface(arg)
		f.formatABIValue(iface.typ, iface.dataPtr(), true, flags, width, prec, hasWidth, hasPrec, 0)
		return
	}
	numFlags := stripVFlags(flags)
	switch v := arg.(type) {
	case bool:
		if v {
			f.writeString("true")
		} else {
			f.writeString("false")
		}
	case int:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case int8:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case int16:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case int32:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case int64:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case uint:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case uint8:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case uint16:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case uint32:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case uint64:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case uintptr:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, v)
	case float32:
		f.formatFloat('g', numFlags, width, prec, hasWidth, hasPrec, v)
	case float64:
		f.formatFloat('g', numFlags, width, prec, hasWidth, hasPrec, v)
	case complex64:
		f.formatComplex('g', numFlags, width, prec, hasWidth, hasPrec, complex128(v))
	case complex128:
		f.formatComplex('g', numFlags, width, prec, hasWidth, hasPrec, v)
	case string:
		f.writeString(v)
	case error:
		if isNilValueReceiver(arg, 0) {
			f.writeString("<nil>")
			return
		}
		f.writeString(v.Error())
	case Stringer:
		if isNilValueReceiver(arg, 1) {
			f.writeString("<nil>")
			return
		}
		f.writeString(v.String())
	default:
		iface := unpackIface(arg)
		f.formatABIValue(iface.typ, iface.dataPtr(), true, flags, width, prec, hasWidth, hasPrec, 0)
	}
}

// stripVFlags removes the flags that %v gives its own meaning, '#' (Go
// syntax) and '+' (field names), so they don't also reach the numbers it
// prints: in Go, %+v of 5 is "5", not "+5".
func stripVFlags(flags string) string {
	if !containsByte(flags, '#') && !containsByte(flags, '+') {
		return flags
	}
	buf := make([]byte, 0, len(flags))
	for i := 0; i < len(flags); i++ {
		if flags[i] != '#' && flags[i] != '+' {
			buf = append(buf, flags[i])
		}
	}
	return string(buf)
}

func (f *formatter) formatABIValue(typ *abi.Type, ptr unsafe.Pointer, isDirectPtr bool, flags string, width, prec int, hasWidth, hasPrec bool, depth int) {
	if typ == nil {
		f.writeString("<nil>")
		return
	}
	if depth > 300 {
		f.writeString("...")
		return
	}
	sharp := containsByte(flags, '#')
	plus := containsByte(flags, '+')
	numFlags := stripVFlags(flags)

	switch typ.Kind() {
	case abi.Bool:
		if *(*bool)(ptr) {
			f.writeString("true")
		} else {
			f.writeString("false")
		}
	case abi.Int:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*int)(ptr))
	case abi.Int8:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*int8)(ptr))
	case abi.Int16:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*int16)(ptr))
	case abi.Int32:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*int32)(ptr))
	case abi.Int64:
		f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*int64)(ptr))
	case abi.Uint:
		if sharp {
			f.writeString("0x")
			f.formatInt('x', "", 0, 0, false, false, *(*uint)(ptr))
		} else {
			f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*uint)(ptr))
		}
	case abi.Uint8:
		if sharp {
			f.writeString("0x")
			f.formatInt('x', "", 0, 0, false, false, *(*uint8)(ptr))
		} else {
			f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*uint8)(ptr))
		}
	case abi.Uint16:
		if sharp {
			f.writeString("0x")
			f.formatInt('x', "", 0, 0, false, false, *(*uint16)(ptr))
		} else {
			f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*uint16)(ptr))
		}
	case abi.Uint32:
		if sharp {
			f.writeString("0x")
			f.formatInt('x', "", 0, 0, false, false, *(*uint32)(ptr))
		} else {
			f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*uint32)(ptr))
		}
	case abi.Uint64:
		if sharp {
			f.writeString("0x")
			f.formatInt('x', "", 0, 0, false, false, *(*uint64)(ptr))
		} else {
			f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*uint64)(ptr))
		}
	case abi.Uintptr:
		if sharp {
			f.writeString("0x")
			f.formatInt('x', "", 0, 0, false, false, *(*uintptr)(ptr))
		} else {
			f.formatInt('d', numFlags, width, prec, hasWidth, hasPrec, *(*uintptr)(ptr))
		}
	case abi.Float32:
		f.formatFloat('g', numFlags, width, prec, hasWidth, hasPrec, *(*float32)(ptr))
	case abi.Float64:
		f.formatFloat('g', numFlags, width, prec, hasWidth, hasPrec, *(*float64)(ptr))
	case abi.Complex64:
		f.formatComplex('g', numFlags, width, prec, hasWidth, hasPrec, complex128(*(*complex64)(ptr)))
	case abi.Complex128:
		f.formatComplex('g', numFlags, width, prec, hasWidth, hasPrec, *(*complex128)(ptr))
	case abi.String:
		if sharp {
			f.writeQuotedString(*(*string)(ptr))
		} else {
			f.writeString(*(*string)(ptr))
		}
	case abi.Slice:
		s := *(*rawSlice)(ptr)
		elemT := typ.Elem()
		if sharp {
			f.writeTypeName(typ)
			if s.array == nil {
				f.writeString("(nil)")
				return
			}
			f.writeByte('{')
			for i := 0; i < s.len; i++ {
				if i > 0 {
					f.writeString(", ")
				}
				elemPtr := unsafe.Add(s.array, uintptr(i)*elemT.Size())
				f.formatABIValue(elemT, elemPtr, false, "#", 0, 0, false, false, depth+1)
			}
			f.writeByte('}')
			return
		}
		f.writeByte('[')
		for i := 0; i < s.len; i++ {
			if i > 0 {
				f.writeByte(' ')
			}
			elemPtr := unsafe.Add(s.array, uintptr(i)*elemT.Size())
			f.formatABIValue(elemT, elemPtr, false, "", 0, 0, false, false, depth+1)
		}
		f.writeByte(']')
	case abi.Array:
		at := typ.ArrayType()
		if sharp {
			f.writeTypeName(typ)
			f.writeByte('{')
			for i := uintptr(0); i < at.Len; i++ {
				if i > 0 {
					f.writeString(", ")
				}
				elemPtr := unsafe.Add(ptr, i*at.Elem.Size())
				f.formatABIValue(at.Elem, elemPtr, false, "#", 0, 0, false, false, depth+1)
			}
			f.writeByte('}')
			return
		}
		f.writeByte('[')
		for i := uintptr(0); i < at.Len; i++ {
			if i > 0 {
				f.writeByte(' ')
			}
			elemPtr := unsafe.Add(ptr, i*at.Elem.Size())
			f.formatABIValue(at.Elem, elemPtr, false, "", 0, 0, false, false, depth+1)
		}
		f.writeByte(']')
	case abi.Struct:
		f.formatABIStruct(typ, ptr, sharp, plus, depth)
	case abi.Map:
		f.formatABIMap(typ, ptr, sharp, depth)
	case abi.Pointer:
		p := ptr
		if !isDirectPtr {
			p = *(*unsafe.Pointer)(ptr)
		}
		if sharp {
			if p == nil {
				f.writeByte('(')
				f.writeTypeName(typ)
				f.writeString(")(nil)")
				return
			}
			if depth == 0 && len(typ.Name()) == 0 {
				if elem := typ.Elem(); elem != nil {
					switch elem.Kind() {
					case abi.Struct, abi.Array, abi.Slice, abi.Map:
						f.writeByte('&')
						f.formatABIValue(elem, p, false, "#", 0, 0, false, false, depth+1)
						return
					}
				}
			}
			f.writeByte('(')
			f.writeTypeName(typ)
			f.writeString(")(")
			f.writeHexPtr(p)
			f.writeByte(')')
			return
		}
		if p == nil {
			f.writeString("<nil>")
			return
		}
		if depth == 0 {
			if elem := typ.Elem(); elem != nil {
				switch elem.Kind() {
				case abi.Struct, abi.Array, abi.Slice, abi.Map:
					f.writeByte('&')
					f.formatABIValue(elem, p, false, flags, 0, 0, false, false, depth+1)
					return
				}
			}
		}
		f.writeHexPtr(p)
	case abi.UnsafePointer:
		p := ptr
		if !isDirectPtr {
			p = *(*unsafe.Pointer)(ptr)
		}
		if sharp {
			f.writeString("unsafe.Pointer(")
			if p == nil {
				f.writeString("nil")
			} else {
				f.writeHexPtr(p)
			}
			f.writeByte(')')
			return
		}
		if p == nil {
			f.writeString("<nil>")
			return
		}
		f.writeHexPtr(p)
	case abi.Interface:
		f.formatABIInterface(typ, ptr, flags, sharp, depth)
	case abi.Chan, abi.Func:
		p := *(*unsafe.Pointer)(ptr)
		if sharp {
			f.writeByte('(')
			f.writeTypeName(typ)
			f.writeString(")(")
			if p == nil {
				f.writeString("nil")
			} else {
				f.writeHexPtr(p)
			}
			f.writeByte(')')
			return
		}
		if p == nil {
			f.writeString("<nil>")
			return
		}
		f.writeHexPtr(p)
	default:
		f.writeString("(UNSUPPORTED)")
	}
}

func (f *formatter) formatABIStruct(typ *abi.Type, ptr unsafe.Pointer, sharp, plus bool, depth int) {
	st := typ.StructType()
	if sharp {
		if len(typ.Name()) > 0 {
			f.writeTypeName(typ)
		} else {
			f.writeString("struct {")
			for i, field := range st.Fields {
				if i > 0 {
					f.writeByte(';')
				}
				f.writeByte(' ')
				if !field.Embedded {
					f.writeString(field.Name)
					f.writeByte(' ')
				}
				f.writeTypeName(field.Typ)
			}
			if len(st.Fields) > 0 {
				f.writeByte(' ')
			}
			f.writeByte('}')
		}
		f.writeByte('{')
		for i, field := range st.Fields {
			if i > 0 {
				f.writeString(", ")
			}
			if len(field.Name) > 0 {
				f.writeString(field.Name)
				f.writeByte(':')
			}
			fieldPtr := unsafe.Add(ptr, field.Offset)
			f.formatABIValue(field.Typ, fieldPtr, false, "#", 0, 0, false, false, depth+1)
		}
		f.writeByte('}')
		return
	}
	f.writeByte('{')
	for i, field := range st.Fields {
		if i > 0 {
			f.writeByte(' ')
		}
		if plus && len(field.Name) > 0 {
			f.writeString(field.Name)
			f.writeByte(':')
		}
		fieldPtr := unsafe.Add(ptr, field.Offset)
		childFlags := ""
		if plus {
			childFlags = "+"
		}
		f.formatABIValue(field.Typ, fieldPtr, false, childFlags, 0, 0, false, false, depth+1)
	}
	f.writeByte('}')
}

func (f *formatter) formatABIMap(typ *abi.Type, ptr unsafe.Pointer, sharp bool, depth int) {
	m := *(*rawMap)(ptr)
	if sharp {
		f.writeTypeName(typ)
		if m.state == nil {
			f.writeString("(nil)")
			return
		}
		f.writeByte('{')
	} else {
		f.writeString("map[")
	}
	childFlags := ""
	if sharp {
		childFlags = "#"
	}
	if n := fmtMapLen(ptr); n > 0 {
		type kv struct {
			k string
			v string
		}
		items := make([]kv, 0, n)
		it := fmtMapIterInit(ptr)
		for {
			kp, vp, ok := fmtMapIterNext(it)
			if !ok {
				break
			}
			var kb, vb byteBuffer
			kf := formatter{w: &kb}
			kf.formatABIValue(m.keyType, kp, false, childFlags, 0, 0, false, false, depth+1)
			vf := formatter{w: &vb}
			vf.formatABIValue(m.valueType, vp, false, childFlags, 0, 0, false, false, depth+1)
			items = append(items, kv{k: string(kb.buf), v: string(vb.buf)})
		}
		// Insertion sort by key for deterministic output matching Go's fmt.
		for i := 1; i < len(items); i++ {
			cur := items[i]
			j := i - 1
			for j >= 0 && items[j].k > cur.k {
				items[j+1] = items[j]
				j--
			}
			items[j+1] = cur
		}
		for i, item := range items {
			if i > 0 {
				if sharp {
					f.writeString(", ")
				} else {
					f.writeByte(' ')
				}
			}
			f.writeString(item.k)
			f.writeByte(':')
			f.writeString(item.v)
		}
	}
	if sharp {
		f.writeByte('}')
	} else {
		f.writeByte(']')
	}
}

func (f *formatter) formatABIInterface(typ *abi.Type, ptr unsafe.Pointer, flags string, sharp bool, depth int) {
	in := *(*rawIface)(ptr)
	if in.typ == nil {
		f.writeString("<nil>")
		return
	}
	if typ != nil && typ.IsNonEmptyIface() {
		in.typ = (*abi.Itab)(unsafe.Pointer(in.typ)).Typ
	}
	reboxed := *(*any)(unsafe.Pointer(&in))
	if sharp {
		if gs, ok := reboxed.(GoStringer); ok {
			if isNilValueReceiver(reboxed, 2) {
				f.writeString("<nil>")
				return
			}
			f.writeString(gs.GoString())
			return
		}
		f.formatABIValue(in.typ, in.dataPtr(), true, "#", 0, 0, false, false, depth+1)
		return
	}
	if err, ok := reboxed.(error); ok {
		if isNilValueReceiver(reboxed, 0) {
			f.writeString("<nil>")
			return
		}
		f.writeString(err.Error())
		return
	}
	if s, ok := reboxed.(Stringer); ok {
		if isNilValueReceiver(reboxed, 1) {
			f.writeString("<nil>")
			return
		}
		f.writeString(s.String())
		return
	}
	f.formatABIValue(in.typ, in.dataPtr(), true, flags, 0, 0, false, false, depth+1)
}

func (f *formatter) formatComplex(verb byte, flags string, width, prec int, hasWidth, hasPrec bool, v complex128) {
	f.writeByte('(')
	f.formatFloat(verb, flags, width, prec, hasWidth, hasPrec, real(v))
	imFlags := flags
	if !containsByte(imFlags, '+') {
		imFlags = "+" + imFlags
	}
	f.formatFloat(verb, imFlags, width, prec, hasWidth, hasPrec, imag(v))
	f.writeString("i)")
}

// underlyingInteger returns an integer operand as its predeclared type.
// Type switches do not match defined types such as time.Duration or enums.
// SiGo boxes integer interface values by address; use the shared runtime type
// descriptor to read the value at its actual width and preserve signedness.
// Call this only after method dispatch so Stringer and error keep precedence.
func underlyingInteger(arg any) (any, bool) {
	v := unpackIface(arg)
	if v.typ == nil {
		return nil, false
	}

	p := v.dataPtr()
	switch v.typ.Kind() {
	case abi.Int:
		return *(*int)(p), true
	case abi.Int8:
		return *(*int8)(p), true
	case abi.Int16:
		return *(*int16)(p), true
	case abi.Int32:
		return *(*int32)(p), true
	case abi.Int64:
		return *(*int64)(p), true
	case abi.Uint:
		return *(*uint)(p), true
	case abi.Uint8:
		return *(*uint8)(p), true
	case abi.Uint16:
		return *(*uint16)(p), true
	case abi.Uint32:
		return *(*uint32)(p), true
	case abi.Uint64:
		return *(*uint64)(p), true
	case abi.Uintptr:
		return *(*uintptr)(p), true
	}
	return nil, false
}

type cFormatKind uint8

const (
	cFormatInt32 cFormatKind = iota
	cFormatUint32
	cFormatInt64
	cFormatUint64
	cFormatDouble
	cFormatPointer
)

const initialCFormatBufferSize = 64

func cFormatIsSigned(kind cFormatKind) bool {
	return kind == cFormatInt32 || kind == cFormatInt64
}

func cFormatIsUnsigned(kind cFormatKind) bool {
	return kind == cFormatUint32 || kind == cFormatUint64
}

func cFormatIs64Bit(kind cFormatKind) bool {
	return kind == cFormatInt64 || kind == cFormatUint64
}

// callCFormat invokes a fixed-signature C wrapper. Values are always passed by
// pointer so that no integer-pair or VFP argument ABI is involved at this
// boundary.
func callCFormat(kind cFormatKind, buf unsafe.Pointer, size int, format, value unsafe.Pointer) int {
	switch kind {
	case cFormatInt32:
		return int(C.fmt_int(buf, C.int32_t(size), format, value))
	case cFormatUint32:
		return int(C.fmt_uint(buf, C.int32_t(size), format, value))
	case cFormatInt64:
		return int(C.fmt_long(buf, C.int32_t(size), format, value))
	case cFormatUint64:
		return int(C.fmt_ulong(buf, C.int32_t(size), format, value))
	case cFormatDouble:
		return int(C.fmt_double(buf, C.int32_t(size), format, value))
	case cFormatPointer:
		return int(C.fmt_ptr(buf, C.int32_t(size), format, value))
	default:
		return -1
	}
}

func (f *formatter) writeCFormatError(verb byte) {
	f.writeString("%!")
	f.writeByte(verb)
	f.writeString("(FORMATERR)")
}

// writeCFormatted performs snprintf with a stack buffer first, then retries
// with exactly enough storage when snprintf reports a larger required size.
// snprintf returns the number of bytes that would have been written, excluding
// the trailing NUL, so that value must never be used directly as a slice bound
// unless it is smaller than the supplied buffer.
func (f *formatter) writeCFormatted(verb byte, kind cFormatKind, format, value unsafe.Pointer) {
	var initial [initialCFormatBufferSize]byte
	written := callCFormat(
		kind,
		unsafe.Pointer(&initial[0]),
		len(initial),
		format,
		value,
	)
	if written < 0 {
		f.writeCFormatError(verb)
		return
	}
	if written < len(initial) {
		f.write(initial[:written])
		return
	}

	maxInt := int(^uint(0) >> 1)
	for {
		// written+1 is required for snprintf's trailing NUL.
		if written >= maxInt {
			f.writeCFormatError(verb)
			return
		}

		buf := make([]byte, written+1)
		n := callCFormat(
			kind,
			unsafe.Pointer(&buf[0]),
			len(buf),
			format,
			value,
		)
		if n < 0 {
			f.writeCFormatError(verb)
			return
		}
		if n < len(buf) {
			f.write(buf[:n])
			return
		}

		// The formatted size should normally be stable. Retry if the C library
		// reports a larger size on the second call rather than slicing past buf.
		written = n
	}
}

// formatInt handles integer formatting verbs (%d, %x, %X, %o) via snprintf.
func (f *formatter) formatInt(verb byte, flags string, width, prec int, hasWidth, hasPrec bool, arg any) {
	var kind cFormatKind
	var value unsafe.Pointer

	var i32 int32
	var u32 uint32
	var i64 int64
	var u64 uint64

	switch v := arg.(type) {
	case int:
		if unsafe.Sizeof(v) == 8 {
			i64 = int64(v)
			kind = cFormatInt64
			value = unsafe.Pointer(&i64)
		} else {
			i32 = int32(v)
			kind = cFormatInt32
			value = unsafe.Pointer(&i32)
		}
	case int8:
		i32 = int32(v)
		kind = cFormatInt32
		value = unsafe.Pointer(&i32)
	case int16:
		i32 = int32(v)
		kind = cFormatInt32
		value = unsafe.Pointer(&i32)
	case int32:
		i32 = v
		kind = cFormatInt32
		value = unsafe.Pointer(&i32)
	case int64:
		i64 = v
		kind = cFormatInt64
		value = unsafe.Pointer(&i64)
	case uint:
		if unsafe.Sizeof(v) == 8 {
			u64 = uint64(v)
			kind = cFormatUint64
			value = unsafe.Pointer(&u64)
		} else {
			u32 = uint32(v)
			kind = cFormatUint32
			value = unsafe.Pointer(&u32)
		}
	case uint8:
		u32 = uint32(v)
		kind = cFormatUint32
		value = unsafe.Pointer(&u32)
	case uint16:
		u32 = uint32(v)
		kind = cFormatUint32
		value = unsafe.Pointer(&u32)
	case uint32:
		u32 = v
		kind = cFormatUint32
		value = unsafe.Pointer(&u32)
	case uint64:
		u64 = v
		kind = cFormatUint64
		value = unsafe.Pointer(&u64)
	case uintptr:
		if unsafe.Sizeof(v) == 8 {
			u64 = uint64(v)
			kind = cFormatUint64
			value = unsafe.Pointer(&u64)
		} else {
			u32 = uint32(v)
			kind = cFormatUint32
			value = unsafe.Pointer(&u32)
		}
	default:
		if verb == 'x' || verb == 'X' {
			if s, ok := arg.(string); ok {
				f.writeHexBytes([]byte(s), verb == 'X')
				return
			}
			if b, ok := arg.([]byte); ok {
				f.writeHexBytes(b, verb == 'X')
				return
			}
		}
		if v, ok := underlyingInteger(arg); ok {
			f.formatInt(verb, flags, width, prec, hasWidth, hasPrec, v)
			return
		}
		f.writeString("%!")
		f.writeByte(verb)
		f.writeString("(BADTYPE)")
		return
	}

	cVerb := verb
	if verb == 'd' && cFormatIsUnsigned(kind) {
		// C's %d requires a signed argument. Go's %d supports unsigned values,
		// so use the equivalent C unsigned-decimal verb instead.
		cVerb = 'u'
	} else if verb != 'd' && cFormatIsSigned(kind) {
		// C's x/X/o conversions require an unsigned argument. Preserve the
		// underlying bit pattern while avoiding undefined variadic type usage.
		if kind == cFormatInt64 {
			u64 = uint64(i64)
			kind = cFormatUint64
			value = unsafe.Pointer(&u64)
		} else {
			u32 = uint32(i32)
			kind = cFormatUint32
			value = unsafe.Pointer(&u32)
		}
	}

	var cfmt [64]byte
	if buildCFormat(cfmt[:], cVerb, flags, width, prec, hasWidth, hasPrec, kind) < 0 {
		f.writeCFormatError(verb)
		return
	}

	f.writeCFormatted(verb, kind, unsafe.Pointer(&cfmt[0]), value)
}

func (f *formatter) writeHexBytes(b []byte, upper bool) {
	digits := "0123456789abcdef"
	if upper {
		digits = "0123456789ABCDEF"
	}
	var pair [2]byte
	for _, c := range b {
		pair[0] = digits[c>>4]
		pair[1] = digits[c&0xf]
		f.write(pair[:])
	}
}

// formatFloat handles float formatting verbs (%f, %e, %E, %g, %G, %b).
func (f *formatter) formatFloat(verb byte, flags string, width, prec int, hasWidth, hasPrec bool, arg any) {
	var value float64
	bitSize := 64
	switch v := arg.(type) {
	case float32:
		value = float64(v)
		bitSize = 32
	case float64:
		value = v
	case complex64:
		f.formatComplex(verb, flags, width, prec, hasWidth, hasPrec, complex128(v))
		return
	case complex128:
		f.formatComplex(verb, flags, width, prec, hasWidth, hasPrec, v)
		return
	default:
		iface := unpackIface(arg)
		if iface.typ != nil {
			p := iface.dataPtr()
			switch iface.typ.Kind() {
			case abi.Float32:
				value = float64(*(*float32)(p))
				bitSize = 32
			case abi.Float64:
				value = *(*float64)(p)
			case abi.Complex64:
				f.formatComplex(verb, flags, width, prec, hasWidth, hasPrec, complex128(*(*complex64)(p)))
				return
			case abi.Complex128:
				f.formatComplex(verb, flags, width, prec, hasWidth, hasPrec, *(*complex128)(p))
				return
			default:
				f.writeString("%!")
				f.writeByte(verb)
				f.writeString("(BADTYPE)")
				return
			}
		} else {
			f.writeString("%!")
			f.writeByte(verb)
			f.writeString("(BADTYPE)")
			return
		}
	}

	bits := *(*uint64)(unsafe.Pointer(&value))
	neg := (bits >> 63) != 0
	exp := int((bits >> 52) & 0x7ff)
	mant := bits & ((1 << 52) - 1)
	if exp == 0x7ff {
		var s string
		if mant != 0 {
			if containsByte(flags, '+') {
				s = "+NaN"
			} else if containsByte(flags, ' ') {
				s = " NaN"
			} else {
				s = "NaN"
			}
		} else if neg {
			s = "-Inf"
		} else if containsByte(flags, ' ') && !containsByte(flags, '+') {
			s = " Inf"
		} else {
			s = "+Inf"
		}
		f.writePaddedFloatString(s, flags, width, hasWidth, false)
		return
	}

	if ((!hasPrec || prec < 0) && (verb == 'g' || verb == 'G' || verb == 'e' || verb == 'E')) || verb == 'b' {
		s := strconv.FormatFloat(value, verb, -1, bitSize)
		if verb != 'b' && containsByte(flags, '#') {
			s = applySharpFloatFlag(s, verb)
		}
		if len(s) > 0 && s[0] != '-' && s[0] != '+' {
			if containsByte(flags, '+') {
				s = "+" + s
			} else if containsByte(flags, ' ') {
				s = " " + s
			}
		}
		f.writePaddedFloatString(s, flags, width, hasWidth, true)
		return
	}

	var cfmt [64]byte
	if buildCFormat(cfmt[:], verb, flags, width, prec, hasWidth, hasPrec, cFormatDouble) < 0 {
		f.writeCFormatError(verb)
		return
	}

	f.writeCFormatted(
		verb,
		cFormatDouble,
		unsafe.Pointer(&cfmt[0]),
		unsafe.Pointer(&value),
	)
}

func applySharpFloatFlag(str string, verb byte) string {
	num := []byte(str)
	digits := 0
	if verb == 'g' || verb == 'G' {
		digits = 6
	}
	start := 0
	if len(num) > 0 && (num[0] == '-' || num[0] == '+') {
		start = 1
	}
	var tailBuf [8]byte
	tail := tailBuf[:0]
	hasDecimal := false
	sawNonzero := false
	for i := start; i < len(num); i++ {
		c := num[i]
		if c == '.' {
			hasDecimal = true
		} else if c == 'e' || c == 'E' {
			tail = append(tail, num[i:]...)
			num = num[:i]
			break
		} else {
			if c != '0' {
				sawNonzero = true
			}
			if sawNonzero {
				digits--
			}
		}
	}
	if !hasDecimal {
		if len(num)-start == 1 && num[start] == '0' {
			digits--
		}
		num = append(num, '.')
	}
	for digits > 0 {
		num = append(num, '0')
		digits--
	}
	num = append(num, tail...)
	return string(num)
}

func (f *formatter) writePaddedFloatString(s, flags string, width int, hasWidth, allowZeroPad bool) {
	if !hasWidth {
		f.writeString(s)
		return
	}
	left := containsByte(flags, '-')
	w := width
	if w < 0 {
		left = true
		w = -w
	}
	pad := w - len(s)
	if pad <= 0 {
		f.writeString(s)
		return
	}
	if allowZeroPad && containsByte(flags, '0') && !left {
		prefix := ""
		if len(s) > 0 && (s[0] == '+' || s[0] == '-' || s[0] == ' ') {
			prefix = s[:1]
			s = s[1:]
		}
		f.writeString(prefix)
		for i := 0; i < pad; i++ {
			f.writeByte('0')
		}
		f.writeString(s)
		return
	}
	if left {
		f.writeString(s)
		for i := 0; i < pad; i++ {
			f.writeByte(' ')
		}
	} else {
		for i := 0; i < pad; i++ {
			f.writeByte(' ')
		}
		f.writeString(s)
	}
}

// snprintfPtr formats a pointer via snprintf.
func (f *formatter) snprintfPtr(ptr unsafe.Pointer) {
	var cfmt [4]byte
	cfmt[0] = '%'
	cfmt[1] = 'p'
	cfmt[2] = 0

	value := ptr
	f.writeCFormatted(
		'p',
		cFormatPointer,
		unsafe.Pointer(&cfmt[0]),
		unsafe.Pointer(&value),
	)
}

// defaultFormat formats arguments using default formatting for Print/Fprint/Sprint family.
func (f *formatter) defaultFormat(a []any, addNewline bool) {
	for i, arg := range a {
		if addNewline && i > 0 {
			f.writeByte(' ')
		} else if !addNewline && i > 0 {
			_, prevIsString := a[i-1].(string)
			_, curIsString := arg.(string)
			if !prevIsString && !curIsString {
				f.writeByte(' ')
			}
		}
		f.formatDefault("", 0, 0, false, false, arg)
	}
	if addNewline {
		f.writeByte('\n')
	}
}

// buildCFormat constructs a NUL-terminated C format string in dst.
// It returns the number of bytes written excluding the NUL, or -1 if dst is
// too small.
func buildCFormat(dst []byte, verb byte, flags string, width, prec int, hasWidth, hasPrec bool, kind cFormatKind) int {
	if len(dst) < 2 {
		return -1
	}

	i := 0
	dst[i] = '%'
	i++

	for j := 0; j < len(flags); j++ {
		if i >= len(dst)-1 {
			return -1
		}
		dst[i] = flags[j]
		i++
	}

	// A negative width supplied through '*' is equivalent to the '-' flag and
	// a positive width. intMagnitude handles the minimum int without overflow.
	if hasWidth && width < 0 && !containsByte(flags, '-') {
		if i >= len(dst)-1 {
			return -1
		}
		dst[i] = '-'
		i++
	}

	if hasWidth {
		magnitude := intMagnitude(width)
		digits := decimalDigits(magnitude)
		if i+digits >= len(dst) {
			return -1
		}
		i += writeUintToBytes(dst[i:], magnitude)
	}

	// A negative precision supplied through '*' means that precision was not
	// specified.
	if hasPrec && prec >= 0 {
		if i >= len(dst)-1 {
			return -1
		}
		dst[i] = '.'
		i++

		magnitude := uint(prec)
		digits := decimalDigits(magnitude)
		if i+digits >= len(dst) {
			return -1
		}
		i += writeUintToBytes(dst[i:], magnitude)
	}

	if cFormatIs64Bit(kind) {
		if i+2 >= len(dst) {
			return -1
		}
		dst[i] = 'l'
		i++
		dst[i] = 'l'
		i++
	}

	if i >= len(dst)-1 {
		return -1
	}
	dst[i] = verb
	i++
	dst[i] = 0

	return i
}

func containsByte(s string, want byte) bool {
	for i := 0; i < len(s); i++ {
		if s[i] == want {
			return true
		}
	}
	return false
}

func intMagnitude(value int) uint {
	if value >= 0 {
		return uint(value)
	}

	// -(minimum int) overflows. Negate value+1, then add the missing unit in
	// the unsigned domain.
	return uint(-(value + 1)) + 1
}

func decimalDigits(value uint) int {
	digits := 1
	for value >= 10 {
		value /= 10
		digits++
	}
	return digits
}

// writeUintToBytes writes a non-negative integer as decimal digits into dst.
// Returns the number of bytes written.
func writeUintToBytes(dst []byte, value uint) int {
	if value == 0 {
		dst[0] = '0'
		return 1
	}

	var tmp [20]byte
	i := len(tmp)
	for value > 0 {
		i--
		tmp[i] = byte('0' + value%10)
		value /= 10
	}

	n := len(tmp) - i
	copy(dst, tmp[i:])
	return n
}

// encodeRune encodes a rune as UTF-8 into buf, returning the number of bytes written.
func encodeRune(buf []byte, r rune) int {
	u := uint32(r)
	if u < 0x80 {
		buf[0] = byte(u)
		return 1
	} else if u < 0x800 {
		buf[0] = byte(0xC0 | (u >> 6))
		buf[1] = byte(0x80 | (u & 0x3F))
		return 2
	} else if u < 0x10000 {
		buf[0] = byte(0xE0 | (u >> 12))
		buf[1] = byte(0x80 | ((u >> 6) & 0x3F))
		buf[2] = byte(0x80 | (u & 0x3F))
		return 3
	} else {
		buf[0] = byte(0xF0 | (u >> 18))
		buf[1] = byte(0x80 | ((u >> 12) & 0x3F))
		buf[2] = byte(0x80 | ((u >> 6) & 0x3F))
		buf[3] = byte(0x80 | (u & 0x3F))
		return 4
	}
}
