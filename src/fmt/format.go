package fmt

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

// isNumericVerb reports whether verb applies width, precision and padding
// flags directly inside formatInt or formatFloat.
func isNumericVerb(verb byte) bool {
	switch verb {
	case 'd', 'x', 'X', 'o', 'O', 'b', 'f', 'F', 'e', 'E', 'g', 'G':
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
	case 'd', 'x', 'X', 'o', 'O':
		f.formatInt(verb, flags, width, prec, hasWidth, hasPrec, arg)
	case 'b':
		if isFloatOrComplexArg(arg) {
			f.formatFloat('b', flags, width, prec, hasWidth, hasPrec, arg)
		} else {
			f.formatInt('b', flags, width, prec, hasWidth, hasPrec, arg)
		}
	case 'f', 'F', 'e', 'E', 'g', 'G':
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
		if !t.HasStructFields() {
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

func isFloatOrComplexArg(arg any) bool {
	switch arg.(type) {
	case float32, float64, complex64, complex128:
		return true
	}
	iface := unpackIface(arg)
	if iface.typ == nil {
		return false
	}
	switch iface.typ.Kind() {
	case abi.Float32, abi.Float64, abi.Complex64, abi.Complex128:
		return true
	}
	return false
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
	targetID, ok := ifaceType.FirstInterfaceMethodID()
	if !ok {
		return false
	}
	return iface.typ.HasValueReceiverMethod(targetID)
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

const (
	ldigits = "0123456789abcdefx"
	udigits = "0123456789ABCDEFX"
)

func (f *formatter) writePad(b byte, n int) {
	if n <= 0 {
		return
	}
	var chunk [32]byte
	limit := n
	if limit > len(chunk) {
		limit = len(chunk)
	}
	for i := 0; i < limit; i++ {
		chunk[i] = b
	}
	for n > 0 {
		k := n
		if k > len(chunk) {
			k = len(chunk)
		}
		f.write(chunk[:k])
		n -= k
	}
}

func (f *formatter) writePaddedBytes(out []byte, flags string, width int, hasWidth, allowZeroPad bool) {
	if !hasWidth {
		f.write(out)
		return
	}
	left := containsByte(flags, '-')
	w := width
	if w < 0 {
		left = true
		w = -w
	}
	pad := w - len(out)
	if pad <= 0 {
		f.write(out)
		return
	}
	padByte := byte(' ')
	if allowZeroPad && containsByte(flags, '0') && !left {
		padByte = '0'
	}
	if left {
		f.write(out)
		f.writePad(' ', pad)
	} else {
		f.writePad(padByte, pad)
		f.write(out)
	}
}

// formatInt handles integer formatting verbs (%d, %x, %X, %o, %O, %b) in pure Go.
func (f *formatter) formatInt(verb byte, flags string, width, prec int, hasWidth, hasPrec bool, arg any) {
	var u uint64
	isSigned := false

	switch v := arg.(type) {
	case int:
		u = uint64(int64(v))
		isSigned = true
	case int8:
		u = uint64(int64(v))
		isSigned = true
	case int16:
		u = uint64(int64(v))
		isSigned = true
	case int32:
		u = uint64(int64(v))
		isSigned = true
	case int64:
		u = uint64(v)
		isSigned = true
	case uint:
		u = uint64(v)
	case uint8:
		u = uint64(v)
	case uint16:
		u = uint64(v)
	case uint32:
		u = uint64(v)
	case uint64:
		u = v
	case uintptr:
		u = uint64(v)
	default:
		if verb == 'x' || verb == 'X' {
			if isFloatOrComplexArg(arg) {
				f.formatFloat(verb, flags, width, prec, hasWidth, hasPrec, arg)
				return
			}
			if s, ok := arg.(string); ok {
				f.formatHexBytes([]byte(s), verb == 'X', flags, width, prec, hasWidth, hasPrec)
				return
			}
			if b, ok := arg.([]byte); ok {
				f.formatHexBytes(b, verb == 'X', flags, width, prec, hasWidth, hasPrec)
				return
			}
			iface := unpackIface(arg)
			if iface.typ != nil && iface.typ.Kind() == abi.String {
				f.formatHexBytes([]byte(*(*string)(iface.value)), verb == 'X', flags, width, prec, hasWidth, hasPrec)
				return
			}
			if iface.typ != nil && iface.typ.Kind() == abi.Slice {
				if elem := iface.typ.Elem(); elem != nil && elem.Kind() == abi.Uint8 {
					s := *(*rawSlice)(iface.value)
					f.formatHexBytes(unsafe.Slice((*byte)(s.array), s.len), verb == 'X', flags, width, prec, hasWidth, hasPrec)
					return
				}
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

	minus := containsByte(flags, '-')
	plus := containsByte(flags, '+')
	space := containsByte(flags, ' ')
	zero := containsByte(flags, '0')
	sharp := containsByte(flags, '#')

	if hasWidth && width < 0 {
		minus = true
		width = -width
	}
	if hasPrec && prec < 0 {
		hasPrec = false
		prec = 0
	}

	negative := isSigned && int64(u) < 0
	if negative {
		u = -u
	}

	var intbuf [72]byte
	buf := intbuf[:]
	if hasWidth || hasPrec {
		need := 4 + width + prec
		if need > len(buf) {
			buf = make([]byte, need)
		}
	}

	effPrec := 0
	if hasPrec {
		effPrec = prec
		if effPrec == 0 && u == 0 {
			if hasWidth && width > 0 {
				f.writePad(' ', width)
			}
			return
		}
	} else if zero && !minus && hasWidth {
		effPrec = width
		if negative || plus || space {
			effPrec--
		}
	}

	base := 10
	digits := ldigits
	switch verb {
	case 'x':
		base = 16
	case 'X':
		base = 16
		digits = udigits
	case 'o', 'O':
		base = 8
	case 'b':
		base = 2
	}

	i := len(buf)
	switch base {
	case 10:
		for u >= 10 {
			i--
			next := u / 10
			buf[i] = byte('0' + u - next*10)
			u = next
		}
	case 16:
		for u >= 16 {
			i--
			buf[i] = digits[u&0xF]
			u >>= 4
		}
	case 8:
		for u >= 8 {
			i--
			buf[i] = byte('0' + u&7)
			u >>= 3
		}
	case 2:
		for u >= 2 {
			i--
			buf[i] = byte('0' + u&1)
			u >>= 1
		}
	}
	i--
	buf[i] = digits[u]
	for i > 0 && effPrec > len(buf)-i {
		i--
		buf[i] = '0'
	}

	if sharp {
		switch base {
		case 2:
			i--
			buf[i] = 'b'
			i--
			buf[i] = '0'
		case 8:
			if buf[i] != '0' {
				i--
				buf[i] = '0'
			}
		case 16:
			i--
			buf[i] = digits[16]
			i--
			buf[i] = '0'
		}
	}
	if verb == 'O' {
		i--
		buf[i] = 'o'
		i--
		buf[i] = '0'
	}

	if negative {
		i--
		buf[i] = '-'
	} else if plus {
		i--
		buf[i] = '+'
	} else if space {
		i--
		buf[i] = ' '
	}

	out := buf[i:]
	if !hasWidth || width <= len(out) {
		f.write(out)
		return
	}
	pad := width - len(out)
	if minus {
		f.write(out)
		f.writePad(' ', pad)
	} else {
		f.writePad(' ', pad)
		f.write(out)
	}
}

func (f *formatter) formatHexBytes(b []byte, upper bool, flags string, width, prec int, hasWidth, hasPrec bool) {
	if hasPrec && prec >= 0 && prec < len(b) {
		b = b[:prec]
	}
	digits := ldigits
	if upper {
		digits = udigits
	}
	sharp := containsByte(flags, '#')
	space := containsByte(flags, ' ')

	length := 2 * len(b)
	if length > 0 {
		if space {
			if sharp {
				length *= 2
			}
			length += len(b) - 1
		} else if sharp {
			length += 2
		}
	}
	var stack [64]byte
	var out []byte
	if length <= len(stack) {
		out = stack[:0]
	} else {
		out = make([]byte, 0, length)
	}
	if length > 0 {
		if sharp && !space {
			out = append(out, '0', digits[16])
		}
		for i, c := range b {
			if i > 0 && space {
				out = append(out, ' ')
			}
			if sharp && space {
				out = append(out, '0', digits[16])
			}
			out = append(out, digits[c>>4], digits[c&0xf])
		}
	}
	f.writePaddedBytes(out, flags, width, hasWidth, true)
}

// formatFloat handles float formatting verbs (%f, %F, %e, %E, %g, %G, %b, %x, %X) in pure Go.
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

	minus := containsByte(flags, '-')
	plus := containsByte(flags, '+')
	space := containsByte(flags, ' ')
	zero := containsByte(flags, '0')
	sharp := containsByte(flags, '#')

	if hasWidth && width < 0 {
		minus = true
		width = -width
	}
	if hasPrec && prec < 0 {
		hasPrec = false
	}

	fmtVerb := verb
	if fmtVerb == 'F' {
		fmtVerb = 'f'
	}

	effPrec := -1
	if hasPrec {
		effPrec = prec
	} else if fmtVerb == 'f' || fmtVerb == 'e' || fmtVerb == 'E' {
		effPrec = 6
	}

	var intbuf [68]byte
	num := strconv.AppendFloat(intbuf[:1], value, fmtVerb, effPrec, bitSize)
	if num[1] == '-' || num[1] == '+' {
		num = num[1:]
	} else {
		num[0] = '+'
	}
	if space && num[0] == '+' && !plus {
		num[0] = ' '
	}

	// Special handling for infinities and NaN: never zero-pad.
	if num[1] == 'I' || num[1] == 'N' {
		if num[1] == 'N' && !space && !plus {
			num = num[1:]
		}
		f.writePaddedBytes(num, flags, width, hasWidth, false)
		return
	}

	// The '#' flag forces a decimal point for non-binary formats and retains
	// trailing zeros for %g/%G/%x/%X.
	if sharp && fmtVerb != 'b' {
		digits := 0
		switch fmtVerb {
		case 'g', 'G', 'x', 'X':
			digits = effPrec
			if digits == -1 {
				digits = 6
			}
		}
		var tailBuf [8]byte
		tail := tailBuf[:0]
		hasDecimal := false
		sawNonzero := false
		for i := 1; i < len(num); i++ {
			switch num[i] {
			case '.':
				hasDecimal = true
			case 'p', 'P':
				tail = append(tail, num[i:]...)
				num = num[:i]
			case 'e', 'E':
				if fmtVerb != 'x' && fmtVerb != 'X' {
					tail = append(tail, num[i:]...)
					num = num[:i]
					break
				}
				fallthrough
			default:
				if num[i] != '0' {
					sawNonzero = true
				}
				if sawNonzero {
					digits--
				}
			}
		}
		if !hasDecimal {
			if len(num) == 2 && num[1] == '0' {
				digits--
			}
			num = append(num, '.')
		}
		for digits > 0 {
			num = append(num, '0')
			digits--
		}
		num = append(num, tail...)
	}

	if plus || num[0] != '+' {
		if zero && !minus && hasWidth && width > len(num) {
			f.writeByte(num[0])
			f.writePad('0', width-len(num))
			f.write(num[1:])
			return
		}
		f.writePaddedBytes(num, flags, width, hasWidth, false)
		return
	}
	f.writePaddedBytes(num[1:], flags, width, hasWidth, true)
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

func containsByte(s string, want byte) bool {
	for i := 0; i < len(s); i++ {
		if s[i] == want {
			return true
		}
	}
	return false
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
