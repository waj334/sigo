package runtime

import (
	"os"
	"unsafe"
)

// _print writes the textual representation of each argument to the debug
// stream (os.Stderr, or os.Stdout when no stderr is set, as gc's builtin print
// does), with no separators. It is the lowering target of the Go `print` builtin.
//
// Values are formatted like gc's runtime print: integers in decimal, floats as
// +d.dddddde+ddd, complex numbers as (re+imi), unsafe.Pointer in hex. Types the
// runtime cannot format without pulling in fmt are rendered as "?".
func _print(args ...any) {
	for _, a := range args {
		printOne(a)
	}
}

// _println is the lowering target of the Go `println` builtin: like _print,
// but with a space between arguments and a trailing newline.
func _println(args ...any) {
	for i, a := range args {
		if i > 0 {
			printBytes([]byte{' '})
		}
		printOne(a)
	}
	printBytes([]byte{'\n'})
}

// printWriter returns where print, println and panic messages go: os.Stderr,
// or os.Stdout on platforms that set only one console stream. It is nil when
// neither is set.
func printWriter() interface{ Write([]byte) (int, error) } {
	if os.Stderr != nil {
		return os.Stderr
	}
	if os.Stdout != nil {
		return os.Stdout
	}
	return nil
}

func printBytes(b []byte) {
	if w := printWriter(); w != nil {
		_, _ = w.Write(b)
	}
}

var floatPrinter func(ptr unsafe.Pointer, k kind)

func printFloatKind(ptr unsafe.Pointer, k kind) {
	switch k {
	case Float32:
		writeFloat(float64(*(*float32)(ptr)), 7)
	case Float64:
		writeFloat(*(*float64)(ptr), 15)
	case Complex64:
		writeComplex(complex128(*(*complex64)(ptr)), 7)
	case Complex128:
		writeComplex(*(*complex128)(ptr), 15)
	}
}

// useFloatPrinter registers float/complex formatting for printOne. Emitted by
// MakeInterfaceOpLowering whenever a float or complex value is boxed into an
// interface so integer-only binaries can dead-strip writeFloat/writeComplex.
func useFloatPrinter() {
	if floatPrinter == nil {
		floatPrinter = printFloatKind
	}
}

func printSpace() {
	printBytes([]byte{' '})
}

func printNL() {
	printBytes([]byte{'\n'})
}

func printBool(v bool) {
	if v {
		printBytes([]byte("true"))
	} else {
		printBytes([]byte("false"))
	}
}

func printInt64(v int64) {
	if printWriter() != nil {
		writeInt64(v)
	}
}

func printUint64(v uint64) {
	if printWriter() != nil {
		writeUint64(v)
	}
}

func printFloat32(v float32) {
	if printWriter() != nil {
		writeFloat(float64(v), 7)
	}
}

func printFloat64(v float64) {
	if printWriter() != nil {
		writeFloat(v, 15)
	}
}

func printComplex64(v complex64) {
	if printWriter() != nil {
		writeComplex(complex128(v), 7)
	}
}

func printComplex128(v complex128) {
	if printWriter() != nil {
		writeComplex(v, 15)
	}
}

func printString(s string) {
	printBytes([]byte(s))
}

func printHexPtr(p uintptr) {
	if printWriter() != nil {
		writeHex64(uint64(p))
	}
}

func printSliceHeader(s _slice) {
	if printWriter() == nil {
		return
	}
	printBytes([]byte{'['})
	writeInt64(int64(s.len))
	printBytes([]byte{'/'})
	writeInt64(int64(s.cap))
	printBytes([]byte{']'})
	writeHex64(uint64(uintptr(s.array)))
}

func printAny(a any) {
	printOne(a)
}

func printIfaceTuple(t, v uintptr) {
	if printWriter() == nil {
		return
	}
	printBytes([]byte{'('})
	writeHex64(uint64(t))
	printBytes([]byte{','})
	writeHex64(uint64(v))
	printBytes([]byte{')'})
}

func printOne(a any) {
	if printWriter() == nil {
		return
	}
	iface := *(*_interface)(unsafe.Pointer(&a))
	if iface.valueT == nil {
		printBytes([]byte("(0x0,0x0)"))
		return
	}

	val := iface.value
	ptr := val
	if iface.valueT.isDirectScalar() {
		ptr = unsafe.Pointer(&val)
	}

	switch iface.valueT.kind {
	case Bool:
		if *(*bool)(ptr) {
			printBytes([]byte("true"))
		} else {
			printBytes([]byte("false"))
		}
	case Int:
		writeInt64(int64(*(*int)(ptr)))
	case Int8:
		writeInt64(int64(*(*int8)(ptr)))
	case Int16:
		writeInt64(int64(*(*int16)(ptr)))
	case Int32:
		writeInt64(int64(*(*int32)(ptr)))
	case Int64:
		writeInt64(*(*int64)(ptr))
	case Uint:
		writeUint64(uint64(*(*uint)(ptr)))
	case Uint8:
		writeUint64(uint64(*(*uint8)(ptr)))
	case Uint16:
		writeUint64(uint64(*(*uint16)(ptr)))
	case Uint32:
		writeUint64(uint64(*(*uint32)(ptr)))
	case Uint64:
		writeUint64(*(*uint64)(ptr))
	case Uintptr:
		writeUint64(uint64(*(*uintptr)(ptr)))
	case Float32, Float64:
		if floatPrinter != nil {
			floatPrinter(ptr, iface.valueT.kind)
		}
	case Complex64, Complex128:
		if floatPrinter != nil {
			floatPrinter(iface.value, iface.valueT.kind)
		}
	case String:
		printBytes([]byte(*(*string)(iface.value)))
	case Pointer, UnsafePointer:
		// Pointer values are stored directly in the interface value slot.
		writeHex64(uint64(uintptr(iface.value)))
	case Slice:
		s := *(*_slice)(iface.value)
		printBytes([]byte{'['})
		writeInt64(int64(s.len))
		printBytes([]byte{'/'})
		writeInt64(int64(s.cap))
		printBytes([]byte{']'})
		writeHex64(uint64(uintptr(s.array)))
	case Map:
		m := *(*_map)(iface.value)
		writeHex64(uint64(uintptr(unsafe.Pointer(m.state))))
	case Chan:
		c := *(*_channel)(iface.value)
		writeHex64(uint64(uintptr(unsafe.Pointer(c.state))))
	case kindFunc:
		writeHex64(uint64(uintptr(*(*unsafe.Pointer)(iface.value))))
	case Interface:
		in := *(*_interface)(iface.value)
		printBytes([]byte{'('})
		writeHex64(uint64(uintptr(unsafe.Pointer(in.valueT))))
		printBytes([]byte{','})
		writeHex64(uint64(uintptr(in.value)))
		printBytes([]byte{')'})
	default:
		printBytes([]byte{'('})
		writeHex64(uint64(uintptr(unsafe.Pointer(iface.valueT))))
		printBytes([]byte{','})
		writeHex64(uint64(uintptr(iface.value)))
		printBytes([]byte{')'})
	}
}

func writeInt64(v int64) {
	if v < 0 {
		printBytes([]byte{'-'})
		writeUint64(uint64(-(v + 1)) + 1)
		return
	}
	writeUint64(uint64(v))
}

func writeUint64(v uint64) {
	var buf [20]byte
	i := len(buf)
	if v == 0 {
		printBytes([]byte{'0'})
		return
	}
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	printBytes(buf[i:])
}

func writeHex64(v uint64) {
	const hex = "0123456789abcdef"
	var buf [18]byte
	i := len(buf)
	if v == 0 {
		printBytes([]byte("0x0"))
		return
	}
	for v > 0 {
		i--
		buf[i] = hex[v&0xf]
		v >>= 4
	}
	i--
	buf[i] = 'x'
	i--
	buf[i] = '0'
	printBytes(buf[i:])
}

// writeFloat formats v in Go 1.27's shortest %g style for print/println.
func writeFloat(v float64, prec int) {
	switch {
	case v != v:
		printBytes([]byte("NaN"))
		return
	case v+v == v && v > 0:
		printBytes([]byte("+Inf"))
		return
	case v+v == v && v < 0:
		printBytes([]byte("-Inf"))
		return
	}

	if v == 0 {
		if 1/v < 0 {
			printBytes([]byte("-0"))
		} else {
			printBytes([]byte("0"))
		}
		return
	}

	neg := false
	if v < 0 {
		neg = true
		v = -v
	}

	// Normalize v into [1, 10) while tracking base-10 exponent e.
	e := 0
	for v >= 1e16 {
		v /= 1e16
		e += 16
	}
	for v >= 1e8 {
		v /= 1e8
		e += 8
	}
	for v >= 1e4 {
		v /= 1e4
		e += 4
	}
	for v >= 10 {
		v /= 10
		e++
	}
	for v < 1e-16 {
		v *= 1e16
		e -= 16
	}
	for v < 1e-8 {
		v *= 1e8
		e -= 8
	}
	for v < 1e-4 {
		v *= 1e4
		e -= 4
	}
	for v < 1 {
		v *= 10
		e--
	}

	scale := 1.0
	limit := uint64(1)
	for i := 0; i < prec-1; i++ {
		scale *= 10
		limit *= 10
	}
	limit *= 10

	d := uint64(v*scale + 0.5)
	if d >= limit {
		d /= 10
		e++
	}

	var digits [20]byte
	for i := prec - 1; i >= 0; i-- {
		digits[i] = byte('0' + d%10)
		d /= 10
	}

	ndigits := prec
	for ndigits > 1 && digits[ndigits-1] == '0' {
		ndigits--
	}

	var out [32]byte
	n := 0
	if neg {
		out[n] = '-'
		n++
	}

	if e < -4 || e >= 6 {
		out[n] = digits[0]
		n++
		if ndigits > 1 {
			out[n] = '.'
			n++
			for i := 1; i < ndigits; i++ {
				out[n] = digits[i]
				n++
			}
		}
		out[n] = 'e'
		n++
		if e < 0 {
			out[n] = '-'
			n++
			e = -e
		} else {
			out[n] = '+'
			n++
		}
		if e >= 100 {
			out[n] = byte('0' + e/100)
			n++
		}
		out[n] = byte('0' + (e/10)%10)
		n++
		out[n] = byte('0' + e%10)
		n++
	} else if e < 0 {
		out[n] = '0'
		n++
		out[n] = '.'
		n++
		for i := 0; i < -e-1; i++ {
			out[n] = '0'
			n++
		}
		for i := 0; i < ndigits; i++ {
			out[n] = digits[i]
			n++
		}
	} else if e+1 >= ndigits {
		for i := 0; i < ndigits; i++ {
			out[n] = digits[i]
			n++
		}
		for i := ndigits; i < e+1; i++ {
			out[n] = '0'
			n++
		}
	} else {
		for i := 0; i < e+1; i++ {
			out[n] = digits[i]
			n++
		}
		out[n] = '.'
		n++
		for i := e + 1; i < ndigits; i++ {
			out[n] = digits[i]
			n++
		}
	}

	printBytes(out[:n])
}

// writeComplex formats v like Go 1.27's runtime.printcomplex: (re+imi).
func writeComplex(v complex128, prec int) {
	re := real(v)
	im := imag(v)
	printBytes([]byte{'('})
	writeFloat(re, prec)
	// Emit '+' before non-negative imaginary part unless it already prints a sign
	// (+Inf prints '+', negative and -0 print '-', NaN prints "NaN" which needs '+').
	isPosInf := im+im == im && im > 0
	isNeg := im < 0 || (im == 0 && 1/im < 0)
	if !isNeg && !isPosInf {
		printBytes([]byte{'+'})
	}
	writeFloat(im, prec)
	printBytes([]byte("i)"))
}
