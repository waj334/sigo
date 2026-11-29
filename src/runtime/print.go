package runtime

import (
	"os"
	"unsafe"
)

// _print writes the textual representation of each argument to os.Stdout, with
// no separators. It is the lowering target of the Go `print` builtin.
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

func printBytes(b []byte) {
	if os.Stdout != nil {
		_, _ = os.Stdout.Write(b)
	}
}

func printOne(a any) {
	if os.Stdout == nil {
		return
	}
	switch v := a.(type) {
	case string:
		_, _ = os.Stdout.Write([]byte(v))
	case []byte:
		_, _ = os.Stdout.Write(v)
	case bool:
		if v {
			_, _ = os.Stdout.Write([]byte("true"))
		} else {
			_, _ = os.Stdout.Write([]byte("false"))
		}
	case int:
		writeInt64(int64(v))
	case int8:
		writeInt64(int64(v))
	case int16:
		writeInt64(int64(v))
	case int32:
		writeInt64(int64(v))
	case int64:
		writeInt64(v)
	case uint:
		writeUint64(uint64(v))
	case uint8:
		writeUint64(uint64(v))
	case uint16:
		writeUint64(uint64(v))
	case uint32:
		writeUint64(uint64(v))
	case uint64:
		writeUint64(v)
	case uintptr:
		writeUint64(uint64(v))
	case float32:
		writeFloat(float64(v))
	case float64:
		writeFloat(v)
	case complex64:
		writeComplex(complex128(v))
	case complex128:
		writeComplex(v)
	case unsafe.Pointer:
		writeHex64(uint64(uintptr(v)))
	default:
		_, _ = os.Stdout.Write([]byte("?"))
	}
}

func writeInt64(v int64) {
	if v < 0 {
		_, _ = os.Stdout.Write([]byte{'-'})
		v = -v
	}
	writeUint64(uint64(v))
}

func writeUint64(v uint64) {
	var buf [20]byte
	i := len(buf)
	if v == 0 {
		_, _ = os.Stdout.Write([]byte{'0'})
		return
	}
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	_, _ = os.Stdout.Write(buf[i:])
}

func writeHex64(v uint64) {
	const hex = "0123456789abcdef"
	var buf [18]byte
	buf[0] = '0'
	buf[1] = 'x'
	i := len(buf)
	if v == 0 {
		_, _ = os.Stdout.Write([]byte("0x0"))
		return
	}
	for v > 0 {
		i--
		buf[i] = hex[v&0xf]
		v >>= 4
	}
	out := append([]byte("0x"), buf[i:]...)
	_, _ = os.Stdout.Write(out)
}

// writeFloat formats v like gc's runtime.printfloat: a sign, one digit, a
// point, six digits and a three-digit exponent (e.g. +1.500000e+000).
func writeFloat(v float64) {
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

	const n = 7 // digits printed
	var buf [n + 7]byte
	buf[0] = '+'
	e := 0 // exponent
	if v == 0 {
		if 1/v < 0 {
			buf[0] = '-'
		}
	} else {
		if v < 0 {
			v = -v
			buf[0] = '-'
		}

		// Normalize to [1, 10).
		for v >= 10 {
			e++
			v /= 10
		}
		for v < 1 {
			e--
			v *= 10
		}

		// Round.
		h := 5.0
		for i := 0; i < n; i++ {
			h /= 10
		}
		v += h
		if v >= 10 {
			e++
			v /= 10
		}
	}

	// Format +d.dddddde+ddd.
	for i := 0; i < n; i++ {
		s := int(v)
		buf[i+2] = byte(s + '0')
		v -= float64(s)
		v *= 10
	}
	buf[1] = buf[2]
	buf[2] = '.'

	buf[n+2] = 'e'
	buf[n+3] = '+'
	if e < 0 {
		e = -e
		buf[n+3] = '-'
	}
	buf[n+4] = byte(e/100 + '0')
	buf[n+5] = byte(e/10)%10 + '0'
	buf[n+6] = byte(e%10) + '0'
	printBytes(buf[:])
}

// writeComplex formats v like gc's runtime.printcomplex: (re+imi).
func writeComplex(v complex128) {
	printBytes([]byte{'('})
	writeFloat(real(v))
	writeFloat(imag(v))
	printBytes([]byte("i)"))
}
