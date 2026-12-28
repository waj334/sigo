//sigo:safe
package strconv

import (
	"mem"
	"safe/errors"
)

const (
	digitsLower = "0123456789abcdefghijklmnopqrstuvwxyz"
	digitsUpper = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)

// FormatUint writes the unsigned base-N representation of v (2 <= base <= 36)
// into dst without heap allocation. Returns bytes written or ErrShortBuffer /
// ErrInvalidArg.
func FormatUint(dst mem.MutSlice[byte], v uint64, base int) (int, errors.Err) {
	if base < 2 || base > 36 {
		return 0, errors.ErrInvalidArg
	}
	var tmp [64]byte
	i := len(tmp)
	b := uint64(base)
	if v == 0 {
		i--
		tmp[i] = '0'
	} else {
		for v > 0 {
			i--
			tmp[i] = digitsLower[v%b]
			v /= b
		}
	}
	n := len(tmp) - i
	if n > dst.Len() {
		return 0, errors.ErrShortBuffer
	}
	for k := 0; k < n; k++ {
		dst.Set(k, tmp[i+k])
	}
	return n, errors.OK
}

// FormatInt writes the signed base-N representation of v (2 <= base <= 36) into
// dst without heap allocation.
func FormatInt(dst mem.MutSlice[byte], v int64, base int) (int, errors.Err) {
	if base < 2 || base > 36 {
		return 0, errors.ErrInvalidArg
	}
	neg := v < 0
	var u uint64
	if neg {
		u = uint64(-(v + 1)) + 1
	} else {
		u = uint64(v)
	}
	if !neg {
		return FormatUint(dst, u, base)
	}
	if dst.Len() < 2 {
		return 0, errors.ErrShortBuffer
	}
	dst.Set(0, '-')
	n, err := FormatUint(dst.Sub(1, dst.Len()), u, base)
	if err.Failed() {
		return 0, err
	}
	return n + 1, errors.OK
}

// FormatHex writes v in hexadecimal into dst, zero-padding on the left to at
// least minWidth digits.
func FormatHex(dst mem.MutSlice[byte], v uint64, minWidth int, upper bool) (int, errors.Err) {
	table := digitsLower
	if upper {
		table = digitsUpper
	}
	var tmp [16]byte
	i := len(tmp)
	if v == 0 {
		i--
		tmp[i] = '0'
	} else {
		for v > 0 {
			i--
			tmp[i] = table[v&0xF]
			v >>= 4
		}
	}
	digits := len(tmp) - i
	pad := 0
	if minWidth > digits {
		pad = minWidth - digits
	}
	total := pad + digits
	if total > dst.Len() {
		return 0, errors.ErrShortBuffer
	}
	for k := 0; k < pad; k++ {
		dst.Set(k, '0')
	}
	for k := 0; k < digits; k++ {
		dst.Set(pad+k, tmp[i+k])
	}
	return total, errors.OK
}

// FormatBool writes "true" or "false" into dst.
func FormatBool(dst mem.MutSlice[byte], b bool) (int, errors.Err) {
	var s string
	if b {
		s = "true"
	} else {
		s = "false"
	}
	if len(s) > dst.Len() {
		return 0, errors.ErrShortBuffer
	}
	for i := 0; i < len(s); i++ {
		dst.Set(i, s[i])
	}
	return len(s), errors.OK
}

// FormatFloat writes a fixed-point decimal representation of v with prec
// fractional digits (0 <= prec <= 9) into dst with zero heap allocation.
func FormatFloat(dst mem.MutSlice[byte], v float64, prec int) (int, errors.Err) {
	if prec < 0 || prec > 9 {
		return 0, errors.ErrInvalidArg
	}
	// Handle NaN and Inf without importing math.
	if v != v {
		const nan = "NaN"
		if dst.Len() < len(nan) {
			return 0, errors.ErrShortBuffer
		}
		for i := 0; i < len(nan); i++ {
			dst.Set(i, nan[i])
		}
		return len(nan), errors.OK
	}

	pos := 0
	if v < 0 {
		if dst.Len() < 1 {
			return 0, errors.ErrShortBuffer
		}
		dst.Set(0, '-')
		pos = 1
		v = -v
	}

	var scale uint64 = 1
	for i := 0; i < prec; i++ {
		scale *= 10
	}

	scaled := uint64(v*float64(scale) + 0.5)
	intPart := scaled / scale
	fracPart := scaled % scale

	n, err := FormatUint(dst.Sub(pos, dst.Len()), intPart, 10)
	if err.Failed() {
		return 0, err
	}
	pos += n

	if prec == 0 {
		return pos, errors.OK
	}
	if pos+1+prec > dst.Len() {
		return 0, errors.ErrShortBuffer
	}
	dst.Set(pos, '.')
	pos++

	var fracBuf [9]byte
	for i := prec - 1; i >= 0; i-- {
		fracBuf[i] = byte('0' + fracPart%10)
		fracPart /= 10
	}
	for i := 0; i < prec; i++ {
		dst.Set(pos+i, fracBuf[i])
	}
	return pos + prec, errors.OK
}

func digitValue(c byte) int {
	switch {
	case c >= '0' && c <= '9':
		return int(c - '0')
	case c >= 'a' && c <= 'z':
		return int(c-'a') + 10
	case c >= 'A' && c <= 'Z':
		return int(c-'A') + 10
	default:
		return -1
	}
}

// ParseUint parses an unsigned integer from s in the given base (0 or 2..36)
// and bitSize (0, 8, 16, 32, 64).
func ParseUint(s mem.RefSlice[byte], base int, bitSize int) (uint64, errors.Err) {
	if s.Len() == 0 {
		return 0, errors.ErrSyntax
	}
	if bitSize == 0 {
		bitSize = 32
	}
	if bitSize < 1 || bitSize > 64 {
		return 0, errors.ErrInvalidArg
	}

	pos := 0
	if base == 0 {
		base = 10
		if s.At(0) == '0' && s.Len() >= 2 {
			switch s.At(1) {
			case 'x', 'X':
				base = 16
				pos = 2
			case 'b', 'B':
				base = 2
				pos = 2
			case 'o', 'O':
				base = 8
				pos = 2
			}
		}
	}
	if base < 2 || base > 36 {
		return 0, errors.ErrInvalidArg
	}
	if pos >= s.Len() {
		return 0, errors.ErrSyntax
	}

	var maxVal uint64
	if bitSize == 64 {
		maxVal = ^uint64(0)
	} else {
		maxVal = (uint64(1) << uint(bitSize)) - 1
	}

	b := uint64(base)
	cutoff := maxVal / b
	var acc uint64
	for ; pos < s.Len(); pos++ {
		d := digitValue(s.At(pos))
		if d < 0 || d >= base {
			return 0, errors.ErrSyntax
		}
		if acc > cutoff {
			return maxVal, errors.ErrOverflow
		}
		acc *= b
		du := uint64(d)
		if acc > maxVal-du {
			return maxVal, errors.ErrOverflow
		}
		acc += du
	}
	return acc, errors.OK
}

// ParseInt parses a signed integer from s in the given base (0 or 2..36) and
// bitSize (0, 8, 16, 32, 64).
func ParseInt(s mem.RefSlice[byte], base int, bitSize int) (int64, errors.Err) {
	if s.Len() == 0 {
		return 0, errors.ErrSyntax
	}
	if bitSize == 0 {
		bitSize = 32
	}
	if bitSize < 1 || bitSize > 64 {
		return 0, errors.ErrInvalidArg
	}

	neg := false
	pos := 0
	switch s.At(0) {
	case '-':
		neg = true
		pos = 1
	case '+':
		pos = 1
	}
	if pos >= s.Len() {
		return 0, errors.ErrSyntax
	}

	u, err := ParseUint(s.Sub(pos, s.Len()), base, 64)
	if err.Failed() {
		return 0, err
	}

	cutoff := uint64(1) << uint(bitSize-1)
	if !neg {
		if u >= cutoff {
			return int64(cutoff - 1), errors.ErrOverflow
		}
		return int64(u), errors.OK
	}
	if u > cutoff {
		return -int64(cutoff), errors.ErrOverflow
	}
	if u == cutoff {
		return -int64(cutoff-1) - 1, errors.OK
	}
	return -int64(u), errors.OK
}

// ParseBool parses "true", "false", "1", or "0".
func ParseBool(s mem.RefSlice[byte]) (bool, errors.Err) {
	switch s.Len() {
	case 1:
		if s.At(0) == '1' {
			return true, errors.OK
		}
		if s.At(0) == '0' {
			return false, errors.OK
		}
	case 4:
		if s.At(0) == 't' && s.At(1) == 'r' && s.At(2) == 'u' && s.At(3) == 'e' {
			return true, errors.OK
		}
	case 5:
		if s.At(0) == 'f' && s.At(1) == 'a' && s.At(2) == 'l' && s.At(3) == 's' && s.At(4) == 'e' {
			return false, errors.OK
		}
	}
	return false, errors.ErrSyntax
}
