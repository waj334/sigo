package time

const (
	Nanosecond  Duration = 1
	Microsecond          = 1000 * Nanosecond
	Millisecond          = 1000 * Microsecond
	Second               = 1000 * Millisecond
	Minute               = 60 * Second
	Hour                 = 60 * Minute

	minDuration Duration = -1 << 63
	maxDuration Duration = 1<<63 - 1
)

type Duration int64

func Since(t Time) Duration {
	if t.hasMono {
		return Duration(int64(nanotime()) - int64(t.mono))
	}
	return Now().Sub(t)
}

func Until(t Time) Duration {
	if t.hasMono {
		return Duration(int64(t.mono) - int64(nanotime()))
	}
	return t.Sub(Now())
}

func (d Duration) Abs() Duration {
	if d < 0 {
		return d * -1
	}
	return d
}

func (d Duration) Hours() float64 {
	return float64(d) / float64(Hour)
}

func (d Duration) Microseconds() int64 {
	return int64(d / Microsecond)
}

func (d Duration) Milliseconds() int64 {
	return int64(d / Millisecond)
}

func (d Duration) Minutes() float64 {
	return float64(d) / float64(Minute)
}

func (d Duration) Nanoseconds() int64 {
	return int64(d)
}

func (d Duration) Round(m Duration) Duration {
	if m < 0 {
		return d
	}

	r := d % m
	if d < 0 {
		r = -r
		if lessThanHalf(r, m) {
			return d + r
		}
		if d1 := d - m + r; d1 < d {
			return d1
		}
		return 0
	}
	if lessThanHalf(r, m) {
		return d - r
	}
	if d1 := d + m - r; d1 > d {
		return d1
	}
	return maxDuration
}

func (d Duration) Seconds() float64 {
	return float64(d) / float64(Second)
}

// String returns d in the form "72h3m0.5s": a sign, then hours, minutes
// and seconds with the fraction trimmed of trailing zeros. Durations under
// a second use ms, µs or ns ("1.5ms"); zero is "0s".
func (d Duration) String() string {
	// Largest form: "-2562047h47m16.854775808s" (25 bytes).
	var buf [32]byte
	w := len(buf)

	u := uint64(d)
	neg := d < 0
	if neg {
		u = -u
	}

	if u < uint64(Second) {
		// Sub-second: one unit, with up to 9 fraction digits.
		var prec int
		w--
		buf[w] = 's'
		w--
		switch {
		case u == 0:
			buf[w] = '0'
			return string(buf[w:])
		case u < uint64(Microsecond):
			prec = 0
			buf[w] = 'n'
		case u < uint64(Millisecond):
			prec = 3
			// U+00B5 'µ' micro sign, UTF-8 0xC2 0xB5.
			w--
			copy(buf[w:], "µ")
		default:
			prec = 6
			buf[w] = 'm'
		}
		w, u = fmtFrac(buf[:w], u, prec)
		w = fmtInt(buf[:w], u)
	} else {
		w--
		buf[w] = 's'
		w, u = fmtFrac(buf[:w], u, 9)
		// u is now whole seconds.
		w = fmtInt(buf[:w], u%60)
		u /= 60
		if u > 0 {
			w--
			buf[w] = 'm'
			w = fmtInt(buf[:w], u%60)
			u /= 60
			if u > 0 {
				w--
				buf[w] = 'h'
				w = fmtInt(buf[:w], u)
			}
		}
	}

	if neg {
		w--
		buf[w] = '-'
	}
	return string(buf[w:])
}

// fmtFrac formats the fraction of v/10**prec (e.g. ".12345") into the tail
// of buf, omitting trailing zeros and the point when the fraction is 0. It
// returns the index where the output begins and v/10**prec.
func fmtFrac(buf []byte, v uint64, prec int) (nw int, nv uint64) {
	w := len(buf)
	printed := false
	for i := 0; i < prec; i++ {
		digit := v % 10
		printed = printed || digit != 0
		if printed {
			w--
			buf[w] = byte(digit) + '0'
		}
		v /= 10
	}
	if printed {
		w--
		buf[w] = '.'
	}
	return w, v
}

// fmtInt formats v into the tail of buf and returns where the output begins.
func fmtInt(buf []byte, v uint64) int {
	w := len(buf)
	if v == 0 {
		w--
		buf[w] = '0'
	} else {
		for v > 0 {
			w--
			buf[w] = byte(v%10) + '0'
			v /= 10
		}
	}
	return w
}

func (d Duration) Truncate(m Duration) Duration {
	if m <= 0 {
		return d
	}
	return d - d%m
}

func lessThanHalf(x, y Duration) bool {
	return uint64(x)+uint64(x) < uint64(y)
}
