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

func (d Duration) String() string {
	return ""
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
