package time

import "sync"

type Time struct {
	// t holds Unix nanoseconds when wall-clock is synced (or constructed via
	// Unix/Date), or monotonic uptime nanoseconds before wall-clock sync.
	t       int64
	mono    uint64
	hasMono bool
}

type Weekday int

const (
	Sunday Weekday = iota
	Monday
	Tuesday
	Wednesday
	Thursday
	Friday
	Saturday
)

var longDayNames = [7]string{
	"Sunday",
	"Monday",
	"Tuesday",
	"Wednesday",
	"Thursday",
	"Friday",
	"Saturday",
}

func (d Weekday) String() string {
	if Sunday <= d && d <= Saturday {
		return longDayNames[d]
	}
	return "invalid"
}

const (
	secondNs = 1000000000
	minuteNs = 60 * secondNs
	hourNs   = 60 * minuteNs
	dayNs    = 24 * hourNs

	// TODO: These cannot be constant.
	monthNs = 2.628e+15
	yearNs  = 3.154e+16

	secondsPerMinute = 60
	secondsPerHour   = 60 * secondsPerMinute
	secondsPerDay    = 24 * secondsPerHour
	secondsPerWeek   = 7 * secondsPerDay
)

var (
	wallMu     sync.Mutex
	wallSynced bool
	wallOffset int64 // wallUnixNano = int64(mono) + wallOffset
)

// SetWallClock synchronizes the system wall clock to unixNano (nanoseconds
// since 1970-01-01 00:00:00 UTC) anchored at the current monotonic instant.
// Monotonic duration calculations (Since, Until, Sub, Before, After on
// monotonic Time values) remain unaffected by wall-clock adjustments.
func SetWallClock(unixNano int64) {
	mono := nanotime()
	wallMu.Lock()
	wallOffset = unixNano - int64(mono)
	wallSynced = true
	wallMu.Unlock()
}

// SetWallClockAt synchronizes the system wall clock to unixNano anchored at
// the monotonic instant recorded in at. If at does not carry a monotonic
// reading, the current monotonic instant is used.
func SetWallClockAt(unixNano int64, at Time) {
	mono := nanotime()
	if at.hasMono {
		mono = at.mono
	}
	wallMu.Lock()
	wallOffset = unixNano - int64(mono)
	wallSynced = true
	wallMu.Unlock()
}

// WallClockSynced reports whether SetWallClock or SetWallClockAt has been
// called at least once.
func WallClockSynced() bool {
	wallMu.Lock()
	synced := wallSynced
	wallMu.Unlock()
	return synced
}

func nowFromMono(mono uint64) Time {
	wallMu.Lock()
	synced := wallSynced
	off := wallOffset
	wallMu.Unlock()
	if synced {
		return Time{
			t:       int64(mono) + off,
			mono:    mono,
			hasMono: true,
		}
	}
	return Time{
		t:       int64(mono),
		mono:    mono,
		hasMono: true,
	}
}

func Now() Time {
	return nowFromMono(nanotime())
}

// Unix returns the UTC Time corresponding to the given Unix time,
// sec seconds and nsec nanoseconds since January 1, 1970 UTC.
func Unix(sec int64, nsec int64) Time {
	if nsec < 0 || nsec >= secondNs {
		n := nsec / secondNs
		sec += n
		nsec -= n * secondNs
		if nsec < 0 {
			nsec += secondNs
			sec--
		}
	}
	return Time{t: sec*secondNs + nsec}
}

// Date returns the UTC Time corresponding to yyyy-mm-dd hh:mm:ss + nsec.
func Date(year int, month Month, day, hour, min, sec, nsec int, loc *Location) Time {
	days := daysFromCivil(year, month, day)
	totalSec := days*secondsPerDay + int64(hour)*secondsPerHour + int64(min)*secondsPerMinute + int64(sec)
	return Unix(totalSec, int64(nsec))
}

func (t Time) splitSecNano() (sec int64, nsec int64) {
	sec = t.t / secondNs
	nsec = t.t % secondNs
	if nsec < 0 {
		nsec += secondNs
		sec--
	}
	return sec, nsec
}

func (t Time) splitDaysSec() (days int64, daySec int64) {
	sec, _ := t.splitSecNano()
	days = sec / secondsPerDay
	daySec = sec % secondsPerDay
	if daySec < 0 {
		daySec += secondsPerDay
		days--
	}
	return days, daySec
}

func (t Time) Add(d Duration) Time {
	out := Time{
		t: t.t + d.Nanoseconds(),
	}
	if t.hasMono {
		newMono := int64(t.mono) + d.Nanoseconds()
		if newMono >= 0 {
			out.mono = uint64(newMono)
			out.hasMono = true
		}
	}
	return out
}

func (t Time) AddDate(years int, months int, days int) Time {
	y, m, d := t.Date()
	hour, min, sec := t.Clock()
	return Date(y+years, m+Month(months), d+days, hour, min, sec, t.Nanosecond(), UTC)
}

func (t Time) After(u Time) bool {
	if t.hasMono && u.hasMono {
		return t.mono > u.mono
	}
	return t.t > u.t
}

func (t Time) Before(u Time) bool {
	if t.hasMono && u.hasMono {
		return t.mono < u.mono
	}
	return t.t < u.t
}

func (t Time) Clock() (hour, min, sec int) {
	_, daySec := t.splitDaysSec()
	hour = int(daySec / secondsPerHour)
	rem := daySec % secondsPerHour
	min = int(rem / secondsPerMinute)
	sec = int(rem % secondsPerMinute)
	return
}

func (t Time) Compare(u Time) int {
	if t.hasMono && u.hasMono {
		switch {
		case t.mono < u.mono:
			return -1
		case t.mono > u.mono:
			return +1
		}
		return 0
	}
	switch {
	case t.t < u.t:
		return -1
	case t.t > u.t:
		return +1
	}
	return 0
}

func (t Time) Date() (year int, month Month, day int) {
	days, _ := t.splitDaysSec()
	return civilFromDays(days)
}

func (t Time) Year() int {
	y, _, _ := t.Date()
	return y
}

func (t Time) Month() Month {
	_, m, _ := t.Date()
	return m
}

func (t Time) Day() int {
	_, _, d := t.Date()
	return d
}

func (t Time) Weekday() Weekday {
	days, _ := t.splitDaysSec()
	w := (days + 4) % 7
	if w < 0 {
		w += 7
	}
	return Weekday(w)
}

func (t Time) Equal(u Time) bool {
	if t.hasMono && u.hasMono {
		return t.mono == u.mono
	}
	return t.t == u.t
}

func (t Time) Format(layout string) string {
	return t.String()
}

func (t Time) GoString() string {
	return t.String()
}

func (t Time) GobEncode() ([]byte, error) {
	return t.MarshalBinary()
}

func (t *Time) GobDecode(data []byte) error {
	return t.UnmarshalBinary(data)
}

func (t Time) Hour() int {
	h, _, _ := t.Clock()
	return h
}

func (t Time) In(loc *Location) Time {
	return t
}

func (t Time) IsDST() bool {
	return false
}

func (t Time) IsZero() bool {
	return t.t == 0 && !t.hasMono
}

func (t Time) Local() Time {
	return t
}

func (t Time) Location() *Location {
	return UTC
}

func (t Time) MarshalBinary() ([]byte, error) {
	return nil, nil
}

func (t Time) MarshalJSON() ([]byte, error) {
	return nil, nil
}

func (t Time) MarshalText() ([]byte, error) {
	return nil, nil
}

func (t Time) Minute() int {
	_, m, _ := t.Clock()
	return m
}

func (t Time) Nanosecond() int {
	_, nsec := t.splitSecNano()
	return int(nsec)
}

func (t Time) Round() Time {
	return t
}

func (t Time) Second() int {
	_, _, s := t.Clock()
	return s
}

func (t Time) String() string {
	y, m, d := t.Date()
	hour, min, sec := t.Clock()
	var buf [23]byte
	if y < 0 {
		y = 0
	}
	buf[0] = byte('0' + (y/1000)%10)
	buf[1] = byte('0' + (y/100)%10)
	buf[2] = byte('0' + (y/10)%10)
	buf[3] = byte('0' + y%10)
	buf[4] = '-'
	buf[5] = byte('0' + int(m)/10)
	buf[6] = byte('0' + int(m)%10)
	buf[7] = '-'
	buf[8] = byte('0' + d/10)
	buf[9] = byte('0' + d%10)
	buf[10] = ' '
	buf[11] = byte('0' + hour/10)
	buf[12] = byte('0' + hour%10)
	buf[13] = ':'
	buf[14] = byte('0' + min/10)
	buf[15] = byte('0' + min%10)
	buf[16] = ':'
	buf[17] = byte('0' + sec/10)
	buf[18] = byte('0' + sec%10)
	buf[19] = ' '
	buf[20] = 'U'
	buf[21] = 'T'
	buf[22] = 'C'
	return string(buf[:])
}

// Sub returns the duration t-u.
func (t Time) Sub(u Time) Duration {
	if t.hasMono && u.hasMono {
		return Duration(int64(t.mono) - int64(u.mono))
	}
	return Duration(t.t - u.t)
}

func (t Time) Truncate(d Duration) Time {
	return t
}

func (t Time) UTC() Time {
	return t
}

func (t Time) Unix() int64 {
	sec, _ := t.splitSecNano()
	return sec
}

func (t Time) UnixMicro() int64 {
	return t.t / 1000
}

func (t Time) UnixMilli() int64 {
	return t.t / 1000000
}

func (t Time) UnixNano() int64 {
	return t.t
}

func (t *Time) UnmarshalBinary(data []byte) error {
	return nil
}

func (t *Time) UnmarshalJSON(data []byte) error {
	return nil
}

func (t *Time) UnmarshalText(data []byte) error {
	return nil
}

// daysFromCivil converts a proleptic Gregorian calendar date to days since
// 1970-01-01 (Howard Hinnant's algorithm).
func daysFromCivil(year int, month Month, day int) int64 {
	y := int64(year)
	m := int64(month)
	d := int64(day)
	if m <= 2 {
		y--
	}
	era := y / 400
	if y < 0 && y%400 != 0 {
		era--
	}
	yoe := uint64(y - era*400)
	var mp uint64
	if m > 2 {
		mp = uint64(m - 3)
	} else {
		mp = uint64(m + 9)
	}
	doy := (153*mp+2)/5 + uint64(d) - 1
	doe := yoe*365 + yoe/4 - yoe/100 + doy
	return era*146097 + int64(doe) - 719468
}

// civilFromDays converts days since 1970-01-01 to a proleptic Gregorian
// calendar date (Howard Hinnant's algorithm).
func civilFromDays(z int64) (year int, month Month, day int) {
	z += 719468
	era := z / 146097
	if z < 0 && z%146097 != 0 {
		era--
	}
	doe := uint64(z - era*146097)
	yoe := (doe - doe/1460 + doe/36524 - doe/146096) / 365
	y := int64(yoe) + era*400
	doy := doe - (365*yoe + yoe/4 - yoe/100)
	mp := (5*doy + 2) / 153
	d := doy - (153*mp+2)/5 + 1
	var m int64
	if mp < 10 {
		m = int64(mp) + 3
	} else {
		m = int64(mp) - 9
	}
	if m <= 2 {
		y++
	}
	return int(y), Month(m), int(d)
}
