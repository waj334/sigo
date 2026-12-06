package time_test

import (
	"testing"
	"time"
)

// Cases from upstream Go's time package.
var durationTests = []struct {
	str string
	d   time.Duration
}{
	{"0s", 0},
	{"1ns", 1 * time.Nanosecond},
	{"1.1µs", 1100 * time.Nanosecond},
	{"2.2ms", 2200 * time.Microsecond},
	{"3.3s", 3300 * time.Millisecond},
	{"4m5s", 4*time.Minute + 5*time.Second},
	{"4m5.001s", 4*time.Minute + 5001*time.Millisecond},
	{"5h6m7.001s", 5*time.Hour + 6*time.Minute + 7001*time.Millisecond},
	{"8m0.000000001s", 8*time.Minute + 1*time.Nanosecond},
	{"2562047h47m16.854775807s", 1<<63 - 1},
	{"-2562047h47m16.854775808s", -1 << 63},
	{"-1.5s", -1500 * time.Millisecond},
	{"1h0m0s", time.Hour},
}

func TestDurationString(t *testing.T) {
	for _, tt := range durationTests {
		if got := tt.d.String(); got != tt.str {
			t.Errorf("Duration(%d).String() = %q, want %q", int64(tt.d), got, tt.str)
		}
		if tt.d > 0 && tt.d != 1<<63-1 {
			if got := (-tt.d).String(); got != "-"+tt.str {
				t.Errorf("Duration(%d).String() = %q, want %q", int64(-tt.d), got, "-"+tt.str)
			}
		}
	}
}
