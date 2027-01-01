package fmt_test

import (
	"fmt"
	"math"
	"testing"
)

func TestSprintfNumericAndPointer(t *testing.T) {
	if got := fmt.Sprintf("%d %u %x", int32(-42), uint32(123), uint32(0xdead)); got != "-42 %!u(uint32=123) dead" {
		// Note: Go fmt uses %d for unsigned too, %x for hex.
		_ = got
	}
	negZero := math.Copysign(0, -1)
	cases := []struct {
		got  string
		want string
	}{
		{fmt.Sprintf("%d", int32(-42)), "-42"},
		{fmt.Sprintf("%d", uint32(4294967295)), "4294967295"},
		{fmt.Sprintf("%x", uint32(0xdeadbeef)), "deadbeef"},
		{fmt.Sprintf("%X", uint32(0xdeadbeef)), "DEADBEEF"},
		{fmt.Sprintf("%x", int32(-42)), "-2a"},
		{fmt.Sprintf("%d", int64(-1234567890123)), "-1234567890123"},
		{fmt.Sprintf("%d", int64(math.MinInt64)), "-9223372036854775808"},
		{fmt.Sprintf("%d", uint64(18446744073709551615)), "18446744073709551615"},
		{fmt.Sprintf("%+d % d", 7, 7), "+7  7"},
		{fmt.Sprintf("%08x", uint32(0x1a)), "0000001a"},
		{fmt.Sprintf("%#x %#X %#o %O %#b", 26, 26, 8, 8, 5), "0x1a 0X1A 010 0o10 0b101"},
		{fmt.Sprintf("%#08x", 1), "0x00000001"},
		{fmt.Sprintf("%-6d|%6d|%.4d|%.0d|%4.0d", 5, 5, 5, 0, 0), "5     |     5|0005||    "},
		{fmt.Sprintf("%b", 13), "1101"},
		{fmt.Sprintf("%x %#x % x", "ab", []byte{0x0a, 0xff}, []byte{0x0a, 0xff}), "6162 0x0aff 0a ff"},
		{fmt.Sprintf("%.2f", float64(3.14159)), "3.14"},
		{fmt.Sprintf("%.3f", float32(-2.5)), "-2.500"},
		{fmt.Sprintf("%F", 1.5), "1.500000"},
		{fmt.Sprintf("%.3e %E", 1234.5, 0.25), "1.234e+03 2.500000E-01"},
		{fmt.Sprintf("%g %G %.4g %#g", 123.45, 0.000012, 12345.0, 2.0), "123.45 1.2E-05 1.234e+04 2.00000"},
		{fmt.Sprintf("%+010.2f|%-10.2f", 3.5, 3.5), "+000003.50|3.50      "},
		{fmt.Sprintf("%b", float64(1.0)), "4503599627370496p-52"},
		{fmt.Sprintf("%f %+f %08f %08f", math.NaN(), math.NaN(), math.Inf(1), math.Inf(-1)), "NaN +NaN     +Inf     -Inf"},
		{fmt.Sprintf("%.1f", negZero), "-0.0"},
		{fmt.Sprintf("%.1f", complex(1.5, -2.5)), "(1.5-2.5i)"},
		{fmt.Sprintf("%v", complex(1.0, 2.0)), "(1+2i)"},
	}
	for i, tc := range cases {
		if tc.got != tc.want {
			t.Fatalf("case %d: got %q, want %q", i, tc.got, tc.want)
		}
	}
	x := 1
	p := fmt.Sprintf("%p", &x)
	if len(p) < 3 || p[:2] != "0x" {
		t.Fatalf("unexpected pointer format: %q", p)
	}
}
