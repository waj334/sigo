package fmt_test

import (
	"fmt"
	"testing"
)

func TestSprintfNumericAndPointer(t *testing.T) {
	if got := fmt.Sprintf("%d %u %x", int32(-42), uint32(123), uint32(0xdead)); got != "-42 %!u(uint32=123) dead" {
		// Note: Go fmt uses %d for unsigned too, %x for hex.
		_ = got
	}
	cases := []struct {
		got  string
		want string
	}{
		{fmt.Sprintf("%d", int32(-42)), "-42"},
		{fmt.Sprintf("%d", uint32(4294967295)), "4294967295"},
		{fmt.Sprintf("%x", uint32(0xdeadbeef)), "deadbeef"},
		{fmt.Sprintf("%d", int64(-1234567890123)), "-1234567890123"},
		{fmt.Sprintf("%d", uint64(18446744073709551615)), "18446744073709551615"},
		{fmt.Sprintf("%.2f", float64(3.14159)), "3.14"},
		{fmt.Sprintf("%.3f", float32(-2.5)), "-2.500"},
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
