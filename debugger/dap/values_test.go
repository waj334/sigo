package dap

import (
	"encoding/binary"
	"testing"
)

func TestCTypeToGo(t *testing.T) {
	for c, want := range map[string]string{
		"main.node *":      "*main.node",
		"main.node **":     "**main.node",
		"void *":           "unsafe.Pointer",
		"uint16 [3]":       "[3]uint16",
		"uint8 [2][4]":     "[2][4]uint8",
		"[]uint8":          "[]uint8",
		"map[string][]int": "map[string][]int",
		"[]*main.node *":   "*[]*main.node",
		"void (*)()":       "void (*)()",
		"time.Duration":    "time.Duration",
	} {
		if got := cTypeToGo(c); got != want {
			t.Errorf("cTypeToGo(%q) = %q, want %q", c, got, want)
		}
	}
}

func TestCDecl(t *testing.T) {
	for _, tc := range []struct{ typ, inner, want string }{
		{"int", "(*)[3]", "int (*)[3]"},
		{"*main.node", "(*)[1]", "'main.node' *(*)[1]"},
		{"[3]uint16", "(*)[2]", "uint16 (*)[2][3]"},
		{"*[3]int", "", "int (*)[3]"},
		{"main.point", "*", "'main.point' *"},
		{"*errors.errorString", "", "'errors.errorString' *"},
		{"unsafe.Pointer", "*", "void **"},
		{"[]uint8", "*", "'[]uint8' *"},
	} {
		if got := cDecl(tc.typ, tc.inner); got != tc.want {
			t.Errorf("cDecl(%q, %q) = %q, want %q", tc.typ, tc.inner, got, tc.want)
		}
	}
}

func TestSplitMapType(t *testing.T) {
	for typ, want := range map[string][2]string{
		"map[string]int":                {"string", "int"},
		"map[[4]uint8][]int":            {"[4]uint8", "[]int"},
		"map[struct { a [2]int }]bool":  {"struct { a [2]int }", "bool"},
		"map[main.key]map[string]error": {"main.key", "map[string]error"},
	} {
		k, v, ok := splitMapType(typ)
		if !ok || k != want[0] || v != want[1] {
			t.Errorf("splitMapType(%q) = %q, %q, %v; want %q, %q", typ, k, v, ok, want[0], want[1])
		}
	}
	if _, _, ok := splitMapType("[]int"); ok {
		t.Error("splitMapType accepted []int")
	}
}

func TestParseAddr(t *testing.T) {
	for s, want := range map[string]uint64{
		"0x60102c90":                   0x60102c90,
		"0x13410 <type_11>":            0x13410,
		`(uint8 *) 0x601029d0 "bytes"`: 0x601029d0,
		`"bytes"`:                      0,
		"":                             0,
	} {
		if got := parseAddr(s); got != want {
			t.Errorf("parseAddr(%q) = %#x, want %#x", s, got, want)
		}
	}
}

func TestFormatBasic(t *testing.T) {
	le := binary.LittleEndian
	for _, tc := range []struct {
		kind uint8
		b    []byte
		want string
	}{
		{kindInt, []byte{0xd6, 0xff, 0xff, 0xff}, "-42"},
		{kindUint8, []byte{200}, "200"},
		{kindInt8, []byte{0xfd}, "-3"},
		{kindBool, []byte{1}, "true"},
		{kindFloat32, []byte{0x00, 0x00, 0xac, 0x41}, "21.5"},
		{kindUint64, []byte{1, 0, 0, 0, 0, 0, 0, 0x80}, "9223372036854775809"},
	} {
		if got := formatBasic(tc.kind, tc.b, le); got != tc.want {
			t.Errorf("formatBasic(%d, % x) = %s, want %s", tc.kind, tc.b, got, tc.want)
		}
	}
}
