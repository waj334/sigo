package dap

import (
	"encoding/binary"
	"errors"
	"strings"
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
		"uint8 (*)[4]":     "*[4]uint8",
		"int32 (*)[2][3]":  "*[2][3]int32",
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

func TestTranslateBuiltins(t *testing.T) {
	types := map[string]string{
		"s":      "string",
		"b":      "main.Bytes",
		"nums":   "[]int",
		"arr":    "[3]uint16",
		"pa":     "uint16 (*)[4]",
		"m":      "map[string]int",
		"ch":     "chan int",
		"c":      "complex128",
		"x":      "int",
		"n":      "*main.node",
		"n.kids": "[]*main.node",
	}
	typeOf := func(e string) (string, error) {
		if t, ok := types[e]; ok {
			return t, nil
		}
		return "", errors.New("No symbol \"" + e + "\" in current context.")
	}
	underlying := func(t string) string {
		if t == "main.Bytes" {
			return "[]uint8"
		}
		return t
	}
	for expr, want := range map[string]string{
		"len(s)":             "(s).len",
		"len(b)":             "(b).len",
		"cap(nums)":          "(nums).cap",
		"len(arr)":           "3",
		"cap(arr)":           "3",
		"len(pa)":            "4",
		"len(m)":             "((m).state == 0 ? 0 : (m).state->size)",
		"len(ch)":            "((ch).state == 0 ? 0 : (ch).state->qcount)",
		"cap(ch)":            "(ch).capacity",
		`len("héllo")`:       "6",
		"real(c) + imag(c)":  "$_creal(c) + $_cimag(c)",
		"max(x, len(s))":     "((x) > ((s).len) ? (x) : ((s).len))",
		"nums[len(nums)-1]":  "(nums).array[(nums).len-1]",
		"s[0]":               "(s).array[0]",
		"arr[1]":             "arr[1]",
		"n.kids[0]":          "(n.kids).array[0]",
		"len(n.kids) * 2":    "(n.kids).len * 2",
		"x + 1":              "x + 1",
		"*(int *)0x20000000": "*(int *)0x20000000",
		"$pc":                "$pc",
	} {
		got, err := translateBuiltins(expr, typeOf, underlying)
		if err != nil || got != want {
			t.Errorf("translateBuiltins(%q) = %q, %v; want %q", expr, got, err, want)
		}
	}
	for expr, want := range map[string]string{
		"len(x)":          "invalid argument",
		"cap(s)":          "invalid argument",
		"len(m)(1)":       "",
		"append(nums, 1)": "doesn't run code",
		"len(nope)":       "No symbol",
		"len(s, s)":       "one argument",
	} {
		_, err := translateBuiltins(expr, typeOf, underlying)
		if want == "" {
			continue
		}
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("translateBuiltins(%q) error = %v, want one containing %q", expr, err, want)
		}
	}
	if needsTranslation("print x") || needsTranslation("info registers") || needsTranslation("x + 1") ||
		!needsTranslation("len(s)") || !needsTranslation("s[1]") {
		t.Error("needsTranslation misjudges console commands")
	}
	for cmd, want := range map[string][2]string{
		"len(s)":         {"print ", "len(s)"},
		"p/x len(s)":     {"p/x ", "len(s)"},
		"print s[1]":     {"print ", "s[1]"},
		"print x":        {"", ""},
		"info registers": {"", ""},
		"next":           {"", ""},
	} {
		prefix, expr, _ := replExpression(cmd)
		if prefix != want[0] || expr != want[1] {
			t.Errorf("replExpression(%q) = %q, %q; want %q, %q", cmd, prefix, expr, want[0], want[1])
		}
	}
	for expr, want := range map[string]bool{
		"a == b": true, "(len(s) > 3)": true, "!ok": true, "a && b": true, "a + b": false, "s": false,
	} {
		if got := isBoolExpr(expr); got != want {
			t.Errorf("isBoolExpr(%q) = %v", expr, got)
		}
	}
}
