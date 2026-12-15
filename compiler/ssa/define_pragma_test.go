package ssa

import "testing"

func TestDefineRegex(t *testing.T) {
	for _, tc := range []struct {
		line        string
		name, value string
		ok          bool
	}{
		{"//sigo:define FOO", "FOO", "", true},
		{"//sigo:define FOO 1", "FOO", "1", true},
		{"// sigo:define FOO  a  b ", "FOO", "a  b", true},
		// Linker-script text, which the general pragma pattern rejects.
		{"//sigo:define PRE_PROGRAM_SECTIONS .boot : ALIGN(4) { KEEP(*(.boot)) } > FLASH",
			"PRE_PROGRAM_SECTIONS", ".boot : ALIGN(4) { KEEP(*(.boot)) } > FLASH", true},
		{"//sigo:define", "", "", false},
		{"//sigo:define 1FOO", "", "", false},
		{"//sigo:defines FOO", "", "", false},
	} {
		m := defineRegex.FindStringSubmatch(tc.line)
		if ok := m != nil; ok != tc.ok {
			t.Errorf("%q: matched %v, want %v", tc.line, ok, tc.ok)
			continue
		}
		if tc.ok && (m[1] != tc.name || m[2] != tc.value) {
			t.Errorf("%q: got %q = %q, want %q = %q", tc.line, m[1], m[2], tc.name, tc.value)
		}
	}
}
