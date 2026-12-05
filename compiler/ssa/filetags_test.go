package ssa

import (
	"os"
	"path/filepath"
	"testing"
)

func tagSet(tags ...string) map[string]bool {
	m := make(map[string]bool, len(tags))
	for _, t := range tags {
		m[t] = true
	}
	return m
}

func TestGoodTargetFile(t *testing.T) {
	active := tagSet("baremetal", "rp2350", "thumb2", "smp", "linux", "arm")
	known := tagSet("baremetal", "rp2350", "rp2040", "thumb2", "smp", "cm4", "cm7",
		"stm32h747xi", "linux", "windows", "arm", "riscv64")

	for _, tc := range []struct {
		name string
		want bool
	}{
		{"goroutine.S", true},
		{"nmi_sample.S", true},          // ordinary word: kept, as go/build does
		{"zz_debug_nmi_rp2350.S", true}, // active target
		{"picobin_rp2040.S", false},     // known, inactive target
		{"spin_thumb2.S", true},         // active architecture
		{"equal_riscv64.s", false},      // GOARCH, not active
		{"io_qspi.S", true},             // ordinary word
		{"rp2350.S", true},              // no '_': never constrained
		{"foo_rp2350_smp.S", true},      // two known tags, both active
		{"foo_rp2350_cm4.S", false},     // two known tags, one inactive
		{"foo_bar_cm4.S", false},        // last tag known and inactive
		{"foo_cm4_bar.S", true},         // last word unknown
		{"foo_windows_test.S", false},   // _test is ignored before matching
		{"foo_rp2350.pb.c", true},       // only the part before the first '.'
		{"foo_rp2040.pb.c", false},
	} {
		if got := goodTargetFile(tc.name, known, active); got != tc.want {
			t.Errorf("goodTargetFile(%q) = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestSourceFileConstraintsOK(t *testing.T) {
	dir := t.TempDir()
	write := func(name, src string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	active := tagSet("rp2350", "smp")

	for _, tc := range []struct {
		name, src, ext string
		want           bool
	}{
		{"a.S", "//go:build rp2350\n\n.syntax unified\n", ".s", true},
		{"b.S", "//go:build rp2040\n\n.syntax unified\n", ".s", false},
		{"c.S", "// header\n//go:build rp2350 && !smp\n\n.text\n", ".s", false},
		{"d.c", "/* licence */\n//go:build smp\n#include <x.h>\n", ".c", true},
		{"e.S", ".text\n//go:build rp2040\n", ".s", true}, // after code: not a constraint
		{"f.ld", "//go:build rp2040\n", ".ld", true},      // not a constrained type
	} {
		p := write(tc.name, tc.src)
		if got := sourceFileConstraintsOK(p, tc.ext, active); got != tc.want {
			t.Errorf("sourceFileConstraintsOK(%s) = %v, want %v", tc.name, got, tc.want)
		}
	}
}
