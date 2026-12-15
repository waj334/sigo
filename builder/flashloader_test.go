package builder

import (
	"strings"
	"testing"
)

func TestIsFlashLoaderOutput(t *testing.T) {
	for output, want := range map[string]bool{
		"build/qspi.flm": true,
		"build/qspi.FLM": true,
		"qspi.Flm":       true,
		"build/fw.elf":   false,
		"build/fw.bin":   false,
		"build/flm":      false,
	} {
		if got := IsFlashLoaderOutput(output); got != want {
			t.Errorf("IsFlashLoaderOutput(%q) = %v, want %v", output, got, want)
		}
	}
}

func TestMissingFlashLoaderEntries(t *testing.T) {
	all := map[string]bool{}
	for _, name := range flashLoaderRequired {
		all[name] = true
	}
	if err := missingFlashLoaderEntries(func(name string) bool { return all[name] }); err != nil {
		t.Fatalf("complete loader rejected: %v", err)
	}

	delete(all, "Init")
	delete(all, "ProgramPage")
	err := missingFlashLoaderEntries(func(name string) bool { return all[name] })
	if err == nil || !strings.Contains(err.Error(), "Init, ProgramPage") {
		t.Fatalf("expected an error naming Init and ProgramPage, got %v", err)
	}
}

func TestGlobalOfSection(t *testing.T) {
	for section, want := range map[string]string{
		".data.flmtest.first":  "flmtest.first",
		".bss.flmtest.table":   "flmtest.table",
		".data.rel.ro.pkg.ptr": "pkg.ptr",
		"PrgData":              "PrgData",
	} {
		if got := globalOfSection(section); got != want {
			t.Errorf("globalOfSection(%q) = %q, want %q", section, got, want)
		}
	}
}
