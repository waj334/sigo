package version

import (
	"strings"
	"testing"
)

func TestLangVersion(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"go1.27.4", "go1.27"},
		{"go1.26.0", "go1.26"},
		{"go1.27rc1", "go1.27"},
		{"devel go1.28-abcdef0123 Thu Dec 25 00:00:00 2026 +0000", "go1.28"},
		{"", ""},
	}
	for _, tc := range cases {
		if got := langVersion(tc.in); got != tc.want {
			t.Errorf("langVersion(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestResolveIncludesGoLangVersion(t *testing.T) {
	info := Resolve()
	if info.GoLangVersion == "" {
		t.Fatalf("Resolve().GoLangVersion is empty (GoVersion=%q)", info.GoVersion)
	}
	if !strings.HasPrefix(info.GoLangVersion, "go1.") {
		t.Errorf("Resolve().GoLangVersion = %q, want go1.X", info.GoLangVersion)
	}
	full := Full()
	if !strings.Contains(full, info.GoLangVersion) {
		t.Errorf("Full() = %q, expected it to contain %q", full, info.GoLangVersion)
	}
}
