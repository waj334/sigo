package programmer

import (
	"regexp"
	"testing"

	"gopkg.in/yaml.v3"
)

func TestParseByteSize(t *testing.T) {
	pattern := regexp.MustCompile(byteSizePattern)
	for _, tc := range []struct {
		in   string
		want ByteSize
	}{
		{"16384", 16384}, {"0x4000", 16384}, {"16K", 16384}, {"16k", 16384},
		{"16KB", 16384}, {"16KiB", 16384}, {"16 K", 16384}, {"512B", 512},
		{"512", 512}, {"1M", 1 << 20}, {"2MiB", 2 << 20}, {"1G", 1 << 30},
	} {
		got, err := ParseByteSize(tc.in)
		if err != nil || got != tc.want {
			t.Errorf("ParseByteSize(%q) = %d, %v; want %d", tc.in, got, err, tc.want)
		}
		if !pattern.MatchString(tc.in) {
			t.Errorf("schema pattern rejects %q", tc.in)
		}
	}
	for _, in := range []string{"", "K", "16X", "16KK", "1.5K", "-4K", "16Kib4", "0x", "99999999999999999999G"} {
		if got, err := ParseByteSize(in); err == nil {
			t.Errorf("ParseByteSize(%q) = %d, want an error", in, got)
		}
	}
}

func TestByteSizeYAML(t *testing.T) {
	var cfg TargetConfigFile
	src := "stackSize: 16K\ncoroStackSize: 512\ncores:\n  - name: cm4\n    stackSize: 0x2000\n"
	if err := yaml.Unmarshal([]byte(src), &cfg); err != nil {
		t.Fatal(err)
	}
	if cfg.StackSize != 16384 || cfg.CoroStackSize != 512 || cfg.Cores[0].StackSize != 8192 {
		t.Fatalf("got %d, %d, %d", cfg.StackSize, cfg.CoroStackSize, cfg.Cores[0].StackSize)
	}
	if err := yaml.Unmarshal([]byte("stackSize: 16Q\n"), &cfg); err == nil {
		t.Fatal("stackSize: 16Q loaded without an error")
	}
}
