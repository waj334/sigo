package main

import (
	"os"
	"path/filepath"
	"testing"

	"pkg.si-go.dev/sigo/programmer"
)

// TestSessionImages: a debug session's firmware images are the debugged
// core's first, then the other cores' it built, or, debugging one core,
// the other cores' outputs on disk.
func TestSessionImages(t *testing.T) {
	dir := t.TempDir()
	elf := func(name string) string {
		p := filepath.Join(dir, name)
		// The start of an ELF header: enough for DetectFormat.
		hdr := append([]byte("\x7fELF\x01\x01\x01"), make([]byte, 57)...)
		if err := os.WriteFile(p, hdr, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	raw := &programmer.TargetConfigFile{BaseDir: dir, Cores: []programmer.CoreTargetYAMLConfig{
		{Name: "cm7", Output: "cm7.elf"},
		{Name: "cm4", Output: "cm4.elf"},
		{Name: "m0", Output: "m0.elf"},
	}}
	cores, err := raw.ExpandCores("")
	if err != nil {
		t.Fatal(err)
	}
	names := func(images []sessionImage) (out []string) {
		for _, img := range images {
			s := img.name
			if img.built {
				s += "*"
			}
			out = append(out, s)
		}
		return out
	}

	cm7 := elf("cm7.elf")
	// One core debugged; cm4 was built before, m0 never was.
	got := names(sessionImages(raw, cores[0], cm7, nil, nil))
	if want := []string{"cm7*"}; !equalStrings(got, want) {
		t.Errorf("before cm4 is built: %v, want %v", got, want)
	}
	elf("cm4.elf")
	got = names(sessionImages(raw, cores[0], cm7, nil, nil))
	if want := []string{"cm7*", "cm4"}; !equalStrings(got, want) {
		t.Errorf("--core cm7: %v, want %v", got, want)
	}
	// Debugging cm4: cm7 is the other.
	got = names(sessionImages(raw, cores[1], filepath.Join(dir, "cm4.elf"), nil, nil))
	if want := []string{"cm4*", "cm7"}; !equalStrings(got, want) {
		t.Errorf("--core cm4: %v, want %v", got, want)
	}
	// Every core built by the session.
	m0 := elf("m0-built.elf")
	got = names(sessionImages(raw, cores[0], cm7, cores[1:], []string{filepath.Join(dir, "cm4.elf"), m0}))
	if want := []string{"cm7*", "cm4*", "m0*"}; !equalStrings(got, want) {
		t.Errorf("all cores: %v, want %v", got, want)
	}
	// A single-core target is one unnamed image.
	got = names(sessionImages(nil, nil, cm7, nil, nil))
	if want := []string{"*"}; !equalStrings(got, want) {
		t.Errorf("single core: %v, want %v", got, want)
	}
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
