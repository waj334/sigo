package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/programmer"
)

func TestLastProgrammed(t *testing.T) {
	t.Setenv("SIGO_CACHE_DIR", t.TempDir())
	dir := t.TempDir()
	cfg := &programmer.TargetConfigFile{Path: filepath.Join(dir, "target.yaml")}
	if _, err := lastProgrammed(cfg); err == nil || !strings.Contains(err.Error(), "hasn't programmed") {
		t.Fatalf("before programming: %v", err)
	}
	// Not an ELF: nothing is kept.
	bin := filepath.Join(dir, "fw.bin")
	_ = os.WriteFile(bin, []byte{1, 2, 3, 4}, 0o644)
	rememberProgrammed(cfg, bin)
	if _, err := lastProgrammed(cfg); err == nil {
		t.Fatal("kept a raw binary")
	}
	exe, err := os.Executable() // the test binary is an ELF
	if err != nil {
		t.Fatal(err)
	}
	rememberProgrammed(cfg, exe)
	got, err := lastProgrammed(cfg)
	if err != nil {
		t.Fatal(err)
	}
	a, _ := os.Stat(exe)
	b, _ := os.Stat(got)
	if a.Size() != b.Size() {
		t.Errorf("kept %d bytes of %d", b.Size(), a.Size())
	}
	// Each core of a target has its own.
	core := *cfg
	core.Name = "cm4"
	if _, err := lastProgrammed(&core); err == nil {
		t.Error("the cm4 core shares the cm7's image")
	}
}
