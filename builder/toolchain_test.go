package builder

import (
	"os"
	"path/filepath"
	"testing"
)

func writeFakeTool(t *testing.T, dir, name string) string {
	t.Helper()
	p := filepath.Join(dir, name+exeSuffix())
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestFindToolOrder(t *testing.T) {
	bundled := t.TempDir()
	onPath := t.TempDir()
	t.Setenv("PATH", onPath)

	pathLLD := writeFakeTool(t, onPath, "ld.lld")
	pathLD := writeFakeTool(t, onPath, "ld")

	// Nothing bundled: the preferred tool on PATH.
	if got, err := findTool(Env{}, "LD", []string{bundled}, "ld.lld", "ld"); err != nil || got != pathLLD {
		t.Fatalf("PATH lookup = %q, %v; want %q", got, err, pathLLD)
	}

	// A release's bundled tool wins over PATH.
	bundledLLD := writeFakeTool(t, bundled, "ld.lld")
	if got, err := findTool(Env{}, "LD", []string{bundled}, "ld.lld", "ld"); err != nil || got != bundledLLD {
		t.Fatalf("bundled lookup = %q, %v; want %q", got, err, bundledLLD)
	}

	// The environment variable overrides everything.
	if got, err := findTool(Env{"LD": "/opt/llvm/bin/ld.lld"}, "LD", []string{bundled}, "ld.lld", "ld"); err != nil || got != "/opt/llvm/bin/ld.lld" {
		t.Fatalf("env override = %q, %v", got, err)
	}

	// No preferred tool anywhere: the fallback on PATH.
	if err := os.Remove(bundledLLD); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(pathLLD); err != nil {
		t.Fatal(err)
	}
	if got, err := findTool(Env{}, "LD", []string{bundled}, "ld.lld", "ld"); err != nil || got != pathLD {
		t.Fatalf("fallback lookup = %q, %v; want %q", got, err, pathLD)
	}
}

func TestBundledToolDirs(t *testing.T) {
	root := t.TempDir()
	dirs := bundledToolDirs(Env{"SIGOROOT": root})
	if len(dirs) == 0 {
		t.Fatal("no bundled tool directories")
	}
	if last := dirs[len(dirs)-1]; last != filepath.Join(root, "bin") {
		t.Errorf("last directory = %q, want $SIGOROOT/bin", last)
	}
}

func TestLinkerFlavorArgs(t *testing.T) {
	for ld, want := range map[string]bool{
		"/usr/bin/lld":    true,
		"lld-18":          true,
		"/usr/bin/ld.lld": false,
		"ld.lld-18":       false,
		"ld":              false,
		"lld-link":        false,
	} {
		if got := len(linkerFlavorArgs(ld)) > 0; got != want {
			t.Errorf("linkerFlavorArgs(%q) picks a flavor: %v, want %v", ld, got, want)
		}
	}
}
