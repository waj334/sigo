package mcpserver

import (
	"os"
	"path/filepath"
	"testing"
)

func TestProjectConfinement(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	for _, d := range []string{"app/cm7", "lib"} {
		if err := os.MkdirAll(filepath.Join(root, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "app", "target.yaml"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(root, "escape")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(root, "lib"), filepath.Join(root, "inner")); err != nil {
		t.Fatal(err)
	}
	p, err := newProject(root)
	if err != nil {
		t.Fatal(err)
	}
	app := filepath.Join(p.root, "app")

	for _, ok := range []struct{ name, base, arg string }{
		{"dir", "", "app"},
		{"nested dir", "", "app/cm7"},
		{"symlink inside", "", "inner"},
		{"file", app, "target.yaml"},
		{"missing output file", app, "build/firmware.elf"},
		{"parent inside", app, "../lib"},
		{"absolute inside", app, filepath.Join(p.root, "lib")},
	} {
		base := ok.base
		if base == "" {
			base = p.root
		}
		if _, err := p.resolve(base, ok.arg); err != nil {
			t.Errorf("%s (%q): %v", ok.name, ok.arg, err)
		}
	}
	for _, bad := range []struct{ name, base, arg string }{
		{"parent outside", p.root, ".."},
		{"deep parent", app, "../../x"},
		{"absolute outside", app, outside},
		{"symlink outside", p.root, "escape"},
		{"through symlink outside", p.root, "escape/new.elf"},
		{"flag", app, "-o"},
	} {
		if _, err := p.resolve(bad.base, bad.arg); err == nil {
			t.Errorf("%s (%q): allowed", bad.name, bad.arg)
		}
	}

	for _, pkg := range []string{"./...", ".", "./cm7", "cm7/...", "../lib/..."} {
		if _, err := p.pkg(app, pkg); err != nil {
			t.Errorf("package %q: %v", pkg, err)
		}
	}
	for _, pkg := range []string{"../../...", "-run=x", outside + "/..."} {
		if _, err := p.pkg(app, pkg); err == nil {
			t.Errorf("package %q: allowed", pkg)
		}
	}

	if _, err := p.dir("app/target.yaml"); err == nil {
		t.Error("a file was accepted as dir")
	}
	if d, err := p.dir(""); err != nil || d != p.root {
		t.Errorf("default dir %q, %v", d, err)
	}
}
