package goroot

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// fakeRoots builds a minimal SiGo root and host GOROOT: SiGo provides
// runtime/a.go, the host provides pkg/, bin/, VERSION and the included
// directory "fake".
func fakeRoots(t *testing.T) (sigoRoot, goRoot string) {
	t.Helper()
	base := t.TempDir()
	sigoRoot = filepath.Join(base, "sigo")
	goRoot = filepath.Join(base, "go")
	write := func(path, content string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write(filepath.Join(sigoRoot, "src", "index.yaml"), "include:\n  - fake\n")
	write(filepath.Join(sigoRoot, "src", "runtime", "a.go"), "package runtime\n")
	write(filepath.Join(goRoot, "VERSION"), "go1.99.0\ntime 2026-12-17\n")
	write(filepath.Join(goRoot, "bin", "go"), "#!/bin/sh\n")
	write(filepath.Join(goRoot, "pkg", "include", "x.h"), "\n")
	write(filepath.Join(goRoot, "src", "fake", "b.go"), "package fake\n")
	write(filepath.Join(goRoot, "src", "other", "c.go"), "package other\n")
	return sigoRoot, goRoot
}

func TestStageStampedSymlink(t *testing.T) {
	sigoRoot, goRoot := fakeRoots(t)
	stageDir := filepath.Join(t.TempDir(), "root")

	if status, _, err := CheckStamp(stageDir, sigoRoot, goRoot, "v1"); err != nil || status != StatusMissing {
		t.Fatalf("before staging: status %q, err %v; want missing", status, err)
	}
	st, err := StageStamped(stageDir, sigoRoot, goRoot, "v1")
	if err != nil {
		t.Fatal(err)
	}
	if st.Mode != ModeSymlink || st.GoVersion != "go1.99.0" {
		t.Fatalf("stamp = %+v; want mode symlink, goVersion go1.99.0", st)
	}
	for _, rel := range []string{"src/runtime/a.go", "src/fake/b.go", "VERSION"} {
		if fi, err := os.Lstat(filepath.Join(stageDir, rel)); err != nil || fi.Mode()&os.ModeSymlink == 0 {
			t.Errorf("%s: want a symlink (err %v)", rel, err)
		}
	}
	if _, err := os.Lstat(filepath.Join(stageDir, "src", "other")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("src/other is not in index.yaml but was staged (err %v)", err)
	}

	check := func(version, want string) {
		t.Helper()
		status, _, err := CheckStamp(stageDir, sigoRoot, goRoot, version)
		if err != nil || status != want {
			t.Fatalf("status %q, err %v; want %q", status, err, want)
		}
	}
	check("v1", StatusOK)
	check("v2", StatusStale) // a different sigoc

	// A symlinked file follows edits, so an edit doesn't make the root stale.
	touch(t, filepath.Join(sigoRoot, "src", "runtime", "a.go"), "package runtime // edited\n")
	check("v1", StatusOK)

	// A new file is missing from the staged tree.
	touch(t, filepath.Join(sigoRoot, "src", "runtime", "new.go"), "package runtime\n")
	check("v1", StatusStale)
	if _, err := StageStamped(stageDir, sigoRoot, goRoot, "v1"); err != nil {
		t.Fatal(err)
	}
	check("v1", StatusOK)

	// A host Go update.
	touch(t, filepath.Join(goRoot, "VERSION"), "go1.99.1\n")
	check("v1", StatusStale)
}

func TestStageStampedCopyFallback(t *testing.T) {
	// Simulate Windows without Developer Mode, on a filesystem where
	// hardlinks fail too: files are copied.
	defer func(s, h func(string, string) error) { symlink, hardlink = s, h }(symlink, hardlink)
	denied := errors.New("a required privilege is not held by the client")
	var junctions int
	defer func(j func(string, string) error) { junction = j }(junction)
	symlink = func(string, string) error { return denied }
	hardlink = func(string, string) error { return denied }
	junction = func(src, dst string) error {
		junctions++
		return os.Symlink(src, dst) // stands in for mklink /J
	}

	sigoRoot, goRoot := fakeRoots(t)
	stageDir := filepath.Join(t.TempDir(), "root")
	st, err := StageStamped(stageDir, sigoRoot, goRoot, "v1")
	if err != nil {
		t.Fatal(err)
	}
	if st.Mode != ModeCopy {
		t.Fatalf("mode = %q; want copy", st.Mode)
	}
	if junctions != 2 {
		t.Errorf("junctions = %d; want 2 (pkg, bin)", junctions)
	}
	fi, err := os.Lstat(filepath.Join(stageDir, "src", "runtime", "a.go"))
	if err != nil || !fi.Mode().IsRegular() {
		t.Fatalf("src/runtime/a.go: want a regular file (err %v)", err)
	}
	if status, _, _ := CheckStamp(stageDir, sigoRoot, goRoot, "v1"); status != StatusOK {
		t.Fatalf("status %q; want ok", status)
	}

	// A copy doesn't follow edits: any edit makes the root stale.
	touch(t, filepath.Join(sigoRoot, "src", "runtime", "a.go"), "package runtime // edited\n")
	if status, _, _ := CheckStamp(stageDir, sigoRoot, goRoot, "v1"); status != StatusStale {
		t.Fatalf("after an edit: status %q; want stale", status)
	}
}

// touch rewrites path and moves its modification time forward, so the
// change shows even on a filesystem with coarse timestamps.
func touch(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	later := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(path, later, later); err != nil {
		t.Fatal(err)
	}
}
