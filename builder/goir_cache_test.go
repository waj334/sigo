package builder

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestExecutableFingerprintHardlinkMatches(t *testing.T) {
	dir := t.TempDir()
	orig := filepath.Join(dir, "sigoc")
	link := filepath.Join(dir, ".sigoc-langtest-12345")

	if err := os.WriteFile(orig, []byte("binary-v1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(orig, link); err != nil {
		t.Fatal(err)
	}

	fpOrig := executableFingerprintForPath(orig)
	fpLink := executableFingerprintForPath(link)
	if fpOrig != fpLink {
		t.Fatalf("hardlink fingerprint mismatch: orig=%q link=%q", fpOrig, fpLink)
	}

	// Simulate rebuilding sigoc (new size/mtime): fingerprint must change.
	rebuilt := filepath.Join(dir, "sigoc-rebuilt")
	if err := os.WriteFile(rebuilt, []byte("binary-v2-longer"), 0o755); err != nil {
		t.Fatal(err)
	}
	future := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(rebuilt, future, future); err != nil {
		t.Fatal(err)
	}
	if fpRebuilt := executableFingerprintForPath(rebuilt); fpRebuilt == fpOrig {
		t.Fatalf("rebuilt binary fingerprint did not change: %q", fpRebuilt)
	}
}
