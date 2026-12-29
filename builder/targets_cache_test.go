package builder

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

func TestTargetIndexCacheHitAndInvalidation(t *testing.T) {
	chipDir := filepath.Clean(filepath.Join("..", "..", "chip"))
	if _, err := os.Stat(filepath.Join(chipDir, "base.td")); err != nil {
		t.Skipf("sibling chip repo not found at %s: %v", chipDir, err)
	}

	cacheDir := t.TempDir()
	env := Env{
		"SIGOCACHE": cacheDir,
		"SIGOROOT":  filepath.Clean(".."),
	}

	// Clear in-memory cache so we exercise cold build -> disk cache -> warm hit.
	targetIndexMemMu.Lock()
	delete(targetIndexMemCache, filepath.Clean(chipDir))
	targetIndexMemMu.Unlock()

	coldIdx := getRootTargetIndex(chipDir, env)
	if len(coldIdx.Targets) == 0 {
		t.Fatalf("expected discovered targets in %s, got 0", chipDir)
	}
	if _, ok := coldIdx.BootstrapByCPU["stm32h747xi"]; !ok {
		t.Fatalf("expected stm32h747xi bootstrap entry in target index")
	}

	// Clear in-memory cache to verify tier-2 disk cache reload produces identical results.
	targetIndexMemMu.Lock()
	delete(targetIndexMemCache, filepath.Clean(chipDir))
	targetIndexMemMu.Unlock()

	diskIdx := getRootTargetIndex(chipDir, env)
	if !reflect.DeepEqual(coldIdx.Targets, diskIdx.Targets) {
		t.Fatalf("disk-cached targets differ from cold parse")
	}
	if !reflect.DeepEqual(coldIdx.BootstrapByCPU, diskIdx.BootstrapByCPU) {
		t.Fatalf("disk-cached bootstrap entries differ from cold parse")
	}

	// Verify manifest hash invalidates when a .td file changes.
	tmpRoot := t.TempDir()
	tdPath := filepath.Join(tmpRoot, "test.td")
	if err := os.WriteFile(tdPath, []byte("// v1\n"), 0o644); err != nil {
		t.Fatalf("write test.td: %v", err)
	}
	h1, err := computeTargetManifestHash(tmpRoot)
	if err != nil {
		t.Fatalf("computeTargetManifestHash v1: %v", err)
	}
	if err := os.WriteFile(tdPath, []byte("// v2 changed\n"), 0o644); err != nil {
		t.Fatalf("rewrite test.td: %v", err)
	}
	future := time.Now().Add(2 * time.Second)
	_ = os.Chtimes(tdPath, future, future)
	h2, err := computeTargetManifestHash(tmpRoot)
	if err != nil {
		t.Fatalf("computeTargetManifestHash v2: %v", err)
	}
	if h1 == h2 {
		t.Fatalf("expected manifest hash to change when .td file changes, both were %s", h1)
	}
}
