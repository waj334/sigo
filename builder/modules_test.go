package builder

import (
	"os"
	"path/filepath"
	"testing"
)

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func resetModuleDownloadCache() {
	moduleDownloadCache.mu.Lock()
	moduleDownloadCache.dirs = nil
	moduleDownloadCache.mu.Unlock()
}

func TestRecommendedModules(t *testing.T) {
	sigoRoot := t.TempDir()
	writeFile(t, filepath.Join(sigoRoot, "examples", "go.mod"), `module pkg.si-go.dev/sigo/examples

go 1.25

require (
	pkg.si-go.dev/board v0.1.2
	pkg.si-go.dev/chip v0.1.0
	pkg.si-go.dev/drivers v0.1.1
	github.com/other/pkg v1.0.0
)
`)
	got := RecommendedModules(Env{"SIGOROOT": sigoRoot})
	if got[ChipModule] != "v0.1.0" || got[BoardModule] != "v0.1.2" || got[DriversModule] != "v0.1.1" {
		t.Fatalf("RecommendedModules = %+v", got)
	}
	if _, ok := got["github.com/other/pkg"]; ok {
		t.Errorf("unexpected non-ecosystem module in RecommendedModules: %+v", got)
	}
}

func TestLocateModuleRootsPrefersPinnedVersionOverNewerCacheEntry(t *testing.T) {
	resetModuleDownloadCache()
	origDownload := downloadModuleFn
	downloadModuleFn = func(env Env, modPath, ver string) string {
		t.Fatalf("unexpected download for cached module %s@%s", modPath, ver)
		return ""
	}
	t.Cleanup(func() { downloadModuleFn = origDownload; resetModuleDownloadCache() })

	sigoRoot := t.TempDir()
	writeFile(t, filepath.Join(sigoRoot, "examples", "go.mod"), `module pkg.si-go.dev/sigo/examples
require pkg.si-go.dev/board v0.1.0
`)

	modCache := t.TempDir()
	pinnedDir := modCacheDirForVersion(modCache, BoardModule, "v0.1.0")
	newerDir := modCacheDirForVersion(modCache, BoardModule, "v0.2.0")
	writeFile(t, filepath.Join(pinnedDir, "go.mod"), "module pkg.si-go.dev/board\n")
	writeFile(t, filepath.Join(newerDir, "go.mod"), "module pkg.si-go.dev/board\n")

	env := Env{"SIGOROOT": sigoRoot, "GOMODCACHE": modCache, "GOWORK": "off"}
	roots := locateModuleRoots("", env, BoardModule, "SIGO_BOARD_DIR_TEST_UNSET")
	if len(roots) != 1 || roots[0] != pinnedDir {
		t.Fatalf("locateModuleRoots = %v, want [%s]", roots, pinnedDir)
	}
}

func TestLocateModuleRootsAutoDownloadsPinnedVersionAndHonorsOffline(t *testing.T) {
	resetModuleDownloadCache()
	sigoRoot := t.TempDir()
	writeFile(t, filepath.Join(sigoRoot, "examples", "go.mod"), `module pkg.si-go.dev/sigo/examples
require pkg.si-go.dev/board v0.1.0
`)

	modCache := t.TempDir()
	downloadedDir := modCacheDirForVersion(modCache, BoardModule, "v0.1.0")

	calls := 0
	origDownload := downloadModuleFn
	downloadModuleFn = func(env Env, modPath, ver string) string {
		calls++
		if modPath != BoardModule || ver != "v0.1.0" {
			t.Errorf("downloadModule(%q, %q), want %s@v0.1.0", modPath, ver, BoardModule)
		}
		writeFile(t, filepath.Join(downloadedDir, "go.mod"), "module pkg.si-go.dev/board\n")
		return downloadedDir
	}
	t.Cleanup(func() { downloadModuleFn = origDownload; resetModuleDownloadCache() })

	// Offline skips download and returns empty when cache has nothing.
	offlineEnv := Env{"SIGOROOT": sigoRoot, "GOMODCACHE": modCache, "GOWORK": "off", "SIGO_OFFLINE": "1"}
	if roots := locateModuleRoots("", offlineEnv, BoardModule, "SIGO_BOARD_DIR_TEST_UNSET"); len(roots) != 0 {
		t.Fatalf("offline locateModuleRoots = %v, want empty", roots)
	}
	if calls != 0 {
		t.Fatalf("offline mode invoked download %d times, want 0", calls)
	}

	// Online downloads pinned version once and finds it.
	env := Env{"SIGOROOT": sigoRoot, "GOMODCACHE": modCache, "GOWORK": "off"}
	roots := locateModuleRoots("", env, BoardModule, "SIGO_BOARD_DIR_TEST_UNSET")
	if len(roots) != 1 || roots[0] != downloadedDir {
		t.Fatalf("online locateModuleRoots = %v, want [%s]", roots, downloadedDir)
	}
	if calls != 1 {
		t.Fatalf("download called %d times, want 1", calls)
	}
}

func TestCheckModuleCompatibility(t *testing.T) {
	sigoRoot := t.TempDir()
	writeFile(t, filepath.Join(sigoRoot, "examples", "go.mod"), `module pkg.si-go.dev/sigo/examples
require (
	pkg.si-go.dev/chip v0.1.0
	pkg.si-go.dev/board v0.1.0
)
`)
	modCache := t.TempDir()

	// chip v0.1.5 declares minSigoc: v0.2.0 in sigo.yaml.
	chipDir := modCacheDirForVersion(modCache, ChipModule, "v0.1.5")
	writeFile(t, filepath.Join(chipDir, "go.mod"), "module pkg.si-go.dev/chip\n")
	writeFile(t, filepath.Join(chipDir, "sigo.yaml"), "minSigoc: v0.2.0\n")

	// board v0.2.0 has no sigo.yaml but is on a newer minor series than sigoc v0.1.0.
	boardDir := modCacheDirForVersion(modCache, BoardModule, "v0.2.0")
	writeFile(t, filepath.Join(boardDir, "go.mod"), "module pkg.si-go.dev/board\n")

	projDir := t.TempDir()
	writeFile(t, filepath.Join(projDir, "go.mod"), `module example.com/app
require (
	pkg.si-go.dev/chip v0.1.5
	pkg.si-go.dev/board v0.2.0
)
`)

	env := Env{"SIGOROOT": sigoRoot, "GOMODCACHE": modCache, "GOWORK": "off"}

	// Dev / pseudo-version sigoc builds skip compatibility warnings.
	if ws := checkModuleCompatibilityWithVersion(projDir, env, "dev"); len(ws) != 0 {
		t.Errorf("dev build got warnings: %+v", ws)
	}
	if ws := checkModuleCompatibilityWithVersion(projDir, env, "v0.0.0-20261226015406-fb0050c00000"); len(ws) != 0 {
		t.Errorf("pseudo-version build got warnings: %+v", ws)
	}

	// Release sigoc v0.1.0 should warn on both chip (minSigoc) and board (newer minor).
	ws := checkModuleCompatibilityWithVersion(projDir, env, "v0.1.0")
	if len(ws) != 2 {
		t.Fatalf("v0.1.0 got %d warnings, want 2: %+v", len(ws), ws)
	}
	if ws[0].Module != ChipModule || ws[0].MinSigoc != "v0.2.0" || ws[0].RecommendedVer != "v0.1.0" {
		t.Errorf("chip warning = %+v", ws[0])
	}
	if ws[1].Module != BoardModule || ws[1].RecommendedVer != "v0.1.0" {
		t.Errorf("board warning = %+v", ws[1])
	}

	// Release sigoc v0.2.0 satisfies both.
	if ws := checkModuleCompatibilityWithVersion(projDir, env, "v0.2.0"); len(ws) != 0 {
		t.Errorf("v0.2.0 got unexpected warnings: %+v", ws)
	}
}
