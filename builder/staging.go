package builder

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"pkg.si-go.dev/sigo/internal/goroot"
	"pkg.si-go.dev/sigo/internal/version"
)

func StageGoRoot(stageDir string, env Env) error {
	return goroot.Stage(stageDir, env.Value("SIGOROOT"), env.Value("GOROOT"))
}

// sigoCacheRoot returns the persistent cache root directory for SiGo build
// artifacts ($SIGOCACHE, else os.UserCacheDir()/sigo, else TempDir/sigo-cache).
func sigoCacheRoot(env Env) string {
	if env != nil {
		if dir := strings.TrimSpace(env.Value("SIGOCACHE")); dir != "" {
			return dir
		}
	}
	if dir := strings.TrimSpace(os.Getenv("SIGOCACHE")); dir != "" {
		return dir
	}
	if dir, err := os.UserCacheDir(); err == nil && dir != "" {
		return filepath.Join(dir, "sigo")
	}
	return filepath.Join(os.TempDir(), "sigo-cache")
}

// cacheDisabled reports whether persistent build caches are disabled for this build.
func cacheDisabled(options BuildOptions) bool {
	if options.NoCache {
		return true
	}
	if options.Environment != nil && strings.TrimSpace(options.Environment.Value("SIGO_NO_CACHE")) != "" {
		return true
	}
	return strings.TrimSpace(os.Getenv("SIGO_NO_CACHE")) != ""
}

var (
	persistentGoRootMu       sync.Mutex
	persistentGoRootVerified = map[string]bool{}
)

// EnsurePersistentGoRoot returns a stable, stamped staged GOROOT directory
// under $SIGOCACHE/goroot-v1/<key> so repeated `go/packages` loads share a
// constant GOROOT path and hit Go's GOCACHE across invocations.
func EnsurePersistentGoRoot(env Env) (string, error) {
	sigoRoot := filepath.Clean(env.Value("SIGOROOT"))
	origGoRoot := filepath.Clean(env.Value("GOROOT"))
	if sigoRoot == "" || sigoRoot == "." || origGoRoot == "" || origGoRoot == "." {
		return "", fmt.Errorf("goroot: missing SIGOROOT (%q) or GOROOT (%q)", sigoRoot, origGoRoot)
	}

	ver := version.Short()
	h := sha256.New()
	_, _ = h.Write([]byte("goroot-v1\x00"))
	_, _ = h.Write([]byte(sigoRoot))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(origGoRoot))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(ver))
	key := hex.EncodeToString(h.Sum(nil))[:16]

	parentDir := filepath.Join(sigoCacheRoot(env), "goroot-v1")
	stageDir := filepath.Join(parentDir, key)

	// Fast in-process path: avoid re-walking SIGOROOT/src on repeated builds in
	// the same process once stamped and verified.
	persistentGoRootMu.Lock()
	alreadyOK := persistentGoRootVerified[stageDir]
	persistentGoRootMu.Unlock()
	if alreadyOK {
		if _, err := os.Stat(filepath.Join(stageDir, goroot.StampFile)); err == nil {
			return stageDir, nil
		}
	}

	// Fast path for batch runners (e.g. QEMURunner) where SIGOROOT/src and
	// GOROOT/src do not change during a run: validate the stamp header
	// lock-free instead of serializing concurrent workers on the global flock
	// and walking the source trees on every subprocess.
	if env.Value("SIGO_ASSUME_GOROOT_FRESH") == "1" || os.Getenv("SIGO_ASSUME_GOROOT_FRESH") == "1" {
		if st, rErr := goroot.ReadStamp(stageDir); rErr == nil &&
			st.Sigoc == ver &&
			st.SigoRoot == sigoRoot &&
			st.GoRoot == origGoRoot {
			persistentGoRootMu.Lock()
			persistentGoRootVerified[stageDir] = true
			persistentGoRootMu.Unlock()
			return stageDir, nil
		}
	}

	if err := os.MkdirAll(parentDir, 0o755); err != nil {
		return "", err
	}

	// Coordinate across concurrent sigoc processes (e.g. parallel test runners).
	lockPath := stageDir + ".lock"
	lockFile, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return "", err
	}
	defer lockFile.Close()
	if err := acquireFileLock(lockFile); err != nil {
		return "", err
	}
	defer releaseFileLock(lockFile)

	status, _, checkErr := goroot.CheckStamp(stageDir, sigoRoot, origGoRoot, ver)
	if checkErr == nil && status == goroot.StatusOK {
		persistentGoRootMu.Lock()
		persistentGoRootVerified[stageDir] = true
		persistentGoRootMu.Unlock()
		return stageDir, nil
	}

	tmpDir := fmt.Sprintf("%s.tmp-%d", stageDir, os.Getpid())
	_ = os.RemoveAll(tmpDir)
	defer os.RemoveAll(tmpDir)

	if _, err := goroot.StageStamped(tmpDir, sigoRoot, origGoRoot, ver); err != nil {
		return "", err
	}
	if err := os.RemoveAll(stageDir); err != nil {
		return "", err
	}
	if err := os.Rename(tmpDir, stageDir); err != nil {
		return "", err
	}

	persistentGoRootMu.Lock()
	persistentGoRootVerified[stageDir] = true
	persistentGoRootMu.Unlock()
	return stageDir, nil
}
