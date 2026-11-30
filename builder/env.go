package builder

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"

	"pkg.si-go.dev/sigo/internal/goroot"
)

type Env map[string]string

func Environment() (Env, error) {
	compilerPath, err := os.Executable()
	if err != nil {
		return nil, err
	}
	if resolved, rErr := filepath.EvalSymlinks(compilerPath); rErr == nil {
		compilerPath = resolved
	}

	// The default root is one directory above bin/sigoc; fall back to
	// goroot.FindSigoRoot() when invoked from a test binary or custom path.
	sigoRoot, err := filepath.Abs(filepath.Join(filepath.Dir(compilerPath), ".."))
	if err != nil {
		return nil, err
	}
	if _, statErr := os.Stat(filepath.Join(sigoRoot, "src", "index.yaml")); statErr != nil {
		if found, fErr := goroot.FindSigoRoot(); fErr == nil {
			sigoRoot = found
		}
	}

	// Query GOROOT, GOPROXY, and GOMODCACHE from the host Go toolchain in one call.
	goRoot, goProxy, goModCache, err := queryGoEnv()
	if err != nil {
		return nil, err
	}

	cwd, err := os.Getwd()
	if err != nil {
		return nil, err
	}

	// Get the user cache directory
	cacheDir, err := os.UserCacheDir()
	if err != nil {
		// Use the temporary directory of the current operating system.
		cacheDir = os.TempDir()
	}

	return map[string]string{
		"SIGOROOT":  getenv("SIGOROOT", sigoRoot),
		"SIGOPATH":  getenv("SIGOPATH", getenv("GOPATH", cwd)),
		"SIGOCACHE": getenv("SIGOCACHE", getenv("GOCACHE", filepath.Join(cacheDir, "go-build"))),

		"GOROOT":     getenv("GOROOT", goRoot),
		"GOPROXY":    getenv("GOPROXY", goProxy),
		"GOMODCACHE": getenv("GOMODCACHE", goModCache),
		"GOCACHE":    getenv("SIGOCACHE", getenv("GOCACHE", filepath.Join(cacheDir, "go-build"))),
		"GOTMPDIR":   getenv("SIGOTMPDIR", filepath.Join(cacheDir, "sigo")),
		"PATH":       os.Getenv("PATH"),
		"CC":         getenv("CC", ""),
		"LD":         getenv("LD", ""),
		"OBJCOPY":    getenv("OBJCOPY", ""),
	}, nil
}

func (e Env) Print() {
	keys := make([]string, 0, len(e))
	for k := range e {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		fmt.Printf("%s=%s\n", k, e[k])
	}
}

func (e Env) Value(key string) string {
	if v, ok := e[key]; ok {
		return v
	}
	return ""
}

func (e Env) List() []string {
	keys := make([]string, 0, len(e))
	for k := range e {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	result := make([]string, 0, len(keys))
	for _, key := range keys {
		result = append(result, fmt.Sprintf("%s=%s", key, e[key]))
	}
	return result
}

func getenv(key, _default string) (value string) {
	value = os.Getenv(key)
	if len(value) == 0 {
		value = _default
	}
	return value
}

func queryGoEnv() (goRoot, goProxy, goModCache string, err error) {
	// If all three are already provided in the environment, avoid spawning `go env`.
	envGoRoot := os.Getenv("GOROOT")
	envGoProxy := os.Getenv("GOPROXY")
	envGoModCache := os.Getenv("GOMODCACHE")
	if envGoRoot != "" && envGoProxy != "" && envGoModCache != "" {
		return envGoRoot, envGoProxy, envGoModCache, nil
	}

	cmd := exec.Command("go", "env", "GOROOT", "GOPROXY", "GOMODCACHE")
	output, runErr := cmd.Output()
	if runErr != nil {
		if envGoRoot != "" {
			return envGoRoot, envGoProxy, envGoModCache, nil
		}
		return "", "", "", fmt.Errorf("go toolchain not found in PATH (install Go 1.21+ or set GOROOT): %w", runErr)
	}
	lines := strings.Split(strings.ReplaceAll(strings.TrimRight(string(output), "\r\n"), "\r\n", "\n"), "\n")
	if len(lines) > 0 {
		goRoot = strings.TrimSpace(lines[0])
	}
	if len(lines) > 1 {
		goProxy = strings.TrimSpace(lines[1])
	}
	if len(lines) > 2 {
		goModCache = strings.TrimSpace(lines[2])
	}
	return goRoot, goProxy, goModCache, nil
}
