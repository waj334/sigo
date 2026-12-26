package builder

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"golang.org/x/mod/modfile"
	"golang.org/x/mod/module"
	"golang.org/x/mod/semver"
	"gopkg.in/yaml.v3"

	"pkg.si-go.dev/sigo/internal/version"
)

const (
	ChipModule    = "pkg.si-go.dev/chip"
	DriversModule = "pkg.si-go.dev/drivers"
)

// EcosystemModules are the Go modules whose compatible versions are pinned
// alongside each sigoc build in SIGOROOT/examples/go.mod.
var EcosystemModules = []string{
	ChipModule,
	BoardModule,
	DriversModule,
}

// moduleDownloadCache memoizes automatic `go mod download` attempts within a
// single sigoc process so repeated DiscoverTargets/DiscoverBoards calls do not
// invoke `go` more than once per module@version.
var moduleDownloadCache struct {
	mu   sync.Mutex
	dirs map[string]string
}

// RecommendedModules returns the compatible versions of SiGo's ecosystem
// modules (pkg.si-go.dev/chip, pkg.si-go.dev/board, pkg.si-go.dev/drivers)
// pinned in SIGOROOT/examples/go.mod.
func RecommendedModules(env Env) map[string]string {
	sigoRoot := env.Value("SIGOROOT")
	if sigoRoot == "" {
		return nil
	}
	return readRecommendedModulesFromFile(filepath.Join(sigoRoot, "examples", "go.mod"))
}

func readRecommendedModulesFromFile(goModPath string) map[string]string {
	raw, err := os.ReadFile(goModPath)
	if err != nil {
		return nil
	}
	f, err := modfile.Parse(goModPath, raw, nil)
	if err != nil {
		return nil
	}
	want := make(map[string]bool, len(EcosystemModules))
	for _, m := range EcosystemModules {
		want[m] = true
	}
	out := make(map[string]string, len(EcosystemModules))
	for _, req := range f.Require {
		if want[req.Mod.Path] && req.Mod.Version != "" {
			out[req.Mod.Path] = req.Mod.Version
		}
	}
	for _, rep := range f.Replace {
		if want[rep.Old.Path] && rep.New.Version != "" {
			out[rep.Old.Path] = rep.New.Version
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// readRequiredModuleVersion returns the version of modPath required (or
// version-replaced) by go.mod in goModDir, or "" if absent or replaced with a
// local filesystem path.
func readRequiredModuleVersion(goModDir, modPath string) string {
	if goModDir == "" {
		return ""
	}
	goModPath := filepath.Join(goModDir, "go.mod")
	raw, err := os.ReadFile(goModPath)
	if err != nil {
		return ""
	}
	f, err := modfile.Parse(goModPath, raw, nil)
	if err != nil {
		return ""
	}
	for _, rep := range f.Replace {
		if rep.Old.Path == modPath {
			// Local path replacement (empty New.Version) is handled by readReplacedDirs.
			return rep.New.Version
		}
	}
	for _, req := range f.Require {
		if req.Mod.Path == modPath {
			return req.Mod.Version
		}
	}
	return ""
}

func modCacheDirForVersion(modCache, modPath, ver string) string {
	if modCache == "" || modPath == "" || ver == "" {
		return ""
	}
	escapedPath, err := module.EscapePath(modPath)
	if err != nil {
		escapedPath = modPath
	}
	escapedVer, err := module.EscapeVersion(ver)
	if err != nil {
		escapedVer = ver
	}
	return filepath.Join(modCache, filepath.FromSlash(escapedPath)+"@"+escapedVer)
}

func isOffline(env Env) bool {
	for _, v := range []string{env.Value("SIGO_OFFLINE"), os.Getenv("SIGO_OFFLINE")} {
		switch strings.ToLower(strings.TrimSpace(v)) {
		case "1", "true", "yes", "on":
			return true
		}
	}
	return false
}

// downloadModuleFn is replaceable in unit tests.
var downloadModuleFn = downloadModuleWithGo

func downloadModule(env Env, modPath, ver string) string {
	if modPath == "" || ver == "" || isOffline(env) {
		return ""
	}
	key := env.Value("GOMODCACHE") + "\x00" + modPath + "@" + ver
	moduleDownloadCache.mu.Lock()
	if moduleDownloadCache.dirs == nil {
		moduleDownloadCache.dirs = map[string]string{}
	}
	if dir, ok := moduleDownloadCache.dirs[key]; ok {
		moduleDownloadCache.mu.Unlock()
		return dir
	}
	moduleDownloadCache.mu.Unlock()

	dir := downloadModuleFn(env, modPath, ver)

	moduleDownloadCache.mu.Lock()
	moduleDownloadCache.dirs[key] = dir
	moduleDownloadCache.mu.Unlock()
	return dir
}

func downloadModuleWithGo(env Env, modPath, ver string) string {
	goExe := "go"
	if runtime.GOOS == "windows" {
		goExe = "go.exe"
	}
	if goRoot := env.Value("GOROOT"); goRoot != "" {
		cand := filepath.Join(goRoot, "bin", goExe)
		if info, err := os.Stat(cand); err == nil && !info.IsDir() {
			goExe = cand
		}
	}
	tmpDir, err := os.MkdirTemp("", "sigo-mod-download-*")
	if err != nil {
		return ""
	}
	defer os.RemoveAll(tmpDir)

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, goExe, "mod", "download", "-json", modPath+"@"+ver)
	cmd.Dir = tmpDir
	cmdEnv := append([]string{}, os.Environ()...)
	cmdEnv = append(cmdEnv, "GOWORK=off")
	if mc := env.Value("GOMODCACHE"); mc != "" {
		cmdEnv = append(cmdEnv, "GOMODCACHE="+mc)
	}
	if gp := env.Value("GOPROXY"); gp != "" {
		cmdEnv = append(cmdEnv, "GOPROXY="+gp)
	}
	cmd.Env = cmdEnv

	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	var resp struct {
		Dir   string `json:"Dir"`
		Error string `json:"Error"`
	}
	if err := json.Unmarshal(out, &resp); err != nil || resp.Error != "" || resp.Dir == "" {
		return ""
	}
	return resp.Dir
}

// ModuleMetadata is optional compatibility metadata stored in sigo.yaml at the
// root of a SiGo ecosystem module (chip, board, drivers).
type ModuleMetadata struct {
	MinSigoc string `yaml:"minSigoc"`
}

// ModuleCompatibilityWarning describes a version mismatch between the installed
// sigoc binary and a SiGo ecosystem module used by a project.
type ModuleCompatibilityWarning struct {
	Module         string
	ModuleVersion  string
	MinSigoc       string
	RecommendedVer string
	Message        string
}

// CheckModuleCompatibility checks whether the SiGo ecosystem modules resolved
// for moduleDir declare a newer minimum sigoc version (via sigo.yaml's
// minSigoc) or newer semver minor series than the running sigoc binary.
//
// Development builds ("dev" or v0.0.0-* pseudo-versions) are not checked so
// local compiler work is never blocked.
func CheckModuleCompatibility(moduleDir string, env Env) []ModuleCompatibilityWarning {
	return checkModuleCompatibilityWithVersion(moduleDir, env, version.Resolve().Version)
}

func checkModuleCompatibilityWithVersion(moduleDir string, env Env, sigocVer string) []ModuleCompatibilityWarning {
	sigocVer = normalizeSemver(sigocVer)
	if !isReleaseSemver(sigocVer) {
		return nil
	}

	recommended := RecommendedModules(env)
	envVars := map[string]string{
		ChipModule:    "SIGO_CHIP_DIR",
		BoardModule:   "SIGO_BOARD_DIR",
		DriversModule: "SIGO_DRIVERS_DIR",
	}

	var warnings []ModuleCompatibilityWarning
	for _, mod := range EcosystemModules {
		reqVer := readRequiredModuleVersion(moduleDir, mod)
		if reqVer == "" {
			continue
		}

		// Locate the module's directory without triggering network downloads.
		offlineEnv := make(Env, len(env)+1)
		for k, v := range env {
			offlineEnv[k] = v
		}
		offlineEnv["SIGO_OFFLINE"] = "1"
		roots := locateModuleRoots(moduleDir, offlineEnv, mod, envVars[mod])

		var minSigoc string
		for _, root := range roots {
			if readModuleName(root) != mod {
				continue
			}
			if meta, ok := readModuleMetadata(root); ok && meta.MinSigoc != "" {
				minSigoc = normalizeSemver(meta.MinSigoc)
			}
			break
		}

		recVer := recommended[mod]
		if minSigoc != "" && semver.IsValid(minSigoc) && semver.Compare(sigocVer, minSigoc) < 0 {
			hint := "upgrade sigoc"
			if recVer != "" {
				hint = fmt.Sprintf("upgrade sigoc or run 'go get %s@%s'", mod, recVer)
			}
			warnings = append(warnings, ModuleCompatibilityWarning{
				Module:         mod,
				ModuleVersion:  reqVer,
				MinSigoc:       minSigoc,
				RecommendedVer: recVer,
				Message: fmt.Sprintf(
					"module %s (%s) requires sigoc >= %s, but this is sigoc %s (%s)",
					mod, reqVer, minSigoc, sigocVer, hint,
				),
			})
			continue
		}

		// If both sigoc and the module are tagged releases, warn if the module
		// is on a newer major/minor series than sigoc.
		modNorm := normalizeSemver(reqVer)
		if isReleaseSemver(modNorm) && semver.Compare(semver.MajorMinor(modNorm), semver.MajorMinor(sigocVer)) > 0 {
			hint := "upgrade sigoc"
			if recVer != "" {
				hint = fmt.Sprintf("upgrade sigoc or run 'go get %s@%s'", mod, recVer)
			}
			warnings = append(warnings, ModuleCompatibilityWarning{
				Module:         mod,
				ModuleVersion:  reqVer,
				RecommendedVer: recVer,
				Message: fmt.Sprintf(
					"module %s (%s) targets a newer SiGo release series than sigoc %s (%s)",
					mod, reqVer, sigocVer, hint,
				),
			})
		}
	}
	return warnings
}

func readModuleMetadata(root string) (ModuleMetadata, bool) {
	raw, err := os.ReadFile(filepath.Join(root, "sigo.yaml"))
	if err != nil {
		return ModuleMetadata{}, false
	}
	var meta ModuleMetadata
	if err := yaml.Unmarshal(raw, &meta); err != nil {
		return ModuleMetadata{}, false
	}
	return meta, true
}

func normalizeSemver(v string) string {
	v = strings.TrimSpace(v)
	if v == "" {
		return ""
	}
	if !strings.HasPrefix(v, "v") && v[0] >= '0' && v[0] <= '9' {
		v = "v" + v
	}
	return v
}

func isReleaseSemver(v string) bool {
	if !semver.IsValid(v) {
		return false
	}
	// Pseudo-versions like v0.0.0-20261226... are dev builds, not tagged releases.
	if strings.HasPrefix(v, "v0.0.0-") {
		return false
	}
	return true
}
