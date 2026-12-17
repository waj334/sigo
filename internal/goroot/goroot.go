package goroot

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"
)

// Index describes the subset of the host Go standard library included when
// staging a SiGo GOROOT.
type Index struct {
	Include []string `yaml:"include"`
	Exclude []string `yaml:"exclude"`
}

// LoadIndex reads and parses <sigoRoot>/src/index.yaml.
func LoadIndex(sigoRoot string) (Index, error) {
	b, err := os.ReadFile(filepath.Join(sigoRoot, "src", "index.yaml"))
	if err != nil {
		return Index{}, err
	}
	var idx Index
	if err := yaml.Unmarshal(b, &idx); err != nil {
		return Index{}, err
	}
	return idx, nil
}

// Stage populates stageDir with a merged GOROOT combining SiGo's standard
// library (<sigoRoot>/src) with the subset of the host Go standard library
// (<goRoot>/src) listed in <sigoRoot>/src/index.yaml. Entries are symlinks
// where the host allows them, else hardlinks or copies (files) and junctions
// (directories), as on Windows without Developer Mode.
func Stage(stageDir, sigoRoot, goRoot string) error {
	_, err := stage(stageDir, sigoRoot, goRoot)
	return err
}

// stage is Stage, also returning the weakest link mode it used.
func stage(stageDir, sigoRoot, goRoot string) (string, error) {
	if sigoRoot == "" {
		return "", errors.New("goroot: empty sigoRoot")
	}
	if goRoot == "" {
		return "", errors.New("goroot: empty goRoot")
	}
	l := &linker{}

	// Symlink the "pkg" and "bin" directories plus go.env and VERSION from
	// GOROOT into the staging directory when present.
	for _, entry := range []struct {
		name     string
		required bool
		dir      bool
	}{
		{name: "pkg", required: true, dir: true},
		{name: "bin", required: false, dir: true},
		{name: "go.env", required: false},
		{name: "VERSION", required: false},
	} {
		srcEntry := filepath.Join(goRoot, entry.name)
		if !entry.required {
			if _, err := os.Stat(srcEntry); err != nil {
				continue
			}
		}
		dstEntry := filepath.Join(stageDir, entry.name)
		link := l.file
		if entry.dir {
			link = l.dir
		}
		if err := link(srcEntry, dstEntry); err != nil && !errors.Is(err, os.ErrExist) {
			return "", err
		}
	}

	// Ensure the SiGo stdlib directory exists.
	sigoStlPath := filepath.Join(sigoRoot, "src")
	if err := os.MkdirAll(sigoStlPath, os.ModePerm); err != nil {
		return "", err
	}

	// Symlink the SiGo standard library into the staged directory.
	var walkErr error
	_ = filepath.WalkDir(sigoStlPath, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			walkErr = err
			return err
		}
		relPath, _ := filepath.Rel(sigoStlPath, path)
		stagedPath := filepath.Join(stageDir, "src", relPath)
		if d.IsDir() {
			if err := os.MkdirAll(stagedPath, os.ModePerm); err != nil {
				walkErr = err
				return err
			}
		} else {
			if err := l.file(path, stagedPath); err != nil {
				walkErr = err
				return err
			}
		}
		return nil
	})
	if walkErr != nil {
		return "", walkErr
	}

	// Read the index.yaml filter from <sigoRoot>/src/index.yaml.
	filter, err := LoadIndex(sigoRoot)
	if err != nil {
		return "", err
	}

	// Symlink the included subset of the host Go standard library where SiGo
	// does not already provide an override file.
	goStlPath := filepath.Join(goRoot, "src")
	_ = filepath.WalkDir(goStlPath, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			walkErr = err
			return err
		}
		relPath, _ := filepath.Rel(goStlPath, path)
		stagedPath := filepath.Join(stageDir, "src", relPath)
		if d.IsDir() {
			if relPath == "." {
				return nil
			}
			if slices.Contains(filter.Include, filepath.ToSlash(relPath)) {
				if _, err := os.Stat(stagedPath); errors.Is(err, os.ErrNotExist) {
					if err := os.MkdirAll(stagedPath, os.ModePerm); err != nil {
						walkErr = err
						return err
					}
				}
			}
		} else {
			if slices.Contains(filter.Include, filepath.ToSlash(filepath.Dir(relPath))) {
				if _, err := os.Stat(stagedPath); errors.Is(err, os.ErrNotExist) {
					if err := l.file(path, stagedPath); err != nil {
						walkErr = err
						return err
					}
				}
			}
		}
		return nil
	})
	return l.Mode(), walkErr
}

// ListStagedPackages returns the sorted import paths of all non-internal-only
// and internal Go packages present in a staged SiGo GOROOT's src directory
// (excluding "builtin", which is documentation-only).
func ListStagedPackages(stageDir string) ([]string, error) {
	srcDir := filepath.Join(stageDir, "src")
	seen := map[string]bool{}
	err := filepath.WalkDir(srcDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		name := d.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			return nil
		}
		dir := filepath.Dir(path)
		rel, err := filepath.Rel(srcDir, dir)
		if err != nil || rel == "." {
			return nil
		}
		pkgPath := filepath.ToSlash(rel)
		if pkgPath == "builtin" {
			return nil
		}
		seen[pkgPath] = true
		return nil
	})
	if err != nil {
		return nil, err
	}
	pkgs := make([]string, 0, len(seen))
	for p := range seen {
		pkgs = append(pkgs, p)
	}
	sort.Strings(pkgs)
	return pkgs, nil
}

// FindGoRoot resolves the host Go toolchain GOROOT.
func FindGoRoot() (string, error) {
	if env := strings.TrimSpace(os.Getenv("GOROOT")); env != "" {
		if _, err := os.Stat(filepath.Join(env, "src")); err == nil {
			return env, nil
		}
	}
	out, err := exec.Command("go", "env", "GOROOT").Output()
	if err != nil {
		return "", fmt.Errorf("goroot: failed to query `go env GOROOT`: %w", err)
	}
	goRoot := strings.TrimSpace(string(out))
	if goRoot == "" {
		return "", errors.New("goroot: `go env GOROOT` returned empty path")
	}
	return goRoot, nil
}

// FindSigoRoot locates the SiGo repository root directory containing
// src/index.yaml.
func FindSigoRoot() (string, error) {
	if env := strings.TrimSpace(os.Getenv("SIGOROOT")); env != "" {
		if hasSigoIndex(env) {
			return env, nil
		}
	}

	if cwd, err := os.Getwd(); err == nil {
		if root, ok := walkUpForSigoRoot(cwd); ok {
			return root, nil
		}
	}

	if exe, err := os.Executable(); err == nil {
		if resolved, rErr := filepath.EvalSymlinks(exe); rErr == nil {
			exe = resolved
		}
		if root, ok := walkUpForSigoRoot(filepath.Dir(exe)); ok {
			return root, nil
		}
	}

	return "", errors.New("goroot: could not locate SIGOROOT (missing src/index.yaml)")
}

func walkUpForSigoRoot(start string) (string, bool) {
	dir, err := filepath.Abs(start)
	if err != nil {
		return "", false
	}
	for {
		if hasSigoIndex(dir) {
			return dir, true
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", false
		}
		dir = parent
	}
}

func hasSigoIndex(dir string) bool {
	_, err := os.Stat(filepath.Join(dir, "src", "index.yaml"))
	return err == nil
}
