package builder

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"golang.org/x/mod/modfile"
	"golang.org/x/mod/module"
	"golang.org/x/tools/go/packages"

	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
)

// stagedModule is a module from the module cache that has cgo files.
type stagedModule struct {
	path   string // module path, as required by the build
	dir    string // its directory in the module cache
	staged string // its writable copy
}

// stageCgoModules copies every module-cache module among pkgs that has cgo
// files into a writable directory, and writes a go.work in workDir that
// replaces each with its copy.
//
// sigoc compiles cgo by overlaying the Go files of a package (see
// ssa.Program.scanCGoFiles), and the go command refuses overlays of files
// beneath GOMODCACHE, so a cgo package can only be built from a copy. The
// copies live in cacheDir, keyed by module version, so each is made once.
//
// It returns the go.work path to use as GOWORK ("" when no module needed a
// copy) and the copies, so callers can map paths back to the module cache.
func stageCgoModules(pkgs []*packages.Package, env Env, moduleDir, workDir, cacheDir string) (string, []stagedModule, error) {
	var mods []stagedModule
	seen := map[string]bool{}
	for _, pkg := range pkgs {
		if pkg.Module == nil || pkg.Dir == "" {
			continue
		}
		// A module replaced by a local directory is not in the module cache;
		// one replaced by another module version is.
		src := pkg.Module
		if src.Replace != nil {
			src = src.Replace
		}
		if src.Version == "" || src.Dir == "" || seen[pkg.Module.Path] {
			continue
		}
		if !dirHasCgo(pkg.Dir) {
			continue
		}
		seen[pkg.Module.Path] = true

		escaped, err := module.EscapePath(src.Path)
		if err != nil {
			return "", nil, err
		}
		mods = append(mods, stagedModule{
			path:   pkg.Module.Path,
			dir:    src.Dir,
			staged: filepath.Join(cacheDir, "sigo-cgo-modules", escaped+"@"+src.Version),
		})
	}
	if len(mods) == 0 {
		return "", nil, nil
	}
	sort.Slice(mods, func(i, j int) bool { return mods[i].path < mods[j].path })

	for _, m := range mods {
		if err := copyModule(m.dir, m.staged); err != nil {
			return "", nil, fmt.Errorf("copying %s for cgo: %w", m.path, err)
		}
	}

	work, err := cgoWorkFile(env, moduleDir, mods)
	if err != nil {
		return "", nil, err
	}
	gowork := filepath.Join(workDir, "go.work")
	if err := os.WriteFile(gowork, work, 0o644); err != nil {
		return "", nil, err
	}
	return gowork, mods, nil
}

// dirHasCgo reports whether any Go file in dir imports "C".
func dirHasCgo(dir string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	fset := token.NewFileSet()
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, e.Name()), nil, parser.ImportsOnly)
		if err != nil {
			continue
		}
		for _, imp := range f.Imports {
			if path, _ := strconv.Unquote(imp.Path.Value); path == "C" {
				return true
			}
		}
	}
	return false
}

// copyModule copies the module-cache directory src to dst unless dst already
// exists. Module-cache contents never change for a version, so an existing
// copy is complete: it is assembled in a temporary directory and renamed into
// place, which also lets concurrent builds race safely.
func copyModule(src, dst string) error {
	if _, err := os.Stat(dst); err == nil {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(filepath.Dir(dst), filepath.Base(dst)+".tmp-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	err = filepath.WalkDir(src, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(src, path)
		if err != nil {
			return err
		}
		target := filepath.Join(tmp, rel)
		if d.IsDir() {
			return os.MkdirAll(target, 0o755)
		}
		if !d.Type().IsRegular() {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		return os.WriteFile(target, data, 0o644)
	})
	if err != nil {
		return err
	}

	if err := os.Rename(tmp, dst); err != nil {
		// Another build put its copy in place first.
		if _, sErr := os.Stat(dst); sErr == nil {
			return nil
		}
		return err
	}
	return nil
}

// cgoWorkFile returns a go.work that keeps the active workspace (or, without
// one, uses moduleDir) and replaces each module in mods with its copy.
// Relative paths in an existing go.work are made absolute because the new
// file lives elsewhere.
func cgoWorkFile(env Env, moduleDir string, mods []stagedModule) ([]byte, error) {
	var work *modfile.WorkFile
	if existing := FindGoWorkFile(moduleDir, env); existing != "" {
		data, err := os.ReadFile(existing)
		if err != nil {
			return nil, err
		}
		work, err = modfile.ParseWork(existing, data, nil)
		if err != nil {
			return nil, err
		}
		base := filepath.Dir(existing)
		abs := func(p string) string {
			if filepath.IsAbs(p) {
				return p
			}
			return filepath.Join(base, filepath.FromSlash(p))
		}
		for _, use := range append([]*modfile.Use(nil), work.Use...) {
			if filepath.IsAbs(use.Path) {
				continue
			}
			if err := work.DropUse(use.Path); err != nil {
				return nil, err
			}
			if err := work.AddUse(abs(use.Path), use.ModulePath); err != nil {
				return nil, err
			}
		}
		for _, rep := range append([]*modfile.Replace(nil), work.Replace...) {
			if rep.New.Version == "" {
				if err := work.AddReplace(rep.Old.Path, rep.Old.Version, abs(rep.New.Path), ""); err != nil {
					return nil, err
				}
			}
		}
	} else {
		data, err := os.ReadFile(filepath.Join(moduleDir, "go.mod"))
		if err != nil {
			return nil, err
		}
		mod, err := modfile.ParseLax(filepath.Join(moduleDir, "go.mod"), data, nil)
		if err != nil {
			return nil, err
		}
		if mod.Go == nil {
			return nil, errors.New("go.mod has no go directive")
		}
		work = new(modfile.WorkFile)
		work.Syntax = new(modfile.FileSyntax)
		if err := work.AddGoStmt(mod.Go.Version); err != nil {
			return nil, err
		}
		if err := work.AddUse(moduleDir, ""); err != nil {
			return nil, err
		}
	}

	for _, m := range mods {
		if err := work.AddReplace(m.path, "", m.staged, ""); err != nil {
			return nil, err
		}
	}
	work.Cleanup()
	return modfile.Format(work.Syntax), nil
}
