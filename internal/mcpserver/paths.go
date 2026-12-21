package mcpserver

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// project confines the paths agents pass to the project directory.
type project struct {
	// root is absolute, with symbolic links resolved.
	root string
}

func newProject(dir string) (*project, error) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	real, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return nil, fmt.Errorf("project directory: %w", err)
	}
	info, err := os.Stat(real)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("project %s is not a directory", dir)
	}
	return &project{root: real}, nil
}

// dir resolves a directory argument, relative to the project root, and
// checks that it is in the project.
func (p *project) dir(arg string) (string, error) {
	if arg == "" {
		return p.root, nil
	}
	path, err := p.resolve(p.root, arg)
	if err != nil {
		return "", err
	}
	info, err := os.Stat(path)
	if err != nil {
		return "", fmt.Errorf("dir %q: %w", arg, err)
	}
	if !info.IsDir() {
		return "", fmt.Errorf("dir %q is not a directory", arg)
	}
	return path, nil
}

// file checks a file argument (target.yaml, image, ELF), relative to dir,
// and returns it as given, for sigoc to resolve in dir.
func (p *project) file(dir, arg string) (string, error) {
	if arg == "" {
		return "", nil
	}
	if _, err := p.resolve(dir, arg); err != nil {
		return "", err
	}
	return arg, nil
}

// pkg checks a package argument: a directory relative to dir, or a pattern
// such as ./... that stays in the project.
func (p *project) pkg(dir, arg string) (string, error) {
	base := strings.TrimSuffix(strings.TrimSuffix(arg, "..."), "/")
	if base == "" || base == "." {
		return arg, nil
	}
	if strings.HasPrefix(arg, "-") {
		return "", fmt.Errorf("package %q: not a package path", arg)
	}
	if _, err := p.resolve(dir, base); err != nil {
		return "", err
	}
	return arg, nil
}

// resolve makes arg absolute against base and checks that it, with
// symbolic links resolved as far as it exists, is inside the project.
func (p *project) resolve(base, arg string) (string, error) {
	if strings.HasPrefix(arg, "-") {
		return "", fmt.Errorf("%q: paths may not start with '-'", arg)
	}
	path := arg
	if !filepath.IsAbs(path) {
		path = filepath.Join(base, path)
	}
	path = filepath.Clean(path)
	real := path
	// Resolve the longest existing prefix: the file may not exist yet.
	for probe, rest := path, ""; ; {
		if r, err := filepath.EvalSymlinks(probe); err == nil {
			real = filepath.Join(r, rest)
			break
		}
		parent := filepath.Dir(probe)
		if parent == probe {
			break
		}
		rest = filepath.Join(filepath.Base(probe), rest)
		probe = parent
	}
	rel, err := filepath.Rel(p.root, real)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%q is outside the project %s", arg, p.root)
	}
	return path, nil
}
