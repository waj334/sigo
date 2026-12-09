package tui

import (
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// pkgRow is one row of the packages pane: "." (the folder being browsed),
// ".." (its parent), a subfolder, or, while filtering, a package anywhere in
// the workspace.
type pkgRow struct {
	name string       // text shown
	dir  string       // absolute directory the row refers to
	pkg  *PackageItem // non-nil when dir is a buildable main package
}

// inspectDir returns the package in dir, or nil if it holds no main package
// (or target.yaml) inside a Go module. Results are cached per directory.
func (m *dashboardModel) inspectDir(dir string) *PackageItem {
	if item, ok := m.pkgCache[dir]; ok {
		return item
	}
	var found *PackageItem
	if modRoot := findModuleRoot(dir); modRoot != "" {
		wsRoot := m.workspaceRoot
		if rel, err := filepath.Rel(wsRoot, dir); wsRoot == "" || err != nil || strings.HasPrefix(rel, "..") {
			wsRoot = modRoot
		}
		if item, ok := inspectCandidatePackageDir(token.NewFileSet(), wsRoot, modRoot, dir); ok {
			found = &item
		}
	}
	m.pkgCache[dir] = found
	return found
}

// findModuleRoot returns the nearest directory at or above dir with a
// go.mod, or "".
func findModuleRoot(dir string) string {
	for {
		if info, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil && !info.IsDir() {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

// loadWorkspaceFor discovers the packages of the module or workspace that
// contains dir, for filtering, unless they are already loaded. Outside any
// module there is nothing to discover, and walking an arbitrary directory
// tree (such as a home directory) would be slow.
func (m *dashboardModel) loadWorkspaceFor(dir string) {
	wsRoot, _ := resolveWorkspaceRoots(dir)
	if wsRoot == m.workspaceRoot && m.workspaceLoaded {
		return
	}
	_, errMod := os.Stat(filepath.Join(wsRoot, "go.mod"))
	_, errWork := os.Stat(filepath.Join(wsRoot, "go.work"))
	if errMod != nil && errWork != nil {
		return
	}
	m.workspaceRoot, m.packages = DiscoverWorkspacePackages(dir)
	m.workspaceLoaded = true
	m.pkgCache = map[string]*PackageItem{}
}

// rebuildPackageRows lists the rows of the packages pane: every package
// matching the filter while filtering, and otherwise ".", ".." and the
// subfolders of the folder being browsed.
func (m *dashboardModel) rebuildPackageRows() {
	m.pkgRows = m.pkgRows[:0]
	if q := strings.ToLower(strings.TrimSpace(m.pkgFilter)); q != "" {
		for i := range m.packages {
			p := &m.packages[i]
			if strings.Contains(strings.ToLower(p.Label), q) || strings.Contains(strings.ToLower(p.InferredCPU), q) {
				m.pkgRows = append(m.pkgRows, pkgRow{name: p.Label, dir: p.Dir, pkg: p})
			}
		}
	} else {
		m.pkgRows = append(m.pkgRows, pkgRow{name: ".", dir: m.pkgDir, pkg: m.inspectDir(m.pkgDir)})
		if parent := filepath.Dir(m.pkgDir); parent != m.pkgDir {
			m.pkgRows = append(m.pkgRows, pkgRow{name: "..", dir: parent})
		}
		var subdirs []pkgRow
		entries, _ := os.ReadDir(m.pkgDir)
		for _, e := range entries {
			name := e.Name()
			if strings.HasPrefix(name, ".") {
				continue
			}
			dir := filepath.Join(m.pkgDir, name)
			if !e.IsDir() {
				// Follow symbolic links to directories.
				if e.Type()&os.ModeSymlink == 0 {
					continue
				}
				if info, err := os.Stat(dir); err != nil || !info.IsDir() {
					continue
				}
			}
			subdirs = append(subdirs, pkgRow{name: name, dir: dir, pkg: m.inspectDir(dir)})
		}
		sort.Slice(subdirs, func(i, j int) bool { return subdirs[i].name < subdirs[j].name })
		m.pkgRows = append(m.pkgRows, subdirs...)
	}
	if m.pkgCursor >= len(m.pkgRows) {
		m.pkgCursor = max(0, len(m.pkgRows)-1)
	}
}

// browsePackages shows folder dir. The cursor goes on the row for cursorOn
// when given, else on the first package (which is "." when dir is one), else
// on ".".
func (m *dashboardModel) browsePackages(dir, cursorOn string) {
	m.pkgDir = dir
	m.loadWorkspaceFor(dir)
	m.rebuildPackageRows()
	m.pkgCursor = 0
	for i, r := range m.pkgRows {
		if cursorOn != "" {
			if r.dir == cursorOn && r.name != "." {
				m.pkgCursor = i
				break
			}
		} else if r.pkg != nil {
			m.pkgCursor = i
			break
		}
	}
	m.applySelectedPackageDefaults()
}

// openPackageRow browses into the folder under the cursor. While filtering
// it browses to the folder of the matched package, clearing the filter.
func (m *dashboardModel) openPackageRow() {
	if m.pkgCursor >= len(m.pkgRows) {
		return
	}
	row := m.pkgRows[m.pkgCursor]
	switch {
	case m.pkgFilter != "":
		m.pkgFilter = ""
		m.browsePackages(filepath.Dir(row.dir), row.dir)
	case row.name == "..":
		m.browsePackages(row.dir, m.pkgDir)
	case row.name == ".":
		// Re-read the folder.
		m.pkgCache = map[string]*PackageItem{}
		m.browsePackages(m.pkgDir, "")
	default:
		m.browsePackages(row.dir, "")
	}
}

// closePackageFolder browses to the parent folder with the cursor on the
// folder just left.
func (m *dashboardModel) closePackageFolder() {
	if m.pkgFilter != "" {
		return
	}
	if parent := filepath.Dir(m.pkgDir); parent != m.pkgDir {
		m.browsePackages(parent, m.pkgDir)
	}
}

// displayPath abbreviates the home directory in dir as "~".
func displayPath(dir string) string {
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		if dir == home {
			return "~"
		}
		if rest, ok := strings.CutPrefix(dir, home+string(filepath.Separator)); ok {
			return "~" + string(filepath.Separator) + rest
		}
	}
	return dir
}

// startPackageDir is the folder browsing starts in: startDir, or its
// examples/ folder when startDir is the SiGo compiler repository.
func startPackageDir(startDir string) string {
	dir, err := filepath.Abs(startDir)
	if err != nil {
		dir = filepath.Clean(startDir)
	}
	if isSigoCompilerRoot(dir) {
		if info, err := os.Stat(filepath.Join(dir, "examples")); err == nil && info.IsDir() {
			return filepath.Join(dir, "examples")
		}
	}
	return dir
}
