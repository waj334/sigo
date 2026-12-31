package builder

import (
	"go/build/constraint"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"

	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/token"
)

// BoardModule is the module of SiGo's board support packages.
const BoardModule = "pkg.si-go.dev/board"

// BoardSummary describes a board support package: a directory holding a
// board.yaml beside the package's Go files.
type BoardSummary struct {
	// Package is the board package's import path.
	Package string `json:"package"`
	Name    string `json:"name"`
	Vendor  string `json:"vendor,omitempty"`
	// CPUs are the targets the board builds for, the usual one first.
	CPUs []string `json:"cpus"`
	// LED names the package's user LED, a pin; empty when it has none.
	LED string `json:"led,omitempty"`
	// PinPackage is the import path of the HAL pin package the board's
	// pins belong to.
	PinPackage string `json:"pinPackage,omitempty"`
	// Programmer is the usual way to flash the board; empty for the
	// target's default.
	Programmer string `json:"programmer,omitempty"`
	// USBSerialCPUs are the CPUs for which the package declares
	// ConfigureUSBSerial(rxBuf, txBuf []byte) error, starting its USB CDC
	// serial port USBSerial.
	USBSerialCPUs []string `json:"usbSerialCpus,omitempty"`
	Dir           string   `json:"dir"`
}

// boardFile is the format of board.yaml.
type boardFile struct {
	Name       string   `yaml:"name"`
	Vendor     string   `yaml:"vendor"`
	CPUs       []string `yaml:"cpus"`
	LED        string   `yaml:"led"`
	Programmer string   `yaml:"programmer"`
}

// DiscoverBoards lists the board packages of the board module, found as
// the chip module is (see DiscoverTargets; SIGO_BOARD_DIR names a
// checkout). A filter keeps boards whose package, name, vendor or CPUs
// contain it, case ignored. Boards are sorted by vendor, then name.
func DiscoverBoards(moduleDir string, env Env, filter string) ([]BoardSummary, error) {
	needle := strings.ToLower(strings.TrimSpace(filter))
	seen := map[string]struct{}{}
	tagsOf := targetTagLookup(moduleDir, env)
	var out []BoardSummary
	for _, root := range locateModuleRoots(moduleDir, env, BoardModule, "SIGO_BOARD_DIR") {
		if readModuleName(root) != BoardModule {
			continue
		}
		_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if d.IsDir() {
				if p != root && (strings.HasPrefix(d.Name(), ".") || d.Name() == "testdata") {
					return fs.SkipDir
				}
				return nil
			}
			if d.Name() != "board.yaml" {
				return nil
			}
			b, ok := readBoard(root, filepath.Dir(p))
			if !ok {
				return nil
			}
			b.USBSerialCPUs = boardUSBSerialCPUs(b.Dir, b.CPUs, tagsOf)
			if _, dup := seen[b.Package]; dup {
				return nil
			}
			if needle != "" && !strings.Contains(strings.ToLower(strings.Join(
				append([]string{b.Package, b.Name, b.Vendor}, b.CPUs...), "\x00")), needle) {
				return nil
			}
			seen[b.Package] = struct{}{}
			out = append(out, b)
			return nil
		})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Vendor != out[j].Vendor {
			return out[i].Vendor < out[j].Vendor
		}
		return out[i].Name < out[j].Name
	})
	return out, nil
}

// readBoard reads the board package in dir, under the board module's root.
func readBoard(root, dir string) (BoardSummary, bool) {
	data, err := os.ReadFile(filepath.Join(dir, "board.yaml"))
	if err != nil {
		return BoardSummary{}, false
	}
	var f boardFile
	if yaml.Unmarshal(data, &f) != nil || f.Name == "" || len(f.CPUs) == 0 {
		return BoardSummary{}, false
	}
	rel, err := filepath.Rel(root, dir)
	if err != nil {
		return BoardSummary{}, false
	}
	return BoardSummary{
		Package:    path.Join(BoardModule, filepath.ToSlash(rel)),
		Name:       f.Name,
		Vendor:     f.Vendor,
		CPUs:       f.CPUs,
		LED:        f.LED,
		PinPackage: boardPinPackage(dir),
		Programmer: f.Programmer,
		Dir:        dir,
	}, true
}

// boardPinPackage returns the HAL pin package a board package in dir
// imports, or "".
func boardPinPackage(dir string) string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return ""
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
			if p, err := strconv.Unquote(imp.Path.Value); err == nil && strings.HasSuffix(p, "/hal/pin") {
				return p
			}
		}
	}
	return ""
}

// targetTagLookup returns the build tags of a CPU, as 'sigoc targets'
// lists them (both float modes), listing the targets on first use. A CPU it
// doesn't know gets its own name as its only tag.
func targetTagLookup(moduleDir string, env Env) func(cpu string) map[string]bool {
	var byCPU map[string]map[string]bool
	return func(cpu string) map[string]bool {
		if byCPU == nil {
			byCPU = map[string]map[string]bool{}
			targets, _ := DiscoverTargets(moduleDir, env, "")
			for _, t := range targets {
				tags := map[string]bool{}
				for _, tag := range append(append([]string{}, t.SoftFloatTags...), t.HardFloatTags...) {
					tags[tag] = true
				}
				byCPU[t.CPU] = tags
			}
		}
		if tags, ok := byCPU[cpu]; ok {
			return tags
		}
		return map[string]bool{strings.ReplaceAll(strings.ToLower(cpu), "-", "_"): true}
	}
}

// boardUSBSerialCPUs returns the cpus for which a Go file of the board
// package in dir, its build constraint satisfied by the CPU's tags, declares
// the function ConfigureUSBSerial.
func boardUSBSerialCPUs(dir string, cpus []string, tagsOf func(cpu string) map[string]bool) []string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var exprs []constraint.Expr // nil: the file builds for every CPU
	found := false
	fset := token.NewFileSet()
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, e.Name()), nil, parser.ParseComments|parser.SkipObjectResolution)
		if err != nil || !declaresFunc(f, "ConfigureUSBSerial") {
			continue
		}
		found = true
		exprs = append(exprs, buildConstraint(f))
	}
	if !found {
		return nil
	}
	var out []string
	for _, cpu := range cpus {
		tags := tagsOf(cpu)
		for _, x := range exprs {
			if x == nil || x.Eval(func(tag string) bool { return tags[tag] }) {
				out = append(out, cpu)
				break
			}
		}
	}
	return out
}

func declaresFunc(f *ast.File, name string) bool {
	for _, d := range f.Decls {
		if fn, ok := d.(*ast.FuncDecl); ok && fn.Recv == nil && fn.Name.Name == name {
			return true
		}
	}
	return false
}

// buildConstraint returns f's //go:build expression, or nil when it has none.
func buildConstraint(f *ast.File) constraint.Expr {
	for _, g := range f.Comments {
		if g.Pos() >= f.Package {
			break
		}
		for _, c := range g.List {
			if constraint.IsGoBuild(c.Text) {
				if x, err := constraint.Parse(c.Text); err == nil {
					return x
				}
			}
		}
	}
	return nil
}
