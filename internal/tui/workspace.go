package tui

import (
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"golang.org/x/mod/modfile"
	"gopkg.in/yaml.v3"

	"pkg.si-go.dev/sigo/programmer"
)

// PackageItem represents a buildable Go main package discovered in the user's
// workspace or module.
type PackageItem struct {
	Label         string // display path relative to workspace root
	Dir           string // absolute package directory
	ModuleRoot    string // enclosing go.mod directory
	RelPkg        string // "./..." relative to ModuleRoot
	HasTargetYAML bool
	YAMLPath      string
	Config        *programmer.TargetConfigFile

	// Inferred defaults when target.yaml does not specify them.
	InferredCPU        string
	InferredFloat      string
	InferredProgrammer string
}

var ignoredScanDirs = map[string]bool{
	".git":         true,
	".hg":          true,
	".idea":        true,
	".vscode":      true,
	".gemini":      true,
	"vendor":       true,
	"node_modules": true,
	"thirdparty":   true,
	"build":        true,
	"dist":         true,
	"sysroots":     true,
	"bin":          true,
	"root":         true,
	"temp":         true,
	"skills":       true,
	"_testdata":    true,
	"_tests":       true,
	"testdata":     true,
}

// DiscoverWorkspacePackages locates buildable main packages starting from
// startDir (honoring go.work, go.mod, and nested examples/go.mod if present).
func DiscoverWorkspacePackages(startDir string) (workspaceRoot string, items []PackageItem) {
	absStart, err := filepath.Abs(startDir)
	if err != nil {
		absStart = filepath.Clean(startDir)
	}

	wsRoot, modRoots := resolveWorkspaceRoots(absStart)
	seenDirs := map[string]bool{}
	fset := token.NewFileSet()

	for _, modRoot := range modRoots {
		_ = filepath.WalkDir(modRoot, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return nil
			}
			if d.IsDir() {
				if path != modRoot && ignoredScanDirs[d.Name()] {
					return filepath.SkipDir
				}
				if path != modRoot && strings.HasPrefix(d.Name(), ".") {
					return filepath.SkipDir
				}
				// Skip nested submodules that have their own go.mod unless it is modRoot itself.
				if path != modRoot {
					if _, statErr := os.Stat(filepath.Join(path, "go.mod")); statErr == nil {
						return filepath.SkipDir
					}
				}
				if seenDirs[path] {
					return nil
				}
				if pkg, ok := inspectCandidatePackageDir(fset, wsRoot, modRoot, path); ok {
					seenDirs[path] = true
					items = append(items, pkg)
				}
			}
			return nil
		})
	}

	sort.Slice(items, func(i, j int) bool {
		return items[i].Label < items[j].Label
	})
	return wsRoot, items
}

func resolveWorkspaceRoots(startDir string) (string, []string) {
	// Walk upward looking for go.work or go.mod.
	cur := startDir
	var foundMod string
	var foundWork string
	for {
		if foundWork == "" {
			if _, err := os.Stat(filepath.Join(cur, "go.work")); err == nil {
				foundWork = cur
			}
		}
		if foundMod == "" {
			if _, err := os.Stat(filepath.Join(cur, "go.mod")); err == nil {
				foundMod = cur
			}
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}

	var roots []string
	addRoot := func(dir string) {
		abs, err := filepath.Abs(dir)
		if err != nil {
			return
		}
		if info, sErr := os.Stat(abs); sErr == nil && info.IsDir() {
			for _, existing := range roots {
				if existing == abs {
					return
				}
			}
			roots = append(roots, abs)
		}
	}

	wsRoot := startDir
	if foundMod != "" {
		wsRoot = foundMod
		// If we are at the SiGo compiler repo root itself, prioritize examples/
		// rather than cmd/* host tools.
		if isSigoCompilerRoot(foundMod) {
			exDir := filepath.Join(foundMod, "examples")
			if _, err := os.Stat(filepath.Join(exDir, "go.mod")); err == nil {
				addRoot(exDir)
				return foundMod, roots
			}
		}
		addRoot(foundMod)
	} else if foundWork != "" {
		wsRoot = foundWork
		if data, err := os.ReadFile(filepath.Join(foundWork, "go.work")); err == nil {
			if wf, pErr := modfile.ParseWork("go.work", data, nil); pErr == nil {
				for _, u := range wf.Use {
					useDir := filepath.Join(foundWork, filepath.FromSlash(u.Path))
					if !isSigoCompilerRoot(useDir) {
						addRoot(useDir)
					}
				}
			}
		}
	}

	if len(roots) == 0 {
		addRoot(startDir)
	}
	return wsRoot, roots
}

func isSigoCompilerRoot(dir string) bool {
	data, err := os.ReadFile(filepath.Join(dir, "go.mod"))
	if err != nil {
		return false
	}
	mf, err := modfile.Parse("go.mod", data, nil)
	if err != nil || mf.Module == nil {
		return false
	}
	return mf.Module.Mod.Path == "pkg.si-go.dev/sigo"
}

func inspectCandidatePackageDir(fset *token.FileSet, wsRoot, modRoot, dir string) (PackageItem, bool) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return PackageItem{}, false
	}

	var goFiles []string
	var yamlPath string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasSuffix(name, ".go") && !strings.HasSuffix(name, "_test.go") {
			goFiles = append(goFiles, filepath.Join(dir, name))
		}
		if yamlPath == "" && (name == "target.yaml" || name == "target.yml") {
			yamlPath = filepath.Join(dir, name)
		}
	}

	if len(goFiles) == 0 && yamlPath == "" {
		return PackageItem{}, false
	}

	isMain := false
	var hintTokens []string
	for _, gf := range goFiles {
		parsed, pErr := parser.ParseFile(fset, gf, nil, parser.ImportsOnly|parser.ParseComments)
		if pErr != nil {
			continue
		}
		if parsed.Name != nil && parsed.Name.Name == "main" {
			isMain = true
		}
		for _, imp := range parsed.Imports {
			hintTokens = append(hintTokens, strings.Trim(imp.Path.Value, `"`))
		}
		for _, cg := range parsed.Comments {
			for _, c := range cg.List {
				if strings.HasPrefix(c.Text, "//go:build") || strings.HasPrefix(c.Text, "// +build") {
					hintTokens = append(hintTokens, c.Text)
				}
			}
		}
	}

	if !isMain && yamlPath == "" {
		return PackageItem{}, false
	}

	relMod, rErr := filepath.Rel(modRoot, dir)
	if rErr != nil || relMod == "." {
		relMod = "."
	} else {
		relMod = "./" + filepath.ToSlash(relMod)
	}

	label, lErr := filepath.Rel(wsRoot, dir)
	if lErr != nil || label == "." {
		label = filepath.Base(dir)
	} else {
		label = filepath.ToSlash(label)
	}

	item := PackageItem{
		Label:      label,
		Dir:        dir,
		ModuleRoot: modRoot,
		RelPkg:     relMod,
	}

	if yamlPath != "" {
		if cfg, cErr := programmer.LoadTargetConfig(yamlPath); cErr == nil {
			cfg.FallbackDir = modRoot
			item.HasTargetYAML = true
			item.YAMLPath = yamlPath
			item.Config = cfg
		}
	}

	cpu, flt, prog := inferTargetFromHints(label, hintTokens)
	if item.Config != nil && len(item.Config.Cores) > 0 {
		// Default to the core that builds this package; fall back to the
		// first core when the package is not one of them.
		core := item.Config.CoreFor(dir, "")
		if core == item.Config {
			core, _ = firstCore(item.Config)
		}
		if core != nil && core.CPU != "" {
			cpu = core.CPU
		}
		if core != nil && core.Float != "" {
			flt = core.Float
		}
	}
	item.InferredCPU = cpu
	item.InferredFloat = flt
	item.InferredProgrammer = prog

	return item, true
}

func inferTargetFromHints(label string, hints []string) (cpu, floatMode, prog string) {
	joined := strings.ToLower(label + " " + strings.Join(hints, " "))
	switch {
	case strings.Contains(joined, "rp2350"):
		return "rp2350", "hardfp", "uf2"
	case strings.Contains(joined, "rp2040"):
		return "rp2040", "softfp", "uf2"
	case strings.Contains(joined, "mps2an521"):
		return "mps2an521", "hardfp", "qemu"
	case strings.Contains(joined, "stm32h747") || strings.Contains(joined, "stm32h7x7") || strings.Contains(joined, "giga-r1"):
		return "stm32h747xi", "hardfp", "auto"
	case strings.Contains(joined, "atsame51"):
		return "atsame51j19a", "hardfp", "auto"
	case strings.Contains(joined, "atsamx5x") || strings.Contains(joined, "atsamd51"):
		return "atsamd51j19a", "hardfp", "auto"
	case strings.Contains(joined, "atsamd21") || strings.Contains(joined, "m0-wifi"):
		return "atsamd21g18a", "softfp", "auto"
	case strings.Contains(joined, "mps2an500") || strings.Contains(joined, "generic/arm"):
		return "mps2an500", "hardfp", "qemu"
	default:
		return "", "softfp", "auto"
	}
}

// SaveTargetYAML writes a clean target.yaml configuration file to path.
func SaveTargetYAML(path string, cfg *programmer.TargetConfigFile) error {
	data, err := yaml.Marshal(cfg)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

// firstCore returns the first core of a multi-core config, merged over the
// top-level settings.
func firstCore(cfg *programmer.TargetConfigFile) (*programmer.TargetConfigFile, bool) {
	cores, err := cfg.ExpandCores("")
	if err != nil || len(cores) == 0 {
		return nil, false
	}
	return cores[0], true
}
