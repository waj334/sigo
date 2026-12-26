package builder

import (
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"

	"golang.org/x/mod/modfile"

	"pkg.si-go.dev/sigo/llvm/tablegen"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// TargetSummary describes a single discoverable MCU/emulated target variant.
type TargetSummary struct {
	CPU        string                 `json:"cpu"`
	Series     string                 `json:"series"`
	Arch       string                 `json:"arch"`
	Core       string                 `json:"core"`
	Triple     string                 `json:"triple"`
	FPU        string                 `json:"fpu"`
	NumCores   int                    `json:"numCores,omitempty"`
	FlashBytes uint64                 `json:"flashBytes"`
	RAMBytes   uint64                 `json:"ramBytes"`
	Package    string                 `json:"package,omitempty"`
	Programmer string                 `json:"programmer,omitempty"`
	Metadata   *elfimg.TargetMetadata `json:"metadata,omitempty"`
	// SoftFloatTags and HardFloatTags are the build tags a build of the
	// target sets with --float softfp and hardfp, baremetal first. They are
	// the same on a part without an FPU.
	SoftFloatTags []string `json:"softFloatTags,omitempty"`
	HardFloatTags []string `json:"hardFloatTags,omitempty"`
}

func locateChipRoots(moduleDir string, env Env) []string {
	return locateModuleRoots(moduleDir, env, "pkg.si-go.dev/chip", "SIGO_CHIP_DIR")
}

// locateModuleRoots lists the directories to search for module's sources:
// moduleDir and its replaced and workspace directories, envVar's directory,
// the module's checkout beside SIGOROOT, and else its newest copy in the
// module cache.
func locateModuleRoots(moduleDir string, env Env, module, envVar string) []string {
	var roots []string
	seen := map[string]struct{}{}
	add := func(dir string) {
		if dir == "" {
			return
		}
		abs, err := filepath.Abs(dir)
		if err != nil {
			abs = filepath.Clean(dir)
		}
		if info, sErr := os.Stat(abs); sErr == nil && info.IsDir() {
			if _, ok := seen[abs]; !ok {
				seen[abs] = struct{}{}
				roots = append(roots, abs)
			}
		}
	}

	if moduleDir != "" {
		add(moduleDir)
		for _, rep := range readReplacedDirs(moduleDir) {
			add(rep)
		}
		for _, wd := range readGoWorkDirs(moduleDir, env) {
			add(wd)
		}
	} else if cwd, err := os.Getwd(); err == nil {
		for _, wd := range readGoWorkDirs(cwd, env) {
			add(wd)
		}
	}
	if dir := os.Getenv(envVar); dir != "" {
		add(dir)
	}
	if sigoRoot := env.Value("SIGOROOT"); sigoRoot != "" {
		add(filepath.Join(filepath.Dir(sigoRoot), path.Base(module)))
	}
	hasModule := func() bool {
		for _, r := range roots {
			if readModuleName(r) == module {
				return true
			}
		}
		return false
	}
	if !hasModule() {
		modCache := env.Value("GOMODCACHE")
		desiredVer := readRequiredModuleVersion(moduleDir, module)
		if desiredVer == "" {
			desiredVer = RecommendedModules(env)[module]
		}
		if desiredVer != "" && modCache != "" {
			add(modCacheDirForVersion(modCache, module, desiredVer))
		}
		if !hasModule() && desiredVer != "" {
			if dir := downloadModule(env, module, desiredVer); dir != "" {
				add(dir)
			}
		}
		if !hasModule() && modCache != "" {
			matches, _ := filepath.Glob(filepath.Join(modCache, filepath.FromSlash(path.Dir(module)), path.Base(module)+"@*"))
			sort.Strings(matches)
			if len(matches) > 0 {
				add(matches[len(matches)-1])
			}
		}
	}
	return roots
}

func readModuleName(goModDir string) string {
	b, err := os.ReadFile(filepath.Join(goModDir, "go.mod"))
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "module ") {
			return strings.TrimSpace(strings.TrimPrefix(line, "module "))
		}
	}
	return ""
}

func readReplacedDirs(goModDir string) []string {
	b, err := os.ReadFile(filepath.Join(goModDir, "go.mod"))
	if err != nil {
		return nil
	}
	var out []string
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(line)
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = strings.TrimSpace(line[:idx])
		}
		_, rhs, ok := strings.Cut(line, "=>")
		if !ok {
			continue
		}
		fields := strings.Fields(rhs)
		if len(fields) != 1 {
			continue
		}
		p := fields[0]
		if !filepath.IsAbs(p) {
			p = filepath.Join(goModDir, p)
		}
		out = append(out, p)
	}
	return out
}

// FindGoWorkFile locates the active go.work file for startDir, honoring GOWORK
// ("off" disables workspace discovery; an explicit file path overrides walking).
func FindGoWorkFile(startDir string, env Env) string {
	gw := strings.TrimSpace(env.Value("GOWORK"))
	if gw == "" {
		gw = strings.TrimSpace(os.Getenv("GOWORK"))
	}
	if gw == "off" {
		return ""
	}
	if gw != "" && gw != "auto" {
		abs, err := filepath.Abs(gw)
		if err != nil {
			abs = filepath.Clean(gw)
		}
		if info, sErr := os.Stat(abs); sErr == nil && !info.IsDir() {
			return abs
		}
		return ""
	}
	if startDir == "" {
		return ""
	}
	dir, err := filepath.Abs(startDir)
	if err != nil {
		dir = filepath.Clean(startDir)
	}
	if info, sErr := os.Stat(dir); sErr == nil && !info.IsDir() {
		dir = filepath.Dir(dir)
	}
	for {
		cand := filepath.Join(dir, "go.work")
		if info, sErr := os.Stat(cand); sErr == nil && !info.IsDir() {
			return cand
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

func readGoWorkDirs(startDir string, env Env) []string {
	workPath := FindGoWorkFile(startDir, env)
	if workPath == "" {
		return nil
	}
	raw, err := os.ReadFile(workPath)
	if err != nil {
		return nil
	}
	wf, err := modfile.ParseWork(workPath, raw, nil)
	if err != nil {
		return nil
	}
	workDir := filepath.Dir(workPath)
	var out []string
	for _, u := range wf.Use {
		if u.Path == "" {
			continue
		}
		p := u.Path
		if !filepath.IsAbs(p) {
			p = filepath.Join(workDir, p)
		}
		out = append(out, filepath.Clean(p))
	}
	for _, r := range wf.Replace {
		if r.New.Version != "" || r.New.Path == "" {
			continue
		}
		p := r.New.Path
		if !filepath.IsAbs(p) {
			p = filepath.Join(workDir, p)
		}
		out = append(out, filepath.Clean(p))
	}
	return out
}

func inferBootstrapTagsForCPU(moduleDir string, env Env, cpu string) ([]string, string) {
	cpuLower := strings.ToLower(strings.TrimSpace(cpu))
	if cpuLower == "" {
		return nil, ""
	}
	roots := locateChipRoots(moduleDir, env)
	var extraTags []string
	var archName string
	seenTag := map[string]bool{}
	addTag := func(t string) {
		t = strings.ReplaceAll(strings.ToLower(strings.TrimSpace(t)), "-", "_")
		if t != "" && !seenTag[t] {
			seenTag[t] = true
			extraTags = append(extraTags, t)
		}
	}

	for _, root := range roots {
		_ = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if d.IsDir() {
				name := d.Name()
				if strings.HasPrefix(name, ".") || name == "thirdparty" || name == "build" || name == "vendor" || name == "reg" {
					return filepath.SkipDir
				}
				return nil
			}
			if d.Name() != "platform.td" {
				return nil
			}
			rk := tablegen.NewRecordKeeper()
			defer rk.Dispose()
			if !tablegen.ParseTableGenFile(path, rk, []string{root, filepath.Dir(path)}) {
				return nil
			}
			for _, series := range rk.GetDerivedRecords("Series") {
				for _, variant := range series.GetValueAsListOfDefs("variants") {
					if strings.ToLower(variant.GetValueAsString("name")) != cpuLower {
						continue
					}
					addTag(series.GetValueAsString("name"))
					for _, vt := range variant.GetValueAsListOfStrings("tags") {
						addTag(vt)
					}
					if (series.HasValue("numCores") && series.GetValueAsInt("numCores") > 1) ||
						(variant.HasValue("numCores") && variant.GetValueAsInt("numCores") > 1) {
						addTag("smp")
					}
					if arch := resolveVariantArch(series, variant); arch != nil {
						if archName == "" {
							archName = arch.GetValueAsString("arch")
						}
						addTag(archName)
						for _, at := range arch.GetValueAsListOfStrings("tags") {
							addTag(at)
						}
					}
				}
			}
			return nil
		})
	}
	return extraTags, archName
}

func sumMemoryKind(memories []elfimg.MemoryRegion, nonVolatile bool) uint64 {
	// Exclude sub-regions completely contained within a larger aggregate region.
	var filtered []elfimg.MemoryRegion
	for i, m := range memories {
		if m.NonVolatile != nonVolatile || m.Size == 0 {
			continue
		}
		isSub := false
		for j, other := range memories {
			if i == j || other.NonVolatile != nonVolatile || other.Size <= m.Size {
				continue
			}
			if m.Origin >= other.Origin && (m.Origin+m.Size) <= (other.Origin+other.Size) {
				isSub = true
				break
			}
		}
		if !isSub {
			filtered = append(filtered, m)
		}
	}
	var total uint64
	for _, m := range filtered {
		total += m.Size
	}
	return total
}

func summarizeProgrammer(flash elfimg.FlashSpec) string {
	if flash.DefaultProgrammer != "" {
		return flash.DefaultProgrammer
	}
	var supported []string
	if flash.JLinkDevice != "" {
		supported = append(supported, "jlink")
	}
	if flash.ProbeRsChip != "" {
		supported = append(supported, "probe-rs")
	}
	if flash.OpenOCDTarget != "" {
		supported = append(supported, "openocd")
	}
	if flash.DFUVidPid != "" {
		supported = append(supported, "dfu")
	}
	if flash.UF2FamilyID != 0 {
		supported = append(supported, "uf2")
	}
	if flash.QEMUMachine != "" {
		supported = append(supported, "qemu")
	}
	return strings.Join(supported, ",")
}

// DiscoverTargets scans available chip/project TableGen files and returns all
// buildable target variants sorted by CPU and core.
func DiscoverTargets(moduleDir string, env Env, filter string) ([]TargetSummary, error) {
	roots := locateChipRoots(moduleDir, env)
	needle := strings.ToLower(strings.TrimSpace(filter))

	type key struct {
		cpu string
		pkg string
	}
	seen := map[key]struct{}{}
	var out []TargetSummary

	for _, root := range roots {
		modName := readModuleName(root)
		_ = filepath.WalkDir(root, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return nil
			}
			if d.IsDir() {
				base := d.Name()
				if base == ".git" || base == "thirdparty" || base == "build" || base == "sysroots" {
					return fs.SkipDir
				}
				return nil
			}
			if d.Name() != "platform.td" {
				return nil
			}

			rk := tablegen.NewRecordKeeper()
			defer rk.Dispose()
			if !tablegen.ParseTableGenFile(path, rk, []string{root, filepath.Dir(path)}) {
				return nil
			}
			for _, series := range rk.GetDerivedRecords("Series") {
				if series.HasValue("internal") && series.GetValueAsBit("internal") {
					continue
				}
				variants := series.GetValueAsListOfDefs("variants")
				if len(variants) == 0 {
					continue
				}
				pkgPath := ""
				if rel, rErr := filepath.Rel(root, filepath.Dir(path)); rErr == nil {
					relSlash := filepath.ToSlash(rel)
					// Platform package is typically the parent of def/ when platform.td sits in .../def/platform.td.
					if strings.HasSuffix(relSlash, "/def") {
						relSlash = strings.TrimSuffix(relSlash, "/def")
					}
					if modName != "" {
						if relSlash == "." || relSlash == "def" {
							pkgPath = modName
						} else {
							pkgPath = modName + "/" + relSlash
						}
					} else {
						pkgPath = relSlash
					}
				}

				for _, variant := range variants {
					arch := resolveVariantArch(series, variant)
					fpu := "none"
					if arch != nil && arch.HasValue("fpu") {
						if fpuDef := arch.GetValueAsDef("fpu"); fpuDef != nil && fpuDef.HasValue("value") {
							if val := fpuDef.GetValueAsString("value"); val != "" && val != "nofpu" {
								fpu = val
							}
						}
					}
					rawName := variant.GetValueAsString("name")
					cpu := strings.ToLower(rawName)
					meta := extractTargetMetadata(series, variant, arch, cpu, "")
					k := key{cpu: cpu, pkg: pkgPath}
					if _, dup := seen[k]; dup {
						continue
					}
					summary := TargetSummary{
						CPU:        cpu,
						Series:     meta.Series,
						Arch:       meta.Arch,
						Core:       meta.CPUType,
						Triple:     meta.Triple,
						FPU:        fpu,
						NumCores:   meta.NumCores,
						FlashBytes: sumMemoryKind(meta.Memories, true),
						RAMBytes:   sumMemoryKind(meta.Memories, false),
						Package:    pkgPath,
						Programmer: summarizeProgrammer(meta.Flash),
						Metadata:   meta,
					}
					summary.SoftFloatTags = append([]string{"baremetal"}, platformTags(series, variant, arch, cpu, "softfp", meta.NumCores).Tags...)
					summary.HardFloatTags = append([]string{"baremetal"}, platformTags(series, variant, arch, cpu, "hardfp", meta.NumCores).Tags...)
					if needle != "" {
						haystack := strings.ToLower(summary.CPU + " " + summary.Series + " " + summary.Core + " " + summary.Package + " " + summary.Programmer)
						if !strings.Contains(haystack, needle) {
							continue
						}
					}
					seen[k] = struct{}{}
					out = append(out, summary)
				}
			}
			return nil
		})
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].CPU != out[j].CPU {
			return out[i].CPU < out[j].CPU
		}
		if out[i].Core != out[j].Core {
			return out[i].Core < out[j].Core
		}
		return out[i].Package < out[j].Package
	})
	return out, nil
}
