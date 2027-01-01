package builder

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"
	"sync"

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
	CFlags     []string               `json:"cflags,omitempty"`
	Sysroot    string                 `json:"sysroot,omitempty"`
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

const targetIndexCacheVersion = "v2"

type cpuBootstrapEntry struct {
	ExtraTags []string `json:"extraTags,omitempty"`
	ArchName  string   `json:"archName,omitempty"`
}

type cachedRootTargetIndex struct {
	Version        string                       `json:"version"`
	Root           string                       `json:"root"`
	ManifestHash   string                       `json:"manifestHash"`
	Targets        []TargetSummary              `json:"targets,omitempty"`
	BootstrapByCPU map[string]cpuBootstrapEntry `json:"bootstrapByCPU,omitempty"`
}

var (
	targetIndexMemMu    sync.Mutex
	targetIndexMemCache = map[string]*cachedRootTargetIndex{}
)

func targetCacheDir(env Env) string {
	return filepath.Join(sigoCacheRoot(env), "targets")
}

func shouldSkipTargetWalkDir(name string) bool {
	return strings.HasPrefix(name, ".") ||
		name == "thirdparty" ||
		name == "build" ||
		name == "sysroots" ||
		name == "vendor" ||
		name == "reg"
}

func computeTargetManifestHash(root string) (string, error) {
	var entries []string
	if info, err := os.Stat(filepath.Join(root, "go.mod")); err == nil && !info.IsDir() {
		entries = append(entries, fmt.Sprintf("go.mod\x00%d\x00%d", info.Size(), info.ModTime().UnixNano()))
	}

	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if d.IsDir() {
			if p != root && shouldSkipTargetWalkDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(d.Name(), ".td") {
			return nil
		}
		info, infoErr := d.Info()
		if infoErr != nil {
			return nil
		}
		rel, relErr := filepath.Rel(root, p)
		if relErr != nil {
			rel = p
		}
		entries = append(entries, fmt.Sprintf("%s\x00%d\x00%d", filepath.ToSlash(rel), info.Size(), info.ModTime().UnixNano()))
		return nil
	})
	if err != nil {
		return "", err
	}

	sort.Strings(entries)
	h := sha256.New()
	_, _ = h.Write([]byte(targetIndexCacheVersion + "\n"))
	_, _ = h.Write([]byte(filepath.Clean(root) + "\n"))
	for _, e := range entries {
		_, _ = h.Write([]byte(e))
		_, _ = h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func buildRootTargetIndex(root, manifestHash string) *cachedRootTargetIndex {
	modName := readModuleName(root)

	type targetKey struct {
		cpu string
		pkg string
	}
	seenTarget := map[targetKey]struct{}{}
	bootstrapTagsSeen := map[string]map[string]bool{}
	idx := &cachedRootTargetIndex{
		Version:        targetIndexCacheVersion,
		Root:           filepath.Clean(root),
		ManifestHash:   manifestHash,
		BootstrapByCPU: map[string]cpuBootstrapEntry{},
	}

	addBootstrapTag := func(cpuLower, t string) {
		t = strings.ReplaceAll(strings.ToLower(strings.TrimSpace(t)), "-", "_")
		if t == "" {
			return
		}
		seen := bootstrapTagsSeen[cpuLower]
		if seen == nil {
			seen = map[string]bool{}
			bootstrapTagsSeen[cpuLower] = seen
		}
		if seen[t] {
			return
		}
		seen[t] = true
		entry := idx.BootstrapByCPU[cpuLower]
		entry.ExtraTags = append(entry.ExtraTags, t)
		idx.BootstrapByCPU[cpuLower] = entry
	}

	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if d.IsDir() {
			if p != root && shouldSkipTargetWalkDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if d.Name() != "platform.td" {
			return nil
		}

		rk := tablegen.NewRecordKeeper()
		defer rk.Dispose()
		if !tablegen.ParseTableGenFile(p, rk, []string{root, filepath.Dir(p)}) {
			return nil
		}

		pkgPath := ""
		if rel, rErr := filepath.Rel(root, filepath.Dir(p)); rErr == nil {
			relSlash := filepath.ToSlash(rel)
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

		for _, series := range rk.GetDerivedRecords("Series") {
			isInternal := series.HasValue("internal") && series.GetValueAsBit("internal")
			variants := series.GetValueAsListOfDefs("variants")
			if len(variants) == 0 {
				continue
			}

			for _, variant := range variants {
				rawName := variant.GetValueAsString("name")
				cpuLower := strings.ToLower(strings.TrimSpace(rawName))
				if cpuLower == "" {
					continue
				}
				arch := resolveVariantArch(series, variant)

				// Populate bootstrap tags for every series (including internal/emulated targets).
				addBootstrapTag(cpuLower, series.GetValueAsString("name"))
				for _, vt := range variant.GetValueAsListOfStrings("tags") {
					addBootstrapTag(cpuLower, vt)
				}
				if (series.HasValue("numCores") && series.GetValueAsInt("numCores") > 1) ||
					(variant.HasValue("numCores") && variant.GetValueAsInt("numCores") > 1) {
					addBootstrapTag(cpuLower, "smp")
				}
				if arch != nil {
					archVal := arch.GetValueAsString("arch")
					entry := idx.BootstrapByCPU[cpuLower]
					if entry.ArchName == "" {
						entry.ArchName = archVal
						idx.BootstrapByCPU[cpuLower] = entry
					}
					addBootstrapTag(cpuLower, entry.ArchName)
					for _, at := range arch.GetValueAsListOfStrings("tags") {
						addBootstrapTag(cpuLower, at)
					}
				}

				if isInternal {
					continue
				}

				fpu := "none"
				if arch != nil && arch.HasValue("fpu") {
					if fpuDef := arch.GetValueAsDef("fpu"); fpuDef != nil && fpuDef.HasValue("value") {
						if val := fpuDef.GetValueAsString("value"); val != "" && val != "nofpu" {
							fpu = val
						}
					}
				}
				meta := extractTargetMetadata(series, variant, arch, cpuLower, "")
				k := targetKey{cpu: cpuLower, pkg: pkgPath}
				if _, dup := seenTarget[k]; dup {
					continue
				}
				var archCFlags []string
				var archSysroot string
				if arch != nil {
					archCFlags = arch.GetValueAsListOfStrings("cflags")
					if len(archCFlags) == 0 {
						archCFlags = nil
					}
					archSysroot = arch.GetValueAsString("sysroot")
				}
				summary := TargetSummary{
					CPU:        cpuLower,
					Series:     meta.Series,
					Arch:       meta.Arch,
					Core:       meta.CPUType,
					Triple:     meta.Triple,
					FPU:        fpu,
					CFlags:     archCFlags,
					Sysroot:    archSysroot,
					NumCores:   meta.NumCores,
					FlashBytes: sumMemoryKind(meta.Memories, true),
					RAMBytes:   sumMemoryKind(meta.Memories, false),
					Package:    pkgPath,
					Programmer: summarizeProgrammer(meta.Flash),
					Metadata:   meta,
				}
				summary.SoftFloatTags = append([]string{"baremetal"}, platformTags(series, variant, arch, cpuLower, "softfp", meta.NumCores).Tags...)
				summary.HardFloatTags = append([]string{"baremetal"}, platformTags(series, variant, arch, cpuLower, "hardfp", meta.NumCores).Tags...)
				seenTarget[k] = struct{}{}
				idx.Targets = append(idx.Targets, summary)
			}
		}
		return nil
	})

	sort.Slice(idx.Targets, func(i, j int) bool {
		if idx.Targets[i].CPU != idx.Targets[j].CPU {
			return idx.Targets[i].CPU < idx.Targets[j].CPU
		}
		if idx.Targets[i].Core != idx.Targets[j].Core {
			return idx.Targets[i].Core < idx.Targets[j].Core
		}
		return idx.Targets[i].Package < idx.Targets[j].Package
	})
	return idx
}

func getRootTargetIndex(root string, env Env) *cachedRootTargetIndex {
	cleanRoot := filepath.Clean(root)
	manifestHash, err := computeTargetManifestHash(cleanRoot)
	if err != nil {
		return buildRootTargetIndex(cleanRoot, "")
	}

	// Tier 1: process-wide in-memory cache.
	targetIndexMemMu.Lock()
	if cached, ok := targetIndexMemCache[cleanRoot]; ok && cached.ManifestHash == manifestHash {
		targetIndexMemMu.Unlock()
		return cached
	}
	targetIndexMemMu.Unlock()

	// Tier 2: on-disk JSON cache under SIGOCACHE / user cache dir.
	cacheDir := targetCacheDir(env)
	cacheFile := filepath.Join(cacheDir, fmt.Sprintf("target-index-%s-%s.json", targetIndexCacheVersion, manifestHash))
	if raw, rErr := os.ReadFile(cacheFile); rErr == nil {
		var diskIdx cachedRootTargetIndex
		if jErr := json.Unmarshal(raw, &diskIdx); jErr == nil &&
			diskIdx.Version == targetIndexCacheVersion &&
			diskIdx.ManifestHash == manifestHash {
			targetIndexMemMu.Lock()
			targetIndexMemCache[cleanRoot] = &diskIdx
			targetIndexMemMu.Unlock()
			return &diskIdx
		}
	}

	// Cache miss: parse platform.td files once and persist atomically.
	idx := buildRootTargetIndex(cleanRoot, manifestHash)
	if raw, mErr := json.Marshal(idx); mErr == nil {
		if mkErr := os.MkdirAll(cacheDir, 0o755); mkErr == nil {
			if tmp, tErr := os.CreateTemp(cacheDir, "target-index-*.tmp"); tErr == nil {
				tmpPath := tmp.Name()
				_, wErr := tmp.Write(raw)
				cErr := tmp.Close()
				if wErr == nil && cErr == nil {
					if rErr := os.Rename(tmpPath, cacheFile); rErr != nil {
						_ = os.Remove(tmpPath)
					}
				} else {
					_ = os.Remove(tmpPath)
				}
			}
		}
	}

	targetIndexMemMu.Lock()
	targetIndexMemCache[cleanRoot] = idx
	targetIndexMemMu.Unlock()
	return idx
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
		if t != "" && !seenTag[t] {
			seenTag[t] = true
			extraTags = append(extraTags, t)
		}
	}

	for _, root := range roots {
		idx := getRootTargetIndex(root, env)
		if entry, ok := idx.BootstrapByCPU[cpuLower]; ok {
			if archName == "" && entry.ArchName != "" {
				archName = entry.ArchName
			}
			for _, t := range entry.ExtraTags {
				addTag(t)
			}
		}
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
		idx := getRootTargetIndex(root, env)
		for _, summary := range idx.Targets {
			k := key{cpu: summary.CPU, pkg: summary.Package}
			if _, dup := seen[k]; dup {
				continue
			}
			if needle != "" {
				haystack := strings.ToLower(summary.CPU + " " + summary.Series + " " + summary.Core + " " + summary.Package + " " + summary.Programmer)
				if !strings.Contains(haystack, needle) {
					continue
				}
			}
			seen[k] = struct{}{}
			copySummary := summary
			copySummary.CFlags = append([]string(nil), summary.CFlags...)
			copySummary.SoftFloatTags = append([]string(nil), summary.SoftFloatTags...)
			copySummary.HardFloatTags = append([]string(nil), summary.HardFloatTags...)
			out = append(out, copySummary)
		}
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
