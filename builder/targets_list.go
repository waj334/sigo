package builder

import (
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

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
	FlashBytes uint64                 `json:"flashBytes"`
	RAMBytes   uint64                 `json:"ramBytes"`
	Package    string                 `json:"package,omitempty"`
	Programmer string                 `json:"programmer,omitempty"`
	Metadata   *elfimg.TargetMetadata `json:"metadata,omitempty"`
}

func locateChipRoots(moduleDir string, env Env) []string {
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
	}
	if chipEnv := os.Getenv("SIGO_CHIP_DIR"); chipEnv != "" {
		add(chipEnv)
	}
	if sigoRoot := env.Value("SIGOROOT"); sigoRoot != "" {
		add(filepath.Join(filepath.Dir(sigoRoot), "chip"))
	}
	if modCache := env.Value("GOMODCACHE"); modCache != "" {
		matches, _ := filepath.Glob(filepath.Join(modCache, "pkg.si-go.dev", "chip@*"))
		sort.Strings(matches)
		if len(matches) > 0 {
			add(matches[len(matches)-1])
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
				arch := series.GetValueAsDef("arch")
				fpu := "none"
				if arch != nil && arch.HasValue("fpu") {
					if fpuDef := arch.GetValueAsDef("fpu"); fpuDef != nil && fpuDef.HasValue("value") {
						if val := fpuDef.GetValueAsString("value"); val != "" && val != "nofpu" {
							fpu = val
						}
					}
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
						FlashBytes: sumMemoryKind(meta.Memories, true),
						RAMBytes:   sumMemoryKind(meta.Memories, false),
						Package:    pkgPath,
						Programmer: summarizeProgrammer(meta.Flash),
						Metadata:   meta,
					}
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
