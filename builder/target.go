package builder

import (
	"pkg.si-go.dev/sigo/compiler/ssa"

	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"golang.org/x/tools/go/packages"

	"pkg.si-go.dev/sigo/internal/version"
	"pkg.si-go.dev/sigo/llvm/tablegen"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func extractFlashSpec(rec *tablegen.Record) elfimg.FlashSpec {
	if rec == nil {
		return elfimg.FlashSpec{}
	}
	getStr := func(field string) string {
		if rec.HasValue(field) {
			return rec.GetValueAsString(field)
		}
		return ""
	}
	getInt := func(field string) int64 {
		if rec.HasValue(field) {
			return rec.GetValueAsInt(field)
		}
		return 0
	}
	return elfimg.FlashSpec{
		DefaultProgrammer: getStr("defaultProgrammer"),
		DebugInterface:    getStr("debugInterface"),
		DefaultSpeedKHz:   int(getInt("defaultSpeedKHz")),
		JLinkDevice:       getStr("jlinkDevice"),
		JLinkCore:         getStr("jlinkCore"),
		JLinkVendor:       getStr("jlinkVendor"),
		ProbeRsChip:       getStr("probeRsChip"),
		OpenOCDInterface:  getStr("openocdInterface"),
		OpenOCDTarget:     getStr("openocdTarget"),
		DFUVidPid:         getStr("dfuVidPid"),
		UF2FamilyID:       uint32(getInt("uf2FamilyID")),
		QEMUMachine:       getStr("qemuMachine"),
		QEMUCPU:           getStr("qemuCPU"),
		ESPChip:           getStr("espChip"),
		ExternalLoader:    getStr("externalLoader"),
	}
}

func normalizeOptimizationLevel(level string) string {
	trimmed := strings.TrimSpace(level)
	if trimmed == "" {
		return "0"
	}
	return trimmed
}

func extractTargetMetadata(series, variant, arch *tablegen.Record, cpuName, floatMode string) *elfimg.TargetMetadata {
	meta := &elfimg.TargetMetadata{
		Version:         elfimg.TargetMetadataVersion,
		CompilerVersion: version.Short(),
		CPU:             strings.ToLower(cpuName),
		Series:          series.GetValueAsString("name"),
		Arch:            arch.GetValueAsString("arch"),
		CPUType:         arch.GetValueAsString("name"),
		Triple:          arch.GetValueAsString("triple"),
		Float:           floatMode,
	}

	if variant.HasValue("defaultTextRegion") {
		meta.DefaultTextRegion = variant.GetValueAsString("defaultTextRegion")
	}
	if variant.HasValue("defaultRAMRegion") {
		meta.DefaultRAMRegion = variant.GetValueAsString("defaultRAMRegion")
	}
	if variant.HasValue("defaultHeapRegion") {
		meta.DefaultHeapRegion = variant.GetValueAsString("defaultHeapRegion")
	}
	if variant.HasValue("defaultStackRegion") {
		meta.DefaultStackRegion = variant.GetValueAsString("defaultStackRegion")
	}
	if variant.HasValue("defaultIPCRegion") {
		meta.DefaultIPCRegion = variant.GetValueAsString("defaultIPCRegion")
	}
	numCores := 1
	if series.HasValue("numCores") {
		if n := int(series.GetValueAsInt("numCores")); n > 1 {
			numCores = n
		}
	}
	if variant.HasValue("numCores") {
		if n := int(variant.GetValueAsInt("numCores")); n > 1 {
			numCores = n
		}
	}
	meta.NumCores = numCores

	var seriesFlash, variantFlash elfimg.FlashSpec
	if series.HasValue("flash") {
		seriesFlash = extractFlashSpec(series.GetValueAsDef("flash"))
	}
	if variant.HasValue("flash") {
		variantFlash = extractFlashSpec(variant.GetValueAsDef("flash"))
	}
	meta.Flash = seriesFlash.Merge(variantFlash)

	if variant.HasValue("memories") {
		memDefs := variant.GetValueAsListOfDefs("memories")
		meta.Memories = make([]elfimg.MemoryRegion, 0, len(memDefs))
		for _, m := range memDefs {
			region := elfimg.MemoryRegion{
				Name:   m.GetValueAsString("name"),
				Origin: uint64(m.GetValueAsInt("offset")),
				Size:   uint64(m.GetValueAsInt("width")),
			}
			if m.HasValue("executable") {
				region.Executable = m.GetValueAsBit("executable")
			}
			if m.HasValue("nonVolatile") {
				region.NonVolatile = m.GetValueAsBit("nonVolatile")
			}
			meta.Memories = append(meta.Memories, region)
		}
	}

	return meta
}

func embedTargetMetadata(objcopy, buildDir, elfPath string, meta *elfimg.TargetMetadata) error {
	if meta == nil {
		return nil
	}
	payload, err := meta.Encode()
	if err != nil {
		return err
	}
	metaFile := filepath.Join(buildDir, "sigo_target.json")
	if err := os.WriteFile(metaFile, payload, 0o644); err != nil {
		return err
	}
	cmd := exec.Command(objcopy, "--add-section", fmt.Sprintf("%s=%s", elfimg.TargetMetadataSection, metaFile), elfPath)
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("embedding %s section failed: %w\n%s", elfimg.TargetMetadataSection, err, strings.TrimSpace(string(out)))
	}
	return nil
}

func resolveVariantArch(series, variant *tablegen.Record) *tablegen.Record {
	if variant != nil && variant.HasValue("arch") {
		if a := variant.GetValueAsDef("arch"); a != nil && a.GetValueAsString("name") != "" {
			return a
		}
	}
	return series.GetValueAsDef("arch")
}

func parsePlatformTDForCPU(tdPath string, includeDirs []string, cpu string, floatMode string) (*elfimg.TargetMetadata, bool) {
	rk := tablegen.NewRecordKeeper()
	if !tablegen.ParseTableGenFile(tdPath, rk, includeDirs) {
		return nil, false
	}
	allSeries := rk.GetDerivedRecords("Series")
	if len(allSeries) != 1 {
		return nil, false
	}
	series := allSeries[0]
	for _, variant := range series.GetValueAsListOfDefs("variants") {
		if strings.EqualFold(variant.GetValueAsString("name"), cpu) {
			arch := resolveVariantArch(series, variant)
			return extractTargetMetadata(series, variant, arch, cpu, floatMode), true
		}
	}
	return nil, false
}

// ResolveTargetMetadata locates the TargetMetadata for cpuName, first via Go
// package imports if moduleDir has a go.mod, and falling back to scanning
// $SIGO_CHIP_DIR (or ../chip next to $SIGOROOT) when flashing standalone images.
func ResolveTargetMetadata(ctx context.Context, moduleDir, packageDir, cpuName, floatMode string, buildTags []string, env Env) (*elfimg.TargetMetadata, error) {
	cpu := strings.ToLower(strings.TrimSpace(cpuName))
	if cpu == "" {
		return nil, errors.New("empty CPU name")
	}

	// 1. Try package import graph if moduleDir contains go.mod.
	if moduleDir != "" {
		if _, err := os.Stat(filepath.Join(moduleDir, "go.mod")); err == nil {
			initTags := []string{"baremetal", strings.ReplaceAll(cpu, "-", "_")}
			initTags = append(initTags, buildTags...)

			stageDir, stageErr := os.MkdirTemp("", "sigo-target-goroot-*")
			if stageErr == nil {
				defer os.RemoveAll(stageDir)
				if StageGoRoot(stageDir, env) == nil {
					envCopy := make(Env, len(env)+1)
					for k, v := range env {
						envCopy[k] = v
					}
					envCopy["GOROOT"] = stageDir
					pkgPattern := packageDir
					if pkgPattern == "" {
						pkgPattern = "."
					}
					cfg := &packages.Config{
						Context: ctx,
						Dir:     moduleDir,
						Mode:    packages.NeedName | packages.NeedFiles | packages.NeedImports | packages.NeedDeps | packages.NeedModule,
					}
					listEnv, listTags := ssa.GoListConfig(envCopy.List(), initTags)
					cfg.BuildFlags = []string{ssa.GoListTagsFlag(listTags)}
					cfg.Env = listEnv
					if pkgs, loadErr := packages.Load(cfg, pkgPattern); loadErr == nil {
						for _, pkg := range collectAllPackages(pkgs) {
							fname := filepath.Join(pkg.Dir, "platform.td")
							if _, statErr := os.Stat(fname); statErr == nil {
								var inc []string
								if pkg.Module != nil && pkg.Module.Dir != "" {
									inc = append(inc, pkg.Module.Dir)
								}
								inc = append(inc, filepath.Dir(fname))
								if meta, ok := parsePlatformTDForCPU(fname, inc, cpu, floatMode); ok {
									return meta, nil
								}
							}
						}
					}
				}
			}
		}
	}

	// 2. Fallback: scan $SIGO_CHIP_DIR, ../chip, or $GOMODCACHE/pkg.si-go.dev/chip@* for standalone prebuilt images.
	for _, chipDir := range locateChipRoots(moduleDir, env) {
		var found *elfimg.TargetMetadata
		_ = filepath.WalkDir(chipDir, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil || found != nil {
				return walkErr
			}
			if !d.IsDir() && d.Name() == "platform.td" {
				if meta, ok := parsePlatformTDForCPU(path, []string{chipDir, filepath.Dir(path)}, cpu, floatMode); ok {
					found = meta
					return fs.SkipAll
				}
			}
			return nil
		})
		if found != nil {
			return found, nil
		}
	}

	return nil, fmt.Errorf("could not find platform definition for CPU %q", cpuName)
}
