package builder

import (
	"io/fs"
	"path/filepath"
	"slices"
	"strings"

	"golang.org/x/tools/go/packages"

	"pkg.si-go.dev/sigo/llvm/tablegen"
)

// fixedTargetTags are the tags sigoc itself may set for a target, regardless
// of what the platform definitions declare.
var fixedTargetTags = []string{
	"baremetal",
	"fpu",
	"hardfp",
	"softfp",
	"smp",
	"nosmp",
	"fpregs",
	"soft_float",
}

// normalizeTag spells a target name the way build tags are spelled: lower
// case, with '-' replaced by '_'.
func normalizeTag(s string) string {
	return strings.ReplaceAll(strings.ToLower(strings.TrimSpace(s)), "-", "_")
}

// knownTargetTags returns every tag that some target could set: sigoc's fixed
// tags plus the series, variant (CPU), architecture and FPU names and tags
// declared by every platform.td in the modules of the build. The file loader
// uses it to tell a filename suffix naming another target (drop the file)
// from an ordinary word (keep it), the way go/build only honors known
// GOOS/GOARCH suffixes.
func knownTargetTags(pkgs []*packages.Package) []string {
	set := map[string]bool{}
	add := func(s string) {
		if t := normalizeTag(s); t != "" {
			set[t] = true
		}
	}
	for _, t := range fixedTargetTags {
		add(t)
	}

	for _, moduleDir := range buildModuleDirs(pkgs) {
		for _, fname := range findPlatformDefinitions(moduleDir) {
			collectPlatformTags(fname, moduleDir, add)
		}
	}

	tags := make([]string, 0, len(set))
	for t := range set {
		tags = append(tags, t)
	}
	slices.Sort(tags)
	return tags
}

// buildModuleDirs returns the root directory of every module that provides a
// package to the build. Standard library packages have no module and are
// skipped.
func buildModuleDirs(pkgs []*packages.Package) []string {
	seen := map[string]bool{}
	var dirs []string
	for _, pkg := range pkgs {
		if pkg.Module == nil || pkg.Module.Dir == "" {
			continue
		}
		dir := filepath.Clean(pkg.Module.Dir)
		if !seen[dir] {
			seen[dir] = true
			dirs = append(dirs, dir)
		}
	}
	slices.Sort(dirs)
	return dirs
}

// findPlatformDefinitions returns the platform.td files under moduleDir. It
// skips directories that never hold one (generated registers, peripheral
// definitions, third-party code) to keep the walk cheap.
func findPlatformDefinitions(moduleDir string) []string {
	var files []string
	_ = filepath.WalkDir(moduleDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			if path == moduleDir {
				return nil
			}
			switch name := d.Name(); {
			case strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_"),
				name == "thirdparty", name == "vendor", name == "build",
				name == "testdata", name == "node_modules",
				name == "reg", name == "peripherals":
				return filepath.SkipDir
			}
			return nil
		}
		if d.Name() == "platform.td" {
			files = append(files, path)
		}
		return nil
	})
	return files
}

// collectPlatformTags parses one platform.td and passes every tag its targets
// could set to add, mirroring how the build derives the active tags.
func collectPlatformTags(fname, moduleDir string, add func(string)) {
	rk := tablegen.NewRecordKeeper()
	defer rk.Dispose()
	if !tablegen.ParseTableGenFile(fname, rk, []string{moduleDir, filepath.Dir(fname)}) {
		return
	}
	for _, series := range rk.GetDerivedRecords("Series") {
		add(series.GetValueAsString("name"))
		if arch := series.GetValueAsDef("arch"); arch != nil {
			add(arch.GetValueAsString("arch"))
			for _, t := range arch.GetValueAsListOfStrings("tags") {
				add(t)
			}
			if fpu := arch.GetValueAsDef("fpu"); fpu != nil {
				for _, f := range fpu.GetValueAsListOfStrings("features") {
					add(f)
				}
			}
		}
		for _, variant := range series.GetValueAsListOfDefs("variants") {
			add(variant.GetValueAsString("name"))
			for _, t := range variant.GetValueAsListOfStrings("tags") {
				add(t)
			}
		}
	}
}

// platformTagSet is what one target's platform definition contributes to a
// build: its build tags and the FPU settings they were derived from.
type platformTagSet struct {
	// Tags holds the series, CPU, float mode and architecture names, the FPU
	// features, the tags the variant and architecture declare, and smp for a
	// multi-core part unless a tag says nosmp. It does not hold baremetal,
	// no_bootloader or tags from target.yaml.
	Tags []string
	// FPUType is the architecture's FPU, "nofpu" when it has none.
	FPUType string
	// FPUFeatures are the LLVM target features the float mode adds.
	FPUFeatures []string
	// FPUEnabled reports hardware floating point.
	FPUEnabled bool
	// Float is the float mode in effect: softfp on a part without an FPU.
	Float string
}

// platformTags derives the tags a build of cpu with floatMode sets from the
// series, variant and architecture records; numCores is the core count from
// the target metadata.
func platformTags(series, variant, arch *tablegen.Record, cpu, floatMode string, numCores int) platformTagSet {
	set := platformTagSet{FPUType: "nofpu", Float: floatMode}
	if arch != nil && arch.HasValue("fpu") {
		if fpu := arch.GetValueAsDef("fpu"); fpu != nil {
			if fpu.HasValue("value") {
				set.FPUType = fpu.GetValueAsString("value")
			}
			if fpu.HasValue("features") {
				set.FPUFeatures = fpu.GetValueAsListOfStrings("features")
			}
		}
	}
	if set.FPUType == "" {
		set.FPUType = "nofpu"
	}
	if set.FPUType == "nofpu" {
		set.Float = "softfp"
	}
	isARM := archFamily(arch) == "arm"

	seen := map[string]bool{}
	add := func(t string) {
		if t = normalizeTag(t); t != "" && !seen[t] {
			seen[t] = true
			set.Tags = append(set.Tags, t)
		}
	}

	switch {
	case set.FPUType != "nofpu" && set.Float == "hardfp":
		set.FPUEnabled = true
		if isARM {
			set.FPUFeatures = append(set.FPUFeatures, "fpregs")
		}
		add("fpu")
	case isARM:
		set.FPUFeatures = append(set.FPUFeatures, "soft-float")
	}

	add(series.GetValueAsString("name"))
	add(cpu)
	add(set.Float)
	if arch != nil {
		add(arch.GetValueAsString("arch"))
	}
	for _, f := range set.FPUFeatures {
		add(f)
	}
	if variant != nil && variant.HasValue("tags") {
		for _, t := range variant.GetValueAsListOfStrings("tags") {
			add(t)
		}
	}
	if arch != nil && arch.HasValue("tags") {
		for _, t := range arch.GetValueAsListOfStrings("tags") {
			add(t)
		}
	}
	if numCores > 1 && !seen["nosmp"] {
		add("smp")
	}
	return set
}

// archFamily returns the name of arch's family, such as arm, or "" if the
// record names none.
func archFamily(arch *tablegen.Record) string {
	if arch != nil && arch.HasValue("family") {
		if fam := arch.GetValueAsDef("family"); fam != nil {
			return fam.GetValueAsString("name")
		}
	}
	return ""
}
