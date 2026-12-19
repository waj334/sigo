package builder

import (
	"fmt"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// collectLinkerIncludePaths returns directories to search for #include in
// linker scripts. The current package's directory plus the directory of
// every .ld/.linker file we found (so a target.ld in the main package can
// #include "linker_chip_xi.ld" from a chip support package).
func collectLinkerIncludePaths(options linkOptions) []string {
	seen := map[string]struct{}{}
	var out []string
	add := func(d string) {
		if _, ok := seen[d]; ok {
			return
		}
		seen[d] = struct{}{}
		out = append(out, d)
	}
	for _, fname := range options.prog.Files[".ld"] {
		add(filepath.Dir(fname))
	}
	for _, fname := range options.prog.Files[".linker"] {
		add(filepath.Dir(fname))
	}
	return out
}

// collectLinkerDefines builds the -D map from BuildOptions and any
// TableGen-derived defaults (RAM_REGION, HEAP_REGION, STACK_REGION, IPC_REGION, NUM_CORES).
func collectLinkerDefines(options linkOptions) map[string]string {
	defines := map[string]string{}

	// Build tags, so linker scripts and assembly can test them with
	// #ifdef _GO_BUILD_TAG_<tag>.
	for _, tag := range options.tags {
		defines[buildTagDefine(tag)] = "1"
	}

	if options.targetMeta != nil {
		if options.targetMeta.DefaultRAMRegion != "" {
			defines["RAM_REGION"] = options.targetMeta.DefaultRAMRegion
		}
		if options.targetMeta.DefaultHeapRegion != "" {
			defines["HEAP_REGION"] = options.targetMeta.DefaultHeapRegion
		}
		if options.targetMeta.DefaultStackRegion != "" {
			defines["STACK_REGION"] = options.targetMeta.DefaultStackRegion
		}
		if options.targetMeta.DefaultIPCRegion != "" {
			defines["IPC_REGION"] = options.targetMeta.DefaultIPCRegion
		}
		if options.targetMeta.NumCores > 1 {
			defines["NUM_CORES"] = strconv.Itoa(options.targetMeta.NumCores)
		}
	}

	// Package-level //sigo:textoffset and //sigo:define pragmas (from board or main packages).
	if options.prog != nil {
		if off, ok := options.prog.TextOffset(); ok {
			if off > 0 {
				defines["TEXT_OFFSET"] = fmt.Sprintf("0x%x", off)
			} else {
				delete(defines, "TEXT_OFFSET")
			}
		}
		for k, v := range options.prog.Defines {
			if k == "TEXT_OFFSET" && isZeroTextOffset(v) {
				delete(defines, "TEXT_OFFSET")
				continue
			}
			defines[k] = v
		}
	}

	// User overrides from target.yaml (textOffset, regions, linkerDefines) or
	// build flags (--text-offset, --*-region, -D).
	// These take precedence by being applied after TableGen and package pragma defaults.
	for k, v := range options.linkerDefines {
		if k == "TEXT_OFFSET" && isZeroTextOffset(v) {
			delete(defines, "TEXT_OFFSET")
			continue
		}
		defines[k] = v
	}

	return defines
}

// buildTagDefine names the preprocessor macro defined for a build tag:
// _GO_BUILD_TAG_ followed by the tag, with any character a macro name can't
// hold (such as the dot in go1.21) replaced by an underscore.
func buildTagDefine(tag string) string {
	return "_GO_BUILD_TAG_" + strings.Map(func(r rune) rune {
		if r == '_' || r >= '0' && r <= '9' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' {
			return r
		}
		return '_'
	}, tag)
}

func isZeroTextOffset(v string) bool {
	v = strings.TrimSpace(v)
	if v == "" {
		return true
	}
	n, err := strconv.ParseUint(v, 0, 64)
	return err == nil && n == 0
}

// regionDefines maps the linker-script region defines to the target
// metadata fields that record them.
var regionDefines = []struct {
	name  string
	field func(*elfimg.TargetMetadata) *string
}{
	{"TEXT_REGION", func(m *elfimg.TargetMetadata) *string { return &m.DefaultTextRegion }},
	{"RAM_REGION", func(m *elfimg.TargetMetadata) *string { return &m.DefaultRAMRegion }},
	{"HEAP_REGION", func(m *elfimg.TargetMetadata) *string { return &m.DefaultHeapRegion }},
	{"STACK_REGION", func(m *elfimg.TargetMetadata) *string { return &m.DefaultStackRegion }},
}

// applyRegionDefines checks the region defines against meta's memory map and
// records them in meta, so the image's .sigo.target, the size report and the
// default load address follow an overridden region.
func applyRegionDefines(defines map[string]string, meta *elfimg.TargetMetadata) error {
	if meta == nil {
		return nil
	}
	for _, rd := range regionDefines {
		region, ok := defines[rd.name]
		if !ok {
			continue
		}
		if len(meta.Memories) > 0 && !slices.ContainsFunc(meta.Memories, func(m elfimg.MemoryRegion) bool { return m.Name == region }) {
			names := make([]string, 0, len(meta.Memories))
			for _, m := range meta.Memories {
				names = append(names, m.Name)
			}
			return fmt.Errorf("%s: %s has no memory region %q; valid regions: %s",
				rd.name, meta.CPU, region, strings.Join(names, ", "))
		}
		*rd.field(meta) = region
	}
	return nil
}
