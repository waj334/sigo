package builder

import (
	"fmt"
	"path/filepath"
	"strconv"
	"strings"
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

	// Explicit linkOptions fields if set.
	if options.ramRegion != "" {
		defines["RAM_REGION"] = options.ramRegion
	}
	if options.heapRegion != "" {
		defines["HEAP_REGION"] = options.heapRegion
	}
	if options.stackRegion != "" {
		defines["STACK_REGION"] = options.stackRegion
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

	// User overrides from target.yaml or build flags (e.g., --text-offset=0, --ram=SRAM1).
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

func isZeroTextOffset(v string) bool {
	v = strings.TrimSpace(v)
	if v == "" {
		return true
	}
	n, err := strconv.ParseUint(v, 0, 64)
	return err == nil && n == 0
}
