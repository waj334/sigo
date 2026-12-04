package builder

import (
	"path/filepath"
	"strconv"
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

	// User overrides from build flags (e.g., --ram=SRAM1).
	// These take precedence by being applied after the TableGen defaults.
	for k, v := range options.linkerDefines {
		defines[k] = v
	}

	return defines
}
