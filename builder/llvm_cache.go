package builder

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/goir/binding/goir"
)

type partitionedLLVMConfig struct {
	llvmModule       mlir.LLVMModuleRef
	targetMachine    mlir.LLVMTargetMachineRef
	newTargetMachine func() mlir.LLVMTargetMachineRef
	triplet          string
	archType         string
	cpuType          string
	fpuType          string
	features         []string
	tags             []string
	options          BuildOptions
}

// compilePartitionedLLVMObjects splits llvmModule into deterministic
// package-group partitions (runtime, chip/board/drivers, stdlib, app), hashes
// each partition's post-lowering LLVM bitcode, reuses cached .o files from
// $SIGOCACHE/llvm-part-v1/, and optimizes + emits any cache-miss partitions in
// parallel. Only invoked for -O0 or explicit --incremental dev builds.
func compilePartitionedLLVMObjects(cfg partitionedLLVMConfig) ([]string, error) {
	sortedFeatures := slices.Clone(cfg.features)
	slices.Sort(sortedFeatures)
	cfgKey := fmt.Sprintf(
		"compiler=%s|triple=%s|cpu=%s|fpu=%s|float=%s|features=%s|opt=%s|nilguard=%t|debug=%t",
		compilerExecutableFingerprint(),
		cfg.triplet,
		cfg.cpuType,
		cfg.fpuType,
		cfg.options.Float,
		strings.Join(sortedFeatures, ","),
		normalizeOptimizationLevel(cfg.options.Optimization),
		slices.Contains(cfg.tags, "nilguard"),
		cfg.options.GenerateDebugInfo,
	)

	// Run AlwaysInlinerPass across the unified module before partitioning so
	// cross-partition alwaysinline runtime helpers (such as runtime.nilcheck)
	// inline identically to monolithic -O0 builds (preserving leaf-function
	// lr/ra registers for fault unwinding and DWARF debuggers).
	inlineOpts := mlir.NewPassBuilderOptions()
	inlineErr := mlir.LLVMRunPasses(cfg.llvmModule, "always-inline", cfg.targetMachine, inlineOpts)
	inlineOpts.Dispose()
	if inlineErr != nil {
		return nil, errors.Join(ErrCodeGeneratorError, inlineErr)
	}

	parts, err := goir.SplitLLVMModuleToPartitions(cfg.llvmModule, cfgKey)
	if err != nil {
		return nil, errors.Join(ErrCodeGeneratorError, err)
	}

	cacheDir := filepath.Join(sigoCacheRoot(cfg.options.Environment), "llvm-part-v1")
	_ = os.MkdirAll(cacheDir, 0o755)

	outObjs := make([]string, len(parts))
	partErrs := make([]error, len(parts))

	workers := cfg.options.NumJobs
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	if workers < 1 {
		workers = 1
	}
	if workers > len(parts) && len(parts) > 0 {
		workers = len(parts)
	}

	sem := make(chan struct{}, max(1, workers))
	var wg sync.WaitGroup

	for i, part := range parts {
		objOut := filepath.Join(cfg.options.BuildDir, fmt.Sprintf("firmware-part-%d.o", part.PartIndex))
		outObjs[i] = objOut
		cacheObj := filepath.Join(cacheDir, part.HashHex+".o")

		// Fast path: reuse cached compiled object file without spinning up LLVM.
		if _, statErr := os.Stat(cacheObj); statErr == nil {
			if cErr := copyFileBytes(cacheObj, objOut); cErr == nil {
				continue
			}
		}

		wg.Add(1)
		go func(idx int, p goir.LLVMPartition, dstObj, cachedPath string) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			partCtx := mlir.NewLLVMContext()
			defer partCtx.Dispose()

			partMod, pErr := goir.ParseLLVMBitcodeModule(partCtx, p.Bitcode)
			if pErr != nil {
				partErrs[idx] = errors.Join(ErrCodeGeneratorError, pErr)
				return
			}
			defer partMod.Dispose()

			partTM := cfg.newTargetMachine()
			defer partTM.Dispose()

			partDL := mlir.NewTargetDataLayout(partTM)
			defer partDL.Dispose()

			if optErr := optimize(partMod, cfg.options.Optimization, partTM); optErr != nil {
				partErrs[idx] = errors.Join(ErrCodeGeneratorError, optErr)
				return
			}
			ensureARMFramePointers(partMod, partDL, cfg.archType)

			if emitErr := partTM.EmitToFile(partMod, dstObj, mlir.LLVMObjectFile); emitErr != nil {
				partErrs[idx] = errors.Join(ErrCodeGeneratorError, emitErr)
				return
			}

			// Persist atomically into the partition object cache (best effort).
			if tmp, tErr := os.CreateTemp(cacheDir, p.HashHex+"-*.tmp"); tErr == nil {
				tmpPath := tmp.Name()
				_ = tmp.Close()
				if copyFileBytes(dstObj, tmpPath) == nil {
					if rErr := os.Rename(tmpPath, cachedPath); rErr != nil {
						_ = os.Remove(tmpPath)
					}
				} else {
					_ = os.Remove(tmpPath)
				}
			}
		}(i, part, objOut, cacheObj)
	}

	wg.Wait()

	for _, pErr := range partErrs {
		if pErr != nil {
			return nil, pErr
		}
	}

	return outObjs, nil
}
