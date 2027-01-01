package builder

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"pkg.si-go.dev/sigo/internal/go/types"
	"slices"
	"sort"
	"strings"
	"sync"

	"pkg.si-go.dev/go-mlir/mlir"
	"pkg.si-go.dev/sigo/compiler/ssa"
	"pkg.si-go.dev/sigo/goir/binding/goir"
	"pkg.si-go.dev/sigo/internal/version"
)

const goirPkgCacheSchemaVersion = "v1"

var (
	compilerFingerprintOnce sync.Once
	compilerFingerprintVal  string
)

func executableFingerprintForPath(exe string) string {
	h := sha256.New()
	_, _ = h.Write([]byte(version.Full() + "\n"))
	if exe != "" {
		if resolved, rErr := filepath.EvalSymlinks(exe); rErr == nil {
			exe = resolved
		}
		if info, sErr := os.Stat(exe); sErr == nil {
			// Hash size and mtime without the executable path so hardlinks
			// (such as QEMURunner's build/.sigoc-langtest-<pid>) share the same
			// cache fingerprint as bin/sigoc while rebuilds still invalidate.
			fmt.Fprintf(h, "%d\x00%d\n", info.Size(), info.ModTime().UnixNano())
		}
	}
	return hex.EncodeToString(h.Sum(nil))[:24]
}

// compilerExecutableFingerprint returns a stable digest identifying the
// currently running sigoc binary so rebuilding the compiler automatically
// invalidates GoIR bytecode and LLVM object caches.
func compilerExecutableFingerprint() string {
	compilerFingerprintOnce.Do(func() {
		exe, _ := os.Executable()
		compilerFingerprintVal = executableFingerprintForPath(exe)
	})
	return compilerFingerprintVal
}

func computeGoIRTargetCfgHash(
	triplet string,
	cpuType string,
	fpuType string,
	floatMode string,
	features []string,
	pointerAlignment int64,
	stackAlignment int64,
	freestanding bool,
	safetyMode string,
	generateDebugInfo bool,
	tags []string,
) string {
	h := sha256.New()
	sortedTags := slices.Clone(tags)
	slices.Sort(sortedTags)
	sortedFeatures := slices.Clone(features)
	slices.Sort(sortedFeatures)

	fmt.Fprintf(h, "goir-cfg-%s\n", goirPkgCacheSchemaVersion)
	fmt.Fprintf(h, "compiler=%s\n", compilerExecutableFingerprint())
	fmt.Fprintf(h, "triple=%s\ncpu=%s\nfpu=%s\nfloat=%s\n", triplet, cpuType, fpuType, floatMode)
	fmt.Fprintf(h, "features=%s\n", strings.Join(sortedFeatures, ","))
	fmt.Fprintf(h, "align=%d,%d\n", pointerAlignment, stackAlignment)
	fmt.Fprintf(h, "freestanding=%t\nsafety=%s\ndebug=%t\n", freestanding, safetyMode, generateDebugInfo)
	fmt.Fprintf(h, "tags=%s\n", strings.Join(sortedTags, ","))
	return hex.EncodeToString(h.Sum(nil))[:24]
}

func mapLogicalCachePath(p string, pathMappings map[string]string) string {
	clean := filepath.Clean(p)
	bestPrefix := ""
	bestReplacement := ""
	for srcPrefix, dstPrefix := range pathMappings {
		srcClean := filepath.Clean(srcPrefix)
		if rel, err := filepath.Rel(srcClean, clean); err == nil && !strings.HasPrefix(rel, "..") {
			if len(srcClean) > len(bestPrefix) {
				bestPrefix = srcClean
				bestReplacement = filepath.Join(dstPrefix, rel)
			}
		}
	}
	if bestPrefix != "" {
		return filepath.ToSlash(filepath.Clean(bestReplacement))
	}
	return filepath.ToSlash(clean)
}

func computePackageGoIRHashes(
	program *ssa.Program,
	targetCfgHash string,
	pathMappings map[string]string,
) map[string]string {
	hashes := make(map[string]string, len(program.OrderedPackages))

	for _, pkg := range program.OrderedPackages {
		h := sha256.New()
		fmt.Fprintf(h, "goir-pkg-%s\n", goirPkgCacheSchemaVersion)
		fmt.Fprintf(h, "cfg=%s\n", targetCfgHash)
		fmt.Fprintf(h, "pkg=%s\nname=%s\n", pkg.PkgPath, pkg.Name)
		isRootMain := program.RootPackage != nil && pkg.PkgPath == program.RootPackage.PkgPath
		fmt.Fprintf(h, "rootMain=%t\n", isRootMain)
		if isRootMain {
			fmt.Fprintf(h, "mainFunc=%s\n", program.MainFunc)
		}
		fmt.Fprintf(h, "trusted=%t\nsafe=%t\n", program.TrustedPackages[pkg.PkgPath], program.SafePackages[pkg.PkgPath])

		// Hash Go source files.
		fileSet := map[string]struct{}{}
		for _, f := range pkg.CompiledGoFiles {
			fileSet[filepath.Clean(f)] = struct{}{}
		}
		for _, f := range pkg.GoFiles {
			fileSet[filepath.Clean(f)] = struct{}{}
		}
		goFiles := make([]string, 0, len(fileSet))
		for f := range fileSet {
			goFiles = append(goFiles, f)
		}
		sort.Strings(goFiles)

		for _, f := range goFiles {
			logical := mapLogicalCachePath(f, pathMappings)
			data, err := os.ReadFile(f)
			if err != nil {
				fmt.Fprintf(h, "file-err=%s:%v\n", logical, err)
				continue
			}
			fh := sha256.Sum256(data)
			fmt.Fprintf(h, "file=%s\x00%x\n", logical, fh)
		}

		// Hash imported C headers/preambles and their transitive header dep stamps
		// so edits to `#include`d `.h` files invalidate this package's GoIR cache.
		if len(pkg.CImports) > 0 {
			cPaths := make([]string, 0, len(pkg.CImports))
			for cp := range pkg.CImports {
				cPaths = append(cPaths, cp)
			}
			sort.Strings(cPaths)
			for _, cp := range cPaths {
				ip := pkg.CImports[cp]
				if ip == nil {
					continue
				}
				fmt.Fprintf(h, "cimport=%s\x00%s\x00%s\n", cp, ip.IncludeExpr, ip.PkgHash)
				for _, dep := range ip.Deps {
					fmt.Fprintf(h, "cdep=%s\x00%d\x00%d\n", dep.Path, dep.Size, dep.ModNano)
				}
			}
		}

		// Hash //go:embed and //sigo:asset resolved payloads for this package.
		prefix := pkg.PkgPath + "."
		var embedSyms []string
		for sym := range program.EmbedContents {
			if strings.HasPrefix(sym, prefix) {
				embedSyms = append(embedSyms, sym)
			}
		}
		sort.Strings(embedSyms)
		for _, sym := range embedSyms {
			eh := sha256.Sum256(program.EmbedContents[sym])
			fmt.Fprintf(h, "embed=%s\x00%x\n", sym, eh)
		}

		// Hash SymbolInfo directives (linknames, exports, sections, ownership).
		if symDigest := program.Symbols.DigestForPackage(pkg.PkgPath); symDigest != "" {
			fmt.Fprintf(h, "syms=%s\n", symDigest)
		}

		// Hash transitive dependency digests (topological order ensures every
		// imported package already has its hash computed).
		impPaths := make([]string, 0, len(pkg.Imports)+1)
		seenImp := map[string]bool{}
		if pkg.PkgPath != "runtime" && hashes["runtime"] != "" {
			impPaths = append(impPaths, "runtime")
			seenImp["runtime"] = true
		}
		for impPath := range pkg.Imports {
			if impPath == "C" || impPath == pkg.PkgPath || seenImp[impPath] {
				continue
			}
			seenImp[impPath] = true
			impPaths = append(impPaths, impPath)
		}
		sort.Strings(impPaths)
		for _, impPath := range impPaths {
			fmt.Fprintf(h, "dep=%s\x00%s\n", impPath, hashes[impPath])
		}

		hashes[pkg.PkgPath] = hex.EncodeToString(h.Sum(nil))[:32]
	}

	return hashes
}

type goirCacheConfig struct {
	mlirCtx           mlir.Context
	mlirModule        mlir.Module
	targetLayout      mlir.LLVMTargetDataRef
	triplet           string
	sizes             *types.StdSizes
	program           *ssa.Program
	pathMappings      map[string]string
	options           BuildOptions
	targetCfgHash     string
	generateDebugInfo bool
}

// generatePackagesWithCache builds or loads cached per-package GoIR MLIR
// bytecode (.goir.bc) modules under $SIGOCACHE/goir-pkg-v1/<targetCfgHash>/,
// splices them into cfg.mlirModule in OrderedPackages dependency order with
// exact package initialization priority offsets, and finalizes merged symbols
// so the entire downstream whole-program GoIR pipeline sees a single unified
// module identical to monolithic compilation.
func generatePackagesWithCache(ctx context.Context, cfg goirCacheConfig) error {
	cacheDir := filepath.Join(sigoCacheRoot(cfg.options.Environment), "goir-pkg-v1", cfg.targetCfgHash)
	_ = os.MkdirAll(cacheDir, 0o755)

	pkgHashes := computePackageGoIRHashes(cfg.program, cfg.targetCfgHash, cfg.pathMappings)

	priorityBase := int32(0)
	for _, pkg := range cfg.program.OrderedPackages {
		if err := ctx.Err(); err != nil {
			return err
		}

		pkgHash := pkgHashes[pkg.PkgPath]
		bcPath := filepath.Join(cacheDir, pkgHash+".goir.bc")
		span := int32(ssa.PackageInitPrioritySpan(pkg))

		// Attempt cache hit first.
		if _, statErr := os.Stat(bcPath); statErr == nil {
			if loadErr := goir.LoadAndSpliceModuleBytecode(cfg.mlirModule, bcPath, priorityBase); loadErr == nil {
				priorityBase += span
				continue
			}
			// Corrupt or incompatible cache entry: remove and rebuild cleanly.
			_ = os.Remove(bcPath)
		}

		// Cache miss: emit this single package into an isolated GoIR module,
		// persist it atomically as MLIR bytecode, and splice in-memory.
		pkgModule := mlir.NewModule(mlir.NewUnknownLoc(cfg.mlirCtx))
		goir.SetTargetDataLayout(pkgModule, cfg.targetLayout)
		goir.SetTargetTriple(pkgModule, cfg.triplet)

		b := ssa.NewBuilder(ssa.Config{
			NumWorkers:      cfg.options.NumJobs,
			Fset:            cfg.program.FileSet,
			Ctx:             cfg.mlirCtx,
			Sizes:           cfg.sizes,
			Module:          pkgModule,
			Program:         cfg.program,
			PathMappings:    cfg.pathMappings,
			SafetyMode:      cfg.options.SafetyMode,
			NoDebugInfo:     !cfg.generateDebugInfo,
			EmitOnlyPackage: pkg.PkgPath,
		})
		if err := b.GeneratePackages(ctx, cfg.program.OrderedPackages); err != nil {
			pkgModule.Destroy()
			return err
		}

		// Write bytecode atomically (best-effort; ignore read-only cache failures).
		if tmp, tErr := os.CreateTemp(cacheDir, pkgHash+"-*.tmp"); tErr == nil {
			tmpPath := tmp.Name()
			_ = tmp.Close()
			if wErr := goir.WriteModuleBytecode(pkgModule, tmpPath); wErr == nil {
				if rErr := os.Rename(tmpPath, bcPath); rErr != nil {
					_ = os.Remove(tmpPath)
				}
			} else {
				_ = os.Remove(tmpPath)
			}
		}

		goir.SpliceAndShiftModule(cfg.mlirModule, pkgModule, priorityBase)
		pkgModule.Destroy()
		priorityBase += span
	}

	goir.FinalizeMergedModule(cfg.mlirModule)
	return nil
}

func copyFileBytes(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		_ = os.Remove(dst)
		return err
	}
	return out.Close()
}
