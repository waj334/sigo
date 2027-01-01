package builder

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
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
	overlay := program.CGoOverlay()
	hashes := make(map[string]string, len(program.OrderedPackages))

	// Index overlay files by parent directory so synthetic _cgo_sigo_generated.go
	// files are always hashed into their owning package even if CompiledGoFiles
	// lists paths differently.
	overlayByDir := map[string][]string{}
	for path := range overlay {
		dir := filepath.Clean(filepath.Dir(path))
		overlayByDir[dir] = append(overlayByDir[dir], path)
	}
	for dir := range overlayByDir {
		sort.Strings(overlayByDir[dir])
	}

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

		// Hash Go source files (preferring CGo overlay contents when present).
		fileSet := map[string]struct{}{}
		for _, f := range pkg.CompiledGoFiles {
			fileSet[filepath.Clean(f)] = struct{}{}
		}
		for _, f := range pkg.GoFiles {
			fileSet[filepath.Clean(f)] = struct{}{}
		}
		if pkg.Dir != "" {
			for _, f := range overlayByDir[filepath.Clean(pkg.Dir)] {
				fileSet[filepath.Clean(f)] = struct{}{}
			}
		}
		goFiles := make([]string, 0, len(fileSet))
		for f := range fileSet {
			goFiles = append(goFiles, f)
		}
		sort.Strings(goFiles)

		for _, f := range goFiles {
			logical := mapLogicalCachePath(f, pathMappings)
			data, inOverlay := overlay[f]
			if !inOverlay {
				var err error
				data, err = os.ReadFile(f)
				if err != nil {
					fmt.Fprintf(h, "file-err=%s:%v\n", logical, err)
					continue
				}
			}
			fh := sha256.Sum256(data)
			fmt.Fprintf(h, "file=%s\x00%x\n", logical, fh)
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

type cgoPreambleCacheMeta struct {
	Deps []cgoDepStamp `json:"deps"`
}

type cgoDepStamp struct {
	Path  string `json:"path"`
	Size  int64  `json:"size"`
	MTime int64  `json:"mtime"`
}

// parseMakeDepFile extracts prerequisite header paths from a clang -MD -MF .d file.
func parseMakeDepFile(data []byte) []string {
	text := strings.ReplaceAll(string(data), "\\\r\n", " ")
	text = strings.ReplaceAll(text, "\\\n", " ")
	_, rhs, ok := strings.Cut(text, ":")
	if !ok {
		return nil
	}
	var out []string
	seen := map[string]bool{}
	for _, field := range strings.Fields(rhs) {
		p := filepath.Clean(field)
		if p == "" || seen[p] {
			continue
		}
		seen[p] = true
		out = append(out, p)
	}
	sort.Strings(out)
	return out
}

func cgoDepsUpToDate(deps []cgoDepStamp) bool {
	for _, d := range deps {
		info, err := os.Stat(d.Path)
		if err != nil || info.Size() != d.Size || info.ModTime().UnixNano() != d.MTime {
			return false
		}
	}
	return true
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

// compileOrCacheCPreamble compiles preamble into preambleObjFile, reusing a
// cached .o under $SIGOCACHE/cgo-v1/ whenever the preamble text, compiler
// flags, and every transitively included C header (.d manifest) are unchanged.
func compileOrCacheCPreamble(
	options BuildOptions,
	ccPath string,
	clangBaseArgs []string,
	preamble string,
	preambleC string,
	preambleObjFile string,
) error {
	if err := os.WriteFile(preambleC, []byte(preamble), 0o644); err != nil {
		return fmt.Errorf("writing preamble: %w", err)
	}

	useCache := !cacheDisabled(options)
	var cacheDir, cacheObj, cacheMeta string
	if useCache {
		h := sha256.New()
		fmt.Fprintf(h, "cgo-preamble-v1\ncc=%s\n", ccPath)
		if info, err := os.Stat(ccPath); err == nil {
			fmt.Fprintf(h, "cc-meta=%d:%d\n", info.Size(), info.ModTime().UnixNano())
		}
		for _, a := range clangBaseArgs {
			fmt.Fprintf(h, "arg=%s\n", a)
		}
		fmt.Fprintf(h, "src=\n%s\n", preamble)
		key := hex.EncodeToString(h.Sum(nil))[:32]
		cacheDir = filepath.Join(sigoCacheRoot(options.Environment), "cgo-v1")
		cacheObj = filepath.Join(cacheDir, key+".o")
		cacheMeta = filepath.Join(cacheDir, key+".meta.json")

		if metaBytes, err := os.ReadFile(cacheMeta); err == nil {
			var meta cgoPreambleCacheMeta
			if json.Unmarshal(metaBytes, &meta) == nil && cgoDepsUpToDate(meta.Deps) {
				if _, sErr := os.Stat(cacheObj); sErr == nil {
					if cErr := copyFileBytes(cacheObj, preambleObjFile); cErr == nil {
						return nil
					}
				}
			}
		}
	}

	depFile := preambleObjFile + ".d"
	args := make([]string, 0, len(clangBaseArgs)+8)
	args = append(args, clangBaseArgs...)
	args = append(args, "-c", preambleC, "-o", preambleObjFile)
	if useCache {
		args = append(args, "-MD", "-MF", depFile)
	}

	clangCmd := exec.Command(ccPath, args...)
	clangCmd.Stderr = options.stderr()
	if err := clangCmd.Run(); err != nil {
		if !options.Quiet {
			fmt.Println()
			fmt.Println("Command failed:", clangCmd.String())
		}
		return fmt.Errorf("C preamble compilation failed: %w", err)
	}

	if useCache {
		if depBytes, err := os.ReadFile(depFile); err == nil {
			depPaths := parseMakeDepFile(depBytes)
			meta := cgoPreambleCacheMeta{Deps: make([]cgoDepStamp, 0, len(depPaths))}
			allOK := true
			for _, dp := range depPaths {
				if filepath.Clean(dp) == filepath.Clean(preambleC) {
					continue
				}
				info, sErr := os.Stat(dp)
				if sErr != nil {
					allOK = false
					break
				}
				meta.Deps = append(meta.Deps, cgoDepStamp{
					Path:  dp,
					Size:  info.Size(),
					MTime: info.ModTime().UnixNano(),
				})
			}
			if allOK && os.MkdirAll(cacheDir, 0o755) == nil {
				if tmpObj, tErr := os.CreateTemp(cacheDir, "preamble-*.tmp"); tErr == nil {
					tmpObjPath := tmpObj.Name()
					_ = tmpObj.Close()
					if copyFileBytes(preambleObjFile, tmpObjPath) == nil {
						_ = os.Rename(tmpObjPath, cacheObj)
					} else {
						_ = os.Remove(tmpObjPath)
					}
				}
				if rawMeta, mErr := json.Marshal(meta); mErr == nil {
					if tmpMeta, tErr := os.CreateTemp(cacheDir, "preamble-meta-*.tmp"); tErr == nil {
						tmpMetaPath := tmpMeta.Name()
						_, wErr := tmpMeta.Write(rawMeta)
						cErr := tmpMeta.Close()
						if wErr == nil && cErr == nil {
							_ = os.Rename(tmpMetaPath, cacheMeta)
						} else {
							_ = os.Remove(tmpMetaPath)
						}
					}
				}
			}
		}
	}

	return nil
}
