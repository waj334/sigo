package cimport

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"

	"pkg.si-go.dev/sigo/internal/go/types"
)

const cacheSchemaVersion = "cimport-v5"

// Importer resolves `"C/..."` header imports and CGo preambles into cached
// *types.Package instances backed by the bundled Clang compiler.
type Importer struct {
	cfg Config

	mu           sync.Mutex
	clangVersion string
	memCache     map[string]*ImportedPackage
	typesCache   map[string]*types.Package
	extraLDFlags []string
	seenLDFlags  map[string]bool
}

// NewImporter creates a Clang-backed C header importer for cfg.
func NewImporter(cfg Config) *Importer {
	if cfg.ClangPath == "" {
		cfg.ClangPath = "clang"
	}
	if cfg.PointerSize <= 0 {
		cfg.PointerSize = 4
	}
	return &Importer{
		cfg:         cfg,
		memCache:    make(map[string]*ImportedPackage),
		typesCache:  make(map[string]*types.Package),
		seenLDFlags: make(map[string]bool),
	}
}

// Tags returns the active Go build tags configured on this importer.
func (imp *Importer) Tags() []string {
	return imp.cfg.Tags
}

// LDFlags returns all deduplicated linker flags accumulated from `cModules`
// matched by imported C packages.
func (imp *Importer) LDFlags() []string {
	imp.mu.Lock()
	defer imp.mu.Unlock()
	out := make([]string, len(imp.extraLDFlags))
	copy(out, imp.extraLDFlags)
	return out
}

// Imported returns all ImportedPackage models loaded by this importer so far
// (useful for Phase 3 bitcode generation and Phase 5 LSP metadata).
func (imp *Importer) Imported() []*ImportedPackage {
	imp.mu.Lock()
	defer imp.mu.Unlock()
	out := make([]*ImportedPackage, 0, len(imp.memCache))
	for _, p := range imp.memCache {
		out = append(out, p)
	}
	return out
}

// ImportHeader imports a native `"C/..."` header package (e.g. `"C/stdio"`,
// `"C/lwip/pbuf"`, `"C/./myheader.h"`) and returns both its *types.Package and
// its cached ImportedPackage metadata.
func (imp *Importer) ImportHeader(importPath, importerDir string, extraCFlags []string) (*types.Package, *ImportedPackage, error) {
	resolved, err := ResolveImportPath(importPath, importerDir)
	if err != nil {
		return nil, nil, err
	}
	src := "#include " + resolved.IncludeExpr + "\n"
	return imp.importCUnit(resolved.ImportPath, resolved.PkgName, resolved.IncludeExpr, src, importerDir, extraCFlags, false)
}

// ImportPreamble imports an inline C preamble (such as a per-package
// `import "C"` comment block) as a synthetic C *types.Package.
func (imp *Importer) ImportPreamble(pkgPath, pkgName, preamble, srcDir string, extraCFlags []string) (*types.Package, *ImportedPackage, error) {
	cSource := preamble
	if strings.TrimSpace(cSource) == "" {
		cSource = "\n"
	}
	return imp.importCUnit(pkgPath, pkgName, "", cSource, srcDir, extraCFlags, true)
}

func (imp *Importer) importCUnit(
	pkgPath, pkgName, includeExpr, cSource, srcDir string,
	extraCFlags []string,
	isPreamble bool,
) (*types.Package, *ImportedPackage, error) {
	includes, cflags, modLDFlags := imp.cfg.collectModuleFlags(pkgPath)
	if srcDir != "" {
		includes = append(includes, srcDir)
	}
	allCFlags := append(cflags, extraCFlags...)

	imp.mu.Lock()
	for _, lf := range modLDFlags {
		if !imp.seenLDFlags[lf] {
			imp.seenLDFlags[lf] = true
			imp.extraLDFlags = append(imp.extraLDFlags, lf)
		}
	}
	imp.mu.Unlock()

	cacheKey := imp.computeCacheKey(pkgPath, cSource, includes, allCFlags)

	imp.mu.Lock()
	if tp, ok := imp.typesCache[cacheKey]; ok {
		ip := imp.memCache[cacheKey]
		imp.mu.Unlock()
		return tp, ip, nil
	}
	imp.mu.Unlock()

	// Try content-addressed disk cache.
	if ip := imp.readDiskCache(cacheKey); ip != nil {
		tp := BuildTypesPackage(ip)
		imp.mu.Lock()
		imp.memCache[cacheKey] = ip
		imp.typesCache[cacheKey] = tp
		imp.mu.Unlock()
		return tp, ip, nil
	}

	// Cache miss: invoke Clang to extract AST, exact layouts, macros, and header deps.
	ip, err := imp.extractWithClang(pkgPath, pkgName, includeExpr, cSource, includes, allCFlags, modLDFlags, isPreamble)
	if err != nil {
		return nil, nil, err
	}

	imp.writeDiskCache(cacheKey, ip)
	tp := BuildTypesPackage(ip)

	imp.mu.Lock()
	imp.memCache[cacheKey] = ip
	imp.typesCache[cacheKey] = tp
	imp.mu.Unlock()
	return tp, ip, nil
}

func (imp *Importer) extractWithClang(
	pkgPath, pkgName, includeExpr, cSource string,
	includes, cflags, ldflags []string,
	isPreamble bool,
) (*ImportedPackage, error) {
	tmpDir, err := os.MkdirTemp("", "sigo-cimport-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmpDir)

	unitFile := filepath.Join(tmpDir, "unit.c")
	depFile := filepath.Join(tmpDir, "unit.d")
	if err := os.WriteFile(unitFile, []byte(cSource), 0o644); err != nil {
		return nil, err
	}

	baseArgs := imp.buildClangBaseArgs(includes, cflags)

	// Step 1: AST JSON + dependency file (-MD -MF).
	astArgs := make([]string, 0, len(baseArgs)+8)
	astArgs = append(astArgs, baseArgs...)
	astArgs = append(astArgs, "-Xclang", "-ast-dump=json", "-fsyntax-only", "-MD", "-MF", depFile, unitFile)
	astJSON, err := runClang(imp.cfg.ClangPath, astArgs)
	if err != nil {
		return nil, fmt.Errorf("cimport %s: clang AST dump failed: %w", pkgPath, err)
	}

	ip, err := parseClangAST(astJSON, imp.cfg.PointerSize)
	if err != nil {
		return nil, fmt.Errorf("cimport %s: %w", pkgPath, err)
	}
	ip.PkgPath = pkgPath
	ip.PkgName = pkgName
	ip.IncludeExpr = includeExpr
	ip.ExtraLDFlags = ldflags
	if isPreamble {
		ph := sha256.Sum256([]byte(pkgPath + "\x00" + cSource))
		pkgHash := hex.EncodeToString(ph[:])[:8]
		ip.IsCGoPreamble = true
		ip.PreambleSource = cSource
		ip.PkgHash = pkgHash
		isFromPreambleFile := func(hf string) bool {
			if hf == "" {
				return true
			}
			base := filepath.Base(hf)
			return base == "unit.c" || strings.HasSuffix(hf, ".go")
		}
		for i := range ip.Funcs {
			if isFromPreambleFile(ip.Funcs[i].HeaderFile) {
				ip.Funcs[i].FromPreamble = true
			}
			if ip.Funcs[i].IsInline || (ip.Funcs[i].IsStatic && ip.Funcs[i].FromPreamble) {
				ip.Funcs[i].LinkName = "__sigo_cinline_" + pkgHash + "_" + ip.Funcs[i].Name
			}
		}
		for i := range ip.Vars {
			if isFromPreambleFile(ip.Vars[i].HeaderFile) {
				ip.Vars[i].FromPreamble = true
			}
		}
	}

	if depBytes, err := os.ReadFile(depFile); err == nil {
		ip.Deps = parseDepFile(string(depBytes), tmpDir)
	}

	// Step 2: exact target struct/union record layouts (only if complete records exist).
	if probeSrc, ok := buildLayoutProbeSource(cSource, ip.Types); ok {
		probeFile := filepath.Join(tmpDir, "layout_probe.c")
		if err := os.WriteFile(probeFile, []byte(probeSrc), 0o644); err == nil {
			layoutArgs := make([]string, 0, len(baseArgs)+6)
			layoutArgs = append(layoutArgs, baseArgs...)
			layoutArgs = append(layoutArgs, "-Xclang", "-fdump-record-layouts", "-fsyntax-only", probeFile)
			if layoutOut, lerr := runClang(imp.cfg.ClangPath, layoutArgs); lerr == nil {
				layouts := parseRecordLayouts(string(layoutOut))
				applyRecordLayouts(ip, layouts)
			}
		}
	}

	// Step 3: #define macro constants via `clang -dM -E`.
	macroArgs := make([]string, 0, len(baseArgs)+4)
	macroArgs = append(macroArgs, baseArgs...)
	macroArgs = append(macroArgs, "-dM", "-E", unitFile)
	if macroOut, merr := runClang(imp.cfg.ClangPath, macroArgs); merr == nil {
		skip := make(map[string]bool, len(ip.Types)+len(ip.Funcs)+len(ip.Vars)+len(ip.Consts))
		for _, t := range ip.Types {
			skip[t.Name] = true
		}
		for _, f := range ip.Funcs {
			skip[f.Name] = true
		}
		for _, v := range ip.Vars {
			skip[v.Name] = true
		}
		for _, c := range ip.Consts {
			skip[c.Name] = true
		}
		ip.Consts = append(ip.Consts, extractMacroConstants(string(macroOut), skip)...)
	}

	return ip, nil
}

func (imp *Importer) buildClangBaseArgs(includes, cflags []string) []string {
	args := make([]string, 0, len(imp.cfg.TargetFlags)+len(includes)+len(cflags)+2)
	args = append(args, imp.cfg.TargetFlags...)
	for _, inc := range includes {
		if inc != "" {
			args = append(args, "-I"+inc)
		}
	}
	args = append(args, cflags...)
	return args
}

func runClang(clangBin string, args []string) ([]byte, error) {
	cmd := exec.Command(clangBin, args...)
	out, err := cmd.Output()
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			return nil, fmt.Errorf("%s\n%s", err, strings.TrimSpace(string(ee.Stderr)))
		}
		return nil, err
	}
	return out, nil
}

func (imp *Importer) getClangVersion() string {
	imp.mu.Lock()
	defer imp.mu.Unlock()
	if imp.clangVersion != "" {
		return imp.clangVersion
	}
	if out, err := exec.Command(imp.cfg.ClangPath, "--version").Output(); err == nil {
		line := strings.TrimSpace(strings.SplitN(string(out), "\n", 2)[0])
		imp.clangVersion = line
	} else {
		imp.clangVersion = imp.cfg.ClangPath
	}
	return imp.clangVersion
}

func (imp *Importer) computeCacheKey(pkgPath, cSource string, includes, cflags []string) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s\nclang=%s\nptr=%d\npkg=%s\n", cacheSchemaVersion, imp.getClangVersion(), imp.cfg.PointerSize, pkgPath)
	for _, f := range imp.cfg.TargetFlags {
		fmt.Fprintf(h, "tf=%s\n", f)
	}
	for _, inc := range includes {
		fmt.Fprintf(h, "I=%s\n", inc)
	}
	for _, cf := range cflags {
		fmt.Fprintf(h, "cf=%s\n", cf)
	}
	fmt.Fprintf(h, "src=\n%s\n", cSource)
	return hex.EncodeToString(h.Sum(nil))
}

func (imp *Importer) readDiskCache(key string) *ImportedPackage {
	if imp.cfg.CacheDir == "" {
		return nil
	}
	path := filepath.Join(imp.cfg.CacheDir, key+".json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var ip ImportedPackage
	if err := json.Unmarshal(data, &ip); err != nil {
		return nil
	}
	for _, dep := range ip.Deps {
		fi, err := os.Stat(dep.Path)
		if err != nil || fi.Size() != dep.Size || fi.ModTime().UnixNano() != dep.ModNano {
			return nil
		}
	}
	return &ip
}

func (imp *Importer) writeDiskCache(key string, ip *ImportedPackage) {
	if imp.cfg.CacheDir == "" {
		return
	}
	if err := os.MkdirAll(imp.cfg.CacheDir, 0o755); err != nil {
		return
	}
	data, err := json.Marshal(ip)
	if err != nil {
		return
	}
	dst := filepath.Join(imp.cfg.CacheDir, key+".json")
	tmp := dst + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return
	}
	_ = os.Rename(tmp, dst)
}
