package lsp

import (
	"context"
	"fmt"
	"go/build"
	"go/build/constraint"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"pkg.si-go.dev/sigo/compiler/check"
	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/scanner"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
)

// DirectiveDoc describes a compiler directive for LSP completion.
type DirectiveDoc struct {
	Name     string
	Prefixes []string
	Syntax   string
	Doc      string
}

// Config configures target-aware analysis for the SiGo LSP workspace.
type Config struct {
	RootDir      string
	GoRoot       string
	StdlibRoots  []string // Ordered stdlib `src/` roots (e.g. $SIGOROOT/src, $SDKROOT/src, host $GOROOT/src)
	GOOS         string
	GOARCH       string
	ClangPath    string
	TargetFlags  []string
	IncludePaths []string
	CModules     []cimport.CModuleConfig
	CacheDir     string
	PointerSize  int64
	Tags         []string
	Version      string
	Directives   []DirectiveDoc
}

// PackageAnalysis holds the parsed ASTs, type-checker info, C header imports,
// and diagnostics for a single Go package directory.
type PackageAnalysis struct {
	Dir         string
	Fset        *token.FileSet
	Files       map[string]*ast.File
	Sources     map[string]string
	Pkg         *types.Package
	Info        *types.Info
	CImported   map[string]*cimport.ImportedPackage
	Diagnostics map[string][]Diagnostic
}

type moduleInfo struct {
	root string
	path string
}

// Workspace manages open files, cached stdlib/dependency type info, and
// Clang-backed C header imports for the LSP server.
type Workspace struct {
	cfg Config

	mu          sync.RWMutex
	docs        map[string]string // abs file path -> in-memory source
	pkgCache    map[string]*types.Package
	loading     map[string]bool
	cImporter   *cimport.Importer
	tagSet      map[string]bool
	tagsSlice   []string
	stdlibRoots []string
	goos        string
	goarch      string
	moduleRoot  string
	modulePath  string
	dirModCache map[string]moduleInfo
	modListMap  map[string]map[string]string // moduleRoot -> (modPath -> dir)
	sizes       types.Sizes
}

// NewWorkspace constructs a Workspace for cfg.
func NewWorkspace(cfg Config) *Workspace {
	if cfg.PointerSize <= 0 {
		cfg.PointerSize = 4
	}
	goos := cfg.GOOS
	if goos == "" {
		goos = "linux"
	}
	goarch := cfg.GOARCH
	if goarch == "" {
		goarch = "arm"
	}

	tagSet := make(map[string]bool, len(cfg.Tags)+4)
	var tagsSlice []string
	addTag := func(t string) {
		t = strings.TrimSpace(t)
		if t != "" && !tagSet[t] {
			tagSet[t] = true
			tagsSlice = append(tagsSlice, t)
		}
	}
	for _, t := range cfg.Tags {
		addTag(t)
	}
	addTag("baremetal")
	addTag("sigo")

	var stdlibRoots []string
	seenStd := map[string]bool{}
	addStdRoot := func(dir string) {
		if dir == "" {
			return
		}
		clean := filepath.Clean(dir)
		if seenStd[clean] {
			return
		}
		if st, err := os.Stat(clean); err == nil && st.IsDir() {
			seenStd[clean] = true
			stdlibRoots = append(stdlibRoots, clean)
		}
	}
	for _, r := range cfg.StdlibRoots {
		addStdRoot(r)
	}
	if cfg.GoRoot != "" {
		addStdRoot(filepath.Join(cfg.GoRoot, "src"))
		addStdRoot(filepath.Join(cfg.GoRoot, "root", "src"))
	}

	var cImp *cimport.Importer
	if cfg.ClangPath != "" || len(cfg.IncludePaths) > 0 {
		cImp = cimport.NewImporter(cimport.Config{
			ClangPath:    cfg.ClangPath,
			TargetFlags:  cfg.TargetFlags,
			IncludePaths: cfg.IncludePaths,
			CModules:     cfg.CModules,
			CacheDir:     cfg.CacheDir,
			Tags:         tagsSlice,
			PointerSize:  cfg.PointerSize,
		})
	}

	w := &Workspace{
		cfg:         cfg,
		docs:        make(map[string]string),
		pkgCache:    make(map[string]*types.Package),
		loading:     make(map[string]bool),
		cImporter:   cImp,
		tagSet:      tagSet,
		tagsSlice:   tagsSlice,
		stdlibRoots: stdlibRoots,
		goos:        goos,
		goarch:      goarch,
		dirModCache: make(map[string]moduleInfo),
		modListMap:  make(map[string]map[string]string),
		sizes: &types.StdSizes{
			WordSize: cfg.PointerSize,
			MaxAlign: cfg.PointerSize,
		},
	}
	if cfg.RootDir != "" {
		w.detectModule(cfg.RootDir)
	}
	return w
}

func (w *Workspace) detectModule(startDir string) {
	info := w.findModuleForDir(startDir)
	if info.root != "" {
		w.moduleRoot = info.root
		w.modulePath = info.path
	}
}

func (w *Workspace) stdlibPkgPathForDir(pkgDir string) (string, bool) {
	cleanDir := filepath.Clean(pkgDir)
	for _, root := range w.stdlibRoots {
		rel, err := filepath.Rel(root, cleanDir)
		if err == nil && rel != "." && !strings.HasPrefix(rel, "..") {
			return filepath.ToSlash(rel), true
		}
	}
	return "", false
}

func (w *Workspace) findModuleForDir(startDir string) moduleInfo {
	clean := filepath.Clean(startDir)
	w.mu.RLock()
	if cached, ok := w.dirModCache[clean]; ok {
		w.mu.RUnlock()
		return cached
	}
	w.mu.RUnlock()

	// Files inside a stdlib root (e.g. $SIGOROOT/src/net/backend/lwip) belong
	// to the standard library, not to the enclosing $SIGOROOT/go.mod compiler module.
	if _, isStd := w.stdlibPkgPathForDir(clean); isStd {
		return moduleInfo{}
	}

	dir := clean
	var found moduleInfo
	for {
		modPath := filepath.Join(dir, "go.mod")
		if data, err := os.ReadFile(modPath); err == nil {
			found.root = dir
			for _, line := range strings.Split(string(data), "\n") {
				line = strings.TrimSpace(line)
				if rest, ok := strings.CutPrefix(line, "module "); ok {
					found.path = strings.Trim(strings.TrimSpace(rest), `"`)
					break
				}
			}
			break
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}

	w.mu.Lock()
	w.dirModCache[clean] = found
	w.mu.Unlock()
	return found
}

func (w *Workspace) moduleDirsFor(modRoot string) map[string]string {
	if modRoot == "" {
		return nil
	}
	w.mu.RLock()
	if cached, ok := w.modListMap[modRoot]; ok {
		w.mu.RUnlock()
		return cached
	}
	w.mu.RUnlock()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, "go", "list", "-e", "-m", "-f", "{{.Path}}\t{{.Dir}}", "all")
	cmd.Dir = modRoot
	out, err := cmd.Output()
	result := make(map[string]string)
	if err == nil {
		for _, line := range strings.Split(string(out), "\n") {
			parts := strings.SplitN(strings.TrimSpace(line), "\t", 2)
			if len(parts) == 2 && parts[0] != "" && parts[1] != "" {
				result[parts[0]] = parts[1]
			}
		}
	}

	w.mu.Lock()
	w.modListMap[modRoot] = result
	w.mu.Unlock()
	return result
}

func (w *Workspace) SetDocument(path, text string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	clean := filepath.Clean(path)
	w.docs[clean] = text
	if w.moduleRoot == "" {
		dir := filepath.Dir(clean)
		w.mu.Unlock()
		w.detectModule(dir)
		w.mu.Lock()
	}
}

func (w *Workspace) DeleteDocument(path string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	delete(w.docs, filepath.Clean(path))
}

func (w *Workspace) GetDocument(path string) (string, bool) {
	w.mu.RLock()
	defer w.mu.RUnlock()
	s, ok := w.docs[filepath.Clean(path)]
	return s, ok
}

// AnalyzeFile parses, type-checks (including native C packages), and runs
// SiGo compiler/check diagnostics for the package containing absFilePath.
func (w *Workspace) AnalyzeFile(absFilePath string) *PackageAnalysis {
	absFilePath = filepath.Clean(absFilePath)
	pkgDir := filepath.Dir(absFilePath)

	w.mu.RLock()
	docsSnap := make(map[string]string, len(w.docs))
	for k, v := range w.docs {
		docsSnap[k] = v
	}
	w.mu.RUnlock()

	return w.analyzePackageDir(pkgDir, absFilePath, docsSnap, w.tagsSlice)
}

func (w *Workspace) makeBuildContext(docs map[string]string, tags []string) build.Context {
	bctx := build.Default
	bctx.GOOS = w.goos
	bctx.GOARCH = w.goarch
	bctx.BuildTags = tags
	bctx.CgoEnabled = false
	bctx.OpenFile = func(p string) (io.ReadCloser, error) {
		if src, ok := docs[filepath.Clean(p)]; ok {
			return io.NopCloser(strings.NewReader(src)), nil
		}
		return os.Open(p)
	}
	return bctx
}

func (w *Workspace) matchGoFile(bctx *build.Context, dir, base string) bool {
	matched, err := bctx.MatchFile(dir, base)
	if err != nil {
		return false
	}
	return matched
}

func extractPositiveConstraintTags(src string) []string {
	var tags []string
	seen := map[string]bool{}
	var walk func(e constraint.Expr)
	walk = func(e constraint.Expr) {
		switch x := e.(type) {
		case *constraint.TagExpr:
			if x.Tag != "" && !seen[x.Tag] {
				seen[x.Tag] = true
				tags = append(tags, x.Tag)
			}
		case *constraint.AndExpr:
			walk(x.X)
			walk(x.Y)
		case *constraint.OrExpr:
			walk(x.X)
		}
	}
	for _, rawLine := range strings.Split(src, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "package ") {
			break
		}
		if strings.HasPrefix(line, "//go:build ") {
			if expr, err := constraint.Parse(line); err == nil {
				walk(expr)
			}
			break
		}
	}
	return tags
}

func (w *Workspace) analyzePackageDir(pkgDir, focusFile string, docs map[string]string, activeTags []string) *PackageAnalysis {
	res := &PackageAnalysis{
		Dir:         pkgDir,
		Fset:        token.NewFileSet(),
		Files:       make(map[string]*ast.File),
		Sources:     make(map[string]string),
		CImported:   make(map[string]*cimport.ImportedPackage),
		Diagnostics: make(map[string][]Diagnostic),
	}

	bctx := w.makeBuildContext(docs, activeTags)

	// If the focused file is guarded by an opt-in tag (e.g. `//go:build enable_tls`),
	// try enabling its positive build tags so it analyzes cleanly against the
	// matching sibling files instead of colliding with `!enable_tls` stubs. If it
	// still doesn't match (e.g. wrong GOOS/GOARCH suffix), skip diagnostics.
	if focusFile != "" {
		if !w.matchGoFile(&bctx, pkgDir, filepath.Base(focusFile)) {
			focusSrc, ok := docs[focusFile]
			if !ok {
				if b, err := os.ReadFile(focusFile); err == nil {
					focusSrc = string(b)
				}
			}
			extra := extractPositiveConstraintTags(focusSrc)
			if len(extra) > 0 {
				augmented := append(append([]string(nil), activeTags...), extra...)
				augCtx := w.makeBuildContext(docs, augmented)
				if w.matchGoFile(&augCtx, pkgDir, filepath.Base(focusFile)) {
					bctx = augCtx
					activeTags = augmented
				} else {
					res.Diagnostics[focusFile] = []Diagnostic{}
					return res
				}
			} else {
				res.Diagnostics[focusFile] = []Diagnostic{}
				return res
			}
		}
	}

	// Discover sibling .go files in pkgDir (plus focusFile even if unsaved).
	isTestFocus := strings.HasSuffix(focusFile, "_test.go")
	fileSet := make(map[string]bool)
	if entries, err := os.ReadDir(pkgDir); err == nil {
		for _, e := range entries {
			if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") {
				continue
			}
			full := filepath.Join(pkgDir, e.Name())
			if strings.HasSuffix(e.Name(), "_test.go") && !isTestFocus {
				continue
			}
			fileSet[full] = true
		}
	}
	if focusFile != "" {
		fileSet[focusFile] = true
	}

	var paths []string
	for p := range fileSet {
		paths = append(paths, p)
	}
	sort.Strings(paths)

	var astFiles []*ast.File
	var pkgName string
	var extraCFlags []string

	// Parse focusFile first (when set) so pkgName reflects focusFile's package
	// (e.g. `foo_test` vs `foo`).
	if focusFile != "" {
		for i, p := range paths {
			if p == focusFile && i > 0 {
				paths = append([]string{focusFile}, append(paths[:i], paths[i+1:]...)...)
				break
			}
		}
	}

	for _, p := range paths {
		if p != focusFile && !w.matchGoFile(&bctx, pkgDir, filepath.Base(p)) {
			continue
		}
		src, ok := docs[p]
		if !ok {
			b, err := os.ReadFile(p)
			if err != nil {
				continue
			}
			src = string(b)
		}
		f, parseErr := parser.ParseFile(res.Fset, p, src, parser.ParseComments)
		if f != nil {
			if pkgName == "" && f.Name != nil {
				pkgName = f.Name.Name
			} else if f.Name != nil && f.Name.Name != pkgName && p != focusFile {
				continue
			}
			res.Files[p] = f
			res.Sources[p] = src
			astFiles = append(astFiles, f)
			if dirs := cimport.ExtractFileDirectives(f, pkgDir); len(dirs.CFlags) > 0 {
				extraCFlags = append(extraCFlags, dirs.CFlags...)
			}
		}
		if parseErr != nil {
			w.appendParseErrors(res, p, parseErr)
		}
	}
	if focusFile != "" {
		if _, ok := res.Diagnostics[focusFile]; !ok {
			res.Diagnostics[focusFile] = []Diagnostic{}
		}
	}
	if len(astFiles) == 0 {
		return res
	}

	res.Info = &types.Info{
		Types:      make(map[ast.Expr]types.TypeAndValue),
		Instances:  make(map[*ast.Ident]types.Instance),
		Defs:       make(map[*ast.Ident]types.Object),
		Uses:       make(map[*ast.Ident]types.Object),
		Implicits:  make(map[ast.Node]types.Object),
		Selections: make(map[*ast.SelectorExpr]*types.Selection),
		Scopes:     make(map[ast.Node]*types.Scope),
	}

	modInfo := w.findModuleForDir(pkgDir)

	pkgPath := pkgName
	if stdPath, isStd := w.stdlibPkgPathForDir(pkgDir); isStd {
		pkgPath = stdPath
	} else if modInfo.root != "" && modInfo.path != "" {
		if rel, err := filepath.Rel(modInfo.root, pkgDir); err == nil && !strings.HasPrefix(rel, "..") {
			if rel == "." {
				pkgPath = modInfo.path
			} else {
				pkgPath = modInfo.path + "/" + filepath.ToSlash(rel)
			}
		}
	}

	preamble := cimport.ExtractPackagePreamble(astFiles, res.Fset, pkgDir, activeTags)
	if preamble.HasImportC && len(preamble.CFlags) > 0 {
		extraCFlags = append(extraCFlags, preamble.CFlags...)
	}

	imp := &lspImporter{
		w:           w,
		pkgDir:      pkgDir,
		pkgPath:     pkgPath,
		modInfo:     modInfo,
		extraCFlags: extraCFlags,
		preamble:    preamble,
		docs:        docs,
		activeTags:  activeTags,
		cImported:   res.CImported,
	}

	conf := types.Config{
		Importer: imp,
		Sizes:    w.sizes,
		Error: func(err error) {
			w.appendTypeError(res, err)
		},
	}

	pkg, _ := conf.Check(pkgPath, res.Fset, astFiles, res.Info)
	res.Pkg = pkg

	// Run SiGo-specific semantic checks (directives, inline asm, ISR channels).
	if pkg != nil {
		for _, f := range astFiles {
			if err := check.CheckAST(res.Fset, pkg, f, res.Info, w.sizes); err != nil {
				w.appendTypeError(res, err)
			}
		}
	}

	return res
}

func (w *Workspace) appendParseErrors(res *PackageAnalysis, fallbackFile string, err error) {
	if list, ok := err.(scanner.ErrorList); ok {
		for _, e := range list {
			file := e.Pos.Filename
			if file == "" {
				file = fallbackFile
			}
			line := e.Pos.Line - 1
			if line < 0 {
				line = 0
			}
			col := e.Pos.Column - 1
			if col < 0 {
				col = 0
			}
			res.Diagnostics[file] = append(res.Diagnostics[file], Diagnostic{
				Range: Range{
					Start: Position{Line: line, Character: col},
					End:   Position{Line: line, Character: col + 1},
				},
				Severity: 1,
				Source:   "sigoc",
				Message:  e.Msg,
			})
		}
		return
	}
	res.Diagnostics[fallbackFile] = append(res.Diagnostics[fallbackFile], Diagnostic{
		Range:    Range{Start: Position{0, 0}, End: Position{0, 1}},
		Severity: 1,
		Source:   "sigoc",
		Message:  err.Error(),
	})
}

func (w *Workspace) appendTypeError(res *PackageAnalysis, err error) {
	if te, ok := err.(types.Error); ok {
		pos := te.Fset.Position(te.Pos)
		file := pos.Filename
		if file == "" {
			return
		}
		line := pos.Line - 1
		if line < 0 {
			line = 0
		}
		col := pos.Column - 1
		if col < 0 {
			col = 0
		}
		res.Diagnostics[file] = append(res.Diagnostics[file], Diagnostic{
			Range: Range{
				Start: Position{Line: line, Character: col},
				End:   Position{Line: line, Character: col + 1},
			},
			Severity: 1,
			Source:   "sigoc",
			Message:  te.Msg,
		})
	}
}

// lspImporter resolves "unsafe", native "c/..." headers via Clang, SiGo/host
// stdlib packages across StdlibRoots, and local or external module packages.
type lspImporter struct {
	w           *Workspace
	pkgDir      string
	pkgPath     string
	modInfo     moduleInfo
	extraCFlags []string
	preamble    cimport.PreambleUnit
	docs        map[string]string
	activeTags  []string
	cImported   map[string]*cimport.ImportedPackage
}

func (li *lspImporter) Import(path string) (*types.Package, error) {
	if path == "unsafe" {
		return types.Unsafe, nil
	}
	if path == "C" {
		if li.w.cImporter == nil {
			return nil, fmt.Errorf("C importer not configured for import \"C\"")
		}
		cKey := li.pkgPath + "$C"
		tp, ip, err := li.w.cImporter.ImportPreamble(cKey, "C", li.preamble.CSource, li.pkgDir, li.extraCFlags)
		if err != nil {
			return nil, err
		}
		if ip != nil && li.cImported != nil {
			li.cImported[cKey] = ip
		}
		return tp, nil
	}
	if cimport.IsCImportPath(path) {
		if li.w.cImporter == nil {
			return nil, fmt.Errorf("C header importer not configured for %q", path)
		}
		tp, ip, err := li.w.cImporter.ImportHeader(path, li.pkgDir, li.extraCFlags)
		if err != nil {
			return nil, err
		}
		if ip != nil && li.cImported != nil {
			li.cImported[path] = ip
		}
		return tp, nil
	}

	li.w.mu.RLock()
	if cached, ok := li.w.pkgCache[path]; ok {
		li.w.mu.RUnlock()
		return cached, nil
	}
	if li.w.loading[path] {
		li.w.mu.RUnlock()
		return nil, fmt.Errorf("import cycle involving %q", path)
	}
	li.w.mu.RUnlock()

	dir := li.resolveGoPkgDir(path)
	if dir == "" {
		return nil, fmt.Errorf("cannot find package %q", path)
	}

	li.w.mu.Lock()
	li.w.loading[path] = true
	li.w.mu.Unlock()
	defer func() {
		li.w.mu.Lock()
		delete(li.w.loading, path)
		li.w.mu.Unlock()
	}()

	sub := li.w.analyzePackageDir(dir, "", li.docs, li.activeTags)
	if sub.Pkg == nil {
		return nil, fmt.Errorf("failed to type-check %q", path)
	}
	li.w.mu.Lock()
	li.w.pkgCache[path] = sub.Pkg
	li.w.mu.Unlock()
	return sub.Pkg, nil
}

func (li *lspImporter) resolveGoPkgDir(importPath string) string {
	// 1. Local module of the importing package.
	if li.modInfo.path != "" && li.modInfo.root != "" {
		if importPath == li.modInfo.path {
			return li.modInfo.root
		}
		if rest, ok := strings.CutPrefix(importPath, li.modInfo.path+"/"); ok {
			cand := filepath.Join(li.modInfo.root, filepath.FromSlash(rest))
			if st, err := os.Stat(cand); err == nil && st.IsDir() {
				return cand
			}
		}
	}

	// 2. Workspace root module (fallback when importing across subdirectories).
	if li.w.modulePath != "" && li.w.moduleRoot != "" && li.w.moduleRoot != li.modInfo.root {
		if importPath == li.w.modulePath {
			return li.w.moduleRoot
		}
		if rest, ok := strings.CutPrefix(importPath, li.w.modulePath+"/"); ok {
			cand := filepath.Join(li.w.moduleRoot, filepath.FromSlash(rest))
			if st, err := os.Stat(cand); err == nil && st.IsDir() {
				return cand
			}
		}
	}

	// 3. Stdlib roots ($SIGOROOT/src, staged $SDKROOT/src, host $GOROOT/src).
	for _, stdRoot := range li.w.stdlibRoots {
		cand := filepath.Join(stdRoot, filepath.FromSlash(importPath))
		if st, err := os.Stat(cand); err == nil && st.IsDir() {
			return cand
		}
	}

	// 4. External modules resolved via `go list -e -m` (supports go.work, replace, GOMODCACHE).
	modRoot := li.modInfo.root
	if modRoot == "" {
		modRoot = li.w.moduleRoot
	}
	if modRoot != "" {
		mods := li.w.moduleDirsFor(modRoot)
		bestMod := ""
		bestDir := ""
		for mp, md := range mods {
			if importPath == mp || strings.HasPrefix(importPath, mp+"/") {
				if len(mp) > len(bestMod) {
					bestMod = mp
					bestDir = md
				}
			}
		}
		if bestDir != "" {
			if importPath == bestMod {
				return bestDir
			}
			rest := strings.TrimPrefix(importPath, bestMod+"/")
			cand := filepath.Join(bestDir, filepath.FromSlash(rest))
			if st, err := os.Stat(cand); err == nil && st.IsDir() {
				return cand
			}
		}
	}

	return ""
}
