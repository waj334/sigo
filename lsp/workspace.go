package lsp

import (
	"fmt"
	"go/build/constraint"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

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

// Workspace manages open files, cached stdlib/dependency type info, and
// Clang-backed C header imports for the LSP server.
type Workspace struct {
	cfg Config

	mu         sync.RWMutex
	docs       map[string]string // abs file path -> in-memory source
	pkgCache   map[string]*types.Package
	loading    map[string]bool
	cImporter  *cimport.Importer
	tagSet     map[string]bool
	moduleRoot string
	modulePath string
	sizes      types.Sizes
}

// NewWorkspace constructs a Workspace for cfg.
func NewWorkspace(cfg Config) *Workspace {
	if cfg.PointerSize <= 0 {
		cfg.PointerSize = 4
	}
	tagSet := make(map[string]bool, len(cfg.Tags)+4)
	for _, t := range cfg.Tags {
		if t != "" {
			tagSet[t] = true
		}
	}
	tagSet["baremetal"] = true
	tagSet["sigo"] = true

	var cImp *cimport.Importer
	if cfg.ClangPath != "" || len(cfg.IncludePaths) > 0 {
		cImp = cimport.NewImporter(cimport.Config{
			ClangPath:    cfg.ClangPath,
			TargetFlags:  cfg.TargetFlags,
			IncludePaths: cfg.IncludePaths,
			CModules:     cfg.CModules,
			CacheDir:     cfg.CacheDir,
			PointerSize:  cfg.PointerSize,
		})
	}

	w := &Workspace{
		cfg:       cfg,
		docs:      make(map[string]string),
		pkgCache:  make(map[string]*types.Package),
		loading:   make(map[string]bool),
		cImporter: cImp,
		tagSet:    tagSet,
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
	dir := filepath.Clean(startDir)
	for {
		modPath := filepath.Join(dir, "go.mod")
		if data, err := os.ReadFile(modPath); err == nil {
			w.moduleRoot = dir
			for _, line := range strings.Split(string(data), "\n") {
				line = strings.TrimSpace(line)
				if rest, ok := strings.CutPrefix(line, "module "); ok {
					w.modulePath = strings.TrimSpace(rest)
					return
				}
			}
			return
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return
		}
		dir = parent
	}
}

func (w *Workspace) SetDocument(path, text string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	clean := filepath.Clean(path)
	w.docs[clean] = text
	if w.moduleRoot == "" {
		w.detectModule(filepath.Dir(clean))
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

	return w.analyzePackageDir(pkgDir, absFilePath, docsSnap)
}

func (w *Workspace) analyzePackageDir(pkgDir, focusFile string, docs map[string]string) *PackageAnalysis {
	res := &PackageAnalysis{
		Dir:         pkgDir,
		Fset:        token.NewFileSet(),
		Files:       make(map[string]*ast.File),
		Sources:     make(map[string]string),
		CImported:   make(map[string]*cimport.ImportedPackage),
		Diagnostics: make(map[string][]Diagnostic),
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

	for _, p := range paths {
		src, ok := docs[p]
		if !ok {
			b, err := os.ReadFile(p)
			if err != nil {
				continue
			}
			src = string(b)
		}
		if p != focusFile && !w.matchesBuildTags(src) {
			continue
		}
		f, parseErr := parser.ParseFile(res.Fset, p, src, parser.ParseComments)
		if f != nil {
			// Skip external `_test` package files when analyzing the main package,
			// and vice versa.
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

	imp := &lspImporter{
		w:           w,
		pkgDir:      pkgDir,
		extraCFlags: extraCFlags,
		docs:        docs,
		cImported:   res.CImported,
	}

	conf := types.Config{
		Importer: imp,
		Sizes:    w.sizes,
		Error: func(err error) {
			w.appendTypeError(res, err)
		},
	}

	pkgPath := pkgName
	if w.moduleRoot != "" && w.modulePath != "" {
		if rel, err := filepath.Rel(w.moduleRoot, pkgDir); err == nil && !strings.HasPrefix(rel, "..") {
			if rel == "." {
				pkgPath = w.modulePath
			} else {
				pkgPath = w.modulePath + "/" + filepath.ToSlash(rel)
			}
		}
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

func (w *Workspace) matchesBuildTags(src string) bool {
	for _, rawLine := range strings.Split(src, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "package ") {
			break
		}
		if strings.HasPrefix(line, "//go:build ") {
			expr, err := constraint.Parse(line)
			if err != nil {
				return true
			}
			return expr.Eval(func(tag string) bool { return w.tagSet[tag] })
		}
	}
	return true
}

// lspImporter resolves "unsafe", native "c/..." headers via Clang, SiGo stdlib
// packages under $SIGOROOT/src, and workspace module packages.
type lspImporter struct {
	w           *Workspace
	pkgDir      string
	extraCFlags []string
	docs        map[string]string
	cImported   map[string]*cimport.ImportedPackage
}

func (li *lspImporter) Import(path string) (*types.Package, error) {
	if path == "unsafe" {
		return types.Unsafe, nil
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

	sub := li.w.analyzePackageDir(dir, "", li.docs)
	if sub.Pkg == nil {
		return nil, fmt.Errorf("failed to type-check %q", path)
	}
	li.w.mu.Lock()
	li.w.pkgCache[path] = sub.Pkg
	li.w.mu.Unlock()
	return sub.Pkg, nil
}

func (li *lspImporter) resolveGoPkgDir(importPath string) string {
	// 1. Module-local package.
	if li.w.modulePath != "" && li.w.moduleRoot != "" {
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
	// 2. SiGo stdlib under $SIGOROOT/src.
	if li.w.cfg.GoRoot != "" {
		cand := filepath.Join(li.w.cfg.GoRoot, "src", filepath.FromSlash(importPath))
		if st, err := os.Stat(cand); err == nil && st.IsDir() {
			return cand
		}
	}
	return ""
}
