package ssa

import (
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"

	"golang.org/x/tools/go/packages"

	"pkg.si-go.dev/sigo/compiler/cimport"
	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/parser"
	"pkg.si-go.dev/sigo/internal/go/scanner"
	"pkg.si-go.dev/sigo/internal/go/token"
	"pkg.si-go.dev/sigo/internal/go/types"
)

// Package represents a loaded, parsed, and type-checked Go package using
// SiGo's version-locked internal/go frontend.
type Package struct {
	ID              string
	Name            string
	PkgPath         string
	Dir             string
	GoFiles         []string
	CompiledGoFiles []string
	EmbedFiles      []string
	EmbedPatterns   []string
	Module          *packages.Module
	Errors          []packages.Error
	Imports         map[string]*Package
	Fset            *token.FileSet
	Syntax          []*ast.File
	Types           *types.Package
	TypesInfo       *types.Info
	TypesSizes      types.Sizes
	CFlags          []string
	CLDFlags        []string
	CImports        map[string]*cimport.ImportedPackage
}

// LoadAndTypeCheckPackages converts packages.Load metadata packages (loaded
// without NeedSyntax / NeedTypes / NeedTypesInfo) into *Package trees parsed
// with internal/go/parser and type-checked with internal/go/types in
// deterministic post-order (dependencies before importers).
func LoadAndTypeCheckPackages(
	rawRoots []*packages.Package,
	fset *token.FileSet,
	sizes types.Sizes,
	overlay map[string][]byte,
) ([]*Package, map[string]*Package) {
	return LoadAndTypeCheckPackagesWithCImport(rawRoots, fset, sizes, overlay, nil)
}

// LoadAndTypeCheckPackagesWithCImport behaves like LoadAndTypeCheckPackages
// and additionally resolves native `"C/..."` C header imports via cImporter,
// honoring per-file `//sigo:cflag` and `//sigo:clib` directives.
func LoadAndTypeCheckPackagesWithCImport(
	rawRoots []*packages.Package,
	fset *token.FileSet,
	sizes types.Sizes,
	overlay map[string][]byte,
	cImporter *cimport.Importer,
) ([]*Package, map[string]*Package) {
	if fset == nil {
		fset = token.NewFileSet()
	}

	// Build a normalized overlay map keyed by both original and cleaned paths.
	normOverlay := make(map[string][]byte, len(overlay)*2)
	for k, v := range overlay {
		normOverlay[k] = v
		normOverlay[filepath.Clean(k)] = v
		if abs, err := filepath.Abs(k); err == nil {
			normOverlay[abs] = v
		}
	}

	byPath := make(map[string]*Package)
	var mirror func(raw *packages.Package) *Package
	mirror = func(raw *packages.Package) *Package {
		if raw == nil || raw.PkgPath == "C" || cimport.IsCImportPath(raw.PkgPath) {
			return nil
		}
		key := raw.PkgPath
		if key == "" {
			key = raw.ID
		}
		if existing, ok := byPath[key]; ok {
			return existing
		}
		pkg := &Package{
			ID:              raw.ID,
			Name:            raw.Name,
			PkgPath:         raw.PkgPath,
			Dir:             raw.Dir,
			GoFiles:         raw.GoFiles,
			CompiledGoFiles: raw.CompiledGoFiles,
			EmbedFiles:      raw.EmbedFiles,
			EmbedPatterns:   raw.EmbedPatterns,
			Module:          raw.Module,
			Errors:          slices.Clone(raw.Errors),
			Imports:         make(map[string]*Package, len(raw.Imports)),
			Fset:            fset,
			TypesSizes:      sizes,
		}
		byPath[key] = pkg

		impKeys := make([]string, 0, len(raw.Imports))
		for k := range raw.Imports {
			impKeys = append(impKeys, k)
		}
		slices.Sort(impKeys)
		for _, k := range impKeys {
			if k == "C" || cimport.IsCImportPath(k) {
				continue
			}
			if dep := mirror(raw.Imports[k]); dep != nil {
				pkg.Imports[k] = dep
			}
		}
		return pkg
	}

	roots := make([]*Package, 0, len(rawRoots))
	for _, raw := range rawRoots {
		if p := mirror(raw); p != nil {
			roots = append(roots, p)
		}
	}

	// Parse and type-check in deterministic post-order.
	const (
		stateUnvisited = iota
		stateVisiting
		stateDone
	)
	visitState := make(map[*Package]int, len(byPath))
	failed := make(map[*Package]bool, len(byPath))

	var checkPkg func(pkg *Package) bool
	checkPkg = func(pkg *Package) bool {
		if pkg == nil {
			return true
		}
		switch visitState[pkg] {
		case stateDone:
			return !failed[pkg]
		case stateVisiting:
			return false
		}
		visitState[pkg] = stateVisiting

		depOK := true
		impKeys := make([]string, 0, len(pkg.Imports))
		for k := range pkg.Imports {
			impKeys = append(impKeys, k)
		}
		slices.Sort(impKeys)
		for _, k := range impKeys {
			if !checkPkg(pkg.Imports[k]) {
				depOK = false
			}
		}

		// "unsafe" is a compiler built-in package; never type-check its doc stub
		// source file into a regular package (which would make unsafe.Pointer an
		// ordinary *ArbitraryType instead of types.UnsafePointer).
		if pkg.PkgPath == "unsafe" {
			pkg.Types = types.Unsafe
			pkg.TypesInfo = &types.Info{}
			visitState[pkg] = stateDone
			return true
		}

		// Check if packages.Load already reported non-CGo metadata errors.
		if hasFatalMetadataErrors(pkg.Errors) {
			failed[pkg] = true
			visitState[pkg] = stateDone
			return false
		}

		// Parse source files with internal/go/parser.
		srcFiles := pkg.CompiledGoFiles
		if len(srcFiles) == 0 {
			srcFiles = pkg.GoFiles
		}
		parseFailed := false
		pkg.Syntax = make([]*ast.File, 0, len(srcFiles))
		for _, fname := range srcFiles {
			var src any
			if data, ok := normOverlay[fname]; ok {
				src = data
			} else if data, ok := normOverlay[filepath.Clean(fname)]; ok {
				src = data
			}
			f, err := parser.ParseFile(fset, fname, src, parser.ParseComments|parser.AllErrors)
			if err != nil {
				parseFailed = true
				var list scanner.ErrorList
				if errors.As(err, &list) {
					for _, e := range list {
						pkg.Errors = append(pkg.Errors, packages.Error{
							Pos:  e.Pos.String(),
							Msg:  e.Msg,
							Kind: packages.ParseError,
						})
					}
				} else {
					pkg.Errors = append(pkg.Errors, packages.Error{
						Pos:  fname,
						Msg:  err.Error(),
						Kind: packages.ParseError,
					})
				}
			}
			if f != nil {
				pkg.Syntax = append(pkg.Syntax, f)
			}
		}

		if pkg.Name == "" && len(pkg.Syntax) > 0 && pkg.Syntax[0].Name != nil {
			pkg.Name = pkg.Syntax[0].Name.Name
		}

		if !depOK || parseFailed {
			failed[pkg] = true
			visitState[pkg] = stateDone
			return false
		}

		// Collect per-package //sigo:cflag and //sigo:clib directives, plus any
		// `import "C"` preambles and `#cgo` flags, before type-checking so both
		// `import "C/..."` and `import "C"` see the package's compiler flags.
		for _, f := range pkg.Syntax {
			dirs := cimport.ExtractFileDirectives(f, pkg.Dir)
			pkg.CFlags = append(pkg.CFlags, dirs.CFlags...)
			pkg.CLDFlags = append(pkg.CLDFlags, dirs.LDFlags...)
		}
		var activeTags []string
		if cImporter != nil {
			activeTags = cImporter.Tags()
		}
		preamble := cimport.ExtractPackagePreamble(pkg.Syntax, fset, pkg.Dir, activeTags)
		if preamble.HasImportC {
			pkg.CFlags = append(pkg.CFlags, preamble.CFlags...)
			pkg.CLDFlags = append(pkg.CLDFlags, preamble.LDFlags...)
		}

		// Type-check using internal/go/types.
		info := &types.Info{
			Types:        make(map[ast.Expr]types.TypeAndValue),
			Instances:    make(map[*ast.Ident]types.Instance),
			Defs:         make(map[*ast.Ident]types.Object),
			Uses:         make(map[*ast.Ident]types.Object),
			Implicits:    make(map[ast.Node]types.Object),
			Selections:   make(map[*ast.SelectorExpr]*types.Selection),
			Scopes:       make(map[ast.Node]*types.Scope),
			FileVersions: make(map[*ast.File]string),
		}
		typeFailed := false
		tc := &types.Config{
			Importer: importerFunc(func(path string) (*types.Package, error) {
				if path == "unsafe" {
					return types.Unsafe, nil
				}
				if path == "C" && cImporter != nil {
					cKey := pkg.PkgPath + "$C"
					tp, ip, err := cImporter.ImportPreamble(cKey, "C", preamble.CSource, pkg.Dir, pkg.CFlags)
					if err != nil {
						return nil, err
					}
					if pkg.CImports == nil {
						pkg.CImports = make(map[string]*cimport.ImportedPackage)
					}
					pkg.CImports[cKey] = ip
					return tp, nil
				}
				if cimport.IsCImportPath(path) && cImporter != nil {
					tp, ip, err := cImporter.ImportHeader(path, pkg.Dir, pkg.CFlags)
					if err != nil {
						return nil, err
					}
					if pkg.CImports == nil {
						pkg.CImports = make(map[string]*cimport.ImportedPackage)
					}
					pkg.CImports[path] = ip
					return tp, nil
				}
				if dep, ok := pkg.Imports[path]; ok && dep != nil && dep.Types != nil {
					return dep.Types, nil
				}
				return nil, fmt.Errorf("could not import %s (no metadata for %s)", path, path)
			}),
			Sizes: sizes,
			Error: func(e error) {
				var te types.Error
				if errors.As(e, &te) {
					if cImporter == nil && (strings.Contains(te.Msg, "could not import C") ||
						strings.Contains(te.Msg, "no metadata for C")) {
						return
					}
					pos := ""
					if te.Fset != nil && te.Pos.IsValid() {
						pos = te.Fset.Position(te.Pos).String()
					}
					pkg.Errors = append(pkg.Errors, packages.Error{
						Pos:  pos,
						Msg:  te.Msg,
						Kind: packages.TypeError,
					})
					typeFailed = true
					return
				}
				pkg.Errors = append(pkg.Errors, packages.Error{
					Msg:  e.Error(),
					Kind: packages.TypeError,
				})
				typeFailed = true
			},
		}
		if pkg.Module != nil && pkg.Module.GoVersion != "" {
			tc.GoVersion = "go" + pkg.Module.GoVersion
		}

		tpkg := types.NewPackage(pkg.PkgPath, pkg.Name)
		if err := types.NewChecker(tc, fset, tpkg, info).Files(pkg.Syntax); err != nil && !typeFailed {
			// Checker returned an error without invoking tc.Error (e.g. version error).
			pkg.Errors = append(pkg.Errors, packages.Error{
				Msg:  err.Error(),
				Kind: packages.TypeError,
			})
			typeFailed = true
		}

		pkg.Types = tpkg
		pkg.TypesInfo = info
		if typeFailed {
			failed[pkg] = true
		}
		visitState[pkg] = stateDone
		return !typeFailed
	}

	for _, r := range roots {
		checkPkg(r)
	}

	return roots, byPath
}

type importerFunc func(path string) (*types.Package, error)

func (f importerFunc) Import(path string) (*types.Package, error) {
	return f(path)
}

func hasFatalMetadataErrors(errs []packages.Error) bool {
	for _, e := range errs {
		if strings.Contains(e.Msg, "could not import C") ||
			strings.Contains(e.Msg, "no metadata for C") ||
			isIgnorableCImportListError(e.Msg) {
			continue
		}
		return true
	}
	return false
}

func isIgnorableCImportListError(msg string) bool {
	// `go list` does not know about virtual `"C/..."` C header packages and
	// emits "package C/... is not in std", "no required module provides package C/...",
	// or "malformed import path \"C/./...\"" for relative headers.
	// With CGO_ENABLED=1 it also complains about co-located `.c` files in
	// packages using `import "C/..."` without `import "C"`.
	if strings.Contains(msg, "C source files not allowed when not using cgo") {
		return true
	}
	if strings.Contains(msg, `malformed import path "C/`) {
		return true
	}
	return strings.Contains(msg, "package C/") &&
		(strings.Contains(msg, "is not in std") ||
			strings.Contains(msg, "no required module provides package") ||
			strings.Contains(msg, "cannot find package"))
}
