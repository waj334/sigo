package cimport

import (
	"fmt"
	"go/build/constraint"
	"path/filepath"
	"slices"
	"strings"
	"unicode"

	"pkg.si-go.dev/sigo/internal/go/ast"
)

// CModuleConfig describes SDK-wide C header include paths, preprocessor
// defines, compiler flags, and linker libraries (configured in target.yaml
// under `cModules:`).
type CModuleConfig struct {
	Name        string
	IncludeDirs []string
	Defines     []string
	CFlags      []string
	Libs        []string
	LDFlags     []string
}

// Config configures a Clang-backed C header importer for a single target build.
type Config struct {
	ClangPath    string          // path to bundled clang binary
	TargetFlags  []string        // target flags from clangTargetFlags (--target=, -mthumb, -mcpu=, etc.)
	IncludePaths []string        // sysroot and Clang builtin include directories
	CFlags       []string        // extra global compiler flags (-D..., -std=..., etc.)
	CModules     []CModuleConfig // optional SDK C modules from target.yaml
	CacheDir     string          // disk cache directory (empty disables disk caching)
	Tags         []string        // active Go build tags (for #cgo build-tag filtering)
	PointerSize  int64           // target pointer size in bytes (4 for 32-bit, 8 for 64-bit)
}

// IsCImportPath reports whether importPath is a native SiGo C header import
// (`import "C/stdio"`, `import "C/lwip/pbuf"`, `import "C/./myheader.h"`).
func IsCImportPath(importPath string) bool {
	return strings.HasPrefix(importPath, "C/") && len(importPath) > 2
}

// ResolvedImport describes how a `"C/..."` import path maps to a C `#include`
// directive and Go package name.
type ResolvedImport struct {
	ImportPath  string // original import path, e.g. "C/lwip/pbuf"
	PkgName     string // Go package identifier, e.g. "pbuf"
	IncludeExpr string // C #include operand, e.g. `<lwip/pbuf.h>` or `"/abs/path/myheader.h"`
	IsLocal     bool   // true for relative project header ("C/./..." or "C/../...")
}

// ResolveImportPath resolves a native SiGo C import path into a C `#include`
// directive and valid Go package name.
//
// Rules:
//   - "C/stdio"          -> #include <stdio.h>, pkg "stdio"
//   - "C/lwip/pbuf"      -> #include <lwip/pbuf.h>, pkg "pbuf"
//   - "C/lwip/pbuf.h"    -> #include <lwip/pbuf.h>, pkg "pbuf"
//   - "C/./myheader.h"   -> #include "<importerDir>/myheader.h", pkg "myheader"
//   - "C/./sub/foo"      -> #include "<importerDir>/sub/foo.h", pkg "foo"
func ResolveImportPath(importPath, importerDir string) (ResolvedImport, error) {
	if !IsCImportPath(importPath) {
		return ResolvedImport{}, fmt.Errorf("not a C import path: %q", importPath)
	}
	rel := strings.TrimPrefix(importPath, "C/")
	if rel == "" {
		return ResolvedImport{}, fmt.Errorf("empty C header path in %q", importPath)
	}

	isLocal := strings.HasPrefix(rel, "./") || strings.HasPrefix(rel, "../")
	header := rel
	if !strings.HasSuffix(header, ".h") && !strings.HasSuffix(header, ".hh") && !strings.HasSuffix(header, ".hpp") {
		header += ".h"
	}

	var includeExpr string
	if isLocal {
		baseDir := importerDir
		if baseDir == "" {
			baseDir = "."
		}
		absPath, err := filepath.Abs(filepath.Join(baseDir, filepath.FromSlash(header)))
		if err != nil {
			return ResolvedImport{}, fmt.Errorf("resolving relative C header %q: %w", importPath, err)
		}
		includeExpr = `"` + strings.ReplaceAll(filepath.ToSlash(absPath), `"`, `\"`) + `"`
	} else {
		includeExpr = "<" + header + ">"
	}

	pkgName := sanitizePkgName(rel)
	return ResolvedImport{
		ImportPath:  importPath,
		PkgName:     pkgName,
		IncludeExpr: includeExpr,
		IsLocal:     isLocal,
	}, nil
}

func sanitizePkgName(headerPath string) string {
	base := headerPath
	if idx := strings.LastIndexByte(base, '/'); idx >= 0 {
		base = base[idx+1:]
	}
	for _, ext := range []string{".hpp", ".hh", ".h"} {
		if strings.HasSuffix(base, ext) {
			base = strings.TrimSuffix(base, ext)
			break
		}
	}
	var b strings.Builder
	for i, r := range base {
		if r == '_' || unicode.IsLetter(r) || (i > 0 && unicode.IsDigit(r)) {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	name := b.String()
	if name == "" {
		return "c"
	}
	if unicode.IsDigit(rune(name[0])) {
		name = "_" + name
	}
	return name
}

// Directives holds C compiler and linker flags extracted from `//sigo:clib`
// and `//sigo:cflag` directives or `#cgo` preamble pragmas.
type Directives struct {
	CFlags  []string // compiler flags (-I..., -D..., -std=..., etc.)
	LDFlags []string // linker flags (-l..., -L..., etc.)
}

// ExtractFileDirectives scans all comments in file for `//sigo:clib` and
// `//sigo:cflag` directives, expanding `${SRCDIR}` to srcDir.
func ExtractFileDirectives(file *ast.File, srcDir string) Directives {
	var out Directives
	if file == nil {
		return out
	}
	for _, cg := range file.Comments {
		for _, c := range cg.List {
			text := c.Text
			if !strings.HasPrefix(text, "//sigo:") {
				continue
			}
			body := strings.TrimPrefix(text, "//sigo:")
			if rest, ok := strings.CutPrefix(body, "clib"); ok && (rest == "" || rest[0] == ' ' || rest[0] == '\t') {
				for _, tok := range splitShellTokens(expandSrcDir(rest, srcDir)) {
					if tok == "" {
						continue
					}
					if strings.HasPrefix(tok, "-") {
						out.LDFlags = append(out.LDFlags, tok)
					} else {
						out.LDFlags = append(out.LDFlags, "-l"+tok)
					}
				}
			} else if rest, ok := strings.CutPrefix(body, "cflag"); ok && (rest == "" || rest[0] == ' ' || rest[0] == '\t') {
				out.CFlags = append(out.CFlags, splitShellTokens(expandSrcDir(rest, srcDir))...)
			}
		}
	}
	return out
}

// ParseCGoPragmas parses `#cgo [build-constraints] CFLAGS|CPPFLAGS|CXXFLAGS|FFLAGS|LDFLAGS: ...`
// lines from a raw C preamble comment, honoring optional Go build tag
// constraints against activeTags and expanding `${SRCDIR}` to srcDir.
// Returns the preamble text with all `#cgo` lines stripped plus the matching
// compiler and linker flags.
func ParseCGoPragmas(raw, srcDir string, activeTags []string) (cleanText string, dirs Directives) {
	tagSet := make(map[string]bool, len(activeTags))
	for _, t := range activeTags {
		tagSet[t] = true
	}

	var kept []string
	for _, line := range strings.Split(raw, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "#cgo ") && !strings.HasPrefix(trimmed, "#cgo\t") {
			kept = append(kept, line)
			continue
		}
		rest := strings.TrimSpace(trimmed[4:])
		colonIdx := strings.IndexByte(rest, ':')
		if colonIdx < 0 {
			kept = append(kept, line)
			continue
		}
		header := strings.Fields(rest[:colonIdx])
		if len(header) == 0 {
			continue
		}
		flagKind := header[len(header)-1]
		switch flagKind {
		case "CFLAGS", "CPPFLAGS", "CXXFLAGS", "FFLAGS", "LDFLAGS":
		default:
			continue
		}

		// Optional build tag constraints precede flagKind (e.g. `#cgo !windows,arm CFLAGS: -DFOO`).
		if len(header) > 1 {
			if !matchCGoConstraints(header[:len(header)-1], tagSet) {
				continue
			}
		}

		val := expandSrcDir(rest[colonIdx+1:], srcDir)
		tokens := splitShellTokens(val)
		if flagKind == "LDFLAGS" {
			dirs.LDFlags = append(dirs.LDFlags, tokens...)
		} else {
			dirs.CFlags = append(dirs.CFlags, tokens...)
		}
	}
	return strings.Join(kept, "\n"), dirs
}

func matchCGoConstraints(terms []string, tagSet map[string]bool) bool {
	// Space-separated terms in `#cgo` are OR'd; comma-separated tags within a
	// term are AND'd (matching upstream `cmd/cgo` / legacy `+build` rules).
	expr, err := constraint.Parse("// +build " + strings.Join(terms, " "))
	if err != nil {
		return false
	}
	return expr.Eval(func(tag string) bool {
		return tagSet[tag]
	})
}

func expandSrcDir(s, srcDir string) string {
	if srcDir == "" {
		return s
	}
	return strings.ReplaceAll(s, "${SRCDIR}", srcDir)
}

// splitShellTokens splits a compiler/linker flag string respecting single and
// double quotes and backslash escapes.
func splitShellTokens(s string) []string {
	var out []string
	var cur strings.Builder
	inToken := false
	var quote byte
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if quote != 0 {
			if ch == quote {
				quote = 0
				continue
			}
			if ch == '\\' && quote == '"' && i+1 < len(s) {
				i++
				cur.WriteByte(s[i])
				continue
			}
			cur.WriteByte(ch)
			continue
		}
		switch ch {
		case ' ', '\t', '\r', '\n':
			if inToken {
				out = append(out, cur.String())
				cur.Reset()
				inToken = false
			}
		case '"', '\'':
			quote = ch
			inToken = true
		case '\\':
			if i+1 < len(s) {
				i++
				cur.WriteByte(s[i])
				inToken = true
			}
		default:
			cur.WriteByte(ch)
			inToken = true
		}
	}
	if inToken {
		out = append(out, cur.String())
	}
	return out
}

// collectModuleFlags gathers all include paths, defines, cflags, and ldflags
// from cfg.CModules (matching moduleName if non-empty, plus unnamed global
// modules).
func (cfg *Config) collectModuleFlags(importPath string) (includes, cflags, ldflags []string) {
	includes = append(includes, cfg.IncludePaths...)
	cflags = append(cflags, cfg.CFlags...)
	rel := strings.TrimPrefix(importPath, "C/")
	for _, m := range cfg.CModules {
		if m.Name != "" && rel != m.Name && !strings.HasPrefix(rel, m.Name+"/") {
			continue
		}
		for _, dir := range m.IncludeDirs {
			if !slices.Contains(includes, dir) {
				includes = append(includes, dir)
			}
		}
		for _, def := range m.Defines {
			cflags = append(cflags, "-D"+def)
		}
		cflags = append(cflags, m.CFlags...)
		for _, lib := range m.Libs {
			if strings.HasPrefix(lib, "-") {
				ldflags = append(ldflags, lib)
			} else {
				ldflags = append(ldflags, "-l"+lib)
			}
		}
		ldflags = append(ldflags, m.LDFlags...)
	}
	return includes, cflags, ldflags
}
