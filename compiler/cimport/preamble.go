package cimport

import (
	"fmt"
	"path/filepath"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/internal/go/ast"
	"pkg.si-go.dev/sigo/internal/go/token"
)

var cLineStringEscaper = strings.NewReplacer(`\`, `\\`, `"`, `\"`)

// FormatCLineDirective formats a C preprocessor #line directive with file
// properly escaped as a C string literal so Windows paths do not trigger
// invalid escape sequences in Clang.
func FormatCLineDirective(line int, file string) string {
	return fmt.Sprintf("#line %d \"%s\"\n", line, cLineStringEscaper.Replace(file))
}

// PreambleUnit holds the combined `import "C"` preamble C source and `#cgo`
// compiler/linker flags extracted from all Go files in a package.
type PreambleUnit struct {
	HasImportC bool
	CSource    string
	CFlags     []string
	LDFlags    []string
	GoFiles    []string
}

// ExtractPackagePreamble scans files for `import "C"` declarations, extracts
// their doc-comment C preambles with `#line` directives pointing back to the
// originating `.go` files, and parses `#cgo` directives respecting activeTags
// and `${SRCDIR}`.
func ExtractPackagePreamble(files []*ast.File, fset *token.FileSet, pkgDir string, activeTags []string) PreambleUnit {
	var unit PreambleUnit
	var sb strings.Builder
	seenGoFile := make(map[string]bool)

	for _, f := range files {
		if f == nil {
			continue
		}
		for _, decl := range f.Decls {
			gd, ok := decl.(*ast.GenDecl)
			if !ok || gd.Tok != token.IMPORT {
				continue
			}
			for _, spec := range gd.Specs {
				is, ok := spec.(*ast.ImportSpec)
				if !ok || is.Path == nil {
					continue
				}
				impPath, err := strconv.Unquote(is.Path.Value)
				if err != nil || impPath != "C" {
					continue
				}
				unit.HasImportC = true

				goFile := ""
				if fset != nil && is.Pos().IsValid() {
					goFile = fset.Position(is.Pos()).Filename
				}
				if goFile != "" {
					if abs, aErr := filepath.Abs(goFile); aErr == nil {
						goFile = abs
					}
					if !seenGoFile[goFile] {
						seenGoFile[goFile] = true
						unit.GoFiles = append(unit.GoFiles, goFile)
					}
				}

				// Upstream cmd/cgo attaches the C preamble to the comment group
				// immediately preceding `import "C"` (either spec.Doc in a
				// grouped import or gd.Doc on a standalone import).
				doc := is.Doc
				if doc == nil && len(gd.Specs) == 1 {
					doc = gd.Doc
				}
				if doc == nil || len(doc.List) == 0 {
					continue
				}

				srcDir := pkgDir
				if srcDir == "" && goFile != "" {
					srcDir = filepath.Dir(goFile)
				}

				goLine := 1
				if fset != nil && doc.Pos().IsValid() {
					pos := fset.Position(doc.Pos())
					goLine = pos.Line
					if goFile == "" && pos.Filename != "" {
						goFile = pos.Filename
						if abs, aErr := filepath.Abs(goFile); aErr == nil {
							goFile = abs
						}
					}
				}
				firstComment := doc.List[0].Text
				if strings.HasPrefix(firstComment, "/*\n") || strings.HasPrefix(firstComment, "/*\r\n") {
					goLine++
				}

				cleaned, cflags, ldflags := stripCGoPragmasPreserveLines(doc.Text(), srcDir, activeTags)
				unit.CFlags = append(unit.CFlags, cflags...)
				unit.LDFlags = append(unit.LDFlags, ldflags...)

				if goFile != "" {
					sb.WriteString(FormatCLineDirective(goLine, goFile))
				}
				sb.WriteString(cleaned)
				if !strings.HasSuffix(cleaned, "\n") {
					sb.WriteByte('\n')
				}
			}
		}
	}

	unit.CSource = sb.String()
	return unit
}

// stripCGoPragmasPreserveLines replaces `#cgo` lines with blank lines (keeping
// Clang `#line` numbers aligned with the originating `.go` file) while
// collecting matching compiler and linker flags.
func stripCGoPragmasPreserveLines(raw, srcDir string, activeTags []string) (cleaned string, cflags []string, ldflags []string) {
	var sb strings.Builder
	lines := strings.Split(raw, "\n")
	for i, line := range lines {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "#cgo ") || strings.HasPrefix(trimmed, "#cgo\t") {
			_, dirs := ParseCGoPragmas(line, srcDir, activeTags)
			cflags = append(cflags, dirs.CFlags...)
			ldflags = append(ldflags, dirs.LDFlags...)
		} else {
			sb.WriteString(line)
		}
		if i+1 < len(lines) {
			sb.WriteByte('\n')
		}
	}
	return sb.String(), cflags, ldflags
}
