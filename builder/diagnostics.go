package builder

import (
	"fmt"
	"os"
	"strings"

	"pkg.si-go.dev/sigo/goir/binding/goir"
)

// FormatDiagnostic renders a structured MLIR diagnostic in a rustc/gcc-style
// multi-line format with source context lines, caret pointers, and attached
// notes.
func FormatDiagnostic(d goir.Diagnostic) string {
	cache := map[string][]string{}
	return formatDiagnosticWithCache(d, cache)
}

// FormatDiagnostics formats a slice of diagnostics separated by blank lines.
func FormatDiagnostics(diags []goir.Diagnostic) string {
	if len(diags) == 0 {
		return ""
	}
	cache := map[string][]string{}
	var b strings.Builder
	for i, d := range diags {
		if i > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(formatDiagnosticWithCache(d, cache))
	}
	return b.String()
}

func formatDiagnosticWithCache(d goir.Diagnostic, cache map[string][]string) string {
	var b strings.Builder
	sev := d.Severity
	if sev == "" {
		sev = "error"
	}
	writeLocPrefix(&b, d.File, d.Line, d.Column)
	b.WriteString(sev)
	b.WriteString(": ")
	b.WriteString(d.Message)
	b.WriteByte('\n')
	writeSourceSnippet(&b, d.File, d.Line, d.Column, cache)
	for _, n := range d.Notes {
		writeLocPrefix(&b, n.File, n.Line, n.Column)
		b.WriteString("note: ")
		b.WriteString(n.Message)
		b.WriteByte('\n')
		writeSourceSnippet(&b, n.File, n.Line, n.Column, cache)
	}
	return b.String()
}

func writeLocPrefix(b *strings.Builder, file string, line, col int) {
	if file == "" {
		return
	}
	b.WriteString(file)
	if line > 0 {
		fmt.Fprintf(b, ":%d", line)
		if col > 0 {
			fmt.Fprintf(b, ":%d", col)
		}
	}
	b.WriteString(": ")
}

func writeSourceSnippet(b *strings.Builder, file string, line, col int, cache map[string][]string) {
	if file == "" || line <= 0 {
		return
	}
	lines, ok := cache[file]
	if !ok {
		data, err := os.ReadFile(file)
		if err != nil {
			cache[file] = nil
			return
		}
		lines = strings.Split(strings.ReplaceAll(string(data), "\r\n", "\n"), "\n")
		cache[file] = lines
	}
	if lines == nil || line > len(lines) {
		return
	}
	raw := lines[line-1]
	// Expand leading/embedded tabs to 4 spaces consistently for line and caret.
	var expanded strings.Builder
	caretOffset := 0
	targetCol := col
	if targetCol < 1 {
		targetCol = 1
	}
	colIdx := 1
	caretRecorded := false
	for _, r := range raw {
		if colIdx == targetCol && !caretRecorded {
			caretOffset = expanded.Len()
			caretRecorded = true
		}
		if r == '\t' {
			expanded.WriteString("    ")
		} else {
			expanded.WriteRune(r)
		}
		colIdx++
	}
	if !caretRecorded {
		caretOffset = expanded.Len()
	}
	b.WriteString("    ")
	b.WriteString(expanded.String())
	b.WriteByte('\n')
	b.WriteString("    ")
	if caretOffset > 0 {
		b.WriteString(strings.Repeat(" ", caretOffset))
	}
	b.WriteString("^\n")
}

func rewriteDiagnosticPaths(diags []goir.Diagnostic, stagingRoot, sigoRoot, hostGoRoot string) {
	if stagingRoot == "" {
		return
	}
	rewrite := func(p string) string {
		if p == "" {
			return p
		}
		return rewriteStagedGoRootError(fmt.Errorf("%s", p), stagingRoot, sigoRoot, hostGoRoot).Error()
	}
	for i := range diags {
		diags[i].File = rewrite(diags[i].File)
		for j := range diags[i].Notes {
			diags[i].Notes[j].File = rewrite(diags[i].Notes[j].File)
		}
	}
}
