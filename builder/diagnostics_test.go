package builder

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/goir/binding/goir"
)

func TestFormatDiagnosticWithSourceAndNotes(t *testing.T) {
	dir := t.TempDir()
	srcPath := filepath.Join(dir, "frame.go")
	src := "package main\n\nfunc bad() {\n\thdr := buf.Ref()\n\tbuf.Append(1)\n\tuse(hdr)\n}\n"
	if err := os.WriteFile(srcPath, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	got := FormatDiagnostic(goir.Diagnostic{
		File:     srcPath,
		Line:     5,
		Column:   2,
		Severity: "error",
		Message:  "cannot mutate `buf` while it has an active shared borrow",
		Notes: []goir.DiagnosticNote{
			{File: srcPath, Line: 4, Column: 9, Message: "shared borrow starts here"},
			{File: srcPath, Line: 6, Column: 6, Message: "shared borrow is later used here"},
		},
	})

	for _, want := range []string{
		srcPath + ":5:2: error: cannot mutate `buf` while it has an active shared borrow",
		"        buf.Append(1)",
		"        ^",
		srcPath + ":4:9: note: shared borrow starts here",
		"        hdr := buf.Ref()",
		srcPath + ":6:6: note: shared borrow is later used here",
		"        use(hdr)",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("FormatDiagnostic missing %q:\n%s", want, got)
		}
	}
}
