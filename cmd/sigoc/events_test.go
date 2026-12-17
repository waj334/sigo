package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/programmer"
)

func TestParseDiagnostic(t *testing.T) {
	dir := t.TempDir()
	spaced := filepath.Join(dir, "my project", "main.go")
	if err := os.MkdirAll(filepath.Dir(spaced), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(spaced, nil, 0o644); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		line string
		want diagnostic
		ok   bool
	}{
		{
			line: `/src/app/main.go:10:14: cannot use "hello" (untyped string constant) as int value in variable declaration`,
			want: diagnostic{File: "/src/app/main.go", Line: 10, Column: 14, Severity: "error",
				Message: `cannot use "hello" (untyped string constant) as int value in variable declaration`},
			ok: true,
		},
		{
			line: "Compiler error (cm7): /src/app/main.go:11:17: undefined: undefinedThing",
			want: diagnostic{File: "/src/app/main.go", Line: 11, Column: 17, Severity: "error", Message: "undefined: undefinedThing"},
			ok:   true,
		},
		{
			line: "/src/app/link.ld:42: warning: section overlaps",
			want: diagnostic{File: "/src/app/link.ld", Line: 42, Severity: "warning", Message: "section overlaps"},
			ok:   true,
		},
		{
			line: spaced + ":3:1: expected declaration",
			want: diagnostic{File: spaced, Line: 3, Column: 1, Severity: "error", Message: "expected declaration"},
			ok:   true,
		},
		{line: "Linking firmware.elf...", ok: false},
		{line: "flash: 12.5 KiB of 1 MiB", ok: false},
	}
	for _, tt := range tests {
		got, ok := parseDiagnostic(tt.line)
		if ok != tt.ok {
			t.Errorf("parseDiagnostic(%q) ok = %v, want %v", tt.line, ok, tt.ok)
			continue
		}
		if ok && got != tt.want {
			t.Errorf("parseDiagnostic(%q)\n got %+v\nwant %+v", tt.line, got, tt.want)
		}
	}
}

func TestEventStream(t *testing.T) {
	var buf bytes.Buffer
	s := &eventStream{out: &buf, restore: func() {}}
	lw := &lineWriter{s: s, core: "cm4", stream: "build"}
	fmt.Fprint(lw, "Compiling...\n/src/a.go:1:2: warning: unused")
	lw.Flush()
	s.progress("cm4", "Linking", "done", 0, "")

	amb := &programmer.AmbiguousDeviceError{Driver: "uf2", Candidates: []programmer.CandidateDevice{{ID: "E:\\", Kind: "uf2"}}}
	s.finish("", fmt.Errorf("Flash error: %w", amb))

	// A build failure whose diagnostics build() already reported.
	s.finish("", reportedError{errors.New("/src/b.go:3:4: undefined: x")})

	var kinds []string
	for _, line := range strings.Split(strings.TrimSpace(buf.String()), "\n") {
		var e map[string]any
		if err := json.Unmarshal([]byte(line), &e); err != nil {
			t.Fatalf("line %q: %v", line, err)
		}
		k := e["event"].(string)
		if k == "diagnostic" {
			k += ":" + e["severity"].(string)
		}
		if k == "done" && e["ambiguousDevice"] != nil {
			k += ":ambiguous"
		}
		kinds = append(kinds, k)
	}
	want := []string{"log", "log", "diagnostic:warning", "progress", "done:ambiguous", "done"}
	if strings.Join(kinds, " ") != strings.Join(want, " ") {
		t.Errorf("events = %v, want %v", kinds, want)
	}
}
