package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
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
		{
			line: `loc("/src/app/frame.go":48:5): error: cannot mutate buf while it is borrowed`,
			want: diagnostic{File: "/src/app/frame.go", Line: 48, Column: 5, Severity: "error", Message: "cannot mutate buf while it is borrowed"},
			ok:   true,
		},
		{
			line: `loc(fused<#go<scope[loc("/src/app/frame.go":40:1) : loc("/src/app/frame.go":55:1)]>>["/src/app/frame.go":45:12]): note: shared borrow starts here`,
			want: diagnostic{File: "/src/app/frame.go", Line: 45, Column: 12, Severity: "warning", Message: "shared borrow starts here"},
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
		if ok && !reflect.DeepEqual(got, tt.want) {
			t.Errorf("parseDiagnostic(%q)\n got %+v\nwant %+v", tt.line, got, tt.want)
		}
	}
}

func TestEventStreamDiagnosticNotes(t *testing.T) {
	var buf bytes.Buffer
	s := &eventStream{out: &buf, restore: func() {}}
	s.diagnostic("cm7", diagnostic{
		File:     "/src/app/frame.go",
		Line:     48,
		Column:   5,
		Severity: "error",
		Message:  "cannot mutate `buf` while it has an active shared borrow",
		Notes: []diagnosticNote{
			{File: "/src/app/frame.go", Line: 45, Column: 12, Message: "shared borrow starts here"},
			{File: "/src/app/frame.go", Line: 50, Column: 15, Message: "shared borrow is later used here"},
		},
	})
	var e map[string]any
	if err := json.Unmarshal(bytes.TrimSpace(buf.Bytes()), &e); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if e["event"] != "diagnostic" || e["severity"] != "error" || e["core"] != "cm7" {
		t.Fatalf("unexpected diagnostic event: %v", e)
	}
	notes, ok := e["notes"].([]any)
	if !ok || len(notes) != 2 {
		t.Fatalf("expected 2 notes, got %v", e["notes"])
	}
	n0 := notes[0].(map[string]any)
	if n0["message"] != "shared borrow starts here" || int(n0["line"].(float64)) != 45 {
		t.Fatalf("unexpected note[0]: %v", n0)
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
