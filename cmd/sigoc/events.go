package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"pkg.si-go.dev/sigo/builder"
	"pkg.si-go.dev/sigo/goir/binding/goir"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// eventStream writes 'sigoc build --json' / 'flash --json' events: one JSON
// object per line on stdout, each with an "event" field:
//
//	start       {command}
//	progress    {core, phase, status: started|done|failed, durationMs, detail}
//	log         {core, stream: build|flash, line}
//	diagnostic  {core, file, line, column, severity: error|warning, message}
//	size        {core, report}
//	artifact    {core, path, format, combined}
//	done        {ok, error, ambiguousDevice: {driver, candidates}}
//
// While a stream is open, os.Stdout points at stderr, so nothing else the
// build or a programmer prints can corrupt the stream.
type eventStream struct {
	mu  sync.Mutex
	out io.Writer
	// restore puts os.Stdout back.
	restore func()
}

type event map[string]any

func newEventStream(command string) *eventStream {
	real := os.Stdout
	os.Stdout = os.Stderr
	s := &eventStream{out: real, restore: func() { os.Stdout = real }}
	s.emit(event{"event": "start", "command": command, "ideInterface": ideInterfaceVersion})
	return s
}

func (s *eventStream) emit(e event) {
	s.mu.Lock()
	defer s.mu.Unlock()
	b, err := json.Marshal(e)
	if err != nil {
		b, _ = json.Marshal(event{"event": "log", "stream": "sigoc", "line": "unencodable event: " + err.Error()})
	}
	b = append(b, '\n')
	_, _ = s.out.Write(b)
}

func withCore(e event, core string) event {
	if core != "" {
		e["core"] = core
	}
	return e
}

func (s *eventStream) progress(core, phase, status string, d time.Duration, detail string) {
	e := event{"event": "progress", "phase": phase, "status": status}
	if d > 0 {
		e["durationMs"] = d.Milliseconds()
	}
	if detail != "" {
		e["detail"] = detail
	}
	s.emit(withCore(e, core))
}

// logLine emits a log line, and a diagnostic too when it reads as one.
func (s *eventStream) logLine(core, stream, line string) {
	s.logLineWithDiag(core, stream, line, true)
}

func (s *eventStream) logLineWithDiag(core, stream, line string, parseDiag bool) {
	s.emit(withCore(event{"event": "log", "stream": stream, "line": line}, core))
	if parseDiag {
		if d, ok := parseDiagnostic(line); ok && d.Severity == "warning" {
			s.diagnostic(core, d)
		}
	}
}

func (s *eventStream) diagnostic(core string, d diagnostic) {
	e := event{"event": "diagnostic", "file": d.File, "line": d.Line, "severity": d.Severity, "message": d.Message}
	if d.Column > 0 {
		e["column"] = d.Column
	}
	if len(d.Notes) > 0 {
		notes := make([]event, len(d.Notes))
		for i, n := range d.Notes {
			ne := event{"message": n.Message}
			if n.File != "" {
				ne["file"] = absPath(n.File)
			}
			if n.Line > 0 {
				ne["line"] = n.Line
			}
			if n.Column > 0 {
				ne["column"] = n.Column
			}
			notes[i] = ne
		}
		e["notes"] = notes
	}
	s.emit(withCore(e, core))
}

func (s *eventStream) artifact(core, path string, combined bool) {
	e := event{"event": "artifact", "path": absPath(path)}
	if f, err := elfimg.DetectFormat(path); err == nil {
		e["format"] = string(f)
	}
	if combined {
		e["combined"] = true
	}
	s.emit(withCore(e, core))
}

// finish emits the done event, with diagnostics parsed from err first, and
// puts os.Stdout back.
func (s *eventStream) finish(core string, err error) {
	defer s.restore()
	if err == nil {
		s.emit(event{"event": "done", "ok": true})
		return
	}
	var reported reportedError
	if !errors.As(err, &reported) {
		for _, d := range parseDiagnostics(err.Error()) {
			s.diagnostic(core, d)
		}
	}
	e := event{"event": "done", "ok": false, "error": err.Error()}
	var amb *programmer.AmbiguousDeviceError
	if errors.As(err, &amb) {
		e["ambiguousDevice"] = event{"driver": amb.Driver, "candidates": amb.Candidates}
	}
	s.emit(e)
}

// lineWriter turns writes into log events, a line at a time.
type lineWriter struct {
	s            *eventStream
	core         string
	stream       string
	suppressDiag bool
	mu           sync.Mutex
	buf          bytes.Buffer
}

func (w *lineWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.buf.Write(p)
	for {
		i := bytes.IndexAny(w.buf.Bytes(), "\r\n")
		if i < 0 {
			return len(p), nil
		}
		line := strings.TrimRight(string(w.buf.Next(i+1)), "\r\n")
		if strings.TrimSpace(line) != "" {
			w.s.logLineWithDiag(w.core, w.stream, line, !w.suppressDiag)
		}
	}
}

func (w *lineWriter) Flush() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if line := strings.TrimSpace(w.buf.String()); line != "" {
		w.s.logLineWithDiag(w.core, w.stream, line, !w.suppressDiag)
	}
	w.buf.Reset()
}

// build runs one build, reporting its phases, log and size report.
func (s *eventStream) build(ctx context.Context, core string, opts builder.BuildOptions) error {
	lw := &lineWriter{s: s, core: core, stream: "build"}
	opts.Quiet = true
	opts.LogWriter = lw
	opts.OnEvent = func(ev builder.BuildEvent) {
		if ev.SizeReport != nil {
			s.emit(withCore(event{"event": "size", "report": ev.SizeReport}, core))
		}
		if ev.Phase != "" {
			s.progress(core, ev.Phase, string(ev.Status), ev.Duration, ev.Detail)
		}
	}
	emittedStructured := false
	opts.OnDiagnostic = func(d goir.Diagnostic) {
		emittedStructured = true
		lw.mu.Lock()
		lw.suppressDiag = true
		lw.mu.Unlock()
		sev := d.Severity
		if sev == "" {
			sev = "error"
		}
		var notes []diagnosticNote
		for _, n := range d.Notes {
			notes = append(notes, diagnosticNote{
				File:    n.File,
				Line:    n.Line,
				Column:  n.Column,
				Message: n.Message,
			})
		}
		file := d.File
		if file != "" {
			file = absPath(file)
		}
		s.diagnostic(core, diagnostic{
			File:     file,
			Line:     d.Line,
			Column:   d.Column,
			Severity: sev,
			Message:  d.Message,
			Notes:    notes,
		})
	}
	outPath := builder.OutputPath(opts)
	err := builder.BuildPackages(ctx, opts)
	lw.Flush()
	if err == nil {
		s.artifact(core, outPath, false)
		return nil
	}
	// Report this core's diagnostics now, tagged with the core: finish
	// only sees the error after the command has wrapped it.
	if !emittedStructured {
		for _, d := range parseDiagnostics(err.Error()) {
			s.diagnostic(core, d)
		}
	}
	return reportedError{err}
}

// reportedError marks an error whose diagnostics were already emitted.
type reportedError struct{ error }

func (e reportedError) Unwrap() error { return e.error }

type diagnosticNote struct {
	File    string
	Line    int
	Column  int
	Message string
}

type diagnostic struct {
	File     string
	Line     int
	Column   int
	Severity string
	Message  string
	Notes    []diagnosticNote
}

// diagRe matches "file:line[:col]: message". The file is the shortest prefix
// ending in an extension, so it may hold spaces and a drive letter.
var diagRe = regexp.MustCompile(`^(.+?\.[A-Za-z0-9]+):(\d+)(?::(\d+))?: ?(.*)$`)

// mlirLocDiagRe matches MLIR's raw diagnostic format such as:
// loc("file.go":48:5): error: msg
// loc(fused<...>["file.go":48:5]): error: msg
var mlirLocDiagRe = regexp.MustCompile(`^loc\(.*"([^"]+)":(\d+)(?::(\d+))?[^)]*\): ?(.*)$`)

func parseDiagnostic(line string) (diagnostic, bool) {
	trimmed := strings.TrimSpace(line)
	if m := mlirLocDiagRe.FindStringSubmatch(trimmed); m != nil {
		d := diagnostic{File: absPath(m[1]), Severity: "error", Message: m[4]}
		d.Line, _ = strconv.Atoi(m[2])
		d.Column, _ = strconv.Atoi(m[3])
		for _, sev := range []string{"warning", "error", "note"} {
			if rest, ok := strings.CutPrefix(d.Message, sev+": "); ok {
				d.Severity, d.Message = sev, rest
				break
			}
		}
		if d.Severity == "note" {
			d.Severity = "warning"
		}
		return d, true
	}
	m := diagRe.FindStringSubmatch(trimmed)
	if m == nil {
		return diagnostic{}, false
	}
	file := m[1]
	// Drop a wrapping prefix such as "build failed (cm7): ".
	if i := strings.LastIndex(file, ": "); i >= 0 {
		file = file[i+2:]
	}
	if strings.ContainsAny(file, " \t") && !fileExists(file) {
		return diagnostic{}, false
	}
	d := diagnostic{File: absPath(file), Severity: "error", Message: m[4]}
	d.Line, _ = strconv.Atoi(m[2])
	d.Column, _ = strconv.Atoi(m[3])
	for _, sev := range []string{"warning", "error", "note"} {
		if rest, ok := strings.CutPrefix(d.Message, sev+": "); ok {
			d.Severity, d.Message = sev, rest
			break
		}
	}
	if d.Severity == "note" {
		d.Severity = "warning"
	}
	return d, true
}

func parseDiagnostics(text string) []diagnostic {
	var out []diagnostic
	for _, line := range strings.Split(text, "\n") {
		if d, ok := parseDiagnostic(line); ok {
			out = append(out, d)
		}
	}
	return out
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

func absPath(p string) string {
	if abs, err := filepath.Abs(p); err == nil {
		return abs
	}
	return p
}
