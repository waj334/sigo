package mcpserver

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// The event stream of 'sigoc build/flash/test --json' (cmd/sigoc/events.go,
// testevents.go) folded into one bounded result for an agent.

const (
	defaultMaxDiagnostics = 50
	defaultLogLines       = 40
	// maxTestOutputLines is how much of a failed test's output is kept.
	maxTestOutputLines = 40
)

// Diagnostic is a compiler error or warning.
type Diagnostic struct {
	Core     string `json:"core,omitempty"`
	File     string `json:"file"`
	Line     int    `json:"line"`
	Column   int    `json:"column,omitempty"`
	Severity string `json:"severity" jsonschema:"error or warning"`
	Message  string `json:"message"`
}

// Artifact is a file a build wrote.
type Artifact struct {
	Core     string `json:"core,omitempty"`
	Path     string `json:"path"`
	Format   string `json:"format,omitempty"`
	Combined bool   `json:"combined,omitempty" jsonschema:"the combined image of a multi-core target"`
}

// Size is a firmware image's memory use, by region.
type Size struct {
	Core    string               `json:"core,omitempty"`
	Path    string               `json:"path"`
	Text    uint64               `json:"text"`
	Data    uint64               `json:"data"`
	BSS     uint64               `json:"bss"`
	Regions []elfimg.RegionUsage `json:"regions,omitempty"`
}

// Phase is a build or flash step that failed or took time.
type Phase struct {
	Core       string `json:"core,omitempty"`
	Phase      string `json:"phase"`
	Status     string `json:"status"`
	DurationMs int64  `json:"durationMs,omitempty"`
	Detail     string `json:"detail,omitempty"`
}

// AmbiguousDevice: more than one device matched and none was chosen.
type AmbiguousDevice struct {
	Driver     string   `json:"driver"`
	Candidates []string `json:"candidates"`
}

// TestCase is one test's result.
type TestCase struct {
	Name    string  `json:"name"`
	Result  string  `json:"result" jsonschema:"pass, fail or skip"`
	Elapsed float64 `json:"elapsedSeconds,omitempty"`
	// Output is kept for failed tests only.
	Output []string `json:"output,omitempty"`
}

// TestPackage is one package's test run.
type TestPackage struct {
	Package string     `json:"package"`
	Result  string     `json:"result" jsonschema:"pass, fail or skip"`
	Elapsed float64    `json:"elapsedSeconds,omitempty"`
	Reason  string     `json:"reason,omitempty"`
	Passed  int        `json:"passed"`
	Failed  int        `json:"failed"`
	Skipped int        `json:"skipped"`
	Tests   []TestCase `json:"tests,omitempty" jsonschema:"failed tests, and every test when the package has few"`
	// Output is package output outside any test (a crash, a panic before
	// the first test), kept when the package failed.
	Output []string `json:"output,omitempty"`
}

// OpResult is the result of a build, flash or test.
type OpResult struct {
	OK                 bool             `json:"ok"`
	Error              string           `json:"error,omitempty"`
	Diagnostics        []Diagnostic     `json:"diagnostics,omitempty"`
	DiagnosticsOmitted int              `json:"diagnosticsOmitted,omitempty"`
	Artifacts          []Artifact       `json:"artifacts,omitempty"`
	Sizes              []Size           `json:"sizes,omitempty"`
	Phases             []Phase          `json:"phases,omitempty" jsonschema:"steps that failed, with their durations"`
	AmbiguousDevice    *AmbiguousDevice `json:"ambiguousDevice,omitempty" jsonschema:"several devices matched: choose one with the probe argument and retry"`
	Tests              []TestPackage    `json:"tests,omitempty"`
	// Log is the end of the command's log (build output, programmer
	// output), LogOmitted the lines before it.
	Log        []string `json:"log,omitempty"`
	LogOmitted int      `json:"logOmitted,omitempty"`
	DurationMs int64    `json:"durationMs"`
}

// eventFolder folds events into an OpResult.
type eventFolder struct {
	res            OpResult
	maxDiagnostics int
	logLines       int
	log            []string
	seenDiag       map[Diagnostic]bool
	testPkgs       map[string]*testPkgState
	pkgOrder       []string
	sawDone        bool
	// onLog, if set, gets every log line (the sigoc log source).
	onLog func(string)
}

type testPkgState struct {
	pkg     TestPackage
	cases   []TestCase
	output  map[string][]string
	pkgOut  []string
	current string
}

func newEventFolder(maxDiagnostics, logLines int) *eventFolder {
	if maxDiagnostics <= 0 {
		maxDiagnostics = defaultMaxDiagnostics
	}
	if logLines <= 0 {
		logLines = defaultLogLines
	}
	return &eventFolder{
		maxDiagnostics: maxDiagnostics,
		logLines:       logLines,
		seenDiag:       map[Diagnostic]bool{},
		testPkgs:       map[string]*testPkgState{},
	}
}

type rawEvent struct {
	Event      string             `json:"event"`
	Core       string             `json:"core"`
	Phase      string             `json:"phase"`
	Status     string             `json:"status"`
	DurationMs int64              `json:"durationMs"`
	Detail     string             `json:"detail"`
	Stream     string             `json:"stream"`
	Line       json.RawMessage    `json:"line"`
	File       string             `json:"file"`
	Column     int                `json:"column"`
	Severity   string             `json:"severity"`
	Message    string             `json:"message"`
	Report     *elfimg.SizeReport `json:"report"`
	Path       string             `json:"path"`
	Format     string             `json:"format"`
	Combined   bool               `json:"combined"`
	OK         bool               `json:"ok"`
	Error      string             `json:"error"`
	Ambiguous  *AmbiguousDevice   `json:"ambiguousDevice"`
	Package    string             `json:"package"`
	Test       string             `json:"test"`
	Action     string             `json:"action"`
	Elapsed    float64            `json:"elapsed"`
	Reason     string             `json:"reason"`
	Output     string             `json:"output"`
}

// add folds one event line; lines that aren't events go to the log.
func (f *eventFolder) add(line []byte) {
	var e rawEvent
	if json.Unmarshal(line, &e) != nil || e.Event == "" {
		f.appendLog(string(line))
		return
	}
	switch e.Event {
	case "progress":
		if e.Status == "failed" {
			f.res.Phases = append(f.res.Phases, Phase{Core: e.Core, Phase: e.Phase, Status: e.Status, DurationMs: e.DurationMs, Detail: e.Detail})
		}
	case "log":
		// "line" is a string, except in diagnostics, where it's a number.
		var text string
		if json.Unmarshal(e.Line, &text) == nil {
			f.appendLog(text)
		}
	case "diagnostic":
		var line int
		_ = json.Unmarshal(e.Line, &line)
		d := Diagnostic{Core: e.Core, File: e.File, Line: line, Column: e.Column, Severity: e.Severity, Message: e.Message}
		if f.seenDiag[d] {
			return
		}
		f.seenDiag[d] = true
		if len(f.res.Diagnostics) < f.maxDiagnostics {
			f.res.Diagnostics = append(f.res.Diagnostics, d)
		} else {
			f.res.DiagnosticsOmitted++
		}
	case "size":
		if e.Report != nil {
			f.res.Sizes = append(f.res.Sizes, Size{Core: e.Core, Path: e.Report.Path, Text: e.Report.Text, Data: e.Report.Data, BSS: e.Report.BSS, Regions: e.Report.Regions})
		}
	case "artifact":
		f.res.Artifacts = append(f.res.Artifacts, Artifact{Core: e.Core, Path: e.Path, Format: e.Format, Combined: e.Combined})
	case "done":
		f.sawDone = true
		f.res.OK = e.OK
		f.res.Error = e.Error
		f.res.AmbiguousDevice = e.Ambiguous
	case "testPackage":
		f.testPackage(e)
	case "test":
		f.test(e)
	}
}

func (f *eventFolder) appendLog(line string) {
	if strings.TrimSpace(line) == "" {
		return
	}
	if f.onLog != nil {
		f.onLog(line)
	}
	f.log = append(f.log, line)
	if len(f.log) > f.logLines {
		f.res.LogOmitted += len(f.log) - f.logLines
		f.log = append(f.log[:0], f.log[len(f.log)-f.logLines:]...)
	}
}

func (f *eventFolder) pkgState(name string) *testPkgState {
	st := f.testPkgs[name]
	if st == nil {
		st = &testPkgState{pkg: TestPackage{Package: name}, output: map[string][]string{}}
		f.testPkgs[name] = st
		f.pkgOrder = append(f.pkgOrder, name)
	}
	return st
}

func (f *eventFolder) testPackage(e rawEvent) {
	st := f.pkgState(e.Package)
	switch e.Action {
	case "pass", "fail", "skip":
		st.pkg.Result = e.Action
		st.pkg.Elapsed = e.Elapsed
		st.pkg.Reason = e.Reason
	}
}

func (f *eventFolder) test(e rawEvent) {
	st := f.pkgState(e.Package)
	if e.Test == "" {
		if e.Action == "output" {
			st.pkgOut = appendBounded(st.pkgOut, strings.TrimRight(e.Output, "\n"), maxTestOutputLines)
		}
		return
	}
	switch e.Action {
	case "output":
		st.output[e.Test] = appendBounded(st.output[e.Test], strings.TrimRight(e.Output, "\n"), maxTestOutputLines)
	case "pass", "fail", "skip":
		tc := TestCase{Name: e.Test, Result: e.Action, Elapsed: e.Elapsed}
		if e.Action == "fail" {
			tc.Output = st.output[e.Test]
		}
		delete(st.output, e.Test)
		st.cases = append(st.cases, tc)
	}
}

// appendBounded appends line, keeping the last max lines.
func appendBounded(lines []string, line string, max int) []string {
	if strings.TrimSpace(line) == "" {
		return lines
	}
	lines = append(lines, line)
	if len(lines) > max {
		lines = append(lines[:0], lines[len(lines)-max:]...)
	}
	return lines
}

// fewTests: a package with at most this many tests lists them all; a larger
// one lists only its failures.
const fewTests = 20

// result returns the folded result. exitErr is the command's own error,
// used when it ended without a done event.
func (f *eventFolder) result(exitErr error, stderr string) OpResult {
	r := f.res
	r.Log = f.log
	if !f.sawDone {
		r.OK = false
		if exitErr != nil {
			r.Error = exitErr.Error()
		} else {
			r.Error = "sigoc ended without reporting a result"
		}
		if s := strings.TrimSpace(stderr); s != "" {
			for _, l := range strings.Split(s, "\n") {
				f.appendLog(l)
			}
			r.Log = f.log
			r.LogOmitted = f.res.LogOmitted
		}
	}
	r.Error = f.trimRestatedDiagnostics(r.Error)
	for _, name := range f.pkgOrder {
		st := f.testPkgs[name]
		p := st.pkg
		for _, tc := range st.cases {
			switch tc.Result {
			case "pass":
				p.Passed++
			case "fail":
				p.Failed++
			case "skip":
				p.Skipped++
			}
		}
		for _, tc := range st.cases {
			if len(st.cases) <= fewTests || tc.Result == "fail" {
				p.Tests = append(p.Tests, tc)
			}
		}
		if p.Result == "fail" {
			p.Output = st.pkgOut
		}
		r.Tests = append(r.Tests, p)
	}
	return r
}

// trimRestatedDiagnostics drops the lines of a build error that only restate
// a diagnostic ("Compiler error: file:line:col: message" and one line per
// further diagnostic), which the result already has, structured.
func (f *eventFolder) trimRestatedDiagnostics(msg string) string {
	if len(f.seenDiag) == 0 || msg == "" {
		return msg
	}
	restates := func(line string) bool {
		for d := range f.seenDiag {
			if strings.Contains(line, d.File+":") && strings.HasSuffix(line, d.Message) {
				return true
			}
		}
		return false
	}
	var kept []string
	prefix := -1 // index in kept of the first line's "Compiler error" prefix
	dropped := 0
	for i, line := range strings.Split(msg, "\n") {
		if !restates(line) {
			kept = append(kept, line)
			continue
		}
		dropped++
		if i == 0 {
			if j := strings.Index(line, ": "); j > 0 && !strings.Contains(line[:j], string(filepath.Separator)) {
				prefix = len(kept)
				kept = append(kept, line[:j])
			}
		}
	}
	if dropped == 0 {
		return msg
	}
	note := fmt.Sprintf("(%d errors: see diagnostics)", dropped)
	if dropped == 1 {
		note = "(1 error: see diagnostics)"
	}
	if prefix >= 0 {
		kept[prefix] += " " + note
	} else {
		kept = append(kept, note)
	}
	return strings.Join(kept, "\n")
}
