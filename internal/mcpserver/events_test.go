package mcpserver

import (
	"errors"
	"fmt"
	"strings"
	"testing"
)

func fold(f *eventFolder, lines ...string) {
	for _, l := range lines {
		f.add([]byte(l))
	}
}

func TestFoldBuildEvents(t *testing.T) {
	f := newEventFolder(2, 3)
	fold(f,
		`{"event":"start","command":"build"}`,
		`{"event":"progress","phase":"compile","status":"started"}`,
		`{"event":"log","stream":"build","line":"one"}`,
		`{"event":"log","stream":"build","line":"two"}`,
		`{"event":"diagnostic","file":"/p/main.go","line":3,"column":2,"severity":"error","message":"undefined: x"}`,
		// The same diagnostic again (from the error at the end): once only.
		`{"event":"diagnostic","file":"/p/main.go","line":3,"column":2,"severity":"error","message":"undefined: x"}`,
		`{"event":"diagnostic","file":"/p/main.go","line":4,"severity":"error","message":"undefined: y"}`,
		`{"event":"diagnostic","file":"/p/main.go","line":5,"severity":"warning","message":"unused"}`,
		`{"event":"log","stream":"build","line":"three"}`,
		`{"event":"log","stream":"build","line":"four"}`,
		`{"event":"progress","phase":"compile","status":"failed","durationMs":120,"detail":"2 errors"}`,
		`{"event":"done","ok":false,"error":"build failed"}`,
	)
	r := f.result(errors.New("exit status 1"), "")
	if r.OK || r.Error != "build failed" {
		t.Errorf("ok=%v error=%q", r.OK, r.Error)
	}
	if len(r.Diagnostics) != 2 || r.DiagnosticsOmitted != 1 {
		t.Errorf("diagnostics %+v, omitted %d; want 2 and 1 omitted", r.Diagnostics, r.DiagnosticsOmitted)
	}
	if d := r.Diagnostics[0]; d.File != "/p/main.go" || d.Line != 3 || d.Column != 2 || d.Message != "undefined: x" {
		t.Errorf("first diagnostic %+v", d)
	}
	if got := strings.Join(r.Log, ","); got != "two,three,four" || r.LogOmitted != 1 {
		t.Errorf("log %q omitted %d; want the last 3 and 1 omitted", got, r.LogOmitted)
	}
	if len(r.Phases) != 1 || r.Phases[0].Phase != "compile" || r.Phases[0].DurationMs != 120 {
		t.Errorf("phases %+v: want the failed compile only", r.Phases)
	}
}

func TestFoldSuccessWithSizeAndArtifact(t *testing.T) {
	f := newEventFolder(0, 0)
	fold(f,
		`{"event":"size","core":"cm7","report":{"path":"/p/cm7.elf","text":100,"data":8,"bss":16,"total":124,"regions":[{"name":"FLASH","origin":134217728,"used":108,"size":1048576}],"sections":[{"name":".text"}]}}`,
		`{"event":"artifact","core":"cm7","path":"/p/cm7.elf","format":"elf"}`,
		`{"event":"artifact","path":"/p/firmware.elf","format":"elf","combined":true}`,
		`{"event":"done","ok":true}`,
	)
	r := f.result(nil, "")
	if !r.OK || r.Error != "" {
		t.Fatalf("ok=%v error=%q", r.OK, r.Error)
	}
	if len(r.Sizes) != 1 || r.Sizes[0].Core != "cm7" || r.Sizes[0].Text != 100 || len(r.Sizes[0].Regions) != 1 {
		t.Errorf("sizes %+v", r.Sizes)
	}
	if len(r.Artifacts) != 2 || !r.Artifacts[1].Combined {
		t.Errorf("artifacts %+v", r.Artifacts)
	}
}

func TestFoldWithoutDone(t *testing.T) {
	f := newEventFolder(0, 0)
	fold(f, `{"event":"log","stream":"build","line":"compiling"}`, `not json`)
	r := f.result(errors.New("signal: segmentation fault"), "panic: boom\ngoroutine 1")
	if r.OK || r.Error != "signal: segmentation fault" {
		t.Errorf("ok=%v error=%q", r.OK, r.Error)
	}
	if got := strings.Join(r.Log, "|"); got != "compiling|not json|panic: boom|goroutine 1" {
		t.Errorf("log %q: want the events' log, stray stdout, then stderr", got)
	}
}

func TestFoldTests(t *testing.T) {
	f := newEventFolder(0, 0)
	fold(f,
		`{"event":"testPackage","package":"example.com/a","action":"start"}`,
		`{"event":"test","package":"example.com/a","test":"TestOK","action":"run"}`,
		`{"event":"test","package":"example.com/a","test":"TestOK","action":"output","output":"fine\n"}`,
		`{"event":"test","package":"example.com/a","test":"TestOK","action":"pass","elapsed":0.01}`,
		`{"event":"test","package":"example.com/a","test":"TestBad","action":"run"}`,
		`{"event":"test","package":"example.com/a","test":"TestBad","action":"output","output":"a_test.go:9: got 1, want 2\n"}`,
		`{"event":"test","package":"example.com/a","test":"TestBad","action":"fail","elapsed":0.02}`,
		`{"event":"test","package":"example.com/a","action":"output","output":"FAIL\n"}`,
		`{"event":"testPackage","package":"example.com/a","action":"fail","elapsed":1.5}`,
		`{"event":"testPackage","package":"example.com/b","action":"skip","reason":"no test files"}`,
		`{"event":"done","ok":false,"error":"tests failed"}`,
	)
	r := f.result(nil, "")
	if len(r.Tests) != 2 {
		t.Fatalf("tests %+v", r.Tests)
	}
	a := r.Tests[0]
	if a.Result != "fail" || a.Passed != 1 || a.Failed != 1 || a.Elapsed != 1.5 {
		t.Errorf("package a %+v", a)
	}
	if len(a.Tests) != 2 || a.Tests[1].Name != "TestBad" || strings.Join(a.Tests[1].Output, "") != "a_test.go:9: got 1, want 2" {
		t.Errorf("package a tests %+v", a.Tests)
	}
	if a.Tests[0].Output != nil {
		t.Errorf("a passing test kept its output: %+v", a.Tests[0])
	}
	if strings.Join(a.Output, "") != "FAIL" {
		t.Errorf("package output %q", a.Output)
	}
	if b := r.Tests[1]; b.Result != "skip" || b.Reason != "no test files" {
		t.Errorf("package b %+v", b)
	}
}

func TestFoldManyTestsListsFailuresOnly(t *testing.T) {
	f := newEventFolder(0, 0)
	for i := 0; i < fewTests+5; i++ {
		action := "pass"
		if i == 3 {
			action = "fail"
		}
		fold(f, fmt.Sprintf(`{"event":"test","package":"p","test":"T%d","action":"%s"}`, i, action))
	}
	fold(f, `{"event":"testPackage","package":"p","action":"fail"}`, `{"event":"done","ok":false}`)
	p := f.result(nil, "").Tests[0]
	if p.Passed != fewTests+4 || p.Failed != 1 || len(p.Tests) != 1 || p.Tests[0].Name != "T3" {
		t.Errorf("package %+v: want counts for all, and only the failure listed", p)
	}
}

func TestErrorDropsRestatedDiagnostics(t *testing.T) {
	f := newEventFolder(0, 0)
	fold(f,
		`{"event":"diagnostic","file":"/p/main.go","line":6,"column":7,"severity":"error","message":"undefined: x"}`,
		`{"event":"diagnostic","file":"/p/main.go","line":7,"column":2,"severity":"error","message":"declared and not used: y"}`,
		`{"event":"done","ok":false,"error":"Compiler error: /p/main.go:6:7: undefined: x\n/p/main.go:7:2: declared and not used: y"}`,
	)
	if got := f.result(nil, "").Error; got != "Compiler error (2 errors: see diagnostics)" {
		t.Errorf("error %q", got)
	}

	f = newEventFolder(0, 0)
	fold(f,
		`{"event":"diagnostic","file":"/p/main.go","line":6,"severity":"error","message":"undefined: x"}`,
		`{"event":"done","ok":false,"error":"linker failed: missing symbol z\n/p/main.go:6:7: undefined: x"}`,
	)
	if got := f.result(nil, "").Error; got != "linker failed: missing symbol z\n(1 error: see diagnostics)" {
		t.Errorf("error %q: want other text kept", got)
	}
}
