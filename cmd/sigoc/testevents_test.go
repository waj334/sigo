package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

// parseTestOutput feeds out to a testOutputParser in small writes and
// returns its events as "action test output" strings.
func parseTestOutput(t *testing.T, out string) []string {
	t.Helper()
	var buf bytes.Buffer
	s := &eventStream{out: &buf, restore: func() {}}
	p := newTestOutputParser(s, "example.com/p")
	for len(out) > 0 {
		n := min(7, len(out))
		if _, err := p.Write([]byte(out[:n])); err != nil {
			t.Fatal(err)
		}
		out = out[n:]
	}
	p.Close()

	var got []string
	for _, line := range strings.Split(strings.TrimSpace(buf.String()), "\n") {
		var e struct {
			Event, Package, Action, Test, Output string
		}
		if err := json.Unmarshal([]byte(line), &e); err != nil {
			t.Fatalf("%q: %v", line, err)
		}
		if e.Event != "test" || e.Package != "example.com/p" {
			t.Fatalf("unexpected event %q", line)
		}
		got = append(got, strings.TrimSpace(e.Action+" "+e.Test+" "+strings.TrimSuffix(e.Output, "\n")))
	}
	return got
}

func TestTestOutputParser(t *testing.T) {
	got := parseTestOutput(t, `=== RUN   TestA
--- PASS: TestA (0.01s)
    logged
=== RUN   TestB
=== RUN   TestB/one
--- FAIL: TestB/one (0.00s)
    want 1
    got 2
--- FAIL: TestB (0.00s)
=== RUN   TestC
--- SKIP: TestC (0.00s)
    not here
FAIL
`)
	want := []string{
		"run TestA",
		"output TestA logged",
		"pass TestA",
		"run TestB",
		"run TestB/one",
		"output TestB/one want 1",
		"output TestB/one got 2",
		"fail TestB/one",
		"fail TestB",
		"run TestC",
		"output TestC not here",
		"skip TestC",
		"output  FAIL",
	}
	if strings.Join(got, "\n") != strings.Join(want, "\n") {
		t.Errorf("got\n%s\nwant\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
}

// A test that crashes or times out never prints a result: it fails when the
// output ends, and what it printed is its output.
func TestTestOutputParserUnfinishedTestFails(t *testing.T) {
	got := parseTestOutput(t, "=== RUN   TestA\n=== RUN   TestA/sub\npanic: boom\n[exit]")
	want := []string{
		"run TestA",
		"run TestA/sub",
		"output TestA/sub panic: boom",
		"output TestA/sub [exit]",
		"fail TestA/sub",
		"fail TestA",
	}
	if strings.Join(got, "\n") != strings.Join(want, "\n") {
		t.Errorf("got\n%s\nwant\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
}
