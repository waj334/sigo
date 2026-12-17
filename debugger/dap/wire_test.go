package dap

import (
	"bytes"
	"testing"
)

func TestFraming(t *testing.T) {
	var buf bytes.Buffer
	w := NewWriter(&buf)
	if err := w.Write(&Message{Seq: 1, Type: "request", Command: "threads"}); err != nil {
		t.Fatal(err)
	}
	if err := w.Write(&Message{Seq: 2, Type: "event", Event: "stopped", Body: []byte(`{"reason":"step"}`)}); err != nil {
		t.Fatal(err)
	}
	r := NewReader(&buf)
	m, err := r.ReadMessage()
	if err != nil || m.Command != "threads" || m.Seq != 1 {
		t.Fatalf("first message = %+v, %v", m, err)
	}
	m, err = r.ReadMessage()
	if err != nil || m.Event != "stopped" || string(m.Body) != `{"reason":"step"}` {
		t.Fatalf("second message = %+v, %v", m, err)
	}
}

func TestMainName(t *testing.T) {
	const prefix = "github.com/u/app"
	for _, tc := range []struct{ in, quoted, bare string }{
		{"main.handler", "'github.com/u/app.handler'", "github.com/u/app.handler"},
		{"main.main", "main.main", "main.main"},
		{"main.count + 1", "'github.com/u/app.count' + 1", "github.com/u/app.count + 1"},
		{"x.main.y", "x.main.y", "x.main.y"},
		{"'main.x'", "'main.x'", "'main.x'"},
		{"runtime.main", "runtime.main", "runtime.main"},
	} {
		if got := MainName(tc.in, prefix, true); got != tc.quoted {
			t.Errorf("MainName(%q, quoted) = %q, want %q", tc.in, got, tc.quoted)
		}
		if got := MainName(tc.in, prefix, false); got != tc.bare {
			t.Errorf("MainName(%q) = %q, want %q", tc.in, got, tc.bare)
		}
	}
	if got := MainName("main.handler", "main", true); got != "main.handler" {
		t.Errorf("prefix main changed %q", got)
	}
}

func TestPackageOf(t *testing.T) {
	for in, want := range map[string]string{
		"github.com/u/app.(*T).M": "github.com/u/app",
		"github.com/u/app.f":      "github.com/u/app",
		"main.main":               "main",
		"nodot":                   "",
	} {
		if got := packageOf(in); got != want {
			t.Errorf("packageOf(%q) = %q, want %q", in, got, want)
		}
	}
}
