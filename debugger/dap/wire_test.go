package dap

import (
	"bytes"
	"encoding/json"
	"slices"
	"strconv"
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

func TestHitCondition(t *testing.T) {
	cases := []struct {
		text  string
		stops []int // the hits, of 1 to 6, that stop
	}{
		{"3", []int{3, 4, 5, 6}},
		{">= 3", []int{3, 4, 5, 6}},
		{"== 3", []int{3}},
		{"=3", []int{3}},
		{"!= 3", []int{1, 2, 4, 5, 6}},
		{"> 4", []int{5, 6}},
		{"< 3", []int{1, 2}},
		{"<=2", []int{1, 2}},
		{"% 2", []int{2, 4, 6}},
	}
	for _, c := range cases {
		h, err := parseHitCondition(c.text)
		if err != nil {
			t.Errorf("%q: %v", c.text, err)
			continue
		}
		var stops []int
		for hit := 1; hit <= 6; hit++ {
			if h.holds(hit) {
				stops = append(stops, hit)
			}
		}
		if !slices.Equal(stops, c.stops) {
			t.Errorf("%q stops on %v, want %v", c.text, stops, c.stops)
		}
	}
	for _, bad := range []string{"often", "% 0", ">= -1", "3 4"} {
		if _, err := parseHitCondition(bad); err == nil {
			t.Errorf("%q parsed", bad)
		}
	}
}

func TestTrimOutermostFrame(t *testing.T) {
	ok := true
	frames := func(m *Message) []string {
		var body struct {
			StackFrames []struct{ Name string } `json:"stackFrames"`
			TotalFrames int                     `json:"totalFrames"`
		}
		_ = json.Unmarshal(m.Body, &body)
		var names []string
		for _, f := range body.StackFrames {
			names = append(names, f.Name)
		}
		return append(names, strconv.Itoa(body.TotalFrames))
	}

	m := &Message{Success: &ok, Body: json.RawMessage(`{"stackFrames":[{"name":"main.worker","instructionPointerReference":"0x90c"},{"name":"startGoroutine","instructionPointerReference":"0xf4a6"},{"name":"???","instructionPointerReference":"0x0"}],"totalFrames":3}`)}
	trimOutermostFrame(m)
	if got := frames(m); !slices.Equal(got, []string{"main.worker", "startGoroutine", "2"}) {
		t.Errorf("trimmed = %v", got)
	}

	// A stack that doesn't end at pc 0 (a page of a longer one) is left alone.
	m = &Message{Success: &ok, Body: json.RawMessage(`{"stackFrames":[{"name":"main.worker","instructionPointerReference":"0x90c"}]}`)}
	trimOutermostFrame(m)
	if got := frames(m); !slices.Equal(got, []string{"main.worker", "0"}) {
		t.Errorf("untouched = %v", got)
	}
}
