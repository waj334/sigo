package mcpserver

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// dapRequests returns the fake adapter's requests named command.
func (f *fakeEnv) dapRequests(command string) []json.RawMessage {
	var out []json.RawMessage
	for _, c := range f.calls() {
		if c.DAP == command {
			out = append(out, c.DAPArgs)
		}
	}
	return out
}

func TestDebugFlow(t *testing.T) {
	f := newFake(t, "", true)
	cs := f.session

	var bps debugBreakpointsOut
	if e := call(t, cs, "debug_breakpoints", map[string]any{"set": []map[string]any{{"file": "app/main.go", "line": 12}}}, &bps); e != "" {
		t.Fatal(e)
	}
	if len(bps.Breakpoints) != 1 || bps.Breakpoints[0].Verified || bps.Session.State != stateNone {
		t.Fatalf("before a session: %+v", bps)
	}

	var start debugStartOut
	if e := call(t, cs, "debug_start", map[string]any{"dir": "app", "target": "target.yaml", "core": "cm7"}, &start); e != "" {
		t.Fatal(e)
	}
	if start.Session.State != stateRunning || start.Session.ID != 1 || !slices.Contains(start.Console, "Debugger attached: the program is running.") {
		t.Errorf("started: %+v", start)
	}
	c := f.lastCall()
	if real, _ := filepath.EvalSymlinks(filepath.Join(f.root, "app")); !slices.Equal(c.Args, []string{"dap"}) || c.Dir != real {
		t.Errorf("adapter ran as %q in %s", c.Args, c.Dir)
	}
	launches := f.dapRequests("launch")
	if len(launches) != 1 {
		t.Fatalf("launch requests %v", launches)
	}
	var launch struct {
		Args []string `json:"args"`
		Cwd  string   `json:"cwd"`
	}
	_ = json.Unmarshal(launches[0], &launch)
	if !slices.Equal(launch.Args, []string{"--core", "cm7", "target.yaml"}) || launch.Cwd != c.Dir {
		t.Errorf("launch %+v", launch)
	}

	var st sessionOut
	if e := call(t, cs, "debug_continue", map[string]any{"timeout_ms": 2000}, &st); e != "" {
		t.Fatal(e)
	}
	if st.Session.Reason != "breakpoint" || st.Session.Location == nil || st.Session.Location.Line != 12 {
		t.Fatalf("after continue: %+v", st.Session)
	}
	if e := call(t, cs, "debug_step", map[string]any{"count": 2}, &st); e != "" {
		t.Fatal(e)
	}
	if st.Session.Reason != "step" || st.Session.Location.Line != 14 {
		t.Errorf("after 2 steps: %+v", st.Session)
	}

	var state debugStateOut
	if e := call(t, cs, "debug_state", map[string]any{"frames": 2}, &state); e != "" {
		t.Fatal(e)
	}
	if len(state.Stack) != 2 || !state.Truncated || state.Stack[1].Function != "main.main" {
		t.Errorf("state %+v", state)
	}

	if e := call(t, cs, "target_reset", nil, &st); e != "" {
		t.Fatal(e)
	}
	if st.Session.Reason != "entry" || st.Session.Location.Line != 1 {
		t.Errorf("after reset: %+v", st.Session)
	}

	// wait: false answers while the target runs; debug_state waits for
	// the stop without pausing it.
	if e := call(t, cs, "debug_continue", map[string]any{"wait": false}, &st); e != "" || st.Session.State != stateRunning {
		t.Fatalf("continue without waiting: %q %+v", e, st.Session)
	}
	state = debugStateOut{}
	if e := call(t, cs, "debug_state", map[string]any{"wait_ms": 2000}, &state); e != "" || state.Session.Reason != "breakpoint" || state.Session.Location == nil || state.Session.Location.Line != 12 {
		t.Fatalf("waiting for the stop: %q %+v", e, state.Session)
	}

	// Breakpoints set during the session go to GDB at once.
	if e := call(t, cs, "debug_breakpoints", map[string]any{
		"set": []map[string]any{{"function": "main.loop"}}, "exceptions": []string{"panic"},
	}, &bps); e != "" {
		t.Fatal(e)
	}
	if len(bps.Breakpoints) != 2 || !bps.Breakpoints[1].Verified || !slices.Equal(bps.Exceptions, []string{"panic"}) {
		t.Errorf("breakpoints %+v", bps)
	}

	if e := call(t, cs, "debug_stop", nil, &st); e != "" {
		t.Fatal(e)
	}
	if st.Session.State != stateEnded || st.Session.Reason != "stopped by agent" {
		t.Errorf("after stop: %+v", st.Session)
	}
	if e := call(t, cs, "debug_state", nil, &state); e != "" || state.Session.State != stateEnded {
		t.Errorf("state after the end: %+v %s", state, e)
	}
	if e := call(t, cs, "debug_continue", nil, nil); !strings.Contains(e, "no debug session") {
		t.Errorf("continue without a session: %q", e)
	}
	// A new session on the same board: the ended one names it.
	if e := call(t, cs, "debug_start", map[string]any{"dir": "app", "target": "target.yaml", "core": "cm7"}, &start); e != "" {
		t.Fatal(e)
	}
	if e := call(t, cs, "debug_continue", map[string]any{"session": 1}, nil); !strings.Contains(e, "has ended") || !strings.Contains(e, fmt.Sprintf("use session %d", start.Session.ID)) {
		t.Errorf("continue on the ended session: %q", e)
	}
	state = debugStateOut{}
	if e := call(t, cs, "debug_state", map[string]any{"session": 1}, &state); e != "" || state.Session.ReplacedBy != start.Session.ID {
		t.Errorf("state of the ended session: %+v %s", state.Session, e)
	}
}

func TestDebugStartFlashGate(t *testing.T) {
	f := newFake(t, "", false)
	if e := call(t, f.session, "debug_start", nil, nil); !strings.Contains(e, "disabled") || !strings.Contains(e, "flash: false") {
		t.Errorf("debug_start with flashing disabled: %q", e)
	}
	var start debugStartOut
	if e := call(t, f.session, "debug_start", map[string]any{"flash": false, "stop_on_entry": true}, &start); e != "" {
		t.Fatal(e)
	}
	if start.Session.State != stateStopped || start.Session.Reason != "entry" {
		t.Errorf("attached: %+v", start.Session)
	}
	attach := f.dapRequests("attach")
	if len(attach) != 1 || !strings.Contains(string(attach[0]), `"--flash=false"`) || len(f.dapRequests("launch")) != 0 {
		t.Errorf("attach requests %s", attach)
	}
	// A second start joins the open session, without starting another.
	var again debugStartOut
	if e := call(t, f.session, "debug_start", map[string]any{"flash": false}, &again); e != "" || !again.Joined || again.Session.ID != start.Session.ID {
		t.Errorf("a second start: %q %+v", e, again)
	}
	if n := len(f.dapRequests("attach")); n != 1 {
		t.Errorf("%d attach requests after joining", n)
	}
}

func TestDebugStartFailure(t *testing.T) {
	f := newFake(t, "launchfail", true)
	e := call(t, f.session, "debug_start", nil, nil)
	if !strings.Contains(e, "build failed") || !strings.Contains(e, "undefined: x") {
		t.Errorf("failed start: %q, want the error and the console", e)
	}
	var state debugStateOut
	call(t, f.session, "debug_state", nil, &state)
	if state.Session.State != stateEnded || !strings.HasPrefix(state.Session.Reason, "failed to start: ") {
		t.Errorf("after a failed start: %+v", state.Session)
	}
	// A new session can start after a failed one.
	if e := call(t, f.session, "debug_start", nil, nil); !strings.Contains(e, "build failed") {
		t.Errorf("second start: %q", e)
	}
}

func TestDebugArgumentChecks(t *testing.T) {
	f := newFake(t, "", true)
	for _, c := range []struct {
		args map[string]any
		want string
	}{
		{map[string]any{"set": []map[string]any{{"file": "../x.go", "line": 1}}}, "outside the project"},
		{map[string]any{"set": []map[string]any{{"file": "a.go", "line": 1, "function": "main.f"}}}, "one of"},
		{map[string]any{"set": []map[string]any{{"file": "a.go"}}}, "needs file and a line"},
		{map[string]any{"set": []map[string]any{{"file": "notes.txt", "line": 3}}}, "not a Go or assembly"},
		{map[string]any{"set": []map[string]any{{"function": "main.f", "log_message": "x"}}}, "source breakpoints only"},
		{map[string]any{"exceptions": []string{"segfault"}}, "want panic or hardfault"},
	} {
		if e := call(t, f.session, "debug_breakpoints", c.args, nil); !strings.Contains(e, c.want) {
			t.Errorf("%v: %q, want %q", c.args, e, c.want)
		}
	}
	for _, args := range []map[string]any{
		{"probe": "--ex=shell rm -rf /"},
		{"image": "../../fw.elf"},
		{"target": "/etc/target.yaml"},
	} {
		if e := call(t, f.session, "debug_start", args, nil); e == "" {
			t.Errorf("debug_start %v accepted", args)
		}
	}
	if len(f.calls()) != 0 {
		t.Error("sigoc ran for refused calls")
	}
}

func TestImageMismatchWarning(t *testing.T) {
	f := newFake(t, "mismatch", true)
	var start debugStartOut
	if e := call(t, f.session, "debug_start", map[string]any{"flash": false}, &start); e != "" {
		t.Fatal(e)
	}
	if !strings.HasPrefix(start.Session.Warning, "the target isn't running firmware.elf") {
		t.Errorf("warning %q", start.Session.Warning)
	}
	g := newFake(t, "", true)
	start = debugStartOut{}
	_ = call(t, g.session, "debug_start", nil, &start)
	if start.Session.Warning != "" {
		t.Errorf("warning without a mismatch: %q", start.Session.Warning)
	}
}
