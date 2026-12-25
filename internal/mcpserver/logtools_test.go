package mcpserver

import (
	"context"
	"encoding/json"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestRing(t *testing.T) {
	r := newRing()
	ctx := context.Background()
	r.write("one\r\ntwo\nthr")
	got := r.read(ctx, 0, 10, 0, 0)
	if !slices.Equal(got.Lines, []string{"one", "two"}) || got.Next != 2 || got.More {
		t.Fatalf("first read %+v", got)
	}
	// The unfinished line waits for its end.
	if got := r.read(ctx, 2, 10, 0, 0); len(got.Lines) != 0 || got.Next != 2 {
		t.Fatalf("partial line read %+v", got)
	}
	go func() {
		time.Sleep(30 * time.Millisecond)
		r.write("ee\n")
	}()
	start := time.Now()
	if got := r.read(ctx, 2, 10, 2*time.Second, 0); !slices.Equal(got.Lines, []string{"three"}) || time.Since(start) > time.Second {
		t.Fatalf("waited read %+v after %v", got, time.Since(start))
	}
	if got := r.read(ctx, 3, 10, 20*time.Millisecond, 0); len(got.Lines) != 0 || got.Next != 3 {
		t.Fatalf("read with nothing new %+v", got)
	}
	// The last n lines, and paging.
	if got := r.read(ctx, -1, 2, 0, 0); !slices.Equal(got.Lines, []string{"two", "three"}) {
		t.Fatalf("tail %+v", got)
	}
	if got := r.read(ctx, 0, 1, 0, 0); got.Next != 1 || !got.More {
		t.Fatalf("page %+v", got)
	}

	// A reader that falls behind the ring is told what it missed.
	for i := range ringLines + ringLines/10 + 5 {
		r.line(strings.Repeat("x", i%3))
	}
	got = r.read(ctx, 0, 1, 0, 0)
	if got.Dropped < ringLines/10 || got.Next != got.Dropped+1 {
		t.Fatalf("behind the ring %+v", got)
	}
	// Long lines are cut.
	r.line(strings.Repeat("y", maxLineBytes+10))
	if got := r.read(ctx, -1, 1, 0, 0); len(got.Lines[0]) > maxLineBytes+4 {
		t.Fatalf("long line kept whole: %d bytes", len(got.Lines[0]))
	}
}

func TestLogsConsoleAndSigoc(t *testing.T) {
	f := newFake(t, "", true)
	if e := call(t, f.session, "build", nil, nil); e != "" {
		t.Fatal(e)
	}
	var out logsReadOut
	if e := call(t, f.session, "logs_read", map[string]any{"source": "sigoc"}, &out); e != "" {
		t.Fatal(e)
	}
	if len(out.Lines) != 1 || !strings.HasPrefix(out.Lines[0], "$ sigoc build --json") {
		t.Errorf("sigoc log %+v", out)
	}
	if e := call(t, f.session, "debug_start", nil, nil); e != "" {
		t.Fatal(e)
	}
	out = logsReadOut{}
	if e := call(t, f.session, "logs_read", map[string]any{"cursor": 0}, &out); e != "" {
		t.Fatal(e)
	}
	if out.Source != "console" || !slices.Contains(out.Lines, "Debugging firmware.elf with jlink on 127.0.0.1:2331") || !slices.Contains(out.Lines, "Debugger attached: the program is running.") {
		t.Errorf("console %+v", out)
	}
	if e := call(t, f.session, "logs_read", map[string]any{"source": "rtt"}, nil); !strings.Contains(e, "console, serial, sigoc") {
		t.Errorf("unknown source: %q", e)
	}
	if e := call(t, f.session, "logs_read", map[string]any{"cursor": -2}, nil); !strings.Contains(e, "start at 0") {
		t.Errorf("negative cursor: %q", e)
	}
}

func (f *fakeEnv) monitorCalls() [][]string {
	var out [][]string
	for _, c := range f.calls() {
		if len(c.Args) > 0 && c.Args[0] == "monitor" {
			out = append(out, c.Args)
		}
	}
	return out
}

func TestSerialMonitor(t *testing.T) {
	f := newFake(t, "", true)
	var mon serialMonitorOut
	if e := call(t, f.session, "serial_monitor", map[string]any{"port": "/dev/ttyFAKE", "baud": 9600}, &mon); e != "" {
		t.Fatal(e)
	}
	if !mon.Serial.Running || mon.Serial.Port != "/dev/ttyFAKE" || mon.Cursor != 0 {
		t.Errorf("started %+v", mon)
	}
	if c := f.monitorCalls(); len(c) != 1 || !slices.Equal(c[0], []string{"monitor", "--wait", "--port", "/dev/ttyFAKE", "--baud", "9600"}) {
		t.Errorf("monitor ran as %q", c)
	}
	var lines []string
	cursor := 0
	deadline := time.Now().Add(5 * time.Second)
	for !slices.Contains(lines, "partial line") && time.Now().Before(deadline) {
		var out logsReadOut
		if e := call(t, f.session, "logs_read", map[string]any{"source": "serial", "cursor": cursor, "wait_ms": 1000}, &out); e != "" {
			t.Fatal(e)
		}
		lines = append(lines, out.Lines...)
		cursor = out.Next
		if out.Serial == nil || !out.Serial.Running {
			t.Fatalf("serial state %+v", out.Serial)
		}
	}
	want := []string{"[sigoc monitor: opened /dev/ttyFAKE at 115200 baud]", "boot ok", "tick 1", "partial line"}
	for _, w := range want {
		if !slices.Contains(lines, w) {
			t.Errorf("serial lines %q: want %q", lines, w)
		}
	}

	// Flashing closes the port and opens it again.
	var fl flashOut
	if e := call(t, f.session, "flash", nil, &fl); e != "" || !fl.OK {
		t.Fatalf("flash %+v %s", fl, e)
	}
	if c := f.monitorCalls(); len(c) != 2 || !slices.Equal(c[1], c[0]) {
		t.Errorf("monitor runs after flashing: %q", c)
	}
	var out logsReadOut
	_ = call(t, f.session, "logs_read", map[string]any{"source": "serial", "cursor": cursor}, &out)
	if !slices.Contains(out.Lines, "[sigoc: closing the port while the board is programmed]") {
		t.Errorf("after flashing %q", out.Lines)
	}

	if e := call(t, f.session, "serial_monitor", map[string]any{"action": "stop"}, &mon); e != "" || mon.Serial.Running {
		t.Errorf("stopped %+v %s", mon, e)
	}
}

func TestSerialMonitorFails(t *testing.T) {
	f := newFake(t, "nomonitor", true)
	if e := call(t, f.session, "logs_read", map[string]any{"source": "serial"}, nil); !strings.Contains(e, "no USB serial port found") || !strings.Contains(e, "serial_monitor") {
		t.Errorf("no port: %q", e)
	}
	if e := call(t, f.session, "serial_monitor", map[string]any{"port": "--evil"}, nil); !strings.Contains(e, "not a port") {
		t.Errorf("flag as port: %q", e)
	}
}

func TestFlashInSession(t *testing.T) {
	f := newFake(t, "", true)
	cs := f.session
	if e := call(t, cs, "debug_breakpoints", map[string]any{"set": []map[string]any{{"file": "app/main.go", "line": 12}}}, nil); e != "" {
		t.Fatal(e)
	}
	if e := call(t, cs, "debug_start", map[string]any{"target": "target.yaml"}, nil); e != "" {
		t.Fatal(e)
	}
	if e := call(t, cs, "test", map[string]any{"on_hardware": true}, nil); !strings.Contains(e, "debug_stop") {
		t.Errorf("test on hardware during a session: %q", e)
	}
	var out flashOut
	if e := call(t, cs, "flash", map[string]any{"target": "target.yaml"}, &out); e != "" {
		t.Fatal(e)
	}
	if !out.OK || out.Session == nil || out.Session.ID != 1 || out.Session.Restarts != 1 || out.SessionError != "" {
		t.Fatalf("flash in a session: %+v", out)
	}
	// The order: the first session, the flash, the session again.
	var order []string
	for _, c := range f.calls() {
		switch {
		case c.DAP == "launch" || c.DAP == "attach" || c.DAP == "disconnect" || c.DAP == "sigo/reset":
			order = append(order, c.DAP)
		case len(c.Args) > 0 && c.Args[0] == "flash":
			order = append(order, "flash")
		}
	}
	if !slices.Equal(order, []string{"launch", "disconnect", "flash", "attach", "sigo/reset"}) {
		t.Errorf("order %q", order)
	}
	attach := f.dapRequests("attach")
	var a struct {
		Args        []string `json:"args"`
		StopOnEntry bool     `json:"stopOnEntry"`
	}
	_ = json.Unmarshal(attach[0], &a)
	// It debugs the image just flashed, without building it again.
	if !slices.Equal(a.Args, []string{"--flash=false", "--image", "/p/firmware.elf", "target.yaml"}) || !a.StopOnEntry {
		t.Errorf("attach %+v", a)
	}
	// The breakpoint went to both sessions.
	if n := len(f.dapRequests("setBreakpoints")); n < 2 {
		t.Errorf("setBreakpoints sent %d times", n)
	}
}

func TestFlashInQEMUSession(t *testing.T) {
	f := newFake(t, "qemu", true)
	if e := call(t, f.session, "debug_start", nil, nil); e != "" {
		t.Fatal(e)
	}
	var out flashOut
	if e := call(t, f.session, "flash", nil, &out); e != "" {
		t.Fatal(e)
	}
	if !out.OK || out.Session == nil || out.Session.ID != 1 || out.Session.Restarts != 1 {
		t.Fatalf("flash in a QEMU session: %+v", out)
	}
	for _, c := range f.calls() {
		if len(c.Args) > 0 && c.Args[0] == "flash" {
			t.Errorf("flash ran under QEMU: %q", c.Args)
		}
	}
	if l := f.dapRequests("launch"); len(l) != 2 {
		t.Errorf("%d launches: want the session launched again", len(l))
	}
}

func TestFlashFailureInSession(t *testing.T) {
	// A flash that fails leaves the session ended and says so.
	f2 := newFake(t, "fail", true)
	if e := call(t, f2.session, "debug_start", nil, nil); e != "" {
		t.Fatal(e)
	}
	var out flashOut
	if e := call(t, f2.session, "flash", nil, &out); e != "" {
		t.Fatal(e)
	}
	if out.OK || out.Session != nil || !strings.Contains(out.SessionError, "debug_start") {
		t.Errorf("failed flash in a session: %+v", out)
	}
	var st debugStateOut
	_ = call(t, f2.session, "debug_state", nil, &st)
	if st.Session.State != stateEnded {
		t.Errorf("after a failed flash: %+v", st.Session)
	}
}

// A session that attached to what ran (the IDE's Attach: --last-image) is
// restarted by a flash on what was just programmed, not on that image.
func TestFlashInAttachedSession(t *testing.T) {
	f := newFake(t, "", true)
	cs := f.session
	if e := call(t, cs, "debug_start", map[string]any{"target": "target.yaml", "flash": false}, nil); e != "" {
		t.Fatal(e)
	}
	sess := f.server.mgr.Get(1)
	sess.mu.Lock()
	sess.launch.Args = append([]string{"--last-image"}, sess.launch.Args...)
	sess.mu.Unlock()
	var out flashOut
	if e := call(t, cs, "flash", map[string]any{"target": "target.yaml"}, &out); e != "" || !out.OK || out.SessionError != "" {
		t.Fatalf("flash: %q %+v", e, out)
	}
	attach := f.dapRequests("attach")
	var a struct {
		Args []string `json:"args"`
	}
	_ = json.Unmarshal(attach[len(attach)-1], &a)
	if slices.Contains(a.Args, "--last-image") {
		t.Errorf("restarted with %q", a.Args)
	}
}

// build: false programs what the last build wrote; output names the file.
func TestFlashWithoutBuilding(t *testing.T) {
	f := newFake(t, "", true)
	cs := f.session
	if e := call(t, cs, "flash", map[string]any{"target": "target.yaml", "build": false}, nil); !strings.Contains(e, "build first") {
		t.Errorf("build: false before any build: %q", e)
	}
	var out OpResult
	if e := call(t, cs, "build", map[string]any{"target": "target.yaml", "output": "builds/v1.elf"}, &out); e != "" || !out.OK {
		t.Fatalf("build: %q %+v", e, out)
	}
	last := f.calls()[len(f.calls())-1]
	want := filepath.Join(f.root, "builds", "v1.elf")
	if i := slices.Index(last.Args, "--output"); i < 0 || i+1 >= len(last.Args) || last.Args[i+1] != want {
		t.Errorf("build ran as %q", last.Args)
	}
	if e := call(t, cs, "build", map[string]any{"output": "../outside.elf"}, nil); !strings.Contains(e, "outside the project") {
		t.Errorf("output outside the project: %q", e)
	}
	// build: false programs builds/v1.elf.
	if e := call(t, cs, "flash", map[string]any{"target": "target.yaml", "build": false}, &out); e != "" || !out.OK {
		t.Fatalf("flash without building: %q %+v", e, out)
	}
	last = f.calls()[len(f.calls())-1]
	if i := slices.Index(last.Args, "--image"); i < 0 || i+1 >= len(last.Args) || last.Args[i+1] != want {
		t.Errorf("flash ran as %q", last.Args)
	}
}
