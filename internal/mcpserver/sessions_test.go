package mcpserver

import (
	"context"
	"encoding/json"
	"io"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/dap"
)

// Two sessions (two boards): a breakpoint without a session goes to both,
// one with a session to that one only, and each reports where it landed.
func TestSessionsBreakpointScopes(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	a := m.AddClient("agent", nil)
	s1, log1, _ := newCoreSession(t, m, "")
	s2, log2, _ := newCoreSession(t, m, "")
	if s1.ID != 1 || s2.ID != 2 {
		t.Fatalf("ids %d %d", s1.ID, s2.ID)
	}
	startCore(t, s1, a, true)
	startCore(t, s2, a, true)
	if err := a.SetBreakpoints(ctx, []Breakpoint{
		{File: "/p/main.go", Line: 5},
		{File: "/p/main.go", Line: 7, Session: 2},
	}, nil, false, nil); err != nil {
		t.Fatal(err)
	}
	if l1, l2 := log1.lines("/p/main.go"), log2.lines("/p/main.go"); !slices.Equal(l1, []int{5}) || !slices.Equal(l2, []int{5, 7}) {
		t.Fatalf("session 1 got %v, session 2 got %v", l1, l2)
	}
	bps, _ := a.Breakpoints()
	if len(bps) != 2 || len(bps[0].Placements) != 2 || !bps[0].Verified || bps[1].Session != 2 || !bps[1].Verified || bps[1].Placements != nil {
		t.Fatalf("breakpoints %+v", bps)
	}
	// Session 2's own breakpoint changes only session 2's GDB.
	n1 := log1.count("setBreakpoints")
	if err := a.SetBreakpoints(ctx, []Breakpoint{{File: "/p/main.go", Line: 9, Session: 2}}, nil, false, nil); err != nil {
		t.Fatal(err)
	}
	if log1.count("setBreakpoints") != n1 || !slices.Equal(log2.lines("/p/main.go"), []int{5, 7, 9}) {
		t.Errorf("a session 2 breakpoint: session 1 asked %d more times, session 2 has %v", log1.count("setBreakpoints")-n1, log2.lines("/p/main.go"))
	}
	// Clearing a line without a session clears it everywhere.
	if err := a.SetBreakpoints(ctx, nil, []Breakpoint{{File: "/p/main.go", Line: 5}, {File: "/p/main.go", Line: 7}}, false, nil); err != nil {
		t.Fatal(err)
	}
	if l1, l2 := log1.lines("/p/main.go"), log2.lines("/p/main.go"); len(l1) != 0 || !slices.Equal(l2, []int{9}) {
		t.Errorf("after clearing: session 1 %v, session 2 %v", l1, l2)
	}
	// A session's end leaves its breakpoints pending.
	if err := s2.Stop(ctx, a, false); err != nil {
		t.Fatal(err)
	}
	if bps, _ := a.Breakpoints(); len(bps) != 1 || bps[0].Verified || !strings.Contains(bps[0].Message, "session 2") {
		t.Errorf("after session 2 ended: %+v", bps)
	}
}

// With several sessions open, naming none is an error that lists them.
func TestSessionsPick(t *testing.T) {
	m := newManager()
	a := m.AddClient("agent", nil)
	if _, err := m.Pick(0); err != errNoSession {
		t.Errorf("no session: %v", err)
	}
	s1, _, _ := newCoreSession(t, m, "")
	startCore(t, s1, a, false)
	if s, err := m.Pick(0); err != nil || s != s1 {
		t.Errorf("one session: %v %v", s, err)
	}
	s2, _, _ := newCoreSession(t, m, "")
	if err := s2.start(context.Background(), a, launchConfig{Command: "launch", Args: []string{"--probe", "ABC123", "/p/rx/target.yaml"}}); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Pick(0); err == nil || !strings.Contains(err.Error(), "several") || !strings.Contains(err.Error(), "session 2 (p/rx/target.yaml, probe ABC123)") {
		t.Errorf("two sessions: %v", err)
	}
	if s, err := m.Pick(2); err != nil || s != s2 {
		t.Errorf("session 2: %v %v", s, err)
	}
	if _, err := m.Pick(5); err == nil {
		t.Error("session 5 found")
	}
	if s, err := m.joinable("abc123", false); err != nil || s != s2 {
		t.Errorf("joining by probe: %v %v", s, err)
	}
	if _, err := m.joinable("ABC123", true); err == nil {
		t.Error("a new session on a held probe was allowed")
	}
	if s, err := m.joinable("OTHER", false); err != nil || s != nil {
		t.Errorf("another probe: %v %v", s, err)
	}
	if _, err := m.joinable("", false); err == nil {
		t.Error("no probe among several joined one")
	}
}

// Coordinated run control: both targets resume; one stops at a
// breakpoint, and with halt_others_on_stop the other is paused then;
// without it, it's paused at the timeout.
func TestSessionsContinueGroup(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	a := m.AddClient("agent", nil)
	s1, _, _ := newCoreSession(t, m, "")
	s2, _, _ := newCoreSession(t, m, "")
	startCore(t, s1, a, true)
	startCore(t, s2, a, true)
	if err := a.SetBreakpoints(ctx, []Breakpoint{{File: "/p/main.go", Line: 5, Session: 1}}, nil, false, nil); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	infos, first := continueGroup(ctx, a, []*Session{s1, s2}, 5*time.Second, true)
	if time.Since(start) > 3*time.Second {
		t.Errorf("halt_others took %v", time.Since(start))
	}
	if first != 0 || infos[0].Reason != "breakpoint" || infos[1].State != stateStopped || infos[1].Reason != "halted" || !strings.Contains(infos[1].Description, "session 1") {
		t.Fatalf("halt others: first %d %+v", first, infos)
	}
	if infos[0].Controller != "" || infos[1].Controller != "" {
		t.Errorf("controllers left: %+v", infos)
	}
	// No more breakpoints ahead: both time out and are paused.
	infos, _ = continueGroup(ctx, a, []*Session{s1, s2}, 200*time.Millisecond, false)
	for _, info := range infos {
		if info.State != stateStopped || info.Reason != "timeout" {
			t.Errorf("timeout: %+v", info)
		}
	}
	// Pausing running targets together.
	for _, s := range []*Session{s1, s2} {
		s.opMu.Lock()
		_, err := s.resume(ctx, a, "continue", nil)
		s.opMu.Unlock()
		if err != nil {
			t.Fatal(err)
		}
	}
	infos = pauseGroup(ctx, a, []*Session{s1, s2})
	for _, info := range infos {
		if info.State != stateStopped || info.Reason != "pause" || info.Error != "" {
			t.Errorf("pause: %+v", info)
		}
	}
	// A failure on one session is reported on it; the others still run.
	if err := s2.Stop(ctx, a, false); err != nil {
		t.Fatal(err)
	}
	infos, _ = continueGroup(ctx, a, []*Session{s1, s2}, 200*time.Millisecond, false)
	if infos[0].Reason != "timeout" || infos[1].Error == "" {
		t.Errorf("with session 2 ended: %+v", infos)
	}
}

// Console lines are tagged by session once several sessions wrote; a read
// can take one session's.
func TestRingSessions(t *testing.T) {
	ctx := context.Background()
	r := newRing()
	r.sessionLine(1, "one a")
	if got := r.read(ctx, 0, 10, 0, 0); got.Sessions != nil {
		t.Errorf("one session tagged: %+v", got)
	}
	r.sessionLine(2, "two a")
	r.sessionLine(1, "one b")
	r.line("untagged")
	got := r.read(ctx, 0, 10, 0, 0)
	if !slices.Equal(got.Lines, []string{"one a", "two a", "one b", "untagged"}) || !slices.Equal(got.Sessions, []int{1, 2, 1, 0}) {
		t.Errorf("merged: %+v", got)
	}
	got = r.read(ctx, 0, 1, 0, 1)
	if !slices.Equal(got.Lines, []string{"one a"}) || got.Next != 1 || !got.More || got.Sessions != nil {
		t.Errorf("session 1, first: %+v", got)
	}
	got = r.read(ctx, got.Next, 10, 0, 1)
	if !slices.Equal(got.Lines, []string{"one b"}) || got.Next != 4 || got.More {
		t.Errorf("session 1, rest: %+v", got)
	}
	if got := r.read(ctx, -1, 1, 0, 2); !slices.Equal(got.Lines, []string{"two a"}) {
		t.Errorf("session 2's last: %+v", got)
	}
	// A wait for session 2 isn't woken by session 1.
	go func() {
		time.Sleep(20 * time.Millisecond)
		r.sessionLine(1, "one c")
		time.Sleep(20 * time.Millisecond)
		r.sessionLine(2, "two b")
	}()
	if got := r.read(ctx, 4, 10, 2*time.Second, 2); !slices.Equal(got.Lines, []string{"two b"}) {
		t.Errorf("waiting for session 2: %+v", got)
	}
}

// Two boards through the tools: debug_start per probe, the tools needing
// session with both open, session-scoped breakpoints, a coordinated
// continue, and flash restarting only the board it programs.
func TestSessionsTools(t *testing.T) {
	f := newFake(t, "", true)
	cs := f.session

	var tx, rx debugStartOut
	if e := call(t, cs, "debug_start", map[string]any{"probe": "TX1", "flash": false}, &tx); e != "" {
		t.Fatal(e)
	}
	if e := call(t, cs, "debug_start", map[string]any{"probe": "RX2", "flash": false}, &rx); e != "" {
		t.Fatal(e)
	}
	if tx.Session.ID != 1 || rx.Session.ID != 2 || rx.Joined || tx.Session.Probe != "TX1" || rx.Session.Probe != "RX2" {
		t.Fatalf("started %+v and %+v", tx.Session, rx.Session)
	}
	// The same probe joins its session.
	var again debugStartOut
	if e := call(t, cs, "debug_start", map[string]any{"probe": "rx2"}, &again); e != "" || !again.Joined || again.Session.ID != 2 {
		t.Errorf("start on RX2 again: %q %+v", e, again)
	}
	if e := call(t, cs, "debug_start", map[string]any{"probe": "RX2", "new_session": true}, nil); !strings.Contains(e, "holds probe RX2") {
		t.Errorf("a new session on RX2: %q", e)
	}
	if e := call(t, cs, "debug_start", map[string]any{}, nil); !strings.Contains(e, "several debug sessions") {
		t.Errorf("start without a probe: %q", e)
	}

	var list debugSessionsOut
	if e := call(t, cs, "debug_sessions", nil, &list); e != "" || len(list.Sessions) != 2 || list.Sessions[1].Probe != "RX2" {
		t.Fatalf("debug_sessions: %q %+v", e, list)
	}
	if e := call(t, cs, "debug_state", nil, nil); !strings.Contains(e, "several debug sessions are open") || !strings.Contains(e, "probe RX2)") {
		t.Errorf("debug_state without session: %q", e)
	}
	var st debugStateOut
	if e := call(t, cs, "debug_state", map[string]any{"session": 2}, &st); e != "" || st.Session.ID != 2 {
		t.Errorf("debug_state session 2: %q %+v", e, st.Session)
	}

	// A breakpoint for the receiver only; both run, the receiver stops,
	// the sender is halted with it.
	var bps debugBreakpointsOut
	if e := call(t, cs, "debug_breakpoints", map[string]any{"set": []map[string]any{{"file": "main.go", "line": 12, "session": 2}}}, &bps); e != "" {
		t.Fatal(e)
	}
	if len(bps.Breakpoints) != 1 || bps.Breakpoints[0].Session != 2 || !bps.Breakpoints[0].Verified || len(bps.Sessions) != 2 {
		t.Fatalf("breakpoints %+v", bps)
	}
	var run runOut
	if e := call(t, cs, "debug_continue", map[string]any{"all": true, "halt_others_on_stop": true, "timeout_ms": 5000}, &run); e != "" {
		t.Fatal(e)
	}
	if run.Session.ID != 2 || run.Session.Reason != "breakpoint" || len(run.Sessions) != 2 || run.Sessions[0].Reason != "halted" {
		t.Fatalf("continue all: %+v", run)
	}
	if e := call(t, cs, "debug_continue", map[string]any{"session": 1, "sessions": []int{2}}, nil); !strings.Contains(e, "not both") {
		t.Errorf("session and sessions: %q", e)
	}

	// Flash names its board: only that session restarts.
	if e := call(t, cs, "flash", map[string]any{}, nil); !strings.Contains(e, "several debug sessions") {
		t.Errorf("flash without a session: %q", e)
	}
	var fl flashOut
	if e := call(t, cs, "flash", map[string]any{"probe": "RX2"}, &fl); e != "" || !fl.OK || fl.Session == nil || fl.Session.ID != 2 || fl.Session.Restarts != 1 {
		t.Fatalf("flash RX2: %q %+v", e, fl)
	}
	if e := call(t, cs, "debug_state", map[string]any{"session": 1}, &st); e != "" || st.Session.Restarts != 0 || st.Session.State != stateStopped {
		t.Errorf("session 1 after flashing RX2: %q %+v", e, st.Session)
	}

	var stop sessionOut
	if e := call(t, cs, "debug_stop", map[string]any{"session": 1}, &stop); e != "" || stop.Session.State != stateEnded {
		t.Errorf("stop session 1: %q %+v", e, stop)
	}
	// One left: session may be omitted again.
	if e := call(t, cs, "debug_state", nil, &st); e != "" || st.Session.ID != 2 {
		t.Errorf("debug_state with one left: %q %+v", e, st.Session)
	}
}

// The IDE hears only its own session's adapter events and run events, and
// sees others' breakpoints only where they apply to its session.
func TestIDEFrontSessionFilter(t *testing.T) {
	m := newManager()
	ide := m.addClient(&Client{Name: "ide", ide: true})
	agent := m.addClient(&Client{Name: "agent"})
	f := &ideFront{srv: &Server{mgr: m}, c: ide, sessID: 1, inSession: true, out: newOutQueue(io.Discard),
		own: map[*Breakpoint]bpSent{}, foreign: map[string]bpSent{}}
	pushed := func() int {
		f.out.mu.Lock()
		defer f.out.mu.Unlock()
		return f.out.seq
	}
	s1, s2 := &Session{ID: 1}, &Session{ID: 2}
	f.onRaw(s2, &dap.Message{Type: "event", Event: "stopped", Body: json.RawMessage(`{"reason":"pause"}`)})
	f.onRaw(s2, &dap.Message{Type: "event", Event: "output", Body: json.RawMessage(`{"output":"x"}`)})
	if n := pushed(); n != 0 {
		t.Errorf("session 2's events reached the IDE: %d", n)
	}
	f.onRaw(s1, &dap.Message{Type: "event", Event: "stopped", Body: json.RawMessage(`{"reason":"pause"}`)})
	if n := pushed(); n != 1 {
		t.Errorf("session 1's event: %d pushed", n)
	}
	f.onEvent(Event{Kind: "invalidated", Actor: "agent", Info: SessionInfo{ID: 2}})
	if n := pushed(); n != 1 {
		t.Errorf("session 2's run event reached the IDE: %d", n)
	}
	f.onEvent(Event{Kind: "invalidated", Actor: "agent", Info: SessionInfo{ID: 1}})
	if n := pushed(); n != 2 {
		t.Errorf("session 1's run event: %d pushed", n)
	}

	everywhere := &Breakpoint{File: "/p/main.go", Line: 10}
	onTwo := &Breakpoint{File: "/p/main.go", Line: 20, Session: 2}
	agent.sources = map[string][]*Breakpoint{"/p/main.go": {everywhere, onTwo}}
	f.diffBreakpoints()
	f.mu.Lock()
	_, a := f.foreign["agent|"+everywhere.key()]
	_, b := f.foreign["agent|"+onTwo.key()]
	f.mu.Unlock()
	if !a || b {
		t.Errorf("foreign breakpoints shown: everywhere %v, session 2's %v", a, b)
	}
}

// Control changes reach the clients as "control" events: the user's step
// takes control, handing it back (or continuing) releases it, and an
// agent's call holds it only while it runs.
func TestControlEvents(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	var log eventLog
	var mu sync.Mutex
	var controllers []string
	watch := m.AddClient("watcher", func(e Event) {
		log.add(e)
		if e.Kind == "control" {
			mu.Lock()
			controllers = append(controllers, e.Info.Controller)
			mu.Unlock()
		}
	})
	_ = watch
	a := m.AddClient("agent", nil)
	ide := m.addClient(&Client{Name: "ide", ide: true})
	s, _, _ := newCoreSession(t, m, "")
	ide.scope = s.ID
	startCore(t, s, ide, true)
	if _, err := s.Step(ctx, ide, "over", 1, time.Second); err != nil {
		t.Fatal(err)
	}
	s.releaseIDE()
	s.releaseIDE() // no change: no event
	if _, err := s.Continue(ctx, a, 200*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	got := slices.Clone(controllers)
	mu.Unlock()
	if !slices.Equal(got, []string{"ide", "", "agent", ""}) {
		t.Errorf("controllers %q", got)
	}
}
