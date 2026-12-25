package mcpserver

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// adapterLog records what the fake adapter was asked.
type adapterLog struct {
	mu       sync.Mutex
	commands []string
	// sources is the last setBreakpoints line list per file.
	sources    map[string][]int
	functions  []string
	exceptions []string
	launch     map[string]any
}

func (l *adapterLog) record(command string, args json.RawMessage) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.commands = append(l.commands, command)
	switch command {
	case "setBreakpoints":
		var a struct {
			Source struct {
				Path string `json:"path"`
			} `json:"source"`
			Breakpoints []struct {
				Line int `json:"line"`
			} `json:"breakpoints"`
		}
		_ = json.Unmarshal(args, &a)
		lines := []int{}
		for _, b := range a.Breakpoints {
			lines = append(lines, b.Line)
		}
		if l.sources == nil {
			l.sources = map[string][]int{}
		}
		l.sources[a.Source.Path] = lines
	case "setFunctionBreakpoints":
		var a struct {
			Breakpoints []struct {
				Name string `json:"name"`
			} `json:"breakpoints"`
		}
		_ = json.Unmarshal(args, &a)
		l.functions = nil
		for _, b := range a.Breakpoints {
			l.functions = append(l.functions, b.Name)
		}
	case "setExceptionBreakpoints":
		var a struct {
			Filters []string `json:"filters"`
		}
		_ = json.Unmarshal(args, &a)
		l.exceptions = a.Filters
	case "launch", "attach":
		_ = json.Unmarshal(args, &l.launch)
	}
}

func (l *adapterLog) lines(file string) []int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.sources[file])
}

func (l *adapterLog) count(command string) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	n := 0
	for _, c := range l.commands {
		if c == command {
			n++
		}
	}
	return n
}

// eventLog records a client's events.
type eventLog struct {
	mu     sync.Mutex
	events []Event
}

func (e *eventLog) add(ev Event) {
	e.mu.Lock()
	e.events = append(e.events, ev)
	e.mu.Unlock()
}

func (e *eventLog) kinds() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	var k []string
	for _, ev := range e.events {
		k = append(k, ev.Kind)
	}
	return k
}

// newCoreSession starts a session on m against a fake adapter over pipes.
func newCoreSession(t *testing.T, m *Manager, mode string) (*Session, *adapterLog, func()) {
	t.Helper()
	log := &adapterLog{}
	toAdapterR, toAdapterW := io.Pipe()
	fromAdapterR, fromAdapterW := io.Pipe()
	go func() {
		serveFakeDAP(toAdapterR, fromAdapterW, mode, log.record)
		fromAdapterW.Close()
	}()
	s := newSession(m, fromAdapterR, toAdapterW, nil, "/p", nil)
	crash := func() { fromAdapterW.Close(); toAdapterR.Close() }
	t.Cleanup(func() { toAdapterW.Close(); crash() })
	return s, log, crash
}

func startCore(t *testing.T, s *Session, c *Client, stopOnEntry bool) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := s.start(ctx, c, launchConfig{Command: "launch", Args: []string{"target.yaml"}, StopOnEntry: stopOnEntry}); err != nil {
		t.Fatal(err)
	}
	if stopOnEntry && !s.waitStop(ctx, 0, 2*time.Second) {
		t.Fatal("no entry stop")
	}
}

func TestCoreBreakpointsUnion(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	a := m.AddClient("agent", nil)
	b := m.AddClient("ide", nil)

	// Set before the session: placed at launch.
	if err := a.SetBreakpoints(ctx, []Breakpoint{{File: "/p/main.go", Line: 10}}, nil, false, nil); err != nil {
		t.Fatal(err)
	}
	if got, _ := a.Breakpoints(); len(got) != 1 || got[0].Verified || got[0].Message != pendingMessage {
		t.Fatalf("before a session: %+v", got)
	}
	s, log, _ := newCoreSession(t, m, "")
	startCore(t, s, a, true)
	if got := log.lines("/p/main.go"); !slices.Equal(got, []int{10}) {
		t.Fatalf("at launch GDB has %v, want [10]", got)
	}
	if got, exc := a.Breakpoints(); !got[0].Verified || !slices.Equal(exc, defaultExceptions) {
		t.Errorf("after launch: %+v %v", got, exc)
	}

	// The other client's breakpoints join them; an identical one is sent once.
	if err := b.SetBreakpoints(ctx, []Breakpoint{{File: "/p/main.go", Line: 20}, {File: "/p/main.go", Line: 10}}, nil, false, nil); err != nil {
		t.Fatal(err)
	}
	if got := log.lines("/p/main.go"); !slices.Equal(got, []int{10, 20}) {
		t.Errorf("GDB has %v, want [10 20]", got)
	}
	// A clearing its line 10 leaves B's.
	if err := a.SetBreakpoints(ctx, nil, []Breakpoint{{File: "/p/main.go", Line: 10}}, false, nil); err != nil {
		t.Fatal(err)
	}
	if got := log.lines("/p/main.go"); !slices.Equal(got, []int{20, 10}) {
		t.Errorf("after A clears 10, GDB has %v, want B's [20 10]", got)
	}
	if got, _ := a.Breakpoints(); len(got) != 0 {
		t.Errorf("A still has %+v", got)
	}
	// B clearing everything empties the file.
	if err := b.SetBreakpoints(ctx, nil, nil, true, nil); err != nil {
		t.Fatal(err)
	}
	if got := log.lines("/p/main.go"); len(got) != 0 {
		t.Errorf("after clear_all GDB has %v", got)
	}

	// Exception filters are the union too; [] turns a client's off.
	if err := a.SetBreakpoints(ctx, nil, nil, false, []string{}); err != nil {
		t.Fatal(err)
	}
	log.mu.Lock()
	exc := slices.Clone(log.exceptions)
	log.mu.Unlock()
	if !slices.Equal(exc, []string{"hardfault", "panic"}) {
		t.Errorf("exceptions %v: B still has the defaults", exc)
	}

	// A breakpoint GDB can't place says why.
	if err := a.SetBreakpoints(ctx, []Breakpoint{{File: "/p/main.go", Line: 99}}, nil, false, nil); err != nil {
		t.Fatal(err)
	}
	if got, _ := a.Breakpoints(); len(got) != 1 || got[0].Verified || got[0].Message != "no code at line 99" {
		t.Errorf("unplaceable: %+v", got)
	}

	// Removing a client takes its breakpoints out of GDB.
	_ = b.SetBreakpoints(ctx, []Breakpoint{{File: "/p/other.go", Line: 5}}, nil, false, nil)
	m.RemoveClient(ctx, b)
	if got := log.lines("/p/other.go"); len(got) != 0 {
		t.Errorf("removed client's breakpoints still in GDB: %v", got)
	}
}

func TestCoreEventsAndInvalidation(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	var aEvents, bEvents eventLog
	a := m.AddClient("agent", aEvents.add)
	m.AddClient("ide", bEvents.add)
	s, _, _ := newCoreSession(t, m, "")
	_ = a.SetBreakpoints(ctx, []Breakpoint{{File: "/p/main.go", Line: 7}}, nil, false, nil)
	startCore(t, s, a, true)

	info, err := s.Continue(ctx, a, 2*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if info.State != stateStopped || info.Reason != "breakpoint" || info.Location == nil || info.Location.Line != 7 || info.LastActor != "agent" {
		t.Fatalf("after continue: %+v", info)
	}
	if info.Thread != "goroutine 1 (main)" || info.Location.Function != "main.loop" {
		t.Errorf("location %+v thread %q", info.Location, info.Thread)
	}
	// Both hear the stops; only the other client hears the invalidation.
	k := slices.DeleteFunc(bEvents.kinds(), func(k string) bool { return k == "breakpoints" || k == "started" || k == "control" })
	if !slices.Equal(k, []string{"stopped", "invalidated", "stopped"}) {
		t.Errorf("ide events %v, want the entry stop, invalidated, the breakpoint stop", k)
	}
	if k := aEvents.kinds(); slices.Contains(k, "invalidated") || !slices.Contains(k, "stopped") {
		t.Errorf("agent events %v: the actor isn't invalidated", k)
	}
	bEvents.mu.Lock()
	for _, ev := range bEvents.events {
		if ev.Kind == "invalidated" && ev.Actor != "agent" {
			t.Errorf("invalidated by %q", ev.Actor)
		}
	}
	bEvents.mu.Unlock()
}

func TestCorePolicy(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	a := m.AddClient("agent", nil)
	ide := m.addClient(&Client{Name: "ide", ide: true})
	s, _, _ := newCoreSession(t, m, "")
	ide.scope = s.ID
	startCore(t, s, ide, true)
	// The IDE's step takes control: the agent waits until it continues.
	if info, err := s.Step(ctx, ide, "over", 1, time.Second); err != nil || info.Reason != "step" || info.LastActor != "ide" || info.Controller != "ide" {
		t.Errorf("ide step: %+v %v", info, err)
	}
	if _, err := s.Continue(ctx, a, time.Second); !errors.Is(err, errIDEHasControl) {
		t.Errorf("agent continue: %v", err)
	}
	if _, err := s.Step(ctx, a, "over", 1, time.Second); !errors.Is(err, errIDEHasControl) {
		t.Errorf("agent step: %v", err)
	}
	if err := s.Stop(ctx, a, false); !errors.Is(err, errIDEHasControl) {
		t.Errorf("agent stop: %v", err)
	}
	// The IDE continues: control is handed back, but the agent still can't
	// end the IDE's session.
	if err := s.claim(ide, "continue"); err != nil {
		t.Fatal(err)
	}
	if info := s.Info(); info.Controller != "" {
		t.Errorf("controller %q after the IDE continued", info.Controller)
	}
	if info, err := s.Step(ctx, a, "over", 1, time.Second); err != nil || info.LastActor != "agent" || info.Controller != "" {
		t.Errorf("agent step after the IDE continued: %+v %v", info, err)
	}
	if err := s.Stop(ctx, a, false); !errors.Is(err, errIDEDebugging) {
		t.Errorf("agent stop with an IDE attached: %v", err)
	}
}

// An IDE command cuts short an agent's continue waiting for a stop.
func TestCorePreempt(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	a := m.AddClient("agent", nil)
	ide := m.addClient(&Client{Name: "ide", ide: true})
	s, _, _ := newCoreSession(t, m, "")
	startCore(t, s, a, false)
	done := make(chan SessionInfo, 1)
	go func() {
		info, err := s.Continue(ctx, a, 30*time.Second)
		if err != nil {
			t.Error(err)
		}
		done <- info
	}()
	time.Sleep(200 * time.Millisecond)
	if c := s.Info().Controller; c != "agent" {
		t.Errorf("controller %q during the agent's continue", c)
	}
	start := time.Now()
	if err := s.claim(ide, "pause"); err != nil {
		t.Fatal(err)
	}
	select {
	case info := <-done:
		if info.Preempted != "ide" || info.Controller != "ide" {
			t.Errorf("preempted continue: %+v", info)
		}
		if d := time.Since(start); d > 2*time.Second {
			t.Errorf("the continue returned after %v", d)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the agent's continue wasn't preempted")
	}
}

func TestCoreContinueTimeoutPauses(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	a := m.AddClient("agent", nil)
	s, _, _ := newCoreSession(t, m, "")
	startCore(t, s, a, false)
	if st := s.State(); st != stateRunning {
		t.Fatalf("state %s after a launch without stop_on_entry", st)
	}
	start := time.Now()
	info, err := s.Continue(ctx, a, 200*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if info.State != stateStopped || info.Reason != "timeout" || info.Location == nil {
		t.Errorf("after a continue with no breakpoint: %+v", info)
	}
	if took := time.Since(start); took > 3*time.Second {
		t.Errorf("took %v", took)
	}
}

func TestCoreSteps(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	a := m.AddClient("agent", nil)
	s, _, _ := newCoreSession(t, m, "")
	startCore(t, s, a, true)
	info, err := s.Step(ctx, a, "over", 3, time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if info.Reason != "step" || info.Location == nil || info.Location.Line != 4 {
		t.Errorf("after 3 steps from line 1: %+v", info)
	}
	if _, err := s.Step(ctx, a, "sideways", 1, time.Second); err == nil {
		t.Error("bad mode accepted")
	}

	m2 := newManager()
	a2 := m2.AddClient("agent", nil)
	s2, _, _ := newCoreSession(t, m2, "stephang")
	startCore(t, s2, a2, true)
	info, err = s2.Step(ctx, a2, "over", 5, 200*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if info.Reason != "timeout" || !strings.Contains(info.Description, "step") {
		t.Errorf("a step that never finishes: %+v", info)
	}
}

func TestCoreProgramExit(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	a := m.AddClient("agent", nil)
	s, _, _ := newCoreSession(t, m, "exit")
	startCore(t, s, a, true)
	info, err := s.Continue(ctx, a, 2*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if info.State != stateEnded || info.Reason != "the program exited with code 0" || info.ExitCode == nil {
		t.Errorf("after the program ends: %+v", info)
	}
	if len(m.Live()) != 0 {
		t.Error("an ended session is still active")
	}
	if _, err := s.Continue(ctx, a, time.Second); !errors.Is(err, errEnded) {
		t.Errorf("continue after the end: %v", err)
	}
}

func TestCoreAdapterCrash(t *testing.T) {
	m := newManager()
	a := m.AddClient("agent", nil)
	s, _, crash := newCoreSession(t, m, "")
	startCore(t, s, a, true)
	crash()
	if !s.waitStop(context.Background(), 1<<30, 2*time.Second) {
		t.Fatal("the session didn't end")
	}
	if info := s.Info(); info.State != stateEnded || info.Reason != "the debug adapter exited" {
		t.Errorf("after the adapter died: %+v", info)
	}
}

func TestCoreResetAndConsole(t *testing.T) {
	ctx := context.Background()
	m := newManager()
	a := m.AddClient("agent", nil)
	s, _, _ := newCoreSession(t, m, "")
	startCore(t, s, a, true)
	if _, err := s.Step(ctx, a, "over", 2, time.Second); err != nil {
		t.Fatal(err)
	}
	info, err := s.Reset(ctx, a, true)
	if err != nil {
		t.Fatal(err)
	}
	if info.State != stateStopped || info.Reason != "entry" || info.Location.Line != 1 {
		t.Errorf("after reset: %+v", info)
	}
	// Output split across events is joined into lines.
	if c := s.Console(10); !slices.Contains(c, "Debugger attached: the program is running.") {
		t.Errorf("console %q", c)
	}
	if err := s.Stop(ctx, a, false); err != nil {
		t.Fatal(err)
	}
	if info := s.Info(); info.State != stateEnded || info.Reason != "stopped by agent" {
		t.Errorf("after stop: %+v", info)
	}
}
