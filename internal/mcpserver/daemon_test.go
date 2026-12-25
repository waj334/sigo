//go:build unix

package mcpserver

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"pkg.si-go.dev/sigo/debugger/dap"
)

type daemonEnv struct {
	root     string
	stateDir string
	disc     *Discovery
	done     chan error
	cancel   context.CancelFunc
}

// startTestDaemon runs a daemon over the fake sigoc.
func startTestDaemon(t *testing.T, mode string, idle time.Duration) *daemonEnv {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "app"), 0o755); err != nil {
		t.Fatal(err)
	}
	// A short path: a socket path is limited to about 100 bytes.
	stateDir, err := os.MkdirTemp("", "sd")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(stateDir) })
	env := append(os.Environ(), "FAKE_SIGOC=1", "FAKE_SIGOC_LOG="+filepath.Join(t.TempDir(), "calls"), "FAKE_SIGOC_MODE="+mode)
	ready := make(chan *Discovery, 1)
	ctx, cancel := context.WithCancel(context.Background())
	e := &daemonEnv{root: root, stateDir: stateDir, done: make(chan error, 1), cancel: cancel}
	go func() {
		e.done <- RunDaemon(ctx, DaemonOptions{
			Options:     Options{Sigoc: exe, Project: root, Env: env, Version: "test", AllowFlash: true},
			IdleTimeout: idle,
			StateDir:    stateDir,
			Ready:       func(d *Discovery) { ready <- d },
		})
	}()
	select {
	case e.disc = <-ready:
	case err := <-e.done:
		t.Fatalf("daemon: %v", err)
	case <-time.After(10 * time.Second):
		t.Fatal("the daemon didn't start")
	}
	t.Cleanup(func() {
		cancel()
		select {
		case <-e.done:
		case <-time.After(30 * time.Second):
			t.Error("the daemon didn't exit")
		}
	})
	return e
}

func TestDaemonDiscovery(t *testing.T) {
	e := startTestDaemon(t, "", time.Hour)
	d, err := FindDaemon(e.root, e.stateDir)
	if err != nil {
		t.Fatal(err)
	}
	if d.Token != e.disc.Token || d.PID != os.Getpid() || !strings.HasPrefix(d.URL, "http://127.0.0.1:") {
		t.Errorf("discovery %+v", d)
	}
	info, err := os.Stat(pathsFor(e.stateDir, e.disc.Project).discovery)
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Errorf("discovery file: %v %v", info.Mode(), err)
	}
	// A wrong token is refused.
	bad := *d
	bad.Token = "nope"
	if _, err := DialDaemon(&bad, "ping"); err == nil || !strings.Contains(err.Error(), "bad token") {
		t.Errorf("wrong token: %v", err)
	}
	// One daemon per project.
	err = RunDaemon(context.Background(), DaemonOptions{Options: Options{Sigoc: "x", Project: e.root}, StateDir: e.stateDir})
	if err == nil || !strings.Contains(err.Error(), "already serves") {
		t.Errorf("a second daemon: %v", err)
	}
	if _, err := StopDaemon(e.root, e.stateDir); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-e.done:
		if err != nil {
			t.Error(err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("stop didn't end the daemon")
	}
	e.done <- nil // for the cleanup
	if _, err := FindDaemon(e.root, e.stateDir); !errors.Is(err, ErrNoDaemon) {
		t.Errorf("after stop: %v", err)
	}
}

func TestDaemonStaleDiscovery(t *testing.T) {
	root := t.TempDir()
	stateDir := t.TempDir()
	r, _ := projectRoot(root)
	paths := pathsFor(stateDir, r)
	if err := writePrivate(paths.discovery, Discovery{PID: 1, Project: r, Socket: filepath.Join(stateDir, "gone.sock"), Token: "t"}); err != nil {
		t.Fatal(err)
	}
	if _, err := FindDaemon(root, stateDir); !errors.Is(err, ErrNoDaemon) {
		t.Errorf("stale discovery: %v", err)
	}
	if _, err := os.Stat(paths.discovery); !errors.Is(err, os.ErrNotExist) {
		t.Error("the stale discovery file is still there")
	}
}

func TestDaemonIdleExit(t *testing.T) {
	e := startTestDaemon(t, "", 500*time.Millisecond)
	select {
	case err := <-e.done:
		if err != nil {
			t.Error(err)
		}
		e.done <- nil
	case <-time.After(10 * time.Second):
		t.Fatal("the idle daemon didn't exit")
	}
}

type headerTransport struct {
	header http.Header
}

func (h headerTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	for k, v := range h.header {
		r.Header[k] = v
	}
	return http.DefaultTransport.RoundTrip(r)
}

func TestDaemonHTTP(t *testing.T) {
	e := startTestDaemon(t, "", time.Hour)
	post := func(h http.Header) int {
		req, _ := http.NewRequest("POST", e.disc.URL, strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"ping"}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Accept", "application/json, text/event-stream")
		for k, v := range h {
			req.Header[k] = v
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	if c := post(nil); c != http.StatusUnauthorized {
		t.Errorf("no token: %d", c)
	}
	auth := "Bearer " + e.disc.Token
	if c := post(http.Header{"Authorization": {auth}, "Origin": {"https://evil.example"}}); c != http.StatusForbidden {
		t.Errorf("from a web page: %d", c)
	}
	// An MCP client with the token.
	client := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil)
	cs, err := client.Connect(context.Background(), &mcp.StreamableClientTransport{
		Endpoint:   e.disc.URL,
		HTTPClient: &http.Client{Transport: headerTransport{http.Header{"Authorization": {auth}}}},
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer cs.Close()
	tools, err := cs.ListTools(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.ContainsFunc(tools.Tools, func(t *mcp.Tool) bool { return t.Name == "debug_start" }) {
		t.Errorf("tools %d", len(tools.Tools))
	}
}

// ideConn is a DAP client on the daemon, as an IDE.
type ideConn struct {
	t      *testing.T
	w      *dap.Writer
	mu     sync.Mutex
	seq    int
	resps  map[int]chan *dap.Message
	events []*dap.Message
	ch     chan struct{}
	// wait bounds waitEvent.
	wait time.Duration
}

func dialIDE(t *testing.T, d *Discovery) *ideConn {
	t.Helper()
	conn, err := DialDaemon(d, "dap")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })
	return newIDEConn(t, conn, conn)
}

// newIDEConn is a DAP client reading r and writing w.
func newIDEConn(t *testing.T, rd io.Reader, w io.Writer) *ideConn {
	c := &ideConn{t: t, w: dap.NewWriter(w), resps: map[int]chan *dap.Message{}, ch: make(chan struct{}, 1), wait: 10 * time.Second}
	go func() {
		r := dap.NewReader(rd)
		for {
			m, err := r.ReadMessage()
			if err != nil {
				return
			}
			c.mu.Lock()
			if m.Type == "response" {
				if ch := c.resps[m.RequestSeq]; ch != nil {
					ch <- m
				}
			} else {
				c.events = append(c.events, m)
			}
			c.mu.Unlock()
			select {
			case c.ch <- struct{}{}:
			default:
			}
		}
	}()
	return c
}

func (c *ideConn) send(command string, args any) chan *dap.Message {
	c.mu.Lock()
	c.seq++
	m := &dap.Message{Seq: c.seq, Type: "request", Command: command}
	if args != nil {
		m.Arguments, _ = json.Marshal(args)
	}
	ch := make(chan *dap.Message, 1)
	c.resps[m.Seq] = ch
	c.mu.Unlock()
	if err := c.w.Write(m); err != nil {
		c.t.Fatal(err)
	}
	return ch
}

func (c *ideConn) request(command string, args any, body any) *dap.Message {
	c.t.Helper()
	select {
	case r := <-c.send(command, args):
		if body != nil && len(r.Body) > 0 {
			_ = json.Unmarshal(r.Body, body)
		}
		return r
	case <-time.After(15 * time.Second):
		c.t.Fatalf("%s: no response", command)
		return nil
	}
}

// waitEvent waits for an event named name, after the first skip seen, for
// which match (if not nil) is true; it returns its index too.
func (c *ideConn) waitEvent(name string, from int, match func(body map[string]any) bool) (map[string]any, int) {
	c.t.Helper()
	deadline := time.After(c.wait)
	for {
		c.mu.Lock()
		for i := from; i < len(c.events); i++ {
			e := c.events[i]
			if e.Event != name {
				continue
			}
			var body map[string]any
			_ = json.Unmarshal(e.Body, &body)
			if match == nil || match(body) {
				c.mu.Unlock()
				return body, i
			}
		}
		c.mu.Unlock()
		select {
		case <-c.ch:
		case <-deadline:
			c.t.Fatalf("no %s event", name)
		}
	}
}

func (c *ideConn) eventCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.events)
}

func ok(m *dap.Message) bool { return m.Success != nil && *m.Success }

// An IDE and an agent on one session: the IDE launches, the agent joins;
// each sees the other's breakpoints and stops; the IDE's run control wins.
func TestDaemonSharedSession(t *testing.T) {
	e := startTestDaemon(t, "", time.Hour)
	ide := dialIDE(t, e.disc)
	src := filepath.Join(e.disc.Project, "app", "main.go")

	if r := ide.request("initialize", map[string]any{"adapterID": "sigo"}, nil); !ok(r) {
		t.Fatalf("initialize: %s", r.Message)
	}
	launch := ide.send("launch", map[string]any{"args": []string{}, "cwd": e.disc.Project, "stopOnEntry": true})
	// As with sigoc dap: initialized once GDB is attached; the target
	// waits for the IDE's breakpoints.
	ide.waitEvent("initialized", 0, nil)
	var bps struct {
		Breakpoints []map[string]any `json:"breakpoints"`
	}
	ide.request("setBreakpoints", map[string]any{"source": map[string]any{"path": src}, "breakpoints": []map[string]any{{"line": 5}}}, &bps)
	if len(bps.Breakpoints) != 1 {
		t.Errorf("breakpoints: %v", bps.Breakpoints)
	}
	ide.request("configurationDone", nil, nil)
	select {
	case r := <-launch:
		if !ok(r) {
			t.Fatalf("launch: %s", r.Message)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("launch didn't answer")
	}
	ide.waitEvent("stopped", 0, func(b map[string]any) bool { return b["reason"] == "entry" })
	// GDB placed the IDE's breakpoint.
	if bps.Breakpoints[0]["verified"] != true {
		// Placed after the answer: a change event says so.
		ide.waitEvent("breakpoint", 0, func(b map[string]any) bool {
			bp, _ := b["breakpoint"].(map[string]any)
			return b["reason"] == "changed" && bp["verified"] == true
		})
	}

	// The agent joins and adds a breakpoint: the IDE lists it.
	conn, err := DialDaemon(e.disc, "mcp")
	if err != nil {
		t.Fatal(err)
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil)
	agent, err := client.Connect(context.Background(), &mcp.IOTransport{Reader: conn, Writer: conn}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	var start debugStartOut
	if msg := call(t, agent, "debug_start", nil, &start); msg != "" || !start.Joined || start.Session.State != stateStopped {
		t.Fatalf("debug_start: %q %+v", msg, start)
	}
	var abps debugBreakpointsOut
	if msg := call(t, agent, "debug_breakpoints", map[string]any{"set": []map[string]any{{"file": "app/main.go", "line": 7}}}, &abps); msg != "" {
		t.Fatal(msg)
	}
	if len(abps.Others) != 1 || abps.Others[0].Owner != "ide" || abps.Others[0].Line != 5 {
		t.Errorf("the agent sees others %+v", abps.Others)
	}
	ide.waitEvent("breakpoint", 0, func(b map[string]any) bool {
		bp, _ := b["breakpoint"].(map[string]any)
		return b["reason"] == "new" && bp["line"] == float64(7) && strings.Contains(bp["message"].(string), "agent")
	})

	// The agent's continue: the IDE hears the target run and stop.
	mark := ide.eventCount()
	var cont sessionOut
	if msg := call(t, agent, "debug_continue", map[string]any{"timeout_ms": 5000}, &cont); msg != "" || cont.Session.Location == nil || cont.Session.Location.Line != 5 {
		t.Fatalf("agent continue: %q %+v", msg, cont.Session)
	}
	ide.waitEvent("continued", mark, nil)
	ide.waitEvent("stopped", mark, func(b map[string]any) bool { return b["reason"] == "breakpoint" })

	// The user steps: the agent waits until they continue.
	if r := ide.request("next", map[string]any{"threadId": 1}, nil); !ok(r) {
		t.Fatalf("next: %s", r.Message)
	}
	if msg := call(t, agent, "debug_continue", map[string]any{"timeout_ms": 1000}, nil); !strings.Contains(msg, "ide-has-control") {
		t.Errorf("agent continue while the user steps: %q", msg)
	}
	var state debugStateOut
	call(t, agent, "debug_state", nil, &state)
	if state.Session.Controller != "ide" {
		t.Errorf("controller %q", state.Session.Controller)
	}
	// The IDE hears it holds control, with one agent connected; handing
	// control over releases it without resuming.
	ide.waitEvent("sigo/control", 0, func(b map[string]any) bool { return b["controller"] == "ide" && b["agents"] == float64(1) })
	mark = ide.eventCount()
	if r := ide.request("sigo/handControl", nil, nil); !ok(r) {
		t.Fatalf("sigo/handControl: %s", r.Message)
	}
	ide.waitEvent("sigo/control", mark, func(b map[string]any) bool { return b["controller"] == "" })
	state = debugStateOut{}
	call(t, agent, "debug_state", nil, &state)
	if state.Session.Controller != "" || state.Session.State != stateStopped {
		t.Errorf("after handing control over: %+v", state.Session)
	}
	mark = ide.eventCount()
	if r := ide.request("continue", map[string]any{"threadId": 1}, nil); !ok(r) {
		t.Fatalf("continue: %s", r.Message)
	}
	ide.waitEvent("stopped", mark, nil) // at the agent's line 7
	state = debugStateOut{}
	call(t, agent, "debug_state", nil, &state)
	if state.Session.Controller != "" || state.Session.Location == nil || state.Session.Location.Line != 7 {
		t.Errorf("after the user continued: %+v", state.Session)
	}

	// The agent's function breakpoint shows in the IDE where GDB placed
	// it, and removing it there removes it.
	if msg := call(t, agent, "debug_breakpoints", map[string]any{"set": []map[string]any{{"function": "main.worker"}}}, &abps); msg != "" {
		t.Fatal(msg)
	}
	ide.waitEvent("breakpoint", 0, func(b map[string]any) bool {
		bp, _ := b["breakpoint"].(map[string]any)
		src, _ := bp["source"].(map[string]any)
		return b["reason"] == "new" && bp["line"] == float64(12) && src != nil && src["path"] == fakeFunctionFile
	})
	ide.request("setBreakpoints", map[string]any{"source": map[string]any{"path": fakeFunctionFile}, "breakpoints": []map[string]any{}}, &bps)
	call(t, agent, "debug_breakpoints", nil, &abps)
	for _, b := range abps.Breakpoints {
		if b.Function != "" {
			t.Errorf("the function breakpoint the user removed is still set: %+v", b)
		}
	}

	// The user removes the agent's breakpoint in the IDE.
	ide.request("setBreakpoints", map[string]any{"source": map[string]any{"path": src}, "breakpoints": []map[string]any{{"line": 5}}}, &bps)
	if len(bps.Breakpoints) != 1 {
		t.Errorf("breakpoints %v", bps.Breakpoints)
	}
	call(t, agent, "debug_breakpoints", nil, &abps)
	if len(abps.Breakpoints) != 0 || len(abps.RemovedByIDE) != 1 || abps.RemovedByIDE[0].Line != 7 {
		t.Errorf("after the user removed it: %+v removed %+v", abps.Breakpoints, abps.RemovedByIDE)
	}

	// The user pauses while the agent waits on a continue: it returns.
	done := make(chan sessionOut, 1)
	go func() {
		var out sessionOut
		if msg := call(t, agent, "debug_continue", map[string]any{"timeout_ms": 30000}, &out); msg != "" {
			t.Error(msg)
		}
		done <- out
	}()
	time.Sleep(300 * time.Millisecond)
	if r := ide.request("pause", map[string]any{"threadId": 1}, nil); !ok(r) {
		t.Fatalf("pause: %s", r.Message)
	}
	select {
	case out := <-done:
		if out.Session.Preempted != "ide" {
			t.Errorf("preempted continue: %+v", out.Session)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the agent's continue wasn't cut short")
	}

	// The agent can't end the user's session; the user can.
	if msg := call(t, agent, "debug_stop", nil, nil); !strings.Contains(msg, "busy") {
		t.Errorf("agent debug_stop: %q", msg)
	}
	if r := ide.request("disconnect", map[string]any{"terminateDebuggee": true}, nil); !ok(r) {
		t.Fatalf("disconnect: %s", r.Message)
	}
	state = debugStateOut{}
	call(t, agent, "debug_state", nil, &state)
	if state.Session.State != stateEnded {
		t.Errorf("after the IDE disconnected: %+v", state.Session)
	}
}

// launchIDE connects an IDE that launches the session, stopped at entry.
func launchIDE(t *testing.T, e *daemonEnv) *ideConn {
	t.Helper()
	ide := dialIDE(t, e.disc)
	ide.request("initialize", map[string]any{"adapterID": "sigo"}, nil)
	launch := ide.send("launch", map[string]any{"args": []string{"target.yaml"}, "cwd": e.disc.Project, "stopOnEntry": true})
	ide.waitEvent("initialized", 0, nil)
	ide.request("configurationDone", nil, nil)
	if r := <-launch; !ok(r) {
		t.Fatalf("launch: %s", r.Message)
	}
	ide.waitEvent("stopped", 0, nil)
	return ide
}

// agentOn connects an agent to the daemon's MCP over its socket.
func agentOn(t *testing.T, e *daemonEnv) *mcp.ClientSession {
	t.Helper()
	conn, err := DialDaemon(e.disc, "mcp")
	if err != nil {
		t.Fatal(err)
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil)
	cs, err := client.Connect(context.Background(), &mcp.IOTransport{Reader: conn, Writer: conn}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { cs.Close() })
	return cs
}

// The agent flashing restarts the session; the IDE stays in it.
func TestDaemonFlashKeepsIDE(t *testing.T) {
	e := startTestDaemon(t, "", time.Hour)
	ide := launchIDE(t, e)
	agent := agentOn(t, e)
	var out flashOut
	if msg := call(t, agent, "flash", map[string]any{"target": "target.yaml"}, &out); msg != "" || !out.OK || out.Session == nil || out.Session.ID != 1 || out.Session.Restarts != 1 {
		t.Fatalf("flash: %q %+v", msg, out)
	}
	ide.mu.Lock()
	for _, ev := range ide.events {
		if ev.Event == "terminated" || ev.Event == "exited" {
			t.Errorf("the IDE was told the session ended (%s)", ev.Event)
		}
	}
	ide.mu.Unlock()
	ide.waitEvent("output", 0, func(b map[string]any) bool { return strings.Contains(b["output"].(string), "programming the board") })
	ide.waitEvent("output", 0, func(b map[string]any) bool {
		return strings.Contains(b["output"].(string), "started the debug session again")
	})
	// The IDE debugs the new session.
	var threads struct {
		Threads []map[string]any `json:"threads"`
	}
	if r := ide.request("threads", nil, &threads); !ok(r) || len(threads.Threads) == 0 {
		t.Errorf("threads after the restart: %s %v", r.Message, threads.Threads)
	}
	// While the user steps, the agent may not flash.
	if r := ide.request("next", map[string]any{"threadId": 1}, nil); !ok(r) {
		t.Fatalf("next: %s", r.Message)
	}
	if msg := call(t, agent, "flash", map[string]any{"target": "target.yaml"}, &out); msg != "" || !strings.Contains(out.Error, "ide-has-control") {
		t.Errorf("flash while the user steps: %q %+v", msg, out)
	}
}

// A stopped event names breakpoints by the core's ids; the IDE hears the
// ids it was given, for its own breakpoints and for an agent's.
// Two IDE run configurations for two boards: each launch starts its own
// session; a launch of the same configuration joins its session.
func TestDaemonIDEBoards(t *testing.T) {
	e := startTestDaemon(t, "", time.Hour)
	conn, err := DialDaemon(e.disc, "mcp")
	if err != nil {
		t.Fatal(err)
	}
	agent, err := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil).Connect(context.Background(), &mcp.IOTransport{Reader: conn, Writer: conn}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	sessions := func() int {
		var out debugSessionsOut
		if msg := call(t, agent, "debug_sessions", nil, &out); msg != "" {
			t.Fatal(msg)
		}
		return len(out.Sessions)
	}
	launch := func(args []string) (*ideConn, int) {
		ide := dialIDE(t, e.disc)
		ide.request("initialize", map[string]any{"adapterID": "sigo"}, nil)
		ch := ide.send("launch", map[string]any{"args": args, "cwd": e.disc.Project})
		ide.waitEvent("initialized", 0, nil)
		ide.request("configurationDone", nil, nil)
		select {
		case r := <-ch:
			if !ok(r) {
				t.Fatalf("launch %v: %s", args, r.Message)
			}
		case <-time.After(10 * time.Second):
			t.Fatalf("launch %v didn't answer", args)
		}
		return ide, sessions()
	}
	if _, n := launch([]string{"tx.yaml"}); n != 1 {
		t.Fatalf("sessions after the first launch: %d", n)
	}
	if _, n := launch([]string{"rx.yaml"}); n != 2 {
		t.Errorf("another board's launch: %d sessions, want 2", n)
	}
	if _, n := launch([]string{"rx.yaml"}); n != 2 {
		t.Errorf("the same configuration again: %d sessions, want 2 (joined)", n)
	}
}

func TestIDEBreakpointIDs(t *testing.T) {
	m := newManager()
	mine := &Breakpoint{File: "/p/main.go", Line: 14}
	mine.setPlaced(1, Placement{ID: 3, Verified: true})
	theirs := &Breakpoint{File: "/p/main.go", Line: 22}
	theirs.setPlaced(1, Placement{ID: 7, Verified: true})
	ide := m.addClient(&Client{Name: "ide", ide: true})
	ide.sources = map[string][]*Breakpoint{"/p/main.go": {mine}}
	agent := m.addClient(&Client{Name: "agent"})
	agent.sources = map[string][]*Breakpoint{"/p/main.go": {theirs}}
	f := &ideFront{srv: &Server{mgr: m}, c: ide, sessID: 1,
		own:     map[*Breakpoint]bpSent{mine: {id: 1}},
		foreign: map[string]bpSent{"agent|" + theirs.key(): {id: 2, owner: "agent"}}}
	for in, want := range map[string]string{
		`{"reason":"breakpoint","threadId":1,"hitBreakpointIds":[7]}`:   `{"hitBreakpointIds":[2],"reason":"breakpoint","threadId":1}`,
		`{"reason":"breakpoint","threadId":1,"hitBreakpointIds":[3,7]}`: `{"hitBreakpointIds":[1,2],"reason":"breakpoint","threadId":1}`,
		`{"reason":"breakpoint","threadId":1,"hitBreakpointIds":[9]}`:   `{"reason":"breakpoint","threadId":1}`,
		`{"reason":"pause","threadId":1}`:                               `{"reason":"pause","threadId":1}`,
	} {
		if got := string(f.ideBreakpointIDs(json.RawMessage(in))); got != want {
			t.Errorf("%s: got %s, want %s", in, got, want)
		}
	}
}

// The IDE sets the agents' write gates on a running daemon: tools follow,
// and the discovery file says so.
func TestDaemonGates(t *testing.T) {
	e := startTestDaemon(t, "", time.Hour)
	conn, err := DialDaemon(e.disc, "mcp")
	if err != nil {
		t.Fatal(err)
	}
	agent, err := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil).Connect(context.Background(), &mcp.IOTransport{Reader: conn, Writer: conn}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	if msg := call(t, agent, "flash", nil, nil); strings.Contains(msg, "allow-flash") {
		t.Fatalf("flash refused before the change: %q", msg)
	}
	if err := SetDaemonGates(e.disc, false, true); err != nil {
		t.Fatal(err)
	}
	if msg := call(t, agent, "flash", nil, nil); !strings.Contains(msg, "disabled for agents") {
		t.Errorf("flash after the IDE refused it: %q", msg)
	}
	d, err := FindDaemon(e.disc.Project, e.stateDir)
	if err != nil {
		t.Fatal(err)
	}
	if d.AllowFlash || !d.AllowWrites {
		t.Errorf("discovery gates flash %v writes %v", d.AllowFlash, d.AllowWrites)
	}
	if _, err := DialDaemon(e.disc, "gates maybe true"); err == nil {
		t.Error("a bad gates line was taken")
	}
}

func TestDaemonWatchHoldKeep(t *testing.T) {
	e := startTestDaemon(t, "", time.Hour)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	statuses := make(chan DaemonStatus, 100)
	go func() {
		_ = WatchDaemon(ctx, e.disc.Project, e.stateDir, func(st DaemonStatus) { statuses <- st })
	}()
	next := func(what string, ok func(DaemonStatus) bool) DaemonStatus {
		t.Helper()
		timeout := time.After(10 * time.Second)
		for {
			select {
			case st := <-statuses:
				if ok(st) {
					return st
				}
			case <-timeout:
				t.Fatalf("no status with %s", what)
			}
		}
	}
	st := next("the daemon", func(st DaemonStatus) bool { return st.Running })
	if st.PID != e.disc.PID || st.Agents != 0 || st.KeepServers {
		t.Errorf("status %+v", st)
	}

	// An agent connecting shows.
	conn, err := DialDaemon(e.disc, "mcp")
	if err != nil {
		t.Fatal(err)
	}
	agent, err := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "0"}, nil).Connect(ctx, &mcp.IOTransport{Reader: conn, Writer: conn}, nil)
	if err != nil {
		t.Fatal(err)
	}
	next("an agent", func(st DaemonStatus) bool { return st.Agents == 1 })

	// keep <on> sets the IDE's choice.
	if err := SetDaemonKeep(e.disc, true); err != nil {
		t.Fatal(err)
	}
	next("keeping on", func(st DaemonStatus) bool { return st.KeepServers })
	if _, err := DialDaemon(e.disc, "keep perhaps"); err == nil {
		t.Error("a bad keep line was taken")
	}

	// A hold closes the serial port until it's released.
	if msg := call(t, agent, "serial_monitor", map[string]any{"port": "/dev/ttyFAKE"}, nil); msg != "" {
		t.Fatal(msg)
	}
	next("the monitor", func(st DaemonStatus) bool { return st.Serial != nil && st.Serial.Running })
	t.Setenv("SIGO_DAEMON_DIR", e.stateDir)
	release, err := HoldDaemonFor(filepath.Join(e.disc.Project, "app"))
	if err != nil {
		t.Fatal(err)
	}
	next("the port closed", func(st DaemonStatus) bool { return st.Serial != nil && !st.Serial.Running })
	release()
	next("the port open again", func(st DaemonStatus) bool { return st.Serial != nil && st.Serial.Running })
	agent.Close()

	// The daemon's own children don't hold it.
	t.Setenv(NoHoldEnv, "1")
	if release, err := HoldDaemonFor(e.disc.Project); err != nil {
		t.Fatal(err)
	} else {
		release()
	}

	if _, err := StopDaemon(e.disc.Project, e.stateDir); err != nil {
		t.Fatal(err)
	}
	next("no daemon", func(st DaemonStatus) bool { return !st.Running })
}
