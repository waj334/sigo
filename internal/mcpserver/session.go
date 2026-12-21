package mcpserver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"pkg.si-go.dev/sigo/debugger/dap"
)

// The session core (plan 4.8): a debug session's run state and GDB's
// breakpoints, shared by the clients attached to it: the agent's MCP tools
// and, under 'sigoc daemon', IDEs connected over DAP (dapfront.go). Clients
// and their breakpoints belong to the manager and outlive sessions, as an
// IDE's do. Run control between them is in control.go.

// Session states.
const (
	stateNone      = "none"
	stateLaunching = "launching"
	stateStopped   = "stopped"
	stateRunning   = "running"
	stateEnded     = "ended"
)

// consoleLines is how many lines of the adapter's console output a session
// keeps.
const consoleLines = 200

// defaultExceptions are the exception filters a client that never chose
// gets: stop on a Go panic and on a hard fault.
var defaultExceptions = []string{"panic", "hardfault"}

// Event is what a client hears about the session.
type Event struct {
	Kind string // started, stopped, continued, ended, invalidated, breakpoints
	// Actor is the client that caused it, when one did.
	Actor string
	Info  SessionInfo
}

// Manager owns the clients and the sessions.
type Manager struct {
	mu      sync.Mutex
	clients []*Client
	session *Session
	nextID  int
	// output, if set, gets every whole line of the sessions' consoles.
	output func(line string)
	// restarting: a flash ended the session and starts it again; IDEs
	// stay connected across it.
	restarting bool
	// startMu makes finding no session and starting one atomic, so an IDE
	// and an agent starting together share one session.
	startMu sync.Mutex
}

func newManager() *Manager { return &Manager{} }

// Client is something that debugs through the core: the agent, an IDE.
type Client struct {
	Name    string
	mgr     *Manager
	onEvent func(Event)
	// ide: a person's debugger, which wins over agents (control.go).
	ide bool
	// onRaw, if set, gets the adapter's events as they are.
	onRaw func(*dap.Message)

	// Guarded by mgr.mu.
	sources      map[string][]*Breakpoint // by absolute file
	functions    []*Breakpoint
	instructions []*Breakpoint
	exceptions   []string
	exceptionSet bool
	// removedByIDE: breakpoints of this client the user removed in an IDE,
	// not yet reported.
	removedByIDE []Breakpoint
}

// AddClient registers a client; onEvent, if not nil, hears every event, on
// the adapter's reading goroutine: it must not block or call the session.
func (m *Manager) AddClient(name string, onEvent func(Event)) *Client {
	return m.addClient(&Client{Name: name, onEvent: onEvent})
}

func (m *Manager) addClient(c *Client) *Client {
	c.mgr = m
	c.sources = map[string][]*Breakpoint{}
	m.mu.Lock()
	m.clients = append(m.clients, c)
	m.mu.Unlock()
	return c
}

// hasIDE reports whether an IDE is connected.
func (m *Manager) hasIDE() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.ContainsFunc(m.clients, func(c *Client) bool { return c.ide })
}

// setRestarting marks a flash's restart of the session.
func (m *Manager) setRestarting(v bool) {
	m.mu.Lock()
	m.restarting = v
	m.mu.Unlock()
}

func (m *Manager) isRestarting() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.restarting
}

// forwardRaw gives the adapter's event m to the clients that take them.
func (m *Manager) forwardRaw(msg *dap.Message) {
	m.mu.Lock()
	clients := slices.Clone(m.clients)
	m.mu.Unlock()
	for _, c := range clients {
		if c.onRaw != nil {
			c.onRaw(msg)
		}
	}
}

// RemoveClient unregisters c; its breakpoints leave GDB.
func (m *Manager) RemoveClient(ctx context.Context, c *Client) {
	m.mu.Lock()
	m.clients = slices.DeleteFunc(m.clients, func(o *Client) bool { return o == c })
	files := make([]string, 0, len(c.sources))
	for f := range c.sources {
		files = append(files, f)
	}
	s := m.session
	m.mu.Unlock()
	if s != nil {
		_ = s.syncBreakpoints(ctx, files, true, true, true)
	}
}

// Active returns the session that hasn't ended, or nil.
func (m *Manager) Active() *Session {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.session != nil && m.session.State() == stateEnded {
		return nil
	}
	return m.session
}

// Last returns the latest session, ended or not, or nil.
func (m *Manager) Last() *Session {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.session
}

func (m *Manager) broadcast(e Event) {
	m.mu.Lock()
	clients := slices.Clone(m.clients)
	m.mu.Unlock()
	for _, c := range clients {
		if c.onEvent != nil {
			c.onEvent(e)
		}
	}
}

// broadcastExcept sends e to every client but actor.
func (m *Manager) broadcastExcept(actor *Client, e Event) {
	m.mu.Lock()
	clients := slices.Clone(m.clients)
	m.mu.Unlock()
	for _, c := range clients {
		if c != actor && c.onEvent != nil {
			c.onEvent(e)
		}
	}
}

// Shutdown stops the active session.
func (m *Manager) Shutdown() {
	if s := m.Active(); s != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		_ = s.Stop(ctx, nil, false)
	}
}

// Breakpoint is a client's breakpoint: a source line, a function or an
// instruction address, with what GDB made of it.
type Breakpoint struct {
	File         string `json:"file,omitempty"`
	Line         int    `json:"line,omitempty"`
	Function     string `json:"function,omitempty"`
	Address      string `json:"address,omitempty"`
	Condition    string `json:"condition,omitempty"`
	HitCondition string `json:"hit_condition,omitempty"`
	LogMessage   string `json:"log_message,omitempty"`

	ID         int    `json:"id,omitempty"`
	Verified   bool   `json:"verified"`
	ActualLine int    `json:"actualLine,omitempty" jsonschema:"the line GDB placed it on, when not the one asked for"`
	Message    string `json:"message,omitempty"`
	// ChangedBy: the user changed this breakpoint in the IDE.
	ChangedBy string `json:"changedBy,omitempty" jsonschema:"ide when the user changed it in the IDE"`
}

func (b *Breakpoint) key() string {
	switch {
	case b.Function != "":
		return "f:" + b.Function
	case b.Address != "":
		return "a:" + strings.ToLower(b.Address)
	default:
		return fmt.Sprintf("s:%s:%d", b.File, b.Line)
	}
}

func (b *Breakpoint) resetStatus(msg string) {
	b.ID, b.Verified, b.ActualLine, b.Message = 0, false, 0, msg
}

// pendingMessage is the status of a breakpoint no session has placed.
const pendingMessage = "pending: placed when a debug session starts"

// SetBreakpoints adds or replaces (by file and line, function or address)
// c's breakpoints, removes those in clear, and sets its exception filters
// when exceptions isn't nil; the active session's GDB gets the union of
// every client's.
func (c *Client) SetBreakpoints(ctx context.Context, set, clear []Breakpoint, clearAll bool, exceptions []string) error {
	m := c.mgr
	m.mu.Lock()
	files := map[string]bool{}
	var fn, ins bool
	if clearAll {
		for f := range c.sources {
			files[f] = true
		}
		c.sources = map[string][]*Breakpoint{}
		fn, ins = len(c.functions) > 0, len(c.instructions) > 0
		c.functions, c.instructions = nil, nil
	}
	remove := func(k string) {
		for f, list := range c.sources {
			if n := len(list); n > 0 {
				list = slices.DeleteFunc(list, func(b *Breakpoint) bool { return b.key() == k })
				if len(list) != n {
					files[f] = true
					c.sources[f] = list
				}
			}
		}
		if n := len(c.functions); n > 0 {
			c.functions = slices.DeleteFunc(c.functions, func(b *Breakpoint) bool { return b.key() == k })
			fn = fn || len(c.functions) != n
		}
		if n := len(c.instructions); n > 0 {
			c.instructions = slices.DeleteFunc(c.instructions, func(b *Breakpoint) bool { return b.key() == k })
			ins = ins || len(c.instructions) != n
		}
	}
	for _, b := range clear {
		remove(b.key())
	}
	for _, b := range set {
		b := b
		remove(b.key())
		b.resetStatus(pendingMessage)
		switch {
		case b.Function != "":
			c.functions = append(c.functions, &b)
			fn = true
		case b.Address != "":
			c.instructions = append(c.instructions, &b)
			ins = true
		default:
			c.sources[b.File] = append(c.sources[b.File], &b)
			files[b.File] = true
		}
	}
	exc := exceptions != nil
	if exc {
		c.exceptions = slices.Clone(exceptions)
		c.exceptionSet = true
	}
	for f, list := range c.sources {
		if len(list) == 0 {
			delete(c.sources, f)
		}
	}
	s := m.session
	m.mu.Unlock()
	defer m.broadcast(Event{Kind: "breakpoints", Actor: c.Name})
	if s == nil {
		return nil
	}
	s.mu.Lock()
	switch s.state {
	case stateEnded:
		s.mu.Unlock()
		return nil
	case stateLaunching:
		// start places every breakpoint before the target runs.
		s.bpDirty = true
		s.mu.Unlock()
		return nil
	}
	s.mu.Unlock()
	fileList := make([]string, 0, len(files))
	for f := range files {
		fileList = append(fileList, f)
	}
	return s.syncBreakpoints(ctx, fileList, fn, ins, exc)
}

// TakeRemovedByIDE returns the breakpoints of c the user removed in an IDE
// since the last call.
func (c *Client) TakeRemovedByIDE() []Breakpoint {
	c.mgr.mu.Lock()
	defer c.mgr.mu.Unlock()
	out := c.removedByIDE
	c.removedByIDE = nil
	return out
}

// OwnedBreakpoint is another client's breakpoint.
type OwnedBreakpoint struct {
	Owner string `json:"owner"`
	Breakpoint
}

// Others returns the other clients' breakpoints.
func (c *Client) Others() []OwnedBreakpoint {
	var out []OwnedBreakpoint
	for _, o := range c.mgr.clientList() {
		if o == c {
			continue
		}
		bps, _ := o.Breakpoints()
		for _, b := range bps {
			out = append(out, OwnedBreakpoint{Owner: o.Name, Breakpoint: b})
		}
	}
	return out
}

func (m *Manager) clientList() []*Client {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.clients)
}

// Breakpoints returns copies of c's breakpoints and its exception filters.
func (c *Client) Breakpoints() ([]Breakpoint, []string) {
	m := c.mgr
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []Breakpoint
	files := make([]string, 0, len(c.sources))
	for f := range c.sources {
		files = append(files, f)
	}
	sort.Strings(files)
	for _, f := range files {
		list := slices.Clone(c.sources[f])
		sort.Slice(list, func(i, j int) bool { return list[i].Line < list[j].Line })
		for _, b := range list {
			out = append(out, *b)
		}
	}
	for _, b := range c.functions {
		out = append(out, *b)
	}
	for _, b := range c.instructions {
		out = append(out, *b)
	}
	return out, c.exceptionFilters()
}

func (c *Client) exceptionFilters() []string {
	if !c.exceptionSet {
		return slices.Clone(defaultExceptions)
	}
	return slices.Clone(c.exceptions)
}

// Location is where a stopped goroutine is.
type Location struct {
	Function string `json:"function,omitempty"`
	File     string `json:"file,omitempty"`
	Line     int    `json:"line,omitempty"`
	PC       string `json:"pc,omitempty"`
}

// SessionInfo is the compact session state every debug tool returns.
type SessionInfo struct {
	ID    int    `json:"id,omitempty"`
	State string `json:"state" jsonschema:"none, launching, stopped, running or ended"`
	// Reason and Description: why it stopped (breakpoint, step, pause,
	// exception, entry, timeout) or ended.
	Reason      string    `json:"reason,omitempty"`
	Description string    `json:"description,omitempty"`
	ThreadID    int       `json:"threadId,omitempty"`
	Thread      string    `json:"thread,omitempty" jsonschema:"the stopped goroutine"`
	Location    *Location `json:"location,omitempty"`
	LastActor   string    `json:"lastActor,omitempty" jsonschema:"the client that last ran, stopped or reset the target"`
	// Controller: who is driving the target: the IDE (agents wait until
	// the user continues) or an agent's call in progress.
	Controller string `json:"controller,omitempty" jsonschema:"ide while the user holds run control in the IDE (agent run control is refused until they continue), agent during an agent's call"`
	// Preempted: the IDE took over while this call waited.
	Preempted string `json:"preempted,omitempty" jsonschema:"ide when the user took over in the IDE while this call waited"`
	ExitCode  *int   `json:"exitCode,omitempty"`
	// Unresponsive: a pause after a timeout got no stop; the target may
	// still be running.
	Unresponsive bool `json:"unresponsive,omitempty"`
	// Warning: the target isn't running the debugged image (attached
	// without flashing to other firmware).
	Warning string `json:"warning,omitempty"`
	// Console is the end of the debugger's console output, when the
	// session ended or failed to start.
	Console []string `json:"console,omitempty"`
}

// Session is one debug session: a 'sigoc dap' child and its run state.
type Session struct {
	ID   int
	mgr  *Manager
	conn *dapConn
	proc *adapterProc // nil in tests driving the core over pipes
	dir  string

	// opMu serializes run control and breakpoint updates.
	opMu sync.Mutex

	mu          sync.Mutex
	changed     chan struct{} // closed and replaced on every change
	state       string
	stop        stopInfo
	stops       int // stopped events so far
	lastActor   string
	endReason   string
	exitCode    *int
	console     []string
	partialLine string
	serverGone  bool
	gdbGone     bool
	warning     string
	bpDirty     bool // breakpoints changed while launching
	initialized chan struct{}
	initOnce    sync.Once
	location    *Location
	locationAt  int // stops when location was read
	threadName  string
	// owners maps GDB's breakpoint ids to the clients' breakpoints, for
	// breakpoint events.
	owners map[int]*Breakpoint

	periphs peripheralCache
	syms    symbolCache

	// controller and preempts: run control between clients (control.go).
	controller string
	preempts   int

	// launch is how the session started, for starting it again after a
	// flash; backend is the debug backend its console named.
	launch  launchConfig
	backend string
}

type stopInfo struct {
	reason, description string
	threadID            int
	hitIDs              []int
}

func newSession(m *Manager, r io.Reader, w io.Writer, proc *adapterProc, dir string) *Session {
	m.mu.Lock()
	m.nextID++
	s := &Session{ID: m.nextID, mgr: m, proc: proc, dir: dir, state: stateLaunching,
		changed: make(chan struct{}), initialized: make(chan struct{}), owners: map[int]*Breakpoint{}}
	m.session = s
	m.mu.Unlock()
	s.conn = newDAPConn(r, w, s.handleEvent)
	go func() {
		<-s.conn.done
		reason := "the debug adapter exited"
		if s.proc != nil {
			select {
			case <-s.proc.exited:
			case <-time.After(5 * time.Second):
			}
			if tail := strings.TrimSpace(s.proc.stderr.String()); tail != "" {
				s.appendConsole(tail + "\n")
			}
		}
		s.end(reason, nil)
	}()
	return s
}

// State returns the session's state.
func (s *Session) State() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state
}

func (s *Session) notify() {
	close(s.changed)
	s.changed = make(chan struct{})
}

func (s *Session) handleEvent(m *dap.Message) {
	defer s.mgr.forwardRaw(m)
	switch m.Event {
	case "initialized":
		s.initOnce.Do(func() { close(s.initialized) })
	case "output":
		var b struct {
			Category string `json:"category"`
			Output   string `json:"output"`
		}
		_ = json.Unmarshal(m.Body, &b)
		if b.Category != "telemetry" {
			s.appendConsole(b.Output)
		}
	case "stopped":
		var b struct {
			Reason      string `json:"reason"`
			Description string `json:"description"`
			Text        string `json:"text"`
			ThreadID    int    `json:"threadId"`
			HitIDs      []int  `json:"hitBreakpointIds"`
		}
		_ = json.Unmarshal(m.Body, &b)
		desc := b.Description
		if b.Text != "" && b.Text != desc {
			desc = strings.TrimSpace(desc + ": " + b.Text)
		}
		s.mu.Lock()
		if s.state == stateEnded {
			s.mu.Unlock()
			return
		}
		s.state = stateStopped
		s.stop = stopInfo{reason: b.Reason, description: desc, threadID: b.ThreadID, hitIDs: b.HitIDs}
		s.stops++
		s.location = nil
		s.notify()
		s.mu.Unlock()
		s.mgr.broadcast(Event{Kind: "stopped", Info: s.Info()})
	case "continued":
		s.mu.Lock()
		if s.state == stateEnded || s.state == stateRunning {
			s.mu.Unlock()
			return
		}
		s.state = stateRunning
		s.notify()
		s.mu.Unlock()
		s.mgr.broadcast(Event{Kind: "continued", Info: s.Info()})
	case "exited":
		var b struct {
			ExitCode int `json:"exitCode"`
		}
		_ = json.Unmarshal(m.Body, &b)
		s.mu.Lock()
		code := b.ExitCode
		s.exitCode = &code
		s.mu.Unlock()
	case "terminated":
		s.end("", nil)
	case "breakpoint":
		var b struct {
			Breakpoint struct {
				ID       int    `json:"id"`
				Verified bool   `json:"verified"`
				Line     int    `json:"line"`
				Message  string `json:"message"`
			} `json:"breakpoint"`
		}
		_ = json.Unmarshal(m.Body, &b)
		s.mgr.mu.Lock()
		if bp := s.owners[b.Breakpoint.ID]; bp != nil {
			bp.Verified = b.Breakpoint.Verified
			bp.Message = b.Breakpoint.Message
			if b.Breakpoint.Line != 0 && b.Breakpoint.Line != bp.Line {
				bp.ActualLine = b.Breakpoint.Line
			}
		}
		s.mgr.mu.Unlock()
		s.mgr.broadcast(Event{Kind: "breakpoints"})
	}
}

// debuggingLine is sigoc dap's console line naming the backend:
// "Debugging firmware.elf with qemu on 127.0.0.1:40123".
var debuggingLine = regexp.MustCompile(`^Debugging \S+ with (\S+) on `)

// waitConsole waits up to d for a console line starting with prefix.
func (s *Session) waitConsole(ctx context.Context, prefix string, d time.Duration) bool {
	deadline := time.Now().Add(d)
	for {
		s.mu.Lock()
		found := slices.ContainsFunc(s.console, func(l string) bool { return strings.HasPrefix(l, prefix) })
		ended := s.state == stateEnded
		s.mu.Unlock()
		if found || ended || time.Now().After(deadline) || ctx.Err() != nil {
			return found
		}
		time.Sleep(25 * time.Millisecond)
	}
}

// Backend returns the session's debug backend (qemu, jlink, ...), or "".
func (s *Session) Backend() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.backend
}

func (s *Session) appendConsole(text string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	text = s.partialLine + text
	lines := strings.Split(text, "\n")
	s.partialLine = lines[len(lines)-1]
	for _, l := range lines[:len(lines)-1] {
		l = strings.TrimRight(l, "\r")
		if strings.Contains(l, "The GDB server exited") {
			s.serverGone = true
		}
		if strings.HasPrefix(l, "GDB exited") {
			s.gdbGone = true
		}
		if strings.HasPrefix(l, dap.ImageMismatchWarning) {
			s.warning = strings.TrimPrefix(l, "Warning: ")
		}
		if m := debuggingLine.FindStringSubmatch(l); m != nil && s.backend == "" {
			s.backend = m[1]
		}
		if s.mgr.output != nil {
			s.mgr.output(l)
		}
		if strings.TrimSpace(l) == "" {
			continue
		}
		s.console = append(s.console, l)
	}
	if over := len(s.console) - consoleLines; over > 0 {
		s.console = append(s.console[:0], s.console[over:]...)
	}
}

// end ends the session with reason, or one worked out from what it saw.
func (s *Session) end(reason string, actor *Client) {
	s.mu.Lock()
	if s.state == stateEnded {
		s.mu.Unlock()
		return
	}
	if s.endReason == "" {
		switch {
		case reason != "" && s.serverGone:
			reason = "the GDB server exited"
		case reason != "":
		case s.serverGone:
			reason = "the GDB server exited"
		case s.gdbGone:
			reason = "GDB exited"
		case s.exitCode != nil:
			reason = fmt.Sprintf("the program exited with code %d", *s.exitCode)
		default:
			reason = "the debug session ended"
		}
		s.endReason = reason
	}
	s.state = stateEnded
	if actor != nil {
		s.lastActor = actor.Name
	}
	s.notify()
	s.mu.Unlock()
	s.mgr.broadcast(Event{Kind: "ended", Info: s.Info()})
}

// Info returns the session's state, without a location: see Describe.
func (s *Session) Info() SessionInfo {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.infoLocked()
}

func (s *Session) infoLocked() SessionInfo {
	info := SessionInfo{ID: s.ID, State: s.state, LastActor: s.lastActor, ExitCode: s.exitCode, Warning: s.warning}
	if s.state != stateEnded {
		info.Controller = s.controller
	}
	switch s.state {
	case stateStopped:
		info.Reason, info.Description, info.ThreadID = s.stop.reason, s.stop.description, s.stop.threadID
		if s.locationAt == s.stops {
			info.Location = s.location
			info.Thread = s.threadName
		}
	case stateEnded:
		info.Reason = s.endReason
		info.Console = tail(s.console, 20)
	}
	return info
}

func tail(lines []string, n int) []string {
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return slices.Clone(lines)
}

// Describe returns the session's state with the stopped goroutine's
// location, asking the adapter for it once per stop.
func (s *Session) Describe(ctx context.Context) SessionInfo {
	s.mu.Lock()
	need := s.state == stateStopped && s.locationAt != s.stops
	thread, stops := s.stop.threadID, s.stops
	s.mu.Unlock()
	if need {
		frames, err := s.stack(ctx, thread, 1)
		name := s.threadNameOf(ctx, thread)
		s.mu.Lock()
		if s.stops == stops && err == nil {
			s.locationAt = stops
			s.threadName = name
			if len(frames) > 0 {
				s.location = &frames[0].Location
			} else {
				s.location = nil
			}
		}
		s.mu.Unlock()
	}
	return s.Info()
}

// Frame is a stack frame.
type Frame struct {
	ID int `json:"id"`
	Location
}

func (s *Session) stack(ctx context.Context, thread, levels int) ([]Frame, error) {
	if thread == 0 {
		var err error
		if thread, err = s.firstThread(ctx); err != nil {
			return nil, err
		}
	}
	var body struct {
		StackFrames []struct {
			ID     int    `json:"id"`
			Name   string `json:"name"`
			Line   int    `json:"line"`
			Source *struct {
				Path string `json:"path"`
			} `json:"source"`
			IP string `json:"instructionPointerReference"`
		} `json:"stackFrames"`
	}
	if err := s.conn.call(ctx, "stackTrace", map[string]any{"threadId": thread, "levels": levels}, &body); err != nil {
		return nil, err
	}
	frames := make([]Frame, 0, len(body.StackFrames))
	for _, f := range body.StackFrames {
		fr := Frame{ID: f.ID, Location: Location{Function: f.Name, Line: f.Line, PC: f.IP}}
		if f.Source != nil {
			fr.File = f.Source.Path
		}
		frames = append(frames, fr)
	}
	return frames, nil
}

type threadEntry struct {
	ID   int    `json:"id"`
	Name string `json:"name"`
}

func (s *Session) threads(ctx context.Context) ([]threadEntry, error) {
	var body struct {
		Threads []threadEntry `json:"threads"`
	}
	if err := s.conn.call(ctx, "threads", nil, &body); err != nil {
		return nil, err
	}
	return body.Threads, nil
}

func (s *Session) firstThread(ctx context.Context) (int, error) {
	ts, err := s.threads(ctx)
	if err != nil {
		return 0, err
	}
	if len(ts) == 0 {
		return 0, errors.New("the target has no threads")
	}
	return ts[0].ID, nil
}

func (s *Session) threadNameOf(ctx context.Context, id int) string {
	ts, err := s.threads(ctx)
	if err != nil {
		return ""
	}
	for _, t := range ts {
		if t.ID == id {
			return t.Name
		}
	}
	return ""
}

// launchConfig is how a session starts.
type launchConfig struct {
	Command     string // launch or attach
	Args        []string
	StopOnEntry bool
	// configure, if set, runs once GDB is attached, before the breakpoints
	// are placed and the target runs: an IDE configures its breakpoints
	// then, as with sigoc dap. Not kept for restarts.
	configure func(context.Context)
}

// start runs the DAP start-up: initialize, launch or attach, every
// client's breakpoints, configurationDone. It returns when the launch is
// answered (the firmware built, flashed and GDB attached), or fails.
func (s *Session) start(ctx context.Context, actor *Client, cfg launchConfig) error {
	s.opMu.Lock()
	defer s.opMu.Unlock()
	s.mu.Lock()
	s.lastActor = actor.Name
	s.launch = cfg
	s.launch.configure = nil
	s.mu.Unlock()
	if err := s.conn.call(ctx, "initialize", map[string]any{
		"clientID": "sigoc-mcp", "adapterID": "sigo", "linesStartAt1": true, "columnsStartAt1": true,
		"pathFormat": "path", "supportsInvalidatedEvent": true,
	}, nil); err != nil {
		return err
	}
	launch, err := s.conn.send(cfg.Command, map[string]any{"args": cfg.Args, "cwd": s.dir, "stopOnEntry": cfg.StopOnEntry})
	if err != nil {
		return err
	}
	select {
	case <-s.initialized:
	case r, ok := <-launch:
		// Launch failed before GDB was up.
		if !ok {
			return fmt.Errorf("%s: %w", cfg.Command, errAdapterGone)
		}
		if r.Success != nil && *r.Success {
			return errors.New("the adapter answered launch before initializing")
		}
		return &requestError{command: cfg.Command, message: r.Message}
	case <-ctx.Done():
		return ctx.Err()
	}
	if cfg.configure != nil {
		cfg.configure(ctx)
	}
	s.mu.Lock()
	s.bpDirty = false
	s.mu.Unlock()
	if err := s.syncAll(ctx); err != nil {
		return err
	}
	if err := s.conn.call(ctx, "configurationDone", nil, nil); err != nil {
		return err
	}
	if err := s.conn.await(ctx, cfg.Command, launch, nil); err != nil {
		return err
	}
	s.mu.Lock()
	dirty := s.bpDirty
	s.bpDirty = false
	if s.state == stateLaunching {
		// Without stopOnEntry the proxy resumes the target; with it, a
		// stopped event (reason entry) follows.
		s.state = stateRunning
		s.notify()
	}
	s.mu.Unlock()
	if dirty {
		// Breakpoints set after the first sync.
		if err := s.syncAll(ctx); err != nil {
			return err
		}
	}
	s.mgr.broadcast(Event{Kind: "started", Actor: actor.Name, Info: s.Info()})
	return nil
}

// syncAll places every client's breakpoints and exception filters.
func (s *Session) syncAll(ctx context.Context) error {
	s.mgr.mu.Lock()
	files := map[string]bool{}
	for _, c := range s.mgr.clients {
		for f := range c.sources {
			files[f] = true
		}
	}
	s.mgr.mu.Unlock()
	list := make([]string, 0, len(files))
	for f := range files {
		list = append(list, f)
	}
	sort.Strings(list)
	return s.syncBreakpointsLocked(ctx, list, true, true, true)
}

// syncBreakpoints sends GDB the union of the clients' breakpoints in files,
// and their function, instruction and exception breakpoints as asked.
func (s *Session) syncBreakpoints(ctx context.Context, files []string, functions, instructions, exceptions bool) error {
	s.opMu.Lock()
	defer s.opMu.Unlock()
	return s.syncBreakpointsLocked(ctx, files, functions, instructions, exceptions)
}

func (s *Session) syncBreakpointsLocked(ctx context.Context, files []string, functions, instructions, exceptions bool) error {
	var errs []error
	apply := func(command string, args map[string]any, key string, bps []*Breakpoint, wire []map[string]any) {
		// Deduplicate identical wire breakpoints; every owner gets GDB's
		// answer for the one sent.
		var sent []map[string]any
		index := make([]int, len(bps))
		seen := map[string]int{}
		for i, w := range wire {
			k, _ := json.Marshal(w)
			j, ok := seen[string(k)]
			if !ok {
				j = len(sent)
				seen[string(k)] = j
				sent = append(sent, w)
			}
			index[i] = j
		}
		if sent == nil {
			sent = []map[string]any{}
		}
		args[key] = sent
		var body struct {
			Breakpoints []struct {
				ID       int    `json:"id"`
				Verified bool   `json:"verified"`
				Line     int    `json:"line"`
				Message  string `json:"message"`
			} `json:"breakpoints"`
		}
		err := s.conn.call(ctx, command, args, &body)
		s.mgr.mu.Lock()
		defer s.mgr.mu.Unlock()
		for i, b := range bps {
			j := index[i]
			switch {
			case err != nil:
				b.resetStatus(err.Error())
			case j < len(body.Breakpoints):
				r := body.Breakpoints[j]
				b.ID, b.Verified, b.Message = r.ID, r.Verified, r.Message
				b.ActualLine = 0
				if r.Line != 0 && b.Line != 0 && r.Line != b.Line {
					b.ActualLine = r.Line
				}
				if r.ID != 0 {
					s.owners[r.ID] = b
				}
			default:
				b.resetStatus("no answer for this breakpoint")
			}
		}
		if err != nil {
			errs = append(errs, err)
		}
	}
	defer s.mgr.broadcast(Event{Kind: "breakpoints"})
	condWire := func(b *Breakpoint, w map[string]any) map[string]any {
		if b.Condition != "" {
			w["condition"] = b.Condition
		}
		if b.HitCondition != "" {
			w["hitCondition"] = b.HitCondition
		}
		if b.LogMessage != "" {
			w["logMessage"] = b.LogMessage
		}
		return w
	}

	for _, f := range files {
		s.mgr.mu.Lock()
		var bps []*Breakpoint
		var wire []map[string]any
		for _, c := range s.mgr.clients {
			for _, b := range c.sources[f] {
				bps = append(bps, b)
				wire = append(wire, condWire(b, map[string]any{"line": b.Line}))
			}
		}
		s.mgr.mu.Unlock()
		apply("setBreakpoints", map[string]any{"source": map[string]any{"path": f}}, "breakpoints", bps, wire)
	}
	if functions {
		s.mgr.mu.Lock()
		var bps []*Breakpoint
		var wire []map[string]any
		for _, c := range s.mgr.clients {
			for _, b := range c.functions {
				bps = append(bps, b)
				wire = append(wire, condWire(b, map[string]any{"name": b.Function}))
			}
		}
		s.mgr.mu.Unlock()
		apply("setFunctionBreakpoints", map[string]any{}, "breakpoints", bps, wire)
	}
	if instructions {
		s.mgr.mu.Lock()
		var bps []*Breakpoint
		var wire []map[string]any
		for _, c := range s.mgr.clients {
			for _, b := range c.instructions {
				bps = append(bps, b)
				wire = append(wire, condWire(b, map[string]any{"instructionReference": b.Address}))
			}
		}
		s.mgr.mu.Unlock()
		apply("setInstructionBreakpoints", map[string]any{}, "breakpoints", bps, wire)
	}
	if exceptions {
		s.mgr.mu.Lock()
		set := map[string]bool{}
		for _, c := range s.mgr.clients {
			for _, f := range c.exceptionFilters() {
				set[f] = true
			}
		}
		s.mgr.mu.Unlock()
		filters := make([]string, 0, len(set))
		for f := range set {
			filters = append(filters, f)
		}
		sort.Strings(filters)
		if err := s.conn.call(ctx, "setExceptionBreakpoints", map[string]any{"filters": filters}, nil); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// errNotStopped and friends are run-control refusals.
var (
	errEnded      = errors.New("the debug session has ended: start a new one with debug_start")
	errNotStopped = errors.New("the target is running: pause it first")
	errLaunching  = errors.New("the debug session is still starting")
)

// resume runs command (continue, next, stepIn, stepOut) for actor and
// returns the stop count before it, for waitFor. The caller has claimed op
// and holds opMu. A threadId in args is kept (an IDE's step).
func (s *Session) resume(ctx context.Context, actor *Client, command string, args map[string]any) (int, error) {
	s.mu.Lock()
	switch s.state {
	case stateEnded:
		s.mu.Unlock()
		return 0, errEnded
	case stateLaunching:
		s.mu.Unlock()
		return 0, errLaunching
	case stateRunning:
		if command != "continue" {
			s.mu.Unlock()
			return 0, errNotStopped
		}
		// Already running: wait for its next stop.
		before := s.stops
		s.lastActor = actor.Name
		s.mu.Unlock()
		return before, nil
	}
	thread := s.stop.threadID
	before := s.stops
	prev := s.state
	s.mu.Unlock()
	if args == nil {
		args = map[string]any{}
	}
	if args["threadId"] == nil {
		if thread == 0 {
			var err error
			if thread, err = s.firstThread(ctx); err != nil {
				return 0, err
			}
		}
		args["threadId"] = thread
	}

	s.mu.Lock()
	s.state = stateRunning
	s.lastActor = actor.Name
	s.notify()
	s.mu.Unlock()
	if prev == stateStopped {
		// Frames and variables handed out at this stop are gone.
		s.mgr.broadcastExcept(actor, Event{Kind: "invalidated", Actor: actor.Name, Info: s.Info()})
	}
	if err := s.conn.call(ctx, command, args, nil); err != nil {
		s.mu.Lock()
		if s.state == stateRunning && s.stops == before {
			s.state = prev
			s.notify()
		}
		s.mu.Unlock()
		return 0, err
	}
	return before, nil
}

// waitStop waits until the session stops after the stop count before, or
// ends; it reports false if timeout passed first.
func (s *Session) waitStop(ctx context.Context, before int, timeout time.Duration) bool {
	stopped, _ := s.waitFor(ctx, before, noPreempt, timeout)
	return stopped
}

// pauseGrace is how long a pause may take to stop the target.
const pauseGrace = 5 * time.Second

// Continue resumes the target and waits up to timeout for it to stop; if
// it doesn't, it pauses it and reports reason "timeout".
func (s *Session) Continue(ctx context.Context, actor *Client, timeout time.Duration) (info SessionInfo, err error) {
	mark, err := s.begin(actor, "continue")
	if err != nil {
		return s.Info(), err
	}
	defer s.finish(actor, &info)
	s.opMu.Lock()
	before, err := s.resume(ctx, actor, "continue", nil)
	s.opMu.Unlock()
	if err != nil {
		return SessionInfo{}, err
	}
	return s.settle(ctx, actor, mark, before, timeout, "continue")
}

// settle waits for the stop after before; on timeout it pauses the target.
func (s *Session) settle(ctx context.Context, actor *Client, mark, before int, timeout time.Duration, what string) (SessionInfo, error) {
	stopped, preempted := s.waitFor(ctx, before, mark, timeout)
	switch {
	case preempted:
		return s.preemptedInfo(), nil
	case stopped:
		return s.Describe(ctx), ctx.Err()
	case ctx.Err() != nil:
		return s.Info(), ctx.Err()
	}
	s.opMu.Lock()
	defer s.opMu.Unlock()
	info, err := s.pauseLocked(ctx, actor, mark)
	if err != nil || info.Preempted != "" {
		return info, err
	}
	if info.State == stateStopped {
		info.Reason = "timeout"
		info.Description = fmt.Sprintf("%s didn't stop within %v: paused", what, timeout)
	}
	return info, nil
}

// Pause stops the running target.
func (s *Session) Pause(ctx context.Context, actor *Client) (info SessionInfo, err error) {
	mark, err := s.begin(actor, "pause")
	if err != nil {
		return s.Info(), err
	}
	defer s.finish(actor, &info)
	s.opMu.Lock()
	defer s.opMu.Unlock()
	return s.pauseLocked(ctx, actor, mark)
}

func (s *Session) pauseLocked(ctx context.Context, actor *Client, mark int) (SessionInfo, error) {
	if s.preempted(mark) {
		return s.preemptedInfo(), nil
	}
	s.mu.Lock()
	state, thread, before := s.state, s.stop.threadID, s.stops
	s.mu.Unlock()
	switch state {
	case stateEnded:
		return s.Info(), errEnded
	case stateLaunching:
		return s.Info(), errLaunching
	case stateStopped:
		return s.Describe(ctx), nil
	}
	if thread == 0 {
		thread = 1
	}
	s.mu.Lock()
	s.lastActor = actor.Name
	s.mu.Unlock()
	if err := s.conn.call(ctx, "pause", map[string]any{"threadId": thread}, nil); err != nil {
		return s.Info(), err
	}
	stopped, preempted := s.waitFor(ctx, before, mark, pauseGrace)
	if preempted {
		return s.preemptedInfo(), nil
	}
	if !stopped {
		info := s.Info()
		info.Unresponsive = true
		return info, nil
	}
	return s.Describe(ctx), nil
}

// Step steps count times in mode (over, into, out, instruction); it stops
// early when a stop isn't the step's own (a breakpoint, an exception), and
// pauses a step that doesn't finish within timeout.
func (s *Session) Step(ctx context.Context, actor *Client, mode string, count int, timeout time.Duration) (info SessionInfo, err error) {
	command := map[string]string{"over": "next", "into": "stepIn", "out": "stepOut", "instruction": "next"}[mode]
	if command == "" {
		return SessionInfo{}, fmt.Errorf("mode %q: want over, into, out or instruction", mode)
	}
	if count <= 0 {
		count = 1
	}
	mark, err := s.begin(actor, "step")
	if err != nil {
		return s.Info(), err
	}
	defer s.finish(actor, &info)
	for i := 0; i < count; i++ {
		var args map[string]any
		if mode == "instruction" {
			args = map[string]any{"granularity": "instruction"}
		}
		if s.preempted(mark) {
			return s.preemptedInfo(), nil
		}
		s.opMu.Lock()
		before, err := s.resume(ctx, actor, command, args)
		s.opMu.Unlock()
		if err != nil {
			return s.Info(), err
		}
		if info, err = s.settle(ctx, actor, mark, before, timeout, "the step"); err != nil {
			return info, err
		}
		if info.Preempted != "" || info.State != stateStopped || info.Reason != "step" {
			break
		}
	}
	return info, nil
}

// Reset resets the target through its GDB server, halted or running.
func (s *Session) Reset(ctx context.Context, actor *Client, halt bool) (info SessionInfo, err error) {
	mark, err := s.begin(actor, "reset")
	if err != nil {
		return s.Info(), err
	}
	defer s.finish(actor, &info)
	s.opMu.Lock()
	defer s.opMu.Unlock()
	s.mu.Lock()
	state, before := s.state, s.stops
	s.lastActor = actor.Name
	s.mu.Unlock()
	switch state {
	case stateEnded:
		return s.Info(), errEnded
	case stateLaunching:
		return s.Info(), errLaunching
	}
	if state == stateStopped {
		s.mgr.broadcastExcept(actor, Event{Kind: "invalidated", Actor: actor.Name, Info: s.Info()})
	}
	if err := s.conn.call(ctx, "sigo/reset", map[string]any{"halt": halt}, nil); err != nil {
		return s.Info(), err
	}
	if halt {
		stopped, preempted := s.waitFor(ctx, before, mark, pauseGrace)
		if preempted {
			return s.preemptedInfo(), nil
		}
		if !stopped {
			info := s.Info()
			info.Unresponsive = true
			return info, nil
		}
		return s.Describe(ctx), nil
	}
	s.mu.Lock()
	if s.state == stateStopped {
		s.state = stateRunning
		s.notify()
	}
	s.mu.Unlock()
	return s.Info(), nil
}

// Stop ends the session: GDB disconnects and the target is left running
// (detach) or stopped with its server, then the adapter exits.
func (s *Session) Stop(ctx context.Context, actor *Client, detach bool) error {
	if err := s.claim(actor, "stop"); err != nil {
		return err
	}
	reason := "stopped"
	if actor != nil {
		reason = "stopped by " + actor.Name
	}
	if detach {
		reason = "detached: the target runs on"
		if actor != nil {
			reason = "detached by " + actor.Name + ": the target runs on"
		}
	}
	// Before disconnecting: the adapter's terminated event ends the
	// session as soon as it disconnects.
	s.setEndReason(reason)
	s.opMu.Lock()
	defer s.opMu.Unlock()
	if s.State() != stateEnded {
		dctx, cancel := context.WithTimeout(ctx, 15*time.Second)
		err := s.conn.call(dctx, "disconnect", map[string]any{"terminateDebuggee": !detach}, nil)
		cancel()
		_ = err // the session ends either way
	}
	if s.proc != nil {
		s.proc.stop(10 * time.Second)
	}
	s.end(reason, actor)
	return nil
}

// setEndReason sets why the session ends, unless it has ended or has a
// reason already.
func (s *Session) setEndReason(reason string) {
	s.mu.Lock()
	if s.state != stateEnded && s.endReason == "" {
		s.endReason = reason
	}
	s.mu.Unlock()
}

// Console returns the end of the session's console output.
func (s *Session) Console(n int) []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return tail(s.console, n)
}
