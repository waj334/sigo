package mcpserver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"path/filepath"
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

// Manager owns the clients and the sessions: one per board (plan 14), by
// id. A session started again after a flash keeps its id.
type Manager struct {
	mu       sync.Mutex
	clients  []*Client
	sessions map[int]*Session // the latest run of each id
	last     *Session         // the latest session started or ended
	nextID   int
	// output, if set, gets every whole line of the sessions' consoles.
	output func(sess int, line string)
	// restarting: a flash ended these sessions and starts them again;
	// IDEs stay connected across it.
	restarting map[int]bool
	// startMu makes finding no session and starting one atomic, so an IDE
	// and an agent starting together share one session.
	startMu sync.Mutex
}

func newManager() *Manager {
	return &Manager{sessions: map[int]*Session{}, restarting: map[int]bool{}}
}

// Client is something that debugs through the core: the agent, an IDE.
type Client struct {
	Name    string
	mgr     *Manager
	onEvent func(Event)
	// ide: a person's debugger, which wins over agents (control.go).
	ide bool
	// onRaw, if set, gets the adapters' events as they are.
	onRaw func(*Session, *dap.Message)
	// scope: the session an IDE debugs; its breakpoints apply there only.
	// Guarded by mgr.mu.
	scope int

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

// hasIDEIn reports whether an IDE debugs session id.
func (m *Manager) hasIDEIn(id int) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.ContainsFunc(m.clients, func(c *Client) bool { return c.ide && c.scope == id })
}

// setRestarting marks a flash's restart of session id.
func (m *Manager) setRestarting(id int, v bool) {
	m.mu.Lock()
	if v {
		m.restarting[id] = true
	} else {
		delete(m.restarting, id)
	}
	m.mu.Unlock()
}

func (m *Manager) isRestarting(id int) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.restarting[id]
}

// forwardRaw gives session s's adapter event to the clients that take
// them.
func (m *Manager) forwardRaw(s *Session, msg *dap.Message) {
	m.mu.Lock()
	clients := slices.Clone(m.clients)
	m.mu.Unlock()
	for _, c := range clients {
		if c.onRaw != nil {
			c.onRaw(s, msg)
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
	m.mu.Unlock()
	for _, s := range m.Live() {
		_ = s.syncBreakpoints(ctx, files, true, true, true)
	}
}

// Live returns the sessions that haven't ended, by id.
func (m *Manager) Live() []*Session {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.liveLocked()
}

func (m *Manager) liveLocked() []*Session {
	var out []*Session
	for _, s := range m.sessions {
		if s.State() != stateEnded {
			out = append(out, s)
		}
	}
	slices.SortFunc(out, func(a, b *Session) int { return a.ID - b.ID })
	return out
}

// liveIDs returns the ids of the sessions that haven't ended; the lock is
// held.
func (m *Manager) liveIDsLocked() []int {
	var ids []int
	for _, s := range m.liveLocked() {
		ids = append(ids, s.ID)
	}
	return ids
}

// Get returns session id's latest run, ended or not, or nil.
func (m *Manager) Get(id int) *Session {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.sessions[id]
}

// Last returns the latest session started or ended, or nil.
func (m *Manager) Last() *Session {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.last
}

// Pick returns session id, or with id 0 the only open session. With
// several open and no id, it says which are open.
func (m *Manager) Pick(id int) (*Session, error) {
	if id != 0 {
		if s := m.Get(id); s != nil {
			return s, nil
		}
		return nil, fmt.Errorf("no debug session %d%s", id, m.openList())
	}
	live := m.Live()
	switch len(live) {
	case 0:
		return nil, errNoSession
	case 1:
		return live[0], nil
	}
	return nil, fmt.Errorf("several debug sessions are open: give session%s", m.openList())
}

// successor is the open session debugging ended session s's board: the
// same probe, or without probes the same target; nil for none.
func (m *Manager) successor(s *Session) *Session {
	was := s.Info()
	for _, l := range m.Live() {
		now := l.Info()
		switch {
		case was.Probe != "" && now.Probe != "":
			if strings.EqualFold(was.Probe, now.Probe) {
				return l
			}
		case was.Target != "" && was.Target == now.Target:
			return l
		}
	}
	return nil
}

// endedError is the error for a call on ended session s: how it ended,
// and the session to use instead.
func (m *Manager) endedError(s *Session) error {
	info := s.Info()
	msg := fmt.Sprintf("debug session %d has ended", s.ID)
	if info.Reason != "" {
		msg += " (" + info.Reason + ")"
	}
	if next := m.successor(s); next != nil {
		return fmt.Errorf("%s: %s debugs the same board now; use session %d", msg, next.label(), next.ID)
	}
	return fmt.Errorf("%s%s", msg, m.openList())
}

// openList names the open sessions, for errors.
func (m *Manager) openList() string {
	live := m.Live()
	if len(live) == 0 {
		return " (none is open)"
	}
	parts := make([]string, 0, len(live))
	for _, s := range live {
		parts = append(parts, s.label())
	}
	return " (open: " + strings.Join(parts, "; ") + ")"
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

// Shutdown stops the open sessions.
func (m *Manager) Shutdown() {
	var wg sync.WaitGroup
	for _, s := range m.Live() {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			_ = s.Stop(ctx, nil, false)
		}()
	}
	wg.Wait()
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

	// Session scopes it to one debug session; 0 is every session.
	Session int `json:"session,omitempty" jsonschema:"the debug session it applies to (0 or omitted: every session)"`

	// Its status, in the open session it applies to; see Placements.
	ID         int    `json:"id,omitempty"`
	Verified   bool   `json:"verified"`
	ActualLine int    `json:"actualLine,omitempty" jsonschema:"the line GDB placed it on, when not the one asked for"`
	Message    string `json:"message,omitempty"`
	// Placements: its status in each open session, when it applies to
	// several.
	Placements []Placement `json:"placements,omitempty" jsonschema:"its status in each open session, when it applies to several (verified is then true only if placed in all)"`
	// ChangedBy: the user changed this breakpoint in the IDE.
	ChangedBy string `json:"changedBy,omitempty" jsonschema:"ide when the user changed it in the IDE"`

	// placed is GDB's answer in each session, by session id; note is a
	// status no session gave (removed in the IDE). Guarded by the
	// manager's lock.
	placed map[int]Placement
	note   string
}

// Placement is a breakpoint's status in one session.
type Placement struct {
	Session    int    `json:"session"`
	ID         int    `json:"id,omitempty"`
	Verified   bool   `json:"verified"`
	ActualLine int    `json:"actualLine,omitempty"`
	Message    string `json:"message,omitempty"`
	// File: the source file GDB placed a function breakpoint in.
	File string `json:"file,omitempty"`
}

func (b *Breakpoint) key() string {
	var k string
	switch {
	case b.Function != "":
		k = "f:" + b.Function
	case b.Address != "":
		k = "a:" + strings.ToLower(b.Address)
	default:
		k = fmt.Sprintf("s:%s:%d", b.File, b.Line)
	}
	if b.Session != 0 {
		k = fmt.Sprintf("%d|%s", b.Session, k)
	}
	return k
}

// appliesTo reports whether b is placed in session id.
func (b *Breakpoint) appliesTo(id int) bool { return b.Session == 0 || b.Session == id }

// in returns b's status in session id; the manager's lock is held.
func (b *Breakpoint) in(id int) Placement {
	if p, ok := b.placed[id]; ok {
		return p
	}
	msg := pendingMessage
	if b.note != "" {
		msg = b.note
	}
	return Placement{Session: id, Message: msg}
}

// setPlaced records GDB's answer in session id; the manager's lock is
// held.
func (b *Breakpoint) setPlaced(id int, p Placement) {
	if b.placed == nil {
		b.placed = map[int]Placement{}
	}
	p.Session = id
	b.placed[id] = p
	b.note = ""
}

// resetStatus forgets every placement, with msg as the status.
func (b *Breakpoint) resetStatus(msg string) {
	b.placed = nil
	b.note = msg
	if msg == pendingMessage {
		b.note = ""
	}
}

// view is a copy of b for a client, with its status in the open sessions
// it applies to; the manager's lock is held.
func (b *Breakpoint) view(live []int) Breakpoint {
	cp := *b
	cp.placed, cp.note = nil, ""
	cp.ID, cp.Verified, cp.ActualLine, cp.Message, cp.Placements = 0, false, 0, "", nil
	var ids []int
	for _, id := range live {
		if b.appliesTo(id) {
			ids = append(ids, id)
		}
	}
	switch len(ids) {
	case 0:
		cp.Message = pendingMessage
		if b.note != "" {
			cp.Message = b.note
		} else if b.Session != 0 {
			cp.Message = fmt.Sprintf("pending: placed when debug session %d is open", b.Session)
		}
	case 1:
		p := b.in(ids[0])
		cp.ID, cp.Verified, cp.ActualLine, cp.Message = p.ID, p.Verified, p.ActualLine, p.Message
	default:
		cp.Verified = true
		for _, id := range ids {
			p := b.in(id)
			cp.Placements = append(cp.Placements, p)
			cp.Verified = cp.Verified && p.Verified
		}
	}
	return cp
}

// pendingMessage is the status of a breakpoint no session has placed.
const pendingMessage = "pending: placed when a debug session starts"

// SetBreakpoints adds or replaces (by session, file and line, function or
// address) c's breakpoints, removes those in clear (one without a session
// in every session), and sets its exception filters when exceptions isn't
// nil; each open session's GDB gets the union of every client's that apply
// to it. An IDE's breakpoints apply to its session.
func (c *Client) SetBreakpoints(ctx context.Context, set, clear []Breakpoint, clearAll bool, exceptions []string) error {
	m := c.mgr
	m.mu.Lock()
	files := map[string]bool{}
	var fn, ins bool
	// scopes: the sessions the changes apply to; 0 is all of them.
	scopes := map[int]bool{}
	if c.scope != 0 {
		for i := range set {
			set[i].Session = c.scope
		}
		for i := range clear {
			clear[i].Session = c.scope
		}
	}
	if clearAll {
		scopes[0] = true
		for f := range c.sources {
			files[f] = true
		}
		c.sources = map[string][]*Breakpoint{}
		fn, ins = len(c.functions) > 0, len(c.instructions) > 0
		c.functions, c.instructions = nil, nil
	}
	// remove deletes the breakpoints matching want: its key, or with no
	// session, its location in any session.
	remove := func(want Breakpoint, anySession bool) {
		k := want.key()
		match := func(b *Breakpoint) bool {
			if b.key() == k {
				return true
			}
			if !anySession || want.Session != 0 {
				return false
			}
			cp := *b
			cp.Session = 0
			return cp.key() == k
		}
		del := func(b *Breakpoint) bool {
			if match(b) {
				scopes[b.Session] = true
				return true
			}
			return false
		}
		for f, list := range c.sources {
			if n := len(list); n > 0 {
				list = slices.DeleteFunc(list, del)
				if len(list) != n {
					files[f] = true
					c.sources[f] = list
				}
			}
		}
		if n := len(c.functions); n > 0 {
			c.functions = slices.DeleteFunc(c.functions, del)
			fn = fn || len(c.functions) != n
		}
		if n := len(c.instructions); n > 0 {
			c.instructions = slices.DeleteFunc(c.instructions, del)
			ins = ins || len(c.instructions) != n
		}
	}
	for _, b := range clear {
		remove(b, true)
	}
	for _, b := range set {
		b := b
		remove(b, false)
		scopes[b.Session] = true
		b.placed, b.note, b.Placements = nil, "", nil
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
		scopes[0] = true
	}
	for f, list := range c.sources {
		if len(list) == 0 {
			delete(c.sources, f)
		}
	}
	live := m.liveLocked()
	m.mu.Unlock()
	defer m.broadcast(Event{Kind: "breakpoints", Actor: c.Name})
	fileList := make([]string, 0, len(files))
	for f := range files {
		fileList = append(fileList, f)
	}
	sort.Strings(fileList)
	var errs []error
	for _, s := range live {
		if !scopes[0] && !scopes[s.ID] {
			continue
		}
		s.mu.Lock()
		switch s.state {
		case stateEnded:
			s.mu.Unlock()
			continue
		case stateLaunching:
			// start places every breakpoint before the target runs.
			s.bpDirty = true
			s.mu.Unlock()
			continue
		}
		s.mu.Unlock()
		if err := s.syncBreakpoints(ctx, fileList, fn, ins, exc); err != nil {
			errs = append(errs, fmt.Errorf("session %d: %w", s.ID, err))
		}
	}
	return errors.Join(errs...)
}

// TakeRemovedByIDE returns the breakpoints of c the user removed in an IDE
// since the last call.
func (c *Client) TakeRemovedByIDE() []Breakpoint {
	c.mgr.mu.Lock()
	defer c.mgr.mu.Unlock()
	var out []Breakpoint
	for _, b := range c.removedByIDE {
		out = append(out, b.view(nil))
	}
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

// Breakpoints returns copies of c's breakpoints, with their status in the
// open sessions, and its exception filters.
func (c *Client) Breakpoints() ([]Breakpoint, []string) {
	m := c.mgr
	m.mu.Lock()
	defer m.mu.Unlock()
	live := m.liveIDsLocked()
	var out []Breakpoint
	files := make([]string, 0, len(c.sources))
	for f := range c.sources {
		files = append(files, f)
	}
	sort.Strings(files)
	for _, f := range files {
		list := slices.Clone(c.sources[f])
		sort.SliceStable(list, func(i, j int) bool {
			if list[i].Line != list[j].Line {
				return list[i].Line < list[j].Line
			}
			return list[i].Session < list[j].Session
		})
		for _, b := range list {
			out = append(out, b.view(live))
		}
	}
	for _, b := range c.functions {
		out = append(out, b.view(live))
	}
	for _, b := range c.instructions {
		out = append(out, b.view(live))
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
	// Target and Probe tell sessions apart: the target file (and core)
	// and the probe it was started with.
	Target string `json:"target,omitempty" jsonschema:"the target.yaml (and core) the session debugs"`
	Probe  string `json:"probe,omitempty" jsonschema:"the probe or device the session was started with"`
	// ReplacedBy: an ended session's successor on the same board.
	ReplacedBy int `json:"replacedBy,omitempty" jsonschema:"for an ended session: the open session that debugs the same board now"`
	// Restarts counts flashes that started the session again.
	Restarts int `json:"restarts,omitempty" jsonschema:"times flash started this session again on new firmware"`
	// Error: a call on several sessions failed on this one.
	Error string `json:"error,omitempty" jsonschema:"why a call on several sessions failed on this one"`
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
	targetLost  bool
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
	// target and probe: from the launch arguments, to tell sessions apart.
	target, probe string
	restarts      int
}

type stopInfo struct {
	reason, description string
	threadID            int
	hitIDs              []int
}

// newSession starts a session on the adapter at r and w. A restart passes
// the session it replaces, whose id it keeps.
func newSession(m *Manager, r io.Reader, w io.Writer, proc *adapterProc, dir string, restarts *Session) *Session {
	m.mu.Lock()
	s := &Session{mgr: m, proc: proc, dir: dir, state: stateLaunching,
		changed: make(chan struct{}), initialized: make(chan struct{}), owners: map[int]*Breakpoint{}}
	if restarts != nil {
		s.ID = restarts.ID
		restarts.mu.Lock()
		s.restarts = restarts.restarts + 1
		s.target, s.probe = restarts.target, restarts.probe
		restarts.mu.Unlock()
	} else {
		m.nextID++
		s.ID = m.nextID
	}
	m.sessions[s.ID] = s
	m.last = s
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
	defer s.mgr.forwardRaw(s, m)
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
				Source   struct {
					Path string `json:"path"`
				} `json:"source"`
			} `json:"breakpoint"`
		}
		_ = json.Unmarshal(m.Body, &b)
		s.mgr.mu.Lock()
		if bp := s.owners[b.Breakpoint.ID]; bp != nil {
			p := bp.in(s.ID)
			p.ID = b.Breakpoint.ID
			p.Verified = b.Breakpoint.Verified
			p.Message = b.Breakpoint.Message
			if b.Breakpoint.Line != 0 && b.Breakpoint.Line != bp.Line {
				p.ActualLine = b.Breakpoint.Line
			}
			if bp.Function != "" && b.Breakpoint.Source.Path != "" {
				p.File = b.Breakpoint.Source.Path
			}
			bp.setPlaced(s.ID, p)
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
		if strings.HasPrefix(l, "Lost connection to the target") {
			s.targetLost = true
		}
		if strings.HasPrefix(l, dap.ImageMismatchWarning) {
			s.warning = strings.TrimPrefix(l, "Warning: ")
		}
		if m := debuggingLine.FindStringSubmatch(l); m != nil && s.backend == "" {
			s.backend = m[1]
		}
		if s.mgr.output != nil {
			s.mgr.output(s.ID, l)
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
		case reason != "" && s.targetLost:
			reason = "lost connection to the target"
		case reason != "":
		case s.serverGone:
			reason = "the GDB server exited"
		case s.targetLost:
			reason = "lost connection to the target"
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
	m := s.mgr
	m.mu.Lock()
	if m.sessions[s.ID] == s {
		// Its placements are gone with its GDB; a restart places them again.
		for _, c := range m.clients {
			c.eachBreakpoint(func(b *Breakpoint) { delete(b.placed, s.ID) })
		}
		m.last = s
	}
	m.mu.Unlock()
	m.broadcast(Event{Kind: "ended", Info: s.Info()})
}

// eachBreakpoint calls fn on each of c's breakpoints; the manager's lock is
// held.
func (c *Client) eachBreakpoint(fn func(*Breakpoint)) {
	for _, list := range c.sources {
		for _, b := range list {
			fn(b)
		}
	}
	for _, b := range c.functions {
		fn(b)
	}
	for _, b := range c.instructions {
		fn(b)
	}
}

// label names the session in messages: its id, target and probe.
func (s *Session) label() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	l := fmt.Sprintf("session %d", s.ID)
	var extra []string
	if s.target != "" {
		extra = append(extra, s.target)
	}
	if s.probe != "" {
		extra = append(extra, "probe "+s.probe)
	}
	if len(extra) > 0 {
		l += " (" + strings.Join(extra, ", ") + ")"
	}
	return l
}

// Info returns the session's state, without a location: see Describe.
func (s *Session) Info() SessionInfo {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.infoLocked()
}

func (s *Session) infoLocked() SessionInfo {
	info := SessionInfo{ID: s.ID, State: s.state, Target: s.target, Probe: s.probe, Restarts: s.restarts,
		LastActor: s.lastActor, ExitCode: s.exitCode, Warning: s.warning}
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
	if s.restarts == 0 {
		s.target, s.probe = launchLabel(s.dir, cfg.Args)
	}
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

// launchLabel returns the target file (with its core) and the probe in
// sigoc dap's launch arguments.
func launchLabel(dir string, args []string) (target, probe string) {
	var core string
	for i := 0; i < len(args); i++ {
		a := args[i]
		name, value, hasValue := strings.Cut(a, "=")
		switch name {
		case "--probe", "--device-id", "--core":
			if !hasValue && i+1 < len(args) {
				value = args[i+1]
				i++
			}
			if name == "--core" {
				core = value
			} else if probe == "" {
				probe = value
			}
			continue
		}
		if ext := filepath.Ext(a); !strings.HasPrefix(a, "-") && (ext == ".yaml" || ext == ".yml") {
			target = a
			if rel, err := filepath.Rel(dir, a); err == nil && !strings.HasPrefix(rel, "..") {
				target = rel
			}
		}
	}
	if core != "" {
		if target == "" {
			target = "target.yaml"
		}
		target += " core " + core
	}
	// The directory's name tells apart sessions of several projects, or of
	// the default target.
	if base := filepath.Base(dir); dir != "" && base != "." && base != string(filepath.Separator) {
		if target == "" {
			target = base
		} else {
			target = base + "/" + target
		}
	}
	return target, probe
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
				Source   struct {
					Path string `json:"path"`
				} `json:"source"`
			} `json:"breakpoints"`
		}
		err := s.conn.call(ctx, command, args, &body)
		s.mgr.mu.Lock()
		defer s.mgr.mu.Unlock()
		for i, b := range bps {
			j := index[i]
			switch {
			case err != nil:
				b.setPlaced(s.ID, Placement{Message: err.Error()})
			case j < len(body.Breakpoints):
				r := body.Breakpoints[j]
				p := Placement{ID: r.ID, Verified: r.Verified, Message: r.Message}
				if r.Line != 0 && b.Line != 0 && r.Line != b.Line {
					p.ActualLine = r.Line
				}
				if b.Function != "" {
					p.File, p.ActualLine = r.Source.Path, r.Line
				}
				b.setPlaced(s.ID, p)
				if r.ID != 0 {
					s.owners[r.ID] = b
				}
			default:
				b.setPlaced(s.ID, Placement{Message: "no answer for this breakpoint"})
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
				if !b.appliesTo(s.ID) {
					continue
				}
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
				if !b.appliesTo(s.ID) {
					continue
				}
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
				if !b.appliesTo(s.ID) {
					continue
				}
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
	if timeout <= 0 {
		// Not waiting: the target runs on.
		return s.Info(), nil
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
