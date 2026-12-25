package mcpserver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"pkg.si-go.dev/sigo/debugger/dap"
)

// The DAP front end (plan 12): an IDE's debugger on the session core, under
// 'sigoc daemon'. To the IDE it is sigoc dap: launch and attach start the
// session, or join the one open (the agent's). Breakpoints and run control
// go through the core, so they combine with the agent's (control.go); the
// rest (stacks, variables, evaluate, memory) goes to the session's adapter
// as it is, so both see the same handles. The adapter's events come back
// to the IDE, the agent's stops included; the agent's source breakpoints
// are added to the IDE's list, where the user may change or remove them.

// ideFront serves one IDE connection.
type ideFront struct {
	srv *Server
	c   *Client
	out *outQueue

	ctx    context.Context
	cancel context.CancelFunc

	configured chan struct{}
	configOnce sync.Once

	mu sync.Mutex
	// sessID: the session the IDE debugs, once it launched or attached;
	// other sessions' events don't reach it.
	sessID int
	// inSession: launch or attach was answered; events go to the IDE.
	inSession  bool
	owns       bool // the IDE started the session
	terminated bool
	nextID     int
	// own maps the IDE's breakpoints to the ids it was given, with what it
	// was last told.
	own map[*Breakpoint]bpSent
	// foreign: other clients' source breakpoints added to the IDE's list,
	// by owner and key.
	foreign map[string]bpSent
}

// bpSent is a breakpoint as the IDE last heard of it.
type bpSent struct {
	id    int
	owner string
	// fn: an agent's function breakpoint, shown in the IDE on the line GDB
	// placed it on.
	fn       string
	file     string
	line     int
	verified bool
	actual   int
	message  string
}

// ideStartTimeout bounds an IDE's launch: building and programming.
const ideStartTimeout = 10 * time.Minute

// ServeDAP serves an IDE's DAP connection until it disconnects.
func (s *Server) ServeDAP(ctx context.Context, r io.Reader, w io.Writer, name string) {
	f := &ideFront{srv: s, out: newOutQueue(w), configured: make(chan struct{}),
		own: map[*Breakpoint]bpSent{}, foreign: map[string]bpSent{}}
	f.ctx, f.cancel = context.WithCancel(ctx)
	defer f.cancel()
	f.c = s.mgr.addClient(&Client{Name: name, ide: true, onEvent: f.onEvent, onRaw: f.onRaw})
	go f.out.run()
	defer f.close()

	reader := dap.NewReader(r)
	for {
		m, err := reader.ReadMessage()
		if err != nil {
			return
		}
		if m.Type != "request" {
			continue
		}
		if f.handle(m) {
			return
		}
	}
}

// close ends the IDE's part: control goes back, its breakpoints leave GDB,
// and a session it started, that it didn't disconnect from, ends.
func (f *ideFront) close() {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	f.mu.Lock()
	owns, done := f.owns, f.terminated
	f.mu.Unlock()
	if sess, err := f.session(); err == nil {
		sess.releaseIDE()
		if owns && !done {
			_ = sess.Stop(ctx, f.c, false)
		}
	}
	f.srv.mgr.RemoveClient(ctx, f.c)
	f.out.close()
}

func (f *ideFront) respond(m *dap.Message, body any, err error) {
	r := &dap.Message{Type: "response", RequestSeq: m.Seq, Command: m.Command, Success: dap.Bool(err == nil)}
	if err != nil {
		r.Message = err.Error()
	}
	if body != nil && err == nil {
		r.Body, _ = json.Marshal(body)
	}
	f.out.push(r)
}

func (f *ideFront) event(name string, body any) {
	m := &dap.Message{Type: "event", Event: name}
	if body != nil {
		m.Body, _ = json.Marshal(body)
	}
	f.out.push(m)
}

func (f *ideFront) output(text string) {
	f.event("output", map[string]any{"category": "console", "output": text + "\n"})
}

// handle serves a request; it reports true when the IDE is done.
func (f *ideFront) handle(m *dap.Message) bool {
	switch m.Command {
	case "initialize":
		// As sigoc dap: initialized follows launch, once GDB is attached
		// (an IDE may take it to mean programming is done).
		f.respond(m, dap.Capabilities(), nil)
	case "configurationDone":
		f.configOnce.Do(func() { close(f.configured) })
		f.respond(m, nil, nil)
	case "launch", "attach":
		go f.launch(m)
	case "disconnect", "terminate":
		return f.disconnect(m)
	case "setBreakpoints":
		body, err := f.setBreakpoints(m.Arguments)
		f.respond(m, body, err)
	case "setFunctionBreakpoints":
		body, err := f.setFunctionBreakpoints(m.Arguments)
		f.respond(m, body, err)
	case "setInstructionBreakpoints":
		body, err := f.setInstructionBreakpoints(m.Arguments)
		f.respond(m, body, err)
	case "setExceptionBreakpoints":
		var args struct {
			Filters []string `json:"filters"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		if args.Filters == nil {
			args.Filters = []string{}
		}
		f.respond(m, nil, f.c.SetBreakpoints(f.ctx, nil, nil, false, args.Filters))
	case "continue", "next", "stepIn", "stepOut":
		go f.resume(m)
	case "pause", "sigo/reset", "restart":
		go f.forwardControl(m)
	case "sigo/handControl":
		// The user hands run control to the agent without resuming.
		sess, err := f.session()
		if err == nil {
			sess.releaseIDE()
		}
		f.respond(m, nil, err)
	default:
		go f.forward(m)
	}
	return false
}

// session returns the IDE's session, while it is open.
func (f *ideFront) session() (*Session, error) {
	f.mu.Lock()
	id := f.sessID
	f.mu.Unlock()
	if id != 0 {
		if s := f.srv.mgr.Get(id); s != nil && s.State() != stateEnded {
			return s, nil
		}
	}
	return nil, errors.New("no debug session: launch or attach first")
}

// debugs records that the IDE debugs session id: its breakpoints apply
// there, and that session's events reach it.
func (f *ideFront) debugs(id int) {
	f.mu.Lock()
	f.sessID = id
	f.mu.Unlock()
	f.srv.mgr.mu.Lock()
	f.c.scope = id
	f.srv.mgr.mu.Unlock()
}

// launch starts a session with the IDE's arguments, or joins the open one
// for the same board (see openIDESession).
func (f *ideFront) launch(m *dap.Message) {
	var args dap.LaunchArguments
	if len(m.Arguments) > 0 {
		if err := json.Unmarshal(m.Arguments, &args); err != nil {
			f.respond(m, nil, fmt.Errorf("%s arguments: %w", m.Command, err))
			return
		}
	}
	dir, err := f.srv.project.dir(args.Cwd)
	if err != nil {
		f.respond(m, nil, fmt.Errorf("cwd: %w (sigoc daemon serves %s)", err, f.srv.project.root))
		return
	}
	sess, existing, err := f.srv.openIDESession(dir, args.Args)
	if err != nil {
		f.respond(m, nil, err)
		return
	}
	if existing != nil {
		f.debugs(existing.ID)
		f.join(m, existing)
		return
	}
	f.debugs(sess.ID)
	f.mu.Lock()
	f.owns, f.inSession = true, true
	f.mu.Unlock()
	ctx, cancel := context.WithTimeout(f.ctx, ideStartTimeout)
	defer cancel()
	cfg := launchConfig{Command: m.Command, Args: args.Args, StopOnEntry: args.StopOnEntry, configure: f.configure}
	cfg = f.srv.keptConfig(ctx, sess.ID, dir, cfg)
	if err := sess.start(ctx, f.c, cfg); err != nil {
		console := sess.Console(30)
		sess.setEndReason("failed to start: " + firstLine(err.Error()))
		_ = sess.Stop(context.Background(), nil, false)
		msg := err.Error()
		if len(console) > 0 {
			msg += "\n" + joinLines(console)
		}
		f.respond(m, nil, errors.New(msg))
		return
	}
	f.respond(m, nil, nil)
	f.control(sess.Info())
	f.diffBreakpoints()
}

// configure asks the IDE for its breakpoints (the initialized event) and
// waits for its configurationDone, so they're placed before the target
// runs.
func (f *ideFront) configure(ctx context.Context) {
	f.event("initialized", nil)
	select {
	case <-f.configured:
	case <-time.After(ideConfigureTimeout):
	case <-ctx.Done():
	}
}

// ideConfigureTimeout bounds the wait for an IDE's configurationDone.
const ideConfigureTimeout = 30 * time.Second

// join answers launch or attach by joining sess, and tells the IDE where
// the target is.
func (f *ideFront) join(m *dap.Message, sess *Session) {
	f.mu.Lock()
	f.inSession = true
	f.mu.Unlock()
	f.configure(f.ctx)
	f.respond(m, nil, nil)
	info := sess.Info()
	f.output(fmt.Sprintf("Joined the debug session the %s started (%s).", orName(info.LastActor, "agent"), info.State))
	if info.State == stateStopped {
		f.event("stopped", map[string]any{"reason": info.Reason, "description": info.Description,
			"threadId": info.ThreadID, "allThreadsStopped": true})
	}
	f.control(info)
	f.diffBreakpoints()
}

func orName(name, def string) string {
	if name == "" {
		return def
	}
	return name
}

// disconnect ends the session the IDE started (terminate: the target
// stops; disconnect: as asked, a launched target stopping by default), or
// leaves one it joined. terminate ends even a joined session: the user
// pressed Stop.
func (f *ideFront) disconnect(m *dap.Message) bool {
	var args struct {
		TerminateDebuggee *bool `json:"terminateDebuggee"`
	}
	_ = json.Unmarshal(m.Arguments, &args)
	f.mu.Lock()
	owns := f.owns
	f.terminated = true
	f.mu.Unlock()
	sess, _ := f.session()
	if sess != nil && (owns || m.Command == "terminate") {
		detach := args.TerminateDebuggee != nil && !*args.TerminateDebuggee
		ctx, cancel := context.WithTimeout(f.ctx, 20*time.Second)
		_ = sess.Stop(ctx, f.c, detach)
		cancel()
	}
	f.respond(m, nil, nil)
	if m.Command == "terminate" {
		// The IDE follows with disconnect.
		f.mu.Lock()
		f.owns = false
		f.mu.Unlock()
		return false
	}
	return true
}

// resume runs the IDE's continue or step: it takes control from (or, on
// continue, hands it back to) the agent.
func (f *ideFront) resume(m *dap.Message) {
	sess, err := f.session()
	if err != nil {
		f.respond(m, nil, err)
		return
	}
	op := "step"
	if m.Command == "continue" {
		op = "continue"
	}
	if err := sess.claim(f.c, op); err != nil {
		f.respond(m, nil, err)
		return
	}
	args := map[string]any{}
	if len(m.Arguments) > 0 {
		_ = json.Unmarshal(m.Arguments, &args)
	}
	ctx, cancel := context.WithTimeout(f.ctx, debugCallTimeout)
	defer cancel()
	sess.opMu.Lock()
	_, err = sess.resume(ctx, f.c, m.Command, args)
	sess.opMu.Unlock()
	if errors.Is(err, errNotStopped) {
		err = errors.New("the target is running")
	}
	var body any
	if m.Command == "continue" && err == nil {
		body = map[string]any{"allThreadsContinued": true}
	}
	f.respond(m, body, err)
}

// forwardControl passes pause, reset and restart to the adapter, as the
// IDE's run control.
func (f *ideFront) forwardControl(m *dap.Message) {
	sess, err := f.session()
	if err != nil {
		f.respond(m, nil, err)
		return
	}
	if err := sess.claim(f.c, "pause"); err != nil {
		f.respond(m, nil, err)
		return
	}
	sess.mu.Lock()
	sess.lastActor = f.c.Name
	sess.mu.Unlock()
	f.forwardTo(sess, m)
}

// forward passes a request to the session's adapter and its answer back.
func (f *ideFront) forward(m *dap.Message) {
	sess, err := f.session()
	if err != nil {
		f.respond(m, nil, err)
		return
	}
	f.forwardTo(sess, m)
}

func (f *ideFront) forwardTo(sess *Session, m *dap.Message) {
	var args any
	if len(m.Arguments) > 0 {
		args = m.Arguments
	}
	ch, err := sess.conn.send(m.Command, args)
	if err != nil {
		f.respond(m, nil, err)
		return
	}
	select {
	case r, ok := <-ch:
		if !ok {
			f.respond(m, nil, errAdapterGone)
			return
		}
		r.RequestSeq = m.Seq
		f.out.push(r)
	case <-f.ctx.Done():
	}
}

// --- events ---

// onRaw gets the adapters' events: the IDE hears its session's as from
// sigoc dap, but for those the front end makes itself.
func (f *ideFront) onRaw(sess *Session, m *dap.Message) {
	f.mu.Lock()
	mine := sess.ID == f.sessID
	f.mu.Unlock()
	if !mine {
		return
	}
	switch m.Event {
	case "initialized", "breakpoint", "terminated":
		return
	case "exited":
		// The old session's end while an agent's flash restarts it: the
		// IDE stays (an IDE ends its session on exited).
		if f.srv.mgr.isRestarting(sess.ID) {
			return
		}
	}
	f.mu.Lock()
	in := f.inSession
	c := *m
	if in && m.Event == "stopped" {
		c.Body = f.ideBreakpointIDs(m.Body)
	}
	f.mu.Unlock()
	if in {
		f.out.push(&c)
	}
}

// ideBreakpointIDs rewrites a stopped event's hitBreakpointIds, the core's
// ids, to the ids the IDE knows those breakpoints by; f.mu is held, and the
// manager's lock is taken after it, as diffBreakpoints does. An id the IDE
// was never told of is dropped.
func (f *ideFront) ideBreakpointIDs(body json.RawMessage) json.RawMessage {
	var fields map[string]json.RawMessage
	var hit []int
	if json.Unmarshal(body, &fields) != nil || json.Unmarshal(fields["hitBreakpointIds"], &hit) != nil || len(hit) == 0 {
		return body
	}
	byCore := map[int]int{}
	f.srv.mgr.mu.Lock()
	for b, sent := range f.own {
		byCore[b.in(f.sessID).ID] = sent.id
	}
	for _, c := range f.srv.mgr.clients {
		for _, list := range c.sources {
			for _, b := range list {
				if sent, ok := f.foreign[c.Name+"|"+b.key()]; ok {
					byCore[b.in(f.sessID).ID] = sent.id
				}
			}
		}
	}
	f.srv.mgr.mu.Unlock()
	ids := []int{}
	for _, id := range hit {
		if ide, ok := byCore[id]; ok && id != 0 {
			ids = append(ids, ide)
		}
	}
	if len(ids) == 0 {
		delete(fields, "hitBreakpointIds")
	} else {
		fields["hitBreakpointIds"], _ = json.Marshal(ids)
	}
	out, err := json.Marshal(fields)
	if err != nil {
		return body
	}
	return out
}

// onEvent gets the core's events.
func (f *ideFront) onEvent(e Event) {
	f.mu.Lock()
	// Another session's events aren't the IDE's.
	in := f.inSession && e.Info.ID == f.sessID
	f.mu.Unlock()
	switch e.Kind {
	case "breakpoints":
		// Not on the adapter's goroutine: the diff reads the core.
		go f.diffBreakpoints()
	case "control":
		if in {
			f.control(e.Info)
		}
	case "invalidated":
		// Another client resumed the target: what the IDE shows is gone.
		if in && e.Actor != f.c.Name {
			f.event("continued", map[string]any{"threadId": e.Info.ThreadID, "allThreadsContinued": true})
		}
	case "started":
		if in && e.Actor != f.c.Name {
			f.output(fmt.Sprintf("The %s started the debug session again.", e.Actor))
			f.event("continued", map[string]any{"threadId": 0, "allThreadsContinued": true})
			if e.Info.State == stateStopped {
				f.event("stopped", map[string]any{"reason": e.Info.Reason, "threadId": e.Info.ThreadID, "allThreadsStopped": true})
			}
		}
	case "ended":
		if !in {
			return
		}
		if f.srv.mgr.isRestarting(e.Info.ID) {
			f.output("The agent is programming the board; the debug session starts again on the new firmware.")
			return
		}
		f.mu.Lock()
		f.inSession = false
		f.owns = false
		f.mu.Unlock()
		if e.Info.Reason != "" {
			f.output("Debug session ended: " + e.Info.Reason)
		}
		f.event("terminated", nil)
	}
}

// control tells the IDE who drives the target (sigo/control): "ide" (the
// user, from a pause, step or reset until they continue), "agent" (an agent
// call is running the target) or "", with the agents connected.
func (f *ideFront) control(info SessionInfo) {
	agents := 0
	if f.srv.mcp != nil {
		for range f.srv.mcp.Sessions() {
			agents++
		}
	}
	f.event("sigo/control", map[string]any{"controller": info.Controller, "lastActor": info.LastActor, "agents": agents})
}

// --- breakpoints ---

type sourceBreakpointArg struct {
	Line         int    `json:"line"`
	Condition    string `json:"condition,omitempty"`
	HitCondition string `json:"hitCondition,omitempty"`
	LogMessage   string `json:"logMessage,omitempty"`
}

// setBreakpoints replaces the IDE's breakpoints in a file. Lines where
// another client's breakpoint was added to the IDE's list stay that
// client's: a changed condition changes it, and a missing one means the
// user removed it.
func (f *ideFront) setBreakpoints(raw json.RawMessage) (any, error) {
	var args struct {
		Source struct {
			Path string `json:"path"`
		} `json:"source"`
		Breakpoints []sourceBreakpointArg `json:"breakpoints"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return nil, err
	}
	file := args.Source.Path
	if file == "" {
		return nil, errors.New("setBreakpoints: no source path")
	}
	file = filepath.Clean(file)

	// The other clients' breakpoints the IDE lists in this file.
	f.mu.Lock()
	listed := map[int]string{} // line: foreign key
	for k, b := range f.foreign {
		if b.file == file {
			listed[b.line] = k
		}
	}
	f.mu.Unlock()

	kept := map[string]sourceBreakpointArg{}
	var own []Breakpoint
	for _, a := range args.Breakpoints {
		if k, ok := listed[a.Line]; ok {
			kept[k] = a
			continue
		}
		own = append(own, Breakpoint{File: file, Line: a.Line, Condition: a.Condition, HitCondition: a.HitCondition, LogMessage: a.LogMessage})
	}

	// Changes to the other clients' breakpoints.
	for _, k := range sortedKeys(listed) {
		key := listed[k]
		f.mu.Lock()
		sent := f.foreign[key]
		f.mu.Unlock()
		owner, cur, ok := f.findForeign(sent)
		if !ok {
			continue
		}
		a, stays := kept[key]
		switch {
		case !stays:
			_ = owner.SetBreakpoints(f.ctx, nil, []Breakpoint{cur}, false, nil)
			f.srv.mgr.mu.Lock()
			cur.resetStatus("removed in the IDE")
			owner.removedByIDE = append(owner.removedByIDE, cur)
			f.srv.mgr.mu.Unlock()
			f.mu.Lock()
			delete(f.foreign, key)
			f.mu.Unlock()
		case a.Condition != cur.Condition || a.HitCondition != cur.HitCondition || a.LogMessage != cur.LogMessage:
			cur.Condition, cur.HitCondition, cur.LogMessage, cur.ChangedBy = a.Condition, a.HitCondition, a.LogMessage, "ide"
			_ = owner.SetBreakpoints(f.ctx, []Breakpoint{cur}, nil, false, nil)
		}
	}

	// The IDE's own.
	var clear []Breakpoint
	f.srv.mgr.mu.Lock()
	for _, b := range f.c.sources[file] {
		clear = append(clear, *b)
	}
	f.srv.mgr.mu.Unlock()
	err := f.c.SetBreakpoints(f.ctx, own, clear, false, nil)

	// The answer, in the IDE's order.
	f.mu.Lock()
	defer f.mu.Unlock()
	f.srv.mgr.mu.Lock()
	defer f.srv.mgr.mu.Unlock()
	out := make([]map[string]any, 0, len(args.Breakpoints))
	for _, a := range args.Breakpoints {
		if key, ok := listed[a.Line]; ok {
			if sent, ok := f.foreign[key]; ok {
				out = append(out, f.wire(sent))
				continue
			}
		}
		var bp *Breakpoint
		for _, b := range f.c.sources[file] {
			if b.Line == a.Line {
				bp = b
				break
			}
		}
		if bp == nil {
			out = append(out, map[string]any{"verified": false, "line": a.Line, "message": "not set"})
			continue
		}
		out = append(out, f.wire(f.sentOwn(bp)))
	}
	return map[string]any{"breakpoints": out}, err
}

// findForeign returns the owner of a listed breakpoint and a copy of it.
func (f *ideFront) findForeign(sent bpSent) (*Client, Breakpoint, bool) {
	for _, c := range f.srv.mgr.clientList() {
		if c.Name != sent.owner || c == f.c {
			continue
		}
		f.srv.mgr.mu.Lock()
		if sent.fn != "" {
			for _, b := range c.functions {
				if b.Function == sent.fn {
					cp := *b
					f.srv.mgr.mu.Unlock()
					return c, cp, true
				}
			}
		}
		for _, b := range c.sources[sent.file] {
			if sent.fn == "" && b.Line == sent.line {
				cp := *b
				f.srv.mgr.mu.Unlock()
				return c, cp, true
			}
		}
		f.srv.mgr.mu.Unlock()
	}
	return nil, Breakpoint{}, false
}

// setFunctionBreakpoints replaces the IDE's function breakpoints.
func (f *ideFront) setFunctionBreakpoints(raw json.RawMessage) (any, error) {
	var args struct {
		Breakpoints []struct {
			Name         string `json:"name"`
			Condition    string `json:"condition,omitempty"`
			HitCondition string `json:"hitCondition,omitempty"`
		} `json:"breakpoints"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return nil, err
	}
	var set []Breakpoint
	for _, a := range args.Breakpoints {
		set = append(set, Breakpoint{Function: a.Name, Condition: a.Condition, HitCondition: a.HitCondition})
	}
	return f.replaceKind(set, func(c *Client) []*Breakpoint { return c.functions })
}

// setInstructionBreakpoints replaces the IDE's instruction breakpoints.
func (f *ideFront) setInstructionBreakpoints(raw json.RawMessage) (any, error) {
	var args struct {
		Breakpoints []struct {
			InstructionReference string `json:"instructionReference"`
			Condition            string `json:"condition,omitempty"`
			HitCondition         string `json:"hitCondition,omitempty"`
		} `json:"breakpoints"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return nil, err
	}
	var set []Breakpoint
	for _, a := range args.Breakpoints {
		set = append(set, Breakpoint{Address: a.InstructionReference, Condition: a.Condition, HitCondition: a.HitCondition})
	}
	return f.replaceKind(set, func(c *Client) []*Breakpoint { return c.instructions })
}

func (f *ideFront) replaceKind(set []Breakpoint, list func(*Client) []*Breakpoint) (any, error) {
	var clear []Breakpoint
	f.srv.mgr.mu.Lock()
	for _, b := range list(f.c) {
		clear = append(clear, *b)
	}
	f.srv.mgr.mu.Unlock()
	err := f.c.SetBreakpoints(f.ctx, set, clear, false, nil)
	f.mu.Lock()
	defer f.mu.Unlock()
	f.srv.mgr.mu.Lock()
	defer f.srv.mgr.mu.Unlock()
	out := make([]map[string]any, 0, len(set))
	for _, want := range set {
		var bp *Breakpoint
		for _, b := range list(f.c) {
			if b.key() == want.key() {
				bp = b
				break
			}
		}
		if bp == nil {
			out = append(out, map[string]any{"verified": false, "message": "not set"})
			continue
		}
		out = append(out, f.wire(f.sentOwn(bp)))
	}
	return map[string]any{"breakpoints": out}, err
}

// sentOwn records the IDE's breakpoint b as told; f.mu and the manager's
// lock are held.
func (f *ideFront) sentOwn(b *Breakpoint) bpSent {
	sent, ok := f.own[b]
	if !ok {
		f.nextID++
		sent.id = f.nextID
	}
	sent.file, sent.line = b.File, b.Line
	p := b.in(f.sessID)
	sent.verified, sent.actual, sent.message = p.Verified, p.ActualLine, p.Message
	f.own[b] = sent
	return sent
}

func (f *ideFront) wire(b bpSent) map[string]any {
	w := map[string]any{"id": b.id, "verified": b.verified}
	if b.message != "" {
		w["message"] = b.message
	}
	if b.file != "" {
		w["source"] = map[string]any{"path": b.file, "name": filepath.Base(b.file)}
	}
	if b.actual != 0 {
		w["line"] = b.actual
	} else if b.line != 0 {
		w["line"] = b.line
	}
	return w
}

// diffBreakpoints tells the IDE what changed: GDB placing its breakpoints,
// and other clients' source breakpoints coming and going (reason new,
// changed or removed).
func (f *ideFront) diffBreakpoints() {
	f.mu.Lock()
	if !f.inSession && len(f.own) == 0 {
		// Before launch the IDE only needs the other clients' list once it
		// debugs.
		f.mu.Unlock()
		return
	}
	type change struct {
		reason string
		b      bpSent
	}
	var changes []change
	f.srv.mgr.mu.Lock()
	seenOwn := map[*Breakpoint]bool{}
	ownLines := map[string]bool{}
	for file, list := range f.c.sources {
		for _, b := range list {
			ownLines[fmt.Sprintf("%s:%d", file, b.Line)] = true
		}
	}
	seenForeign := map[string]bool{}
	for _, c := range f.srv.mgr.clients {
		if c == f.c {
			for _, list := range [][]*Breakpoint{c.functions, c.instructions} {
				for _, b := range list {
					f.diffOwn(b, seenOwn, func(s bpSent) { changes = append(changes, change{"changed", s}) })
				}
			}
			for _, list := range c.sources {
				for _, b := range list {
					f.diffOwn(b, seenOwn, func(s bpSent) { changes = append(changes, change{"changed", s}) })
				}
			}
			continue
		}
		if c.ide || !f.inSession {
			// Another IDE's breakpoints are its user's own business.
			continue
		}
		list := func(b *Breakpoint, now bpSent) {
			if ownLines[fmt.Sprintf("%s:%d", now.file, now.line)] {
				return
			}
			key := c.Name + "|" + b.key()
			seenForeign[key] = true
			sent, ok := f.foreign[key]
			if !ok {
				f.nextID++
				now.id = f.nextID
				f.foreign[key] = now
				changes = append(changes, change{"new", now})
				return
			}
			now.id = sent.id
			if now != sent {
				f.foreign[key] = now
				changes = append(changes, change{"changed", now})
			}
		}
		for file, bps := range c.sources {
			for _, b := range bps {
				if !b.appliesTo(f.sessID) {
					continue
				}
				p := b.in(f.sessID)
				list(b, bpSent{owner: c.Name, file: file, line: b.Line, verified: p.Verified, actual: p.ActualLine, message: p.Message})
			}
		}
		// A function breakpoint shows once GDB has placed it on a line.
		for _, b := range c.functions {
			if !b.appliesTo(f.sessID) {
				continue
			}
			if p := b.in(f.sessID); p.Verified && p.File != "" && p.ActualLine != 0 {
				list(b, bpSent{owner: c.Name, fn: b.Function, file: filepath.Clean(p.File), line: p.ActualLine, verified: true, message: p.Message})
			}
		}
	}
	f.srv.mgr.mu.Unlock()
	for b := range f.own {
		if !seenOwn[b] {
			delete(f.own, b)
		}
	}
	for key, sent := range f.foreign {
		if !seenForeign[key] {
			delete(f.foreign, key)
			changes = append(changes, change{"removed", sent})
		}
	}
	f.mu.Unlock()
	for _, c := range changes {
		w := f.wire(c.b)
		if c.b.owner != "" && c.reason != "removed" {
			// The IDE may show who set it.
			msg := "set by " + c.b.owner
			if c.b.message != "" {
				msg += ": " + c.b.message
			}
			w["message"] = msg
		}
		f.event("breakpoint", map[string]any{"reason": c.reason, "breakpoint": w})
	}
}

// diffOwn reports a change in the IDE's breakpoint b's status; f.mu and the
// manager's lock are held. Breakpoints the IDE hasn't been answered about
// yet are left to the answer.
func (f *ideFront) diffOwn(b *Breakpoint, seen map[*Breakpoint]bool, changed func(bpSent)) {
	sent, ok := f.own[b]
	if !ok {
		return
	}
	seen[b] = true
	now := sent
	p := b.in(f.sessID)
	now.verified, now.actual, now.message = p.Verified, p.ActualLine, p.Message
	if now != sent {
		f.own[b] = now
		changed(now)
	}
}

func sortedKeys(m map[int]string) []int {
	keys := make([]int, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

// --- output ---

// outQueue writes messages to the IDE in order, numbering them, without
// making the session's goroutines wait for the IDE.
type outQueue struct {
	w      *dap.Writer
	mu     sync.Mutex
	cond   *sync.Cond
	items  []*dap.Message
	seq    int
	closed bool
	done   chan struct{}
}

func newOutQueue(w io.Writer) *outQueue {
	q := &outQueue{w: dap.NewWriter(w), done: make(chan struct{})}
	q.cond = sync.NewCond(&q.mu)
	return q
}

func (q *outQueue) push(m *dap.Message) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.closed {
		return
	}
	q.seq++
	m.Seq = q.seq
	q.items = append(q.items, m)
	q.cond.Signal()
}

func (q *outQueue) run() {
	defer close(q.done)
	for {
		q.mu.Lock()
		for len(q.items) == 0 && !q.closed {
			q.cond.Wait()
		}
		if len(q.items) == 0 {
			q.mu.Unlock()
			return
		}
		m := q.items[0]
		q.items = q.items[1:]
		q.mu.Unlock()
		if err := q.w.Write(m); err != nil {
			q.mu.Lock()
			q.closed, q.items = true, nil
			q.mu.Unlock()
			return
		}
	}
}

// close writes what is queued, then stops.
func (q *outQueue) close() {
	q.mu.Lock()
	q.closed = true
	q.cond.Signal()
	q.mu.Unlock()
	select {
	case <-q.done:
	case <-time.After(5 * time.Second):
	}
}

// openIDESession starts a session for an IDE's launch in dir with args,
// unless one for the same board is open: then it returns that one as
// existing. The same board is the same probe or, with no probe named, the
// same directory and target: a launch of another run configuration (another
// board) starts its own session, where an agent's debug_start without a
// probe would join the only one.
func (s *Server) openIDESession(dir string, args []string) (sess, existing *Session, err error) {
	target, probe := launchLabel(dir, args)
	s.mgr.startMu.Lock()
	defer s.mgr.startMu.Unlock()
	for _, live := range s.mgr.Live() {
		info := live.Info()
		switch {
		case probe != "" && strings.EqualFold(info.Probe, probe):
			return nil, live, nil
		case probe == "" && live.dir == dir && info.Target == target:
			return nil, live, nil
		}
	}
	sess, err = s.startSession(dir, nil)
	return sess, nil, err
}
