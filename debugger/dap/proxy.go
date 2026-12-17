package dap

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// LaunchArguments are the "launch" and "attach" request arguments 'sigoc
// dap' understands. Everything about the target goes in Args, as on the
// 'sigoc gdb' command line, so both commands take the same options.
type LaunchArguments struct {
	// Args are 'sigoc gdb' arguments: [flags] [target.yaml] [package | image.elf].
	Args []string `json:"args"`
	// Cwd is the directory sigoc runs in.
	Cwd string `json:"cwd"`
	// StopOnEntry leaves the target halted after attaching, reported as a
	// stop with reason "entry"; otherwise it runs.
	StopOnEntry bool `json:"stopOnEntry"`
}

// Backend is a GDB server ready for a GDB client, as a Launcher starts it.
type Backend struct {
	GDB string // the GDB client executable
	// GDBArgs go before -i=dap's own: scripts to source (gdb.py) and so on.
	GDBArgs []string
	ELF     string
	Target  string // host:port of the RSP server
	// MainPrefix is the symbol prefix of the main package's functions (its
	// import path); main.<name> in breakpoints and expressions maps to it.
	MainPrefix string
	// Close stops the server and removes temporary files.
	Close func()
}

// Launcher builds, flashes and starts the GDB server for a launch or attach
// request. output reports progress to the IDE's debug console.
type Launcher func(ctx context.Context, command string, args LaunchArguments, output func(text string)) (*Backend, error)

// ExceptionFilters are the exception breakpoints offered to the IDE, each
// set on the first of its functions that the program has.
var ExceptionFilters = []struct {
	Filter, Label, Description string
	Functions                  []string
}{
	{"panic", "Runtime panics", "Stop when a goroutine panics", []string{"runtime._panic"}},
	{"hardfault", "Hard faults", "Stop in the fault handler (HardFault, exceptions)", []string{"runtime.hardfault", "HardfaultHandler", "HardFault_Handler"}},
}

// Proxy relays DAP between an IDE and 'gdb -i=dap'.
//
// Before the IDE's launch or attach request there is no GDB yet: the proxy
// answers initialize itself, then the Launcher prepares the target and the
// proxy starts GDB, replays initialize and attaches it to the server.
// From then on messages pass through, renumbered in each direction, except:
//
//   - main.<name> in function breakpoints and expressions becomes the
//     main package's import path, as SiGo names its symbols.
//   - Exception breakpoints (panics, hard faults) become GDB breakpoints, and
//     their stops are reported as exceptions.
//   - A step stays on its goroutine: while it runs, the middleware is
//     focused on that goroutine ('monitor sigo focus'), so other goroutines'
//     breakpoint hits are passed over instead of derailing GDB's step.
type Proxy struct {
	launcher Launcher
	ide      *Reader
	ideOut   *Writer

	ideSeq atomic.Int64
	gdbSeq atomic.Int64

	mu       sync.Mutex
	gdb      *Writer
	gdbCmd   *exec.Cmd
	backend  *Backend
	pending  map[int]*pendingRequest
	initArgs json.RawMessage

	// Exception breakpoint numbers, to their filter.
	exceptionBPs map[int]string
	// Whether GDB's stop on attaching is shown, as an entry stop, or
	// passed over.
	stopOnEntry bool
	// Whether the IDE asked for a pause that hasn't stopped yet.
	pausing bool
	// The thread a confined step runs on, or 0.
	stepThread int

	// eventMu keeps GDB's events in order while handling one waits on GDB.
	eventMu  sync.Mutex
	done     chan struct{}
	doneOnce sync.Once
}

type pendingRequest struct {
	ideSeq  int    // the IDE request this answers, or 0 for the proxy's own
	command string // the command to report, when it differs from GDB's
	reply   chan *Message
}

// NewProxy returns a proxy speaking DAP on ide/ideOut.
func NewProxy(ide io.Reader, ideOut io.Writer, launcher Launcher) *Proxy {
	return &Proxy{
		launcher:     launcher,
		ide:          NewReader(ide),
		ideOut:       NewWriter(ideOut),
		pending:      map[int]*pendingRequest{},
		exceptionBPs: map[int]string{},
		done:         make(chan struct{}),
	}
}

// Run serves the IDE until it disconnects or its input ends.
func (p *Proxy) Run(ctx context.Context) error {
	defer p.shutdown()
	for {
		m, err := p.ide.ReadMessage()
		if err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return err
		}
		if m.Type != "request" {
			continue
		}
		if stop := p.handleIDERequest(ctx, m); stop {
			return nil
		}
	}
}

// Output sends text to the IDE's debug console.
func (p *Proxy) Output(category, text string) {
	p.sendEvent("output", map[string]any{"category": category, "output": text})
}

func (p *Proxy) handleIDERequest(ctx context.Context, m *Message) (stop bool) {
	switch m.Command {
	case "initialize":
		p.initArgs = m.Arguments
		p.respond(m, true, "", capabilities())
		return false
	case "launch", "attach":
		p.launch(ctx, m)
		return false
	case "disconnect", "terminate":
		p.disconnect(m)
		return true
	}

	if p.gdbWriter() == nil {
		p.respond(m, false, "not attached yet: send launch or attach first", nil)
		return false
	}

	switch m.Command {
	case "setFunctionBreakpoints":
		m.Arguments = p.rewriteFunctionBreakpoints(m.Arguments)
	case "evaluate", "setExpression":
		m.Arguments = p.rewriteExpression(m.Arguments)
	case "setExceptionBreakpoints":
		p.setExceptionBreakpoints(m)
		return false
	case "next", "stepIn", "stepOut":
		p.confineStep(m.Arguments)
	case "continue", "reverseContinue":
		p.releaseStep()
	case "pause":
		p.mu.Lock()
		p.pausing = true
		p.mu.Unlock()
	}
	p.forward(m)
	return false
}

// capabilities are what GDB's DAP server offers (GDB 14+), plus the
// exception filters the proxy adds.
func capabilities() map[string]any {
	filters := make([]map[string]any, 0, len(ExceptionFilters))
	for _, f := range ExceptionFilters {
		filters = append(filters, map[string]any{
			"filter": f.Filter, "label": f.Label, "description": f.Description, "default": false,
		})
	}
	return map[string]any{
		"supportsConfigurationDoneRequest":      true,
		"supportsFunctionBreakpoints":           true,
		"supportsConditionalBreakpoints":        true,
		"supportsHitConditionalBreakpoints":     true,
		"supportsLogPoints":                     true,
		"supportsEvaluateForHovers":             true,
		"supportsSetVariable":                   true,
		"supportsSetExpression":                 true,
		"supportsReadMemoryRequest":             true,
		"supportsWriteMemoryRequest":            true,
		"supportsDisassembleRequest":            true,
		"supportsInstructionBreakpoints":        true,
		"supportsSteppingGranularity":           true,
		"supportsSingleThreadExecutionRequests": false,
		"supportsTerminateRequest":              true,
		"supportsValueFormattingOptions":        true,
		"exceptionBreakpointFilters":            filters,
	}
}

// launch prepares the target, starts GDB and attaches it. The response to
// the IDE is GDB's attach response, which GDB sends after configurationDone.
func (p *Proxy) launch(ctx context.Context, m *Message) {
	var args LaunchArguments
	if len(m.Arguments) > 0 {
		if err := json.Unmarshal(m.Arguments, &args); err != nil {
			p.respond(m, false, "bad "+m.Command+" arguments: "+err.Error(), nil)
			return
		}
	}
	backend, err := p.launcher(ctx, m.Command, args, func(text string) { p.Output("console", text) })
	if err != nil {
		p.respond(m, false, err.Error(), nil)
		p.sendEvent("terminated", nil)
		return
	}
	p.backend = backend
	p.stopOnEntry = args.StopOnEntry

	gdbArgs := append([]string{"-q", "-nx", "-i=dap"}, backend.GDBArgs...)
	// Loading the ELF first lets breakpoints set before attaching verify.
	gdbArgs = append(gdbArgs, "-iex", "file "+backend.ELF)
	cmd := exec.Command(backend.GDB, gdbArgs...)
	stdin, err := cmd.StdinPipe()
	if err == nil {
		var stdout io.ReadCloser
		stdout, err = cmd.StdoutPipe()
		if err == nil {
			cmd.Stderr = &consoleWriter{p: p}
			err = cmd.Start()
			if err == nil {
				p.mu.Lock()
				p.gdb = NewWriter(stdin)
				p.gdbCmd = cmd
				p.mu.Unlock()
				go p.readGDB(stdout)
			}
		}
	}
	if err != nil {
		p.respond(m, false, fmt.Sprintf("starting %s: %v", backend.GDB, err), nil)
		p.sendEvent("terminated", nil)
		return
	}

	init := p.initArgs
	if len(init) == 0 {
		init = json.RawMessage(`{"adapterID":"sigo","linesStartAt1":true,"columnsStartAt1":true}`)
	}
	if r := p.call("initialize", init, 30*time.Second); r == nil || r.Success == nil || !*r.Success {
		p.respond(m, false, "GDB did not initialize: "+messageOf(r), nil)
		return
	}

	attach, _ := json.Marshal(map[string]any{"program": backend.ELF, "target": backend.Target})
	seq := int(p.gdbSeq.Add(1))
	reply := make(chan *Message, 1)
	p.mu.Lock()
	// GDB answers after configurationDone; that answer goes to the IDE, and
	// the proxy then lets the target run unless it should stop on entry.
	p.pending[seq] = &pendingRequest{ideSeq: m.Seq, command: m.Command, reply: reply}
	p.mu.Unlock()
	_ = p.gdbWriter().Write(&Message{Seq: seq, Type: "request", Command: "attach", Arguments: attach})
	go func() {
		p.toIDE(<-reply, m.Seq, m.Command)
	}()
}

func messageOf(r *Message) string {
	if r == nil {
		return "no response"
	}
	return r.Message
}

func (p *Proxy) disconnect(m *Message) {
	if p.gdbWriter() != nil {
		p.call("disconnect", m.Arguments, 5*time.Second)
	}
	p.shutdown()
	p.respond(m, true, "", nil)
	p.sendEvent("terminated", nil)
}

func (p *Proxy) shutdown() {
	p.doneOnce.Do(func() { close(p.done) })
	p.mu.Lock()
	cmd, backend := p.gdbCmd, p.backend
	p.gdbCmd, p.backend, p.gdb = nil, nil, nil
	p.mu.Unlock()
	if cmd != nil && cmd.Process != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	}
	if backend != nil && backend.Close != nil {
		backend.Close()
	}
}

func (p *Proxy) gdbWriter() *Writer {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.gdb
}

// forward sends an IDE request to GDB; GDB's response goes back to the IDE.
func (p *Proxy) forward(m *Message) {
	seq := int(p.gdbSeq.Add(1))
	p.mu.Lock()
	p.pending[seq] = &pendingRequest{ideSeq: m.Seq}
	w := p.gdb
	p.mu.Unlock()
	out := *m
	out.Seq = seq
	if err := w.Write(&out); err != nil {
		p.respond(m, false, "GDB is gone: "+err.Error(), nil)
	}
}

// call sends the proxy's own request to GDB and waits for its response.
func (p *Proxy) call(command string, args json.RawMessage, timeout time.Duration) *Message {
	w := p.gdbWriter()
	if w == nil {
		return nil
	}
	seq := int(p.gdbSeq.Add(1))
	reply := make(chan *Message, 1)
	p.mu.Lock()
	p.pending[seq] = &pendingRequest{reply: reply}
	p.mu.Unlock()
	if err := w.Write(&Message{Seq: seq, Type: "request", Command: command, Arguments: args}); err != nil {
		return nil
	}
	select {
	case r := <-reply:
		return r
	case <-time.After(timeout):
		return nil
	case <-p.done:
		return nil
	}
}

// repl runs a GDB command; it returns its output.
func (p *Proxy) repl(command string) (string, bool) {
	args, _ := json.Marshal(map[string]any{"expression": command, "context": "repl"})
	r := p.call("evaluate", args, 10*time.Second)
	if r == nil {
		return "", false
	}
	var body struct {
		Result string `json:"result"`
	}
	_ = json.Unmarshal(r.Body, &body)
	return body.Result, r.Success != nil && *r.Success
}

func (p *Proxy) readGDB(r io.Reader) {
	reader := NewReader(r)
	for {
		m, err := reader.ReadMessage()
		if err != nil {
			select {
			case <-p.done:
			default:
				p.sendEvent("terminated", nil)
			}
			return
		}
		switch m.Type {
		case "response":
			p.mu.Lock()
			req := p.pending[m.RequestSeq]
			delete(p.pending, m.RequestSeq)
			p.mu.Unlock()
			switch {
			case req == nil:
			case req.reply != nil:
				req.reply <- m
			default:
				p.toIDE(m, req.ideSeq, req.command)
			}
		case "event":
			// Events are handled on their own goroutine: handling a stop may
			// call GDB, whose responses this loop has to keep reading.
			go p.gdbEvent(m)
		}
	}
}

func (p *Proxy) gdbEvent(m *Message) {
	p.eventMu.Lock()
	defer p.eventMu.Unlock()
	if m.Event == "stopped" {
		var stop struct {
			Reason   string `json:"reason"`
			ThreadID int    `json:"threadId"`
		}
		_ = json.Unmarshal(m.Body, &stop)
		if stop.Reason == "attach" {
			if !p.stopOnEntry {
				args, _ := json.Marshal(map[string]any{"threadId": stop.ThreadID})
				p.call("continue", args, 30*time.Second)
				return
			}
			var body map[string]any
			_ = json.Unmarshal(m.Body, &body)
			body["reason"] = "entry"
			m.Body, _ = json.Marshal(body)
		}
		p.mu.Lock()
		pausing := p.pausing
		p.pausing = false
		p.mu.Unlock()
		if pausing && stop.Reason == "stopped" {
			// GDB doesn't know why an interrupted remote target stopped.
			var body map[string]any
			_ = json.Unmarshal(m.Body, &body)
			body["reason"] = "pause"
			m.Body, _ = json.Marshal(body)
		}
		p.releaseStep()
		m.Body = p.describeStop(m.Body)
	}
	p.toIDE(m, 0, "")
}

// toIDE sends a GDB message on to the IDE, renumbered.
func (p *Proxy) toIDE(m *Message, requestSeq int, command string) {
	out := *m
	out.Seq = int(p.ideSeq.Add(1))
	if m.Type == "response" {
		out.RequestSeq = requestSeq
		if command != "" {
			out.Command = command
		}
	}
	_ = p.ideOut.Write(&out)
}

func (p *Proxy) respond(req *Message, ok bool, message string, body any) {
	m := &Message{Seq: int(p.ideSeq.Add(1)), Type: "response", Command: req.Command, RequestSeq: req.Seq, Success: Bool(ok), Message: message}
	if body != nil {
		m.Body, _ = json.Marshal(body)
	}
	_ = p.ideOut.Write(m)
}

func (p *Proxy) sendEvent(event string, body any) {
	m := &Message{Seq: int(p.ideSeq.Add(1)), Type: "event", Event: event}
	if body != nil {
		m.Body, _ = json.Marshal(body)
	}
	_ = p.ideOut.Write(m)
}

// consoleWriter shows GDB's stderr in the debug console.
type consoleWriter struct{ p *Proxy }

func (w *consoleWriter) Write(b []byte) (int, error) {
	w.p.Output("stderr", string(b))
	return len(b), nil
}

// --- main package names ---

var mainRef = regexp.MustCompile(`(^|[^\w.'"/])main\.([A-Za-z_][A-Za-z0-9_]*)`)

// MainName maps main.<name> to the main package's symbol, quoted for GDB
// expressions when quote is set. main.main keeps its name.
func MainName(text, prefix string, quote bool) string {
	if prefix == "" || prefix == "main" {
		return text
	}
	return mainRef.ReplaceAllStringFunc(text, func(s string) string {
		m := mainRef.FindStringSubmatch(s)
		if m[2] == "main" {
			return s
		}
		name := prefix + "." + m[2]
		if quote {
			name = "'" + name + "'"
		}
		return m[1] + name
	})
}

func (p *Proxy) mainPrefix() string {
	if p.backend == nil {
		return ""
	}
	return p.backend.MainPrefix
}

func (p *Proxy) rewriteFunctionBreakpoints(raw json.RawMessage) json.RawMessage {
	var args map[string]any
	if json.Unmarshal(raw, &args) != nil {
		return raw
	}
	if bps, ok := args["breakpoints"].([]any); ok {
		for _, bp := range bps {
			if b, ok := bp.(map[string]any); ok {
				if name, ok := b["name"].(string); ok {
					b["name"] = MainName(name, p.mainPrefix(), false)
				}
			}
		}
	}
	out, _ := json.Marshal(args)
	return out
}

func (p *Proxy) rewriteExpression(raw json.RawMessage) json.RawMessage {
	var args map[string]any
	if json.Unmarshal(raw, &args) != nil {
		return raw
	}
	if expr, ok := args["expression"].(string); ok {
		args["expression"] = MainName(expr, p.mainPrefix(), true)
	}
	out, _ := json.Marshal(args)
	return out
}

// --- goroutine-confined steps ---

// confineStep focuses the middleware on the stepping goroutine: until the
// step ends, other goroutines' breakpoint hits are passed over and GDB sees
// only this one stop (see 'monitor sigo focus').
func (p *Proxy) confineStep(raw json.RawMessage) {
	var args struct {
		ThreadID int `json:"threadId"`
	}
	if json.Unmarshal(raw, &args) != nil || args.ThreadID == 0 {
		return
	}
	// GDB's thread number is not the RSP thread id the middleware knows.
	out, ok := p.repl(fmt.Sprintf("python print(next((t.ptid[1] for t in gdb.selected_inferior().threads() if t.global_num == %d), 0))", args.ThreadID))
	tid, err := strconv.Atoi(strings.TrimSpace(out))
	if !ok || err != nil || tid == 0 {
		return
	}
	if _, ok := p.repl(fmt.Sprintf("monitor sigo focus %d", tid)); !ok {
		return
	}
	p.mu.Lock()
	p.stepThread = args.ThreadID
	p.mu.Unlock()
}

// releaseStep clears the focus after a confined step.
func (p *Proxy) releaseStep() {
	p.mu.Lock()
	stepping := p.stepThread != 0
	p.stepThread = 0
	p.mu.Unlock()
	if stepping {
		p.repl("monitor sigo focus off")
	}
}

// --- exception breakpoints ---

var breakpointNumber = regexp.MustCompile(`Breakpoint (\d+) at`)

func (p *Proxy) setExceptionBreakpoints(m *Message) {
	var args struct {
		Filters []string `json:"filters"`
	}
	_ = json.Unmarshal(m.Arguments, &args)
	p.mu.Lock()
	old := p.exceptionBPs
	p.exceptionBPs = map[int]string{}
	p.mu.Unlock()
	for id := range old {
		p.repl(fmt.Sprintf("delete %d", id))
	}
	var results []map[string]any
	for _, filter := range args.Filters {
		verified := false
		for _, f := range ExceptionFilters {
			if f.Filter != filter {
				continue
			}
			for _, fn := range f.Functions {
				out, ok := p.repl("break " + fn)
				if mm := breakpointNumber.FindStringSubmatch(out); ok && mm != nil {
					id, _ := strconv.Atoi(mm[1])
					p.mu.Lock()
					p.exceptionBPs[id] = filter
					p.mu.Unlock()
					verified = true
					break
				}
			}
		}
		results = append(results, map[string]any{"verified": verified})
	}
	p.respond(m, true, "", map[string]any{"breakpoints": results})
}

// describeStop reports a stop at an exception breakpoint as an exception.
func (p *Proxy) describeStop(raw json.RawMessage) json.RawMessage {
	var body map[string]any
	if json.Unmarshal(raw, &body) != nil {
		return raw
	}
	ids, _ := body["hitBreakpointIds"].([]any)
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, v := range ids {
		n, _ := v.(float64)
		filter, ok := p.exceptionBPs[int(n)]
		if !ok {
			continue
		}
		for _, f := range ExceptionFilters {
			if f.Filter == filter {
				body["reason"] = "exception"
				body["description"] = f.Label
				body["text"] = f.Label
			}
		}
	}
	out, _ := json.Marshal(body)
	return out
}
