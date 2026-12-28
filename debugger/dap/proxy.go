package dap

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"regexp"
	"sort"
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
	// ResetCommand is the GDB command that resets the target and leaves it
	// halted, such as "monitor reset halt", or "" if it can't.
	ResetCommand string
	// Peripherals returns the target chip's register map for
	// sigo/peripherals, or nil if there is none.
	Peripherals func() (any, error)
	// Sizes returns the firmware's images' memory region and section use,
	// for sigo/sizes; nil if unknown.
	Sizes func() Sizes
	// ServerDone, if not nil, delivers when the GDB server exits; ServerLogs
	// returns its output. The proxy ends the session when it exits early.
	ServerDone <-chan error
	ServerLogs func() string
	// ServerEndsWithProgram: the GDB server exits when the program ends
	// (QEMU with semihosting), which is no failure, unless a signal ended
	// it. GDB reports both alike, as the program's exit: it sees only the
	// connection close.
	ServerEndsWithProgram bool
	// TargetLost, if not nil, delivers a reason when the RSP middleware detects
	// that the probe lost communication with the target while the server stayed
	// open. The proxy ends the session with that explanation.
	TargetLost <-chan string
	// HardwareBreakpoints, if not 0, is how many breakpoints the target can
	// have, each one a hardware breakpoint: an ESP32's two per core, when
	// its OpenOCD can't place software breakpoints in flash. Exception
	// breakpoints then give way to the IDE's own.
	HardwareBreakpoints int
	// Load: program the image through the GDB server (GDB's load) once
	// attached, before the target runs: a server kept between sessions
	// holds the probe, so no other programmer can.
	Load bool
	// Loaded, if set, is called once the load has programmed the target.
	Loaded func()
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
	{"hardfault", "Hard faults", "Stop in the fault handler (HardFault, exceptions)", []string{
		"runtime.hardfault", "HardfaultHandler", "HardFault_Handler", // Cortex-M
		"pkg.si-go.dev/chip/xtensa/lx.fault",  // Xtensa (ESP32, -S2, -S3)
		"pkg.si-go.dev/chip/riscv/rv32.fault", // RISC-V (ESP32-C3)
	}},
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
//   - Hit conditions are the proxy's: GDB's are ignore counts, so the proxy
//     counts a breakpoint's hits itself and continues the target when its
//     hit condition doesn't hold.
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
	// exception is the exception breakpoint the target is stopped at, if
	// it is (fault.go).
	exception *exceptionStop
	// With Backend.HardwareBreakpoints: the IDE's breakpoints GDB placed,
	// by request ("function", "instruction" or "source:" and its path);
	// the exception breakpoints disabled to make room for them; and the
	// labels of those last reported as off.
	userBPs         map[string]int
	exceptionOff    map[int]bool
	exceptionOffMsg string
	// Whether GDB's stop on attaching is shown, as an entry stop, or
	// passed over.
	stopOnEntry bool
	// configured: configurationDone has been answered. GDB 15 reports its
	// stop on attaching before configurationDone (GDB 17 after), and
	// refuses configurationDone once the target runs: the attach stop's
	// resume waits for it (attachThread, when one is waiting).
	configured   bool
	attachThread *int
	// With a server to watch: closed once it has exited, with serverErr
	// set to how.
	serverGone chan struct{}
	serverErr  error
	// targetLost is set once target communication is unrecoverably lost;
	// targetLostDone closes at the same time so gdbEvent can suppress GDB's
	// misleading exit event without racing watchTargetLost.
	targetLost     bool
	targetLostDone chan struct{}
	disconnecting  bool
	// Whether the IDE asked for a pause that hasn't stopped yet.
	pausing bool
	// Whether the target was last resumed and hasn't stopped since.
	running bool
	// While the proxy interrupts the target for itself (to detach or
	// reset it), the stop that causes goes here, not to the IDE.
	quietStop chan struct{}
	// The thread a confined step runs on, or 0.
	stepThread int
	// Hit conditions by GDB breakpoint number, and the hits counted so far.
	hitConds map[int]hitCondition
	hits     map[int]int

	// values renders GDB's variables as Go values.
	values *values

	done     chan struct{}
	doneOnce sync.Once
}

type pendingRequest struct {
	ideSeq  int    // the IDE request this answers, or 0 for the proxy's own
	command string // the command to report, when it differs from GDB's
	reply   chan *Message
	// edit, if set, changes GDB's response before it goes to the IDE.
	edit func(*Message)
}

// NewProxy returns a proxy speaking DAP on ide/ideOut.
func NewProxy(ide io.Reader, ideOut io.Writer, launcher Launcher) *Proxy {
	p := &Proxy{
		launcher:       launcher,
		ide:            NewReader(ide),
		ideOut:         NewWriter(ideOut),
		pending:        map[int]*pendingRequest{},
		exceptionBPs:   map[int]string{},
		userBPs:        map[string]int{},
		exceptionOff:   map[int]bool{},
		hitConds:       map[int]hitCondition{},
		hits:           map[int]int{},
		targetLostDone: make(chan struct{}),
		done:           make(chan struct{}),
	}
	p.values = newValues(p)
	return p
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
	if p.handleRegisterRequest(m) || p.handleELFRequest(m) || p.handleRuntimeRequest(m) || p.handleSizesRequest(m) || p.handleFaultRequest(m) {
		return false
	}
	if m.Command == "sigo/reset" {
		p.reset(m)
		return false
	}
	if p.handleValueRequest(m) {
		return false
	}

	switch m.Command {
	case "configurationDone":
		p.configurationDone(m)
		return false
	case "setBreakpoints", "setInstructionBreakpoints":
		p.whileStopped(func() { p.forwardBreakpoints(m) })
		return false
	case "setFunctionBreakpoints":
		m.Arguments = p.rewriteFunctionBreakpoints(m.Arguments)
		p.whileStopped(func() { p.forwardBreakpoints(m) })
		return false
	case "evaluate", "setExpression":
		m.Arguments = p.rewriteExpression(m.Arguments)
	case "setExceptionBreakpoints":
		p.whileStopped(func() { p.setExceptionBreakpoints(m) })
		return false
	case "next", "stepIn", "stepOut":
		p.confineStep(m.Arguments)
		p.setRunning(true)
	case "continue", "reverseContinue":
		p.releaseStep()
		p.setRunning(true)
	case "pause":
		p.mu.Lock()
		p.pausing = true
		p.mu.Unlock()
	case "stackTrace":
		p.forwardEdited(m, trimOutermostFrame)
		return false
	}
	p.forward(m)
	return false
}

// trimOutermostFrame drops a stack's last frame when its pc is 0. A
// goroutine starts with a zero return address to mark its first frame as the
// outermost, but GDB reports the frame at address 0 before stopping there
// (as "???"), so the IDE would show it below every goroutine.
func trimOutermostFrame(m *Message) {
	if m.Success == nil || !*m.Success || len(m.Body) == 0 {
		return
	}
	var body map[string]json.RawMessage
	if json.Unmarshal(m.Body, &body) != nil {
		return
	}
	var frames []map[string]any
	if json.Unmarshal(body["stackFrames"], &frames) != nil || len(frames) == 0 {
		return
	}
	last := frames[len(frames)-1]
	ip, _ := last["instructionPointerReference"].(string)
	if pc, err := strconv.ParseUint(strings.TrimPrefix(ip, "0x"), 16, 64); err != nil || pc != 0 {
		return
	}
	body["stackFrames"], _ = json.Marshal(frames[:len(frames)-1])
	if raw, ok := body["totalFrames"]; ok {
		var total int
		if json.Unmarshal(raw, &total) == nil && total > 0 {
			body["totalFrames"], _ = json.Marshal(total - 1)
		}
	}
	m.Body, _ = json.Marshal(body)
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
		"supportsExceptionInfoRequest":          true,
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
	// A server's memory map lists flash and RAM, not peripherals, and GDB
	// refuses to touch memory outside it: let the probe decide instead, so
	// registers can be read and written and memory viewed anywhere.
	gdbArgs = append(gdbArgs, "-iex", "set mem inaccessible-by-default off")
	// An internal error in GDB (a bug of its own, such as its unwinder
	// meeting call-frame information it can't handle) asks whether to quit
	// and dump core; with no terminal to answer, GDB aborts and the session
	// ends. Fail just the request instead.
	for _, problem := range []string{"internal-error", "internal-warning"} {
		gdbArgs = append(gdbArgs, "-iex", "maint set "+problem+" quit no", "-iex", "maint set "+problem+" corefile no")
	}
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

	if backend.ServerDone != nil {
		gone := make(chan struct{})
		p.mu.Lock()
		p.serverGone = gone
		p.mu.Unlock()
		go p.watchServer(backend, gone)
	}
	if backend.TargetLost != nil {
		go p.watchTargetLost(backend.TargetLost)
	}

	init := gdbInitArgs(p.initArgs)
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

// watchServer ends the session when the GDB server exits before the
// session does, showing why in the debug console: GDB itself would sit
// there with no target, and the IDE would show nothing.
func (p *Proxy) watchServer(b *Backend, gone chan struct{}) {
	var err error
	select {
	case <-p.done:
		return
	case err = <-b.ServerDone:
	}
	p.mu.Lock()
	p.serverErr = err
	p.mu.Unlock()
	close(gone)
	select {
	case <-p.done:
		return // the session is ending and stopped it
	default:
	}
	if !p.serverFailed(b) {
		return // the program ended, and the server with it
	}
	text := "The GDB server exited"
	if err != nil {
		text += " (" + err.Error() + ")"
	}
	text += ", ending the debug session.\n"
	if b.ServerLogs != nil {
		if logs := lastLines(strings.TrimSpace(b.ServerLogs()), 20); logs != "" {
			text += "--- GDB server log ---\n" + logs + "\n"
		}
	}
	p.Output("stderr", text)
	p.shutdown()
	p.sendEvent("terminated", nil)
}

// serverFailed reports whether the GDB server, which has exited, ended the
// session rather than the program's end ending it: watchServer then says
// so.
func (p *Proxy) serverFailed(b *Backend) bool {
	if !b.ServerEndsWithProgram {
		return true
	}
	p.mu.Lock()
	err := p.serverErr
	p.mu.Unlock()
	var exitErr *exec.ExitError
	return errors.As(err, &exitErr) && exitErr.ExitCode() == -1 // a signal
}

// serverEndsSession reports whether watchServer ends the session, when GDB
// reports its end: losing the server's connection, GDB reports that before
// the server's exit is seen. It waits a while to see whether the server
// has exited too.
func (p *Proxy) serverEndsSession() bool {
	p.mu.Lock()
	gone, b := p.serverGone, p.backend
	p.mu.Unlock()
	if gone == nil || b == nil {
		return false
	}
	select {
	case <-gone:
		return p.serverFailed(b)
	case <-p.done:
		return false
	case <-time.After(3 * time.Second):
		return false // the server is still running
	}
}

// watchTargetLost ends the session when the RSP middleware reports that the
// probe lost contact with the target while the GDB server stayed open.
func (p *Proxy) watchTargetLost(ch <-chan string) {
	select {
	case <-p.done:
		return
	case reason, ok := <-ch:
		if !ok {
			return
		}
		p.endTargetLost(reason)
	}
}

// endTargetLost ends the session once target communication is unrecoverably
// lost (for example J-Link losing SWD contact and returning 0xFFFFFFFF
// registers / failing breakpoint removal while keeping its TCP socket open).
func (p *Proxy) endTargetLost(reason string) {
	p.mu.Lock()
	if p.targetLost || p.disconnecting {
		p.mu.Unlock()
		return
	}
	p.targetLost = true
	close(p.targetLostDone)
	p.mu.Unlock()
	select {
	case <-p.done:
		return
	default:
	}
	text := "Lost connection to the target"
	if reason != "" {
		text += " (" + reason + ")"
	}
	text += ", ending the debug session.\n"
	p.Output("stderr", text)
	p.failPending("lost connection to the target")
	p.shutdown()
	p.sendEvent("terminated", nil)
}

// targetLostEndsSession reports whether watchTargetLost is ending the session
// when GDB reports an exited/terminated event after the middleware closed the
// RSP connection on target loss.
func (p *Proxy) targetLostEndsSession() bool {
	p.mu.Lock()
	lost, b, done := p.targetLost, p.backend, p.targetLostDone
	p.mu.Unlock()
	if lost {
		return true
	}
	if b == nil || b.TargetLost == nil || b.ServerEndsWithProgram {
		return false
	}
	select {
	case <-done:
		return true
	case <-p.done:
		return false
	case <-time.After(100 * time.Millisecond):
		return false
	}
}

// lastLines returns the last n lines of s.
func lastLines(s string, n int) string {
	lines := strings.Split(s, "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}

// gdbInitArgs are the IDE's initialize arguments for GDB, with what the
// proxy needs to render Go values (values.go): variables' types, and
// pointers' addresses, which GDB sends only as memory references (it
// prints a uint8 pointer as the text it points at).
func gdbInitArgs(ide json.RawMessage) json.RawMessage {
	args := map[string]any{"adapterID": "sigo", "linesStartAt1": true, "columnsStartAt1": true}
	if len(ide) > 0 {
		_ = json.Unmarshal(ide, &args)
	}
	args["supportsVariableType"] = true
	args["supportsMemoryReferences"] = true
	out, _ := json.Marshal(args)
	return out
}

func messageOf(r *Message) string {
	if r == nil {
		return "no response"
	}
	return r.Message
}

func (p *Proxy) disconnect(m *Message) {
	p.mu.Lock()
	p.disconnecting = true
	p.mu.Unlock()
	if p.gdbWriter() != nil {
		var args struct {
			TerminateDebuggee bool `json:"terminateDebuggee"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		if !args.TerminateDebuggee {
			// GDB's own disconnect only drops the connection, leaving the
			// target as it was: halted, or running with breakpoints armed.
			// Detaching takes the breakpoints out and lets the target run.
			p.stopQuietly()
			p.repl("detach")
		}
		p.call("disconnect", m.Arguments, 5*time.Second)
	}
	p.shutdown()
	p.respond(m, true, "", nil)
	p.sendEvent("terminated", nil)
}

// stopQuietly interrupts a running target without telling the IDE, for
// commands that need it stopped: GDB detaches only from a stopped target
// (left armed, a breakpoint would halt the core at its next hit with no
// debugger attached), and resets one. It reports whether the target is
// stopped.
func (p *Proxy) stopQuietly() bool {
	p.mu.Lock()
	if !p.running {
		p.mu.Unlock()
		return true
	}
	stopped := make(chan struct{})
	p.quietStop = stopped
	p.mu.Unlock()
	defer func() {
		p.mu.Lock()
		p.quietStop = nil
		p.mu.Unlock()
	}()

	args, _ := json.Marshal(map[string]any{"threadId": 1})
	if r := p.call("pause", args, 5*time.Second); r == nil || r.Success == nil || !*r.Success {
		return false
	}
	select {
	case <-stopped:
		return true
	case <-time.After(5 * time.Second):
	case <-p.done:
	}
	return false
}

// whileStopped runs change, which sets breakpoints, with the target stopped:
// GDB (all-stop) changes breakpoints only then, failing with "Cannot execute
// this command while the target is running". A running target is
// interrupted without telling the IDE, and continued after.
func (p *Proxy) whileStopped(change func()) {
	p.mu.Lock()
	running := p.running
	p.mu.Unlock()
	if !running || !p.stopQuietly() {
		// Stopped already, or it won't stop: GDB's answer says why.
		change()
		return
	}
	change()
	// GDB handles requests in order: the continue goes after the change.
	args, _ := json.Marshal(map[string]any{"threadId": p.firstThread()})
	p.setRunning(true)
	p.call("continue", args, 30*time.Second)
}

func (p *Proxy) setRunning(running bool) {
	p.mu.Lock()
	p.running = running
	if running {
		p.exception = nil
	}
	p.mu.Unlock()
	if running {
		// GDB's variable references end when the target runs; so do the
		// proxy's.
		p.values.reset()
	}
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
	p.forwardEdited(m, nil)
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
	return p.replTimeout(command, 10*time.Second)
}

// replTimeout runs a GDB command, waiting up to timeout.
func (p *Proxy) replTimeout(command string, timeout time.Duration) (string, bool) {
	args, _ := json.Marshal(map[string]any{"expression": command, "context": "repl"})
	r := p.call("evaluate", args, timeout)
	if r == nil {
		return "", false
	}
	var body struct {
		Result string `json:"result"`
	}
	_ = json.Unmarshal(r.Body, &body)
	ok := r.Success != nil && *r.Success
	if !ok && body.Result == "" {
		// GDB says why in the message.
		return r.Message, false
	}
	return body.Result, ok
}

func (p *Proxy) readGDB(r io.Reader) {
	reader := NewReader(r)
	events := newEventQueue()
	go events.run(p.gdbEvent)
	defer events.close()
	for {
		m, err := reader.ReadMessage()
		if err != nil {
			select {
			case <-p.done:
			default:
				if !p.serverEndsSession() {
					p.gdbExited()
				}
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
				if req.edit != nil {
					req.edit(m)
				}
				p.toIDE(m, req.ideSeq, req.command)
			}
		case "event":
			// Handling a stop may call GDB, whose responses this loop has to
			// keep reading: events go to their own goroutine, in order.
			events.push(m)
		}
	}
}

// gdbExited ends the session when GDB exits on its own (it crashed or
// was killed): it fails the requests GDB will never answer, stops the GDB
// server and says why.
func (p *Proxy) gdbExited() {
	// This takes GDB's process from shutdown, which would kill and wait
	// for it: GDB has closed its output, and its exit status follows.
	p.mu.Lock()
	cmd := p.gdbCmd
	p.gdbCmd = nil
	p.mu.Unlock()
	status := ""
	if cmd != nil {
		waited := make(chan error, 1)
		go func() { waited <- cmd.Wait() }()
		select {
		case err := <-waited:
			if err != nil {
				status = " (" + err.Error() + ")"
			}
		case <-time.After(2 * time.Second):
			_ = cmd.Process.Kill()
		}
	}
	p.Output("stderr", "GDB exited"+status+", ending the debug session.\n")
	p.failPending("GDB exited")
	p.shutdown()
	p.sendEvent("terminated", nil)
}

// failPending answers every request waiting on GDB with an error.
func (p *Proxy) failPending(message string) {
	p.mu.Lock()
	pending := p.pending
	p.pending = map[int]*pendingRequest{}
	p.mu.Unlock()
	for _, req := range pending {
		m := &Message{Type: "response", Command: req.command, Success: Bool(false), Message: message}
		if req.reply != nil {
			req.reply <- m
			continue
		}
		if req.ideSeq != 0 {
			p.toIDE(m, req.ideSeq, req.command)
		}
	}
}

func (p *Proxy) gdbEvent(m *Message) {
	p.mu.Lock()
	lost := p.targetLost
	p.mu.Unlock()
	if lost {
		return
	}
	switch m.Event {
	case "continued":
		p.setRunning(true)
	case "exited", "terminated":
		p.setRunning(false)
		if p.serverEndsSession() || p.targetLostEndsSession() {
			return // watchServer / watchTargetLost says why and ends it
		}
	}
	if m.Event == "stopped" {
		p.mu.Lock()
		p.running = false
		quietStop := p.quietStop
		p.quietStop = nil
		p.mu.Unlock()
		if quietStop != nil {
			// The stop the proxy asked for itself.
			close(quietStop)
			return
		}
		var stop struct {
			Reason   string `json:"reason"`
			ThreadID int    `json:"threadId"`
		}
		_ = json.Unmarshal(m.Body, &stop)
		if stop.Reason == "attach" {
			p.mu.Lock()
			b := p.backend
			p.mu.Unlock()
			if b != nil && b.Load {
				if !p.loadImage(b) {
					// The session can't debug what isn't there.
					p.toIDE(m, 0, "")
					return
				}
				stop.ThreadID = p.firstThread()
				var body map[string]any
				_ = json.Unmarshal(m.Body, &body)
				body["threadId"] = stop.ThreadID
				m.Body, _ = json.Marshal(body)
			}
			p.checkImage()
			if !p.stopOnEntry {
				p.mu.Lock()
				configured := p.configured
				if !configured {
					tid := stop.ThreadID
					p.attachThread = &tid
				}
				p.mu.Unlock()
				if configured {
					p.resumeAttached(stop.ThreadID)
				}
				return
			}
			p.Output("console", "Debugger attached: the program is halted.\n")
			var body map[string]any
			_ = json.Unmarshal(m.Body, &body)
			body["reason"] = "entry"
			m.Body, _ = json.Marshal(body)
		}
		p.mu.Lock()
		pausing := p.pausing
		p.pausing = false
		stepping := p.stepThread != 0
		p.mu.Unlock()
		if !pausing && !stepping && !p.countHits(m.Body) {
			// No hit condition holds: nothing the IDE asked for stopped it.
			args, _ := json.Marshal(map[string]any{"threadId": stop.ThreadID})
			p.setRunning(true)
			p.call("continue", args, 30*time.Second)
			return
		}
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
// configurationDone passes the IDE's configurationDone to GDB, then lets
// the target run if its stop on attaching came first and is to be passed
// over. GDB's answer goes to the IDE in order with its others: the IDE may
// wait for it before the launch response that follows it.
func (p *Proxy) configurationDone(m *Message) {
	p.forwardEdited(m, func(*Message) {
		p.mu.Lock()
		p.configured = true
		tid := p.attachThread
		p.attachThread = nil
		p.mu.Unlock()
		if tid != nil {
			// Not on the reader: resuming calls GDB, whose answers the
			// reader has to keep reading.
			go p.resumeAttached(*tid)
		}
	})
}

// resumeAttached lets the target run after GDB's stop on attaching.
func (p *Proxy) resumeAttached(threadID int) {
	p.Output("console", "Debugger attached: the program is running.\n")
	args, _ := json.Marshal(map[string]any{"threadId": threadID})
	p.setRunning(true)
	p.call("continue", args, 30*time.Second)
}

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

// consoleWriter shows GDB's stderr in the debug console and watches for
// fatal breakpoint-removal errors indicating an unrecoverable lost target
// connection (even when middleware is disabled with --no-goroutines).
type consoleWriter struct {
	p       *Proxy
	mu      sync.Mutex
	partial string
}

func (w *consoleWriter) Write(b []byte) (int, error) {
	text := string(b)
	w.p.Output("stderr", text)
	w.mu.Lock()
	combined := w.partial + text
	lines := strings.Split(combined, "\n")
	w.partial = lines[len(lines)-1]
	if len(w.partial) > 4096 {
		w.partial = ""
	}
	w.mu.Unlock()
	for _, line := range lines[:len(lines)-1] {
		if isFatalTargetLossLine(line) {
			go w.p.endTargetLost("GDB could not remove breakpoints; the target is no longer accessible")
			break
		}
	}
	return len(b), nil
}

func isFatalTargetLossLine(line string) bool {
	return strings.Contains(line, "Cannot remove breakpoints because program is no longer writable") ||
		strings.Contains(line, "Further execution is probably impossible")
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
	p.exceptionOff = map[int]bool{}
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
	p.fitExceptionBreakpoints()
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
	p.exception = nil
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
				thread, _ := body["threadId"].(float64)
				p.exception = &exceptionStop{filter: filter, thread: int(thread)}
			}
		}
	}
	out, _ := json.Marshal(body)
	return out
}

// --- hit conditions ---

// hitCondition is a breakpoint's DAP hitCondition: "N" (stop from the Nth
// hit on, as ">= N"), or an operator (==, !=, >, >=, <, <=, %) and N.
type hitCondition struct {
	op string
	n  int
}

var hitConditionSyntax = regexp.MustCompile(`^\s*(==|=|!=|>=|>|<=|<|%)?\s*(\d+)\s*$`)

func parseHitCondition(text string) (hitCondition, error) {
	m := hitConditionSyntax.FindStringSubmatch(text)
	if m == nil {
		return hitCondition{}, fmt.Errorf("hit condition %q is not N, or an operator (==, !=, >, >=, <, <=, %%) and N", text)
	}
	n, err := strconv.Atoi(m[2])
	if err != nil {
		return hitCondition{}, fmt.Errorf("hit condition %q: %v", text, err)
	}
	op := m[1]
	switch op {
	case "":
		op = ">="
	case "=":
		op = "=="
	case "%":
		if n == 0 {
			return hitCondition{}, fmt.Errorf("hit condition %q divides by zero", text)
		}
	}
	return hitCondition{op: op, n: n}, nil
}

// holds reports whether the breakpoint stops on its hits-th hit.
func (h hitCondition) holds(hits int) bool {
	switch h.op {
	case "==":
		return hits == h.n
	case "!=":
		return hits != h.n
	case ">":
		return hits > h.n
	case ">=":
		return hits >= h.n
	case "<":
		return hits < h.n
	case "<=":
		return hits <= h.n
	case "%":
		return hits%h.n == 0
	}
	return false // a hit condition that didn't parse never stops
}

// forwardBreakpoints sends a set*Breakpoints request to GDB without its hit
// conditions, and records them under the breakpoint numbers GDB answers
// with. A changed hit condition counts from zero again; one that doesn't
// parse leaves its breakpoint unverified, and never stops.
func (p *Proxy) forwardBreakpoints(m *Message) {
	var args map[string]any
	if json.Unmarshal(m.Arguments, &args) != nil {
		p.forward(m)
		return
	}
	bps, _ := args["breakpoints"].([]any)
	type spec struct {
		set  bool
		cond hitCondition
		err  error
	}
	specs := make([]spec, len(bps))
	for i, bp := range bps {
		b, ok := bp.(map[string]any)
		if !ok {
			continue
		}
		text, _ := b["hitCondition"].(string)
		delete(b, "hitCondition")
		if strings.TrimSpace(text) == "" {
			continue
		}
		specs[i].set = true
		specs[i].cond, specs[i].err = parseHitCondition(text)
	}
	m.Arguments, _ = json.Marshal(args)

	edit := func(r *Message) {
		var body map[string]any
		if r.Success == nil || !*r.Success || json.Unmarshal(r.Body, &body) != nil {
			return
		}
		results, _ := body["breakpoints"].([]any)
		p.mu.Lock()
		defer p.mu.Unlock()
		for i, res := range results {
			b, ok := res.(map[string]any)
			if !ok || i >= len(specs) {
				continue
			}
			n, _ := b["id"].(float64)
			id := int(n)
			if id == 0 {
				continue
			}
			s := specs[i]
			if !s.set {
				delete(p.hitConds, id)
				delete(p.hits, id)
				continue
			}
			if old, ok := p.hitConds[id]; !ok || old != s.cond {
				p.hits[id] = 0
			}
			p.hitConds[id] = s.cond
			if s.err != nil {
				b["verified"] = false
				b["message"] = s.err.Error()
			}
		}
		r.Body, _ = json.Marshal(body)
	}
	if p.hardwareBreakpoints() == 0 {
		p.forwardEdited(m, edit)
		return
	}

	// Every breakpoint takes one of a few hardware breakpoints: wait for
	// GDB's answer, so the exception breakpoints are fitted around the new
	// set before the IDE's next request can resume the target.
	r := p.call(m.Command, m.Arguments, 30*time.Second)
	if r == nil {
		p.respond(m, false, "GDB didn't answer "+m.Command, nil)
		return
	}
	edit(r)
	p.toIDE(r, m.Seq, "")
	key := m.Command
	if m.Command == "setBreakpoints" {
		var src struct {
			Source struct {
				Path string `json:"path"`
				Name string `json:"name"`
			} `json:"source"`
		}
		_ = json.Unmarshal(m.Arguments, &src)
		key = "source:" + src.Source.Path + "|" + src.Source.Name
	}
	placed := 0
	var body struct {
		Breakpoints []struct {
			Verified bool `json:"verified"`
		} `json:"breakpoints"`
	}
	if r.Success != nil && *r.Success && json.Unmarshal(r.Body, &body) == nil {
		for _, b := range body.Breakpoints {
			if b.Verified {
				placed++
			}
		}
	}
	p.mu.Lock()
	p.userBPs[key] = placed
	p.mu.Unlock()
	p.fitExceptionBreakpoints()
}

func (p *Proxy) hardwareBreakpoints() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.backend == nil {
		return 0
	}
	return p.backend.HardwareBreakpoints
}

// fitExceptionBreakpoints disables the exception breakpoints that would take
// hardware breakpoints the IDE's own need, and enables them again once
// there's room. One hardware breakpoint stays free: GDB places one at the
// return address to step over a call or out of a function.
func (p *Proxy) fitExceptionBreakpoints() {
	limit := p.hardwareBreakpoints()
	if limit == 0 {
		return
	}
	type exceptionBP struct {
		id   int
		rank int
	}
	p.mu.Lock()
	used := 0
	for _, n := range p.userBPs {
		used += n
	}
	var bps []exceptionBP
	for id, filter := range p.exceptionBPs {
		for rank, f := range ExceptionFilters {
			if f.Filter == filter {
				bps = append(bps, exceptionBP{id, rank})
			}
		}
	}
	p.mu.Unlock()
	sort.Slice(bps, func(i, j int) bool { return bps[i].rank < bps[j].rank })

	room := limit - used - 1
	var off []string
	for i, bp := range bps {
		disable := i >= room
		p.mu.Lock()
		was := p.exceptionOff[bp.id]
		p.mu.Unlock()
		if disable != was {
			cmd := "enable"
			if disable {
				cmd = "disable"
			}
			if _, ok := p.repl(fmt.Sprintf("%s %d", cmd, bp.id)); !ok {
				continue
			}
			p.mu.Lock()
			p.exceptionOff[bp.id] = disable
			p.mu.Unlock()
		}
		if disable {
			off = append(off, ExceptionFilters[bp.rank].Label)
		}
	}

	msg := strings.Join(off, " and ")
	p.mu.Lock()
	before := p.exceptionOffMsg
	p.exceptionOffMsg = msg
	p.mu.Unlock()
	switch {
	case msg == before:
	case msg != "":
		p.Output("console", fmt.Sprintf("The target has %d hardware breakpoints, and every breakpoint takes one, with one kept free for stepping: "+
			"the %s exception breakpoints are off while your breakpoints need them.\n", limit, msg))
	default:
		p.Output("console", "The exception breakpoints are back on.\n")
	}
}

// forwardEdited is forward, with edit applied to GDB's response.
func (p *Proxy) forwardEdited(m *Message, edit func(*Message)) {
	seq := int(p.gdbSeq.Add(1))
	p.mu.Lock()
	p.pending[seq] = &pendingRequest{ideSeq: m.Seq, command: m.Command, edit: edit}
	w := p.gdb
	p.mu.Unlock()
	if w == nil {
		p.mu.Lock()
		delete(p.pending, seq)
		p.mu.Unlock()
		p.respond(m, false, "GDB is gone", nil)
		return
	}
	out := *m
	out.Seq = seq
	if err := w.Write(&out); err != nil {
		p.respond(m, false, "GDB is gone: "+err.Error(), nil)
	}
}

// countHits counts a stop's breakpoint hits. It reports whether the stop is
// for the IDE: one at no breakpoint, at a breakpoint without a hit
// condition, or at one whose hit condition holds.
func (p *Proxy) countHits(raw json.RawMessage) bool {
	var body struct {
		HitBreakpointIDs []int `json:"hitBreakpointIds"`
	}
	if json.Unmarshal(raw, &body) != nil || len(body.HitBreakpointIDs) == 0 {
		return true
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	report := false
	for _, id := range body.HitBreakpointIDs {
		cond, ok := p.hitConds[id]
		if !ok {
			report = true
			continue
		}
		p.hits[id]++
		if cond.holds(p.hits[id]) {
			report = true
		}
	}
	return report
}

// Capabilities are the capabilities sigoc dap answers initialize with, for
// a front end serving IDEs on its behalf (sigoc daemon).
func Capabilities() map[string]any { return capabilities() }
