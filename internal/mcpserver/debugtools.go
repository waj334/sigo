package mcpserver

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"pkg.si-go.dev/sigo/debugger/dap"
)

// Debug tool defaults, each capped by Options.MaxTimeout.
const (
	debugStartTimeout    = 10 * time.Minute
	debugContinueTimeout = 10 * time.Second
	debugStepTimeout     = 10 * time.Second
	debugCallTimeout     = 2 * time.Minute
)

// errNoSession: a debug tool needs a session.
var errNoSession = errors.New("no debug session: start one with debug_start")

func (s *Server) addDebugTools(server *mcp.Server) {
	mcp.AddTool(server, &mcp.Tool{
		Name:  "debug_start",
		Title: "Start debugging",
		Description: `Start a debug session on the project's target: build the firmware with debug info, program it to the board (or start it in QEMU), and attach GDB through sigoc's debug proxy, which knows goroutines. One session at a time.
flash (default true) programs the board first. flash: false attaches to the firmware already on the board without programming it; the firmware is still built for its debug symbols (unless image is given), so it must be what the board runs.
Breakpoints set with debug_breakpoints before starting are placed before the target runs. By default the session stops on Go panics and hard faults (see debug_breakpoints' exceptions).
Without stop_on_entry the target runs: use debug_continue, debug_pause or a breakpoint to stop it.
If a session is already open (the user's, debugging in the IDE, or one started earlier), debug_start joins it as it is (joined: true).`,
		Annotations: &mcp.ToolAnnotations{DestructiveHint: ptr(true)},
	}, s.debugStart)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_stop",
		Title:       "Stop debugging",
		Description: `End the debug session. By default the target stops with it (QEMU exits); detach leaves the board running the firmware.`,
		Annotations: &mcp.ToolAnnotations{IdempotentHint: true},
	}, s.debugStop)

	mcp.AddTool(server, &mcp.Tool{
		Name:  "debug_state",
		Title: "Where the target is",
		Description: `The debug session's state and, when stopped, the stopped goroutine's stack and the decoded exception it stopped on (a panic's value, a hard fault's cause). Every debug tool returns the session's state; this one adds the stack.
After a session ends, the state says why (program exit, GDB server exit) with the end of the debugger's console.`,
		Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true},
	}, s.debugState)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_continue",
		Title:       "Continue",
		Description: `Resume the target and wait for it to stop (breakpoint, exception, exit) for up to timeout_ms. If it doesn't stop in time, it is paused and the result's reason is "timeout", with where it was.`,
	}, s.debugContinue)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_pause",
		Title:       "Pause",
		Description: `Stop the running target and report where it is.`,
	}, s.debugPause)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_step",
		Title:       "Step",
		Description: `Step the stopped goroutine: over (next line), into (into calls), out (to the caller) or instruction (one machine instruction), count times. Stepping stays on the goroutine; it stops early at a breakpoint or exception. A step that doesn't finish within timeout_ms (a blocking channel operation) is paused and reported with reason "timeout".`,
	}, s.debugStep)

	mcp.AddTool(server, &mcp.Tool{
		Name:  "debug_breakpoints",
		Title: "Breakpoints",
		Description: `Set or clear breakpoints and choose the exceptions to stop on; returns every breakpoint with whether GDB placed it (verified) and the line it landed on.
Breakpoints are kept across sessions: set them before debug_start to stop early. A breakpoint is a source line (file, line), a function ("main.loop", "pkg.si-go.dev/drivers/x.(*Dev).Read") or an instruction address ("0x10000400"); each may have a condition (Go expression) and a hit_condition ("== 3", ">= 10"). Setting one where one exists replaces it.
exceptions: "panic" (Go panics) and "hardfault" (CPU faults); both are on until changed.`,
		Annotations: &mcp.ToolAnnotations{IdempotentHint: true},
	}, s.debugBreakpoints)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "target_reset",
		Title:       "Reset the target",
		Description: `Reset the target through its debug probe or QEMU without reprogramming it. halt (default true) leaves it stopped at its reset vector; otherwise it runs from reset.`,
		Annotations: &mcp.ToolAnnotations{DestructiveHint: ptr(true)},
	}, s.targetReset)
}

// session returns the active session, or errNoSession.
func (s *Server) activeSession() (*Session, error) {
	if sess := s.mgr.Active(); sess != nil {
		return sess, nil
	}
	return nil, errNoSession
}

// noSessionInfo is the state reported when there is no session.
func (s *Server) noSessionInfo() SessionInfo {
	if last := s.mgr.Last(); last != nil {
		return last.Info()
	}
	return SessionInfo{State: stateNone}
}

// --- debug_start ---

type debugStartIn struct {
	Dir         string `json:"dir,omitempty" jsonschema:"directory to run in, relative to the project (default: the project)"`
	Target      string `json:"target,omitempty" jsonschema:"target.yaml to use (default: found in dir or its module)"`
	Package     string `json:"package,omitempty" jsonschema:"package directory to build and debug, relative to dir (default: target.yaml's, else dir)"`
	Image       string `json:"image,omitempty" jsonschema:"prebuilt ELF image with debug info, instead of building"`
	Core        string `json:"core,omitempty" jsonschema:"core of a multi-core target to debug"`
	Programmer  string `json:"programmer,omitempty" jsonschema:"debug backend: jlink, openocd, probe-rs, qemu, cmsis-dap, usb-stub, esp-usb-jtag (default: target.yaml's)"`
	Probe       string `json:"probe,omitempty" jsonschema:"probe to use: serial number or VID:PID (see devices_list)"`
	Flash       *bool  `json:"flash,omitempty" jsonschema:"program the firmware before attaching (default true); false attaches to what the board runs"`
	StopOnEntry bool   `json:"stop_on_entry,omitempty" jsonschema:"stay stopped after attaching instead of running"`
	// TimeoutSeconds covers building, programming and attaching.
	TimeoutSeconds int `json:"timeout_seconds,omitempty" jsonschema:"give up starting after this long (default 600)"`
}

type debugStartOut struct {
	Session SessionInfo `json:"session"`
	// Joined: a session was already open (the user's, in the IDE, or an
	// earlier one): this call joined it instead of starting one.
	Joined bool `json:"joined,omitempty" jsonschema:"a session was already open (started in the IDE or earlier) and this call joined it: arguments were not applied; debug_stop and debug_start to start over"`
	// Console is the start of the debugger's console: the backend, what
	// was built and programmed.
	Console []string `json:"console,omitempty"`
}

func (s *Server) debugStart(ctx context.Context, _ *mcp.CallToolRequest, in debugStartIn) (*mcp.CallToolResult, debugStartOut, error) {
	if sess := s.mgr.Active(); sess != nil {
		// Shared with an IDE or started earlier: join it as it is.
		ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
		defer cancel()
		return nil, debugStartOut{Session: sess.Describe(ctx), Joined: true, Console: sess.Console(20)}, nil
	}
	flash := in.Flash == nil || *in.Flash
	if flash && !s.opts.AllowFlash {
		return nil, debugStartOut{}, fmt.Errorf("%w; flash: false attaches without programming", errFlashDisabled)
	}
	dir, err := s.project.dir(in.Dir)
	if err != nil {
		return nil, debugStartOut{}, err
	}
	var args []string
	for _, f := range []struct{ name, value string }{
		{"--core", in.Core}, {"--programmer", in.Programmer}, {"--probe", in.Probe},
	} {
		if f.value != "" {
			if f.value[0] == '-' {
				return nil, debugStartOut{}, fmt.Errorf("%s %q: not a value", f.name, f.value)
			}
			args = append(args, f.name, f.value)
		}
	}
	if in.Image != "" {
		image, err := s.project.file(dir, in.Image)
		if err != nil {
			return nil, debugStartOut{}, err
		}
		args = append(args, "--image", image)
	}
	if !flash {
		args = append(args, "--flash=false")
	}
	target, err := s.project.file(dir, in.Target)
	if err != nil {
		return nil, debugStartOut{}, err
	}
	if target != "" {
		args = append(args, target)
	}
	if in.Package != "" {
		pkg, err := s.project.pkg(dir, in.Package)
		if err != nil {
			return nil, debugStartOut{}, err
		}
		args = append(args, pkg)
	}
	command := "launch"
	if !flash {
		command = "attach"
	}

	sess, existing, err := s.openSession(dir)
	if err != nil {
		return nil, debugStartOut{}, err
	}
	if existing != nil {
		ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
		defer cancel()
		return nil, debugStartOut{Session: existing.Describe(ctx), Joined: true, Console: existing.Console(20)}, nil
	}
	ctx, cancel := s.timeout(ctx, in.TimeoutSeconds, debugStartTimeout)
	defer cancel()
	if err := sess.start(ctx, s.agent, launchConfig{Command: command, Args: args, StopOnEntry: in.StopOnEntry}); err != nil {
		// The adapter's console says what went wrong (a build error, no
		// probe): return it with the error.
		console := sess.Console(30)
		msg := err.Error()
		sess.setEndReason("failed to start: " + firstLine(msg))
		_ = sess.Stop(context.Background(), nil, false)
		if errors.Is(err, context.DeadlineExceeded) {
			msg = "starting the debug session timed out; raise timeout_seconds if building and programming need longer"
		}
		if len(console) > 0 {
			msg += "\nconsole:\n" + joinLines(console)
		}
		return nil, debugStartOut{}, errors.New(msg)
	}
	if in.StopOnEntry {
		sess.waitStop(ctx, 0, pauseGrace)
	} else {
		// The attach stop, where the adapter checks the image, can come
		// after the launch's answer: wait for it, briefly.
		sess.waitConsole(ctx, "Debugger attached", 3*time.Second)
	}
	return nil, debugStartOut{Session: sess.Describe(ctx), Console: sess.Console(20)}, nil
}

// openSession starts a session in dir, unless one is open: then it
// returns that one as existing.
func (s *Server) openSession(dir string) (sess, existing *Session, err error) {
	s.mgr.startMu.Lock()
	defer s.mgr.startMu.Unlock()
	if a := s.mgr.Active(); a != nil {
		return nil, a, nil
	}
	sess, err = s.startSession(dir)
	return sess, nil, err
}

// startSession starts a 'sigoc dap' child in dir as the manager's session.
func (s *Server) startSession(dir string) (*Session, error) {
	proc, err := startAdapter(s.opts.Sigoc, dir, s.opts.Env)
	if err != nil {
		return nil, err
	}
	return newSession(s.mgr, proc.stdout, proc.stdin, proc, dir), nil
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

func joinLines(lines []string) string {
	out := ""
	for i, l := range lines {
		if i > 0 {
			out += "\n"
		}
		out += l
	}
	return out
}

// --- debug_stop ---

type debugStopIn struct {
	Detach bool `json:"detach,omitempty" jsonschema:"leave the target running instead of stopping it"`
}

type sessionOut struct {
	Session SessionInfo `json:"session"`
}

func (s *Server) debugStop(ctx context.Context, _ *mcp.CallToolRequest, in debugStopIn) (*mcp.CallToolResult, sessionOut, error) {
	sess := s.mgr.Active()
	if sess == nil {
		return nil, sessionOut{Session: s.noSessionInfo()}, nil
	}
	ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
	defer cancel()
	if err := sess.Stop(ctx, s.agent, in.Detach); err != nil {
		return nil, sessionOut{}, err
	}
	return nil, sessionOut{Session: sess.Info()}, nil
}

// --- debug_state ---

type debugStateIn struct {
	Frames int `json:"frames,omitempty" jsonschema:"stack frames to return (default 10, at most 100)"`
	WaitMs int `json:"wait_ms,omitempty" jsonschema:"wait up to this long (at most 30000) for the session to change (a stop, a resume, the user handing back control) before answering"`
}

type debugStateOut struct {
	Session   SessionInfo `json:"session"`
	Stack     []Frame     `json:"stack,omitempty" jsonschema:"the stopped goroutine's stack, innermost first"`
	Truncated bool        `json:"truncated,omitempty" jsonschema:"the stack has more frames"`
	// Fault is the exception the target stopped on, decoded (debug_fault
	// adds its registers).
	Fault *dap.Fault `json:"fault,omitempty"`
}

func (s *Server) debugState(ctx context.Context, _ *mcp.CallToolRequest, in debugStateIn) (*mcp.CallToolResult, debugStateOut, error) {
	sess := s.mgr.Active()
	if sess == nil {
		return nil, debugStateOut{Session: s.noSessionInfo()}, nil
	}
	if in.WaitMs > 0 {
		sess.waitChange(ctx, min(time.Duration(in.WaitMs)*time.Millisecond, maxStateWait))
	}
	ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
	defer cancel()
	out := debugStateOut{Session: sess.Describe(ctx)}
	if out.Session.State != stateStopped {
		return nil, out, nil
	}
	n := in.Frames
	if n <= 0 {
		n = 10
	}
	n = min(n, 100)
	frames, err := sess.stack(ctx, out.Session.ThreadID, n+1)
	if err != nil {
		return nil, out, err
	}
	if len(frames) > n {
		frames, out.Truncated = frames[:n], true
	}
	out.Stack = frames
	if out.Session.Reason == "exception" {
		if f, err := sess.fault(ctx); err == nil {
			f.Registers = nil
			out.Fault = f
		}
	}
	return nil, out, nil
}

// --- run control ---

type debugContinueIn struct {
	TimeoutMs int `json:"timeout_ms,omitempty" jsonschema:"how long to wait for a stop before pausing (default 10000)"`
}

func (s *Server) waitFor(ms int, def time.Duration) time.Duration {
	d := def
	if ms > 0 {
		d = time.Duration(ms) * time.Millisecond
	}
	return min(d, s.opts.MaxTimeout)
}

func (s *Server) debugContinue(ctx context.Context, _ *mcp.CallToolRequest, in debugContinueIn) (*mcp.CallToolResult, sessionOut, error) {
	sess, err := s.activeSession()
	if err != nil {
		return nil, sessionOut{}, err
	}
	info, err := sess.Continue(ctx, s.agent, s.waitFor(in.TimeoutMs, debugContinueTimeout))
	if err != nil {
		return nil, sessionOut{}, err
	}
	return nil, sessionOut{Session: info}, nil
}

type debugPauseIn struct{}

func (s *Server) debugPause(ctx context.Context, _ *mcp.CallToolRequest, _ debugPauseIn) (*mcp.CallToolResult, sessionOut, error) {
	sess, err := s.activeSession()
	if err != nil {
		return nil, sessionOut{}, err
	}
	ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
	defer cancel()
	info, err := sess.Pause(ctx, s.agent)
	if err != nil {
		return nil, sessionOut{}, err
	}
	return nil, sessionOut{Session: info}, nil
}

type debugStepIn struct {
	Mode      string `json:"mode,omitempty" jsonschema:"over (default), into, out or instruction"`
	Count     int    `json:"count,omitempty" jsonschema:"steps to take (default 1, at most 100)"`
	TimeoutMs int    `json:"timeout_ms,omitempty" jsonschema:"how long each step may take before it is paused (default 10000)"`
}

func (s *Server) debugStep(ctx context.Context, _ *mcp.CallToolRequest, in debugStepIn) (*mcp.CallToolResult, sessionOut, error) {
	sess, err := s.activeSession()
	if err != nil {
		return nil, sessionOut{}, err
	}
	mode := in.Mode
	if mode == "" {
		mode = "over"
	}
	info, err := sess.Step(ctx, s.agent, mode, min(max(in.Count, 1), 100), s.waitFor(in.TimeoutMs, debugStepTimeout))
	if err != nil {
		return nil, sessionOut{}, err
	}
	return nil, sessionOut{Session: info}, nil
}

type targetResetIn struct {
	Halt *bool `json:"halt,omitempty" jsonschema:"stay stopped at the reset vector (default true)"`
}

func (s *Server) targetReset(ctx context.Context, _ *mcp.CallToolRequest, in targetResetIn) (*mcp.CallToolResult, sessionOut, error) {
	sess, err := s.activeSession()
	if err != nil {
		return nil, sessionOut{}, err
	}
	ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
	defer cancel()
	info, err := sess.Reset(ctx, s.agent, in.Halt == nil || *in.Halt)
	if err != nil {
		return nil, sessionOut{}, err
	}
	return nil, sessionOut{Session: info}, nil
}

// --- debug_breakpoints ---

type breakpointSpec struct {
	File         string `json:"file,omitempty" jsonschema:"source file, relative to the project or absolute"`
	Line         int    `json:"line,omitempty" jsonschema:"line in file"`
	Function     string `json:"function,omitempty" jsonschema:"function name: main.loop, pkg/path.Func, pkg/path.(*Type).Method"`
	Address      string `json:"address,omitempty" jsonschema:"instruction address, such as 0x10000400"`
	Condition    string `json:"condition,omitempty" jsonschema:"stop only when this Go expression is true"`
	HitCondition string `json:"hit_condition,omitempty" jsonschema:"stop only on these hits: == 3, >= 10, % 2"`
	LogMessage   string `json:"log_message,omitempty" jsonschema:"log this instead of stopping; {expr} interpolates (source breakpoints)"`
}

type debugBreakpointsIn struct {
	Set        []breakpointSpec `json:"set,omitempty" jsonschema:"breakpoints to add or replace"`
	Clear      []breakpointSpec `json:"clear,omitempty" jsonschema:"breakpoints to remove (file and line, function or address)"`
	ClearAll   bool             `json:"clear_all,omitempty" jsonschema:"remove every breakpoint first"`
	Exceptions []string         `json:"exceptions,omitempty" jsonschema:"exceptions to stop on, replacing the current ones: panic, hardfault; [] for none"`
}

type debugBreakpointsOut struct {
	Breakpoints []Breakpoint `json:"breakpoints"`
	Exceptions  []string     `json:"exceptions"`
	// Others are other clients' breakpoints (the user's, in the IDE): GDB
	// stops at them too.
	Others []OwnedBreakpoint `json:"others,omitempty" jsonschema:"other clients' breakpoints (the user's in the IDE), where the target stops too"`
	// RemovedByIDE: breakpoints of yours the user removed in the IDE.
	RemovedByIDE []Breakpoint `json:"removed_by_ide,omitempty" jsonschema:"your breakpoints the user removed in the IDE since the last call"`
	Session      SessionInfo  `json:"session"`
}

func (s *Server) breakpoint(spec breakpointSpec, forClear bool) (Breakpoint, error) {
	b := Breakpoint{Function: spec.Function, Address: spec.Address, Line: spec.Line,
		Condition: spec.Condition, HitCondition: spec.HitCondition, LogMessage: spec.LogMessage}
	kinds := 0
	if spec.File != "" || spec.Line != 0 {
		kinds++
		if spec.File == "" || spec.Line <= 0 {
			return b, errors.New("a source breakpoint needs file and a line from 1")
		}
		path, err := s.project.resolve(s.project.root, spec.File)
		if err != nil {
			return b, err
		}
		if !forClear && filepath.Ext(path) != ".go" && filepath.Ext(path) != ".s" && filepath.Ext(path) != ".S" {
			return b, fmt.Errorf("%s: not a Go or assembly source file", spec.File)
		}
		b.File = path
	}
	if spec.Function != "" {
		kinds++
	}
	if spec.Address != "" {
		kinds++
	}
	if kinds != 1 {
		return b, errors.New("a breakpoint is one of: file and line, function, or address")
	}
	if spec.LogMessage != "" && b.File == "" {
		return b, errors.New("log_message applies to source breakpoints only")
	}
	return b, nil
}

func (s *Server) debugBreakpoints(ctx context.Context, _ *mcp.CallToolRequest, in debugBreakpointsIn) (*mcp.CallToolResult, debugBreakpointsOut, error) {
	var set, clear []Breakpoint
	for _, spec := range in.Set {
		b, err := s.breakpoint(spec, false)
		if err != nil {
			return nil, debugBreakpointsOut{}, err
		}
		set = append(set, b)
	}
	for _, spec := range in.Clear {
		b, err := s.breakpoint(spec, true)
		if err != nil {
			return nil, debugBreakpointsOut{}, err
		}
		clear = append(clear, b)
	}
	for _, e := range in.Exceptions {
		if e != "panic" && e != "hardfault" {
			return nil, debugBreakpointsOut{}, fmt.Errorf("exception %q: want panic or hardfault", e)
		}
	}
	ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
	defer cancel()
	// An omitted exceptions (nil) leaves the filters alone; [] clears them.
	err := s.agent.SetBreakpoints(ctx, set, clear, in.ClearAll, in.Exceptions)
	bps, exc := s.agent.Breakpoints()
	if bps == nil {
		bps = []Breakpoint{}
	}
	out := debugBreakpointsOut{Breakpoints: bps, Exceptions: exc, Others: s.agent.Others(), RemovedByIDE: s.agent.TakeRemovedByIDE(), Session: s.noSessionInfo()}
	if sess := s.mgr.Active(); sess != nil {
		out.Session = sess.Info()
	}
	if err != nil {
		return nil, out, err
	}
	return nil, out, nil
}
