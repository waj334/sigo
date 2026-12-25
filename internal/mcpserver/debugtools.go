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
		Description: `Start a debug session on the project's target: build the firmware with debug info, program it to the board (or start it in QEMU), and attach GDB through sigoc's debug proxy, which knows goroutines.
flash (default true) programs the board first. flash: false attaches to the firmware already on the board without programming it; the firmware is still built for its debug symbols (unless image is given), so it must be what the board runs.
Breakpoints set with debug_breakpoints before starting are placed before the target runs. By default the session stops on Go panics and hard faults (see debug_breakpoints' exceptions).
Without stop_on_entry the target runs: use debug_continue, debug_pause or a breakpoint to stop it.
Each board is its own session, with its own id: to debug several boards at once (two nodes on a bus), start one session per board with its probe (see devices_list), or new_session: true for another QEMU instance, then name the session in the other debug tools. If a session is already open on the probe asked for, or with no probe, the only open one (the user's, debugging in the IDE, or one started earlier), debug_start joins it as it is (joined: true).`,
		Annotations: &mcp.ToolAnnotations{DestructiveHint: ptr(true)},
	}, s.debugStart)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_sessions",
		Title:       "Debug sessions",
		Description: `List the open debug sessions, one per board, with their ids, targets, probes and states. With several open, the debug and inspection tools need session.`,
		Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true},
	}, s.debugSessions)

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
		Name:  "debug_continue",
		Title: "Continue",
		Description: `Resume the target and wait for it to stop (breakpoint, exception, exit) for up to timeout_ms. If it doesn't stop in time, it is paused and the result's reason is "timeout", with where it was.
wait: false resumes and answers at once, leaving the target running: use it when the user wants to use the device (and a breakpoint may take a while to hit), then debug_state with wait_ms to see whether it stopped.
sessions (or all: true) resumes several sessions' targets together, milliseconds apart, and reports each one's state in sessions; halt_others_on_stop pauses the rest as soon as one stops.`,
	}, s.debugContinue)

	mcp.AddTool(server, &mcp.Tool{
		Name:        "debug_pause",
		Title:       "Pause",
		Description: `Stop the running target and report where it is. sessions (or all: true) pauses several sessions' targets together.`,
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

// sessionArg names the debug session a tool acts on.
type sessionArg struct {
	Session int `json:"session,omitempty" jsonschema:"debug session id (see debug_sessions); needed when several are open"`
}

// activeSession returns session id, or with 0 the only open one.
func (s *Server) activeSession(id int) (*Session, error) {
	sess, err := s.mgr.Pick(id)
	if err == nil && id != 0 && sess.State() == stateEnded {
		return nil, s.mgr.endedError(sess)
	}
	return sess, err
}

// noSessionInfo is the state reported when session id (0: any) isn't
// open: how it ended, or none.
func (s *Server) noSessionInfo(id int) SessionInfo {
	if id != 0 {
		if sess := s.mgr.Get(id); sess != nil {
			return sess.Info()
		}
		return SessionInfo{ID: id, State: stateNone}
	}
	if last := s.mgr.Last(); last != nil {
		return last.Info()
	}
	return SessionInfo{State: stateNone}
}

// stateSession returns the session a state tool reports on: id's, the only
// open one, or none (nil without error) when none is open.
func (s *Server) stateSession(id int) (*Session, error) {
	if id == 0 && len(s.mgr.Live()) == 0 {
		return nil, nil
	}
	return s.mgr.Pick(id)
}

// --- debug_sessions ---

type debugSessionsIn struct{}

type debugSessionsOut struct {
	Sessions []SessionInfo `json:"sessions"`
}

func (s *Server) debugSessions(ctx context.Context, _ *mcp.CallToolRequest, _ debugSessionsIn) (*mcp.CallToolResult, debugSessionsOut, error) {
	ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
	defer cancel()
	out := debugSessionsOut{Sessions: []SessionInfo{}}
	for _, sess := range s.mgr.Live() {
		out.Sessions = append(out.Sessions, sess.Describe(ctx))
	}
	return nil, out, nil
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
	// NewSession starts a session even when one is open: another board,
	// another QEMU instance.
	NewSession bool `json:"new_session,omitempty" jsonschema:"start another session even when one is open (another board without a probe named, another QEMU instance); refused on a probe another session holds"`
	// TimeoutSeconds covers building, programming and attaching.
	TimeoutSeconds int `json:"timeout_seconds,omitempty" jsonschema:"give up starting after this long (default 600)"`
}

type debugStartOut struct {
	Session SessionInfo `json:"session"`
	// Joined: a session was already open (the user's, in the IDE, or an
	// earlier one): this call joined it instead of starting one.
	Joined bool `json:"joined,omitempty" jsonschema:"a session was already open on this board (started in the IDE or earlier) and this call joined it: arguments were not applied; debug_stop and debug_start to start over"`
	// Console is the start of the debugger's console: the backend, what
	// was built and programmed.
	Console []string `json:"console,omitempty"`
}

func (s *Server) debugStart(ctx context.Context, _ *mcp.CallToolRequest, in debugStartIn) (*mcp.CallToolResult, debugStartOut, error) {
	if sess, err := s.mgr.joinable(in.Probe, in.NewSession); err != nil || sess != nil {
		if err != nil {
			return nil, debugStartOut{}, err
		}
		// Shared with an IDE or started earlier: join it as it is.
		ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
		defer cancel()
		return nil, debugStartOut{Session: sess.Describe(ctx), Joined: true, Console: sess.Console(20)}, nil
	}
	flash := in.Flash == nil || *in.Flash
	if flash && !s.allowFlash() {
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

	sess, existing, err := s.openSession(dir, in.Probe, in.NewSession)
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
	cfg := s.keptConfig(ctx, sess.ID, dir, launchConfig{Command: command, Args: args, StopOnEntry: in.StopOnEntry})
	if err := sess.start(ctx, s.agent, cfg); err != nil {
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

// openSession starts a session in dir for probe, unless one it should
// join is open (see Manager.joinable): then it returns that one as
// existing.
func (s *Server) openSession(dir, probe string, forceNew bool) (sess, existing *Session, err error) {
	s.mgr.startMu.Lock()
	defer s.mgr.startMu.Unlock()
	if existing, err = s.mgr.joinable(probe, forceNew); err != nil || existing != nil {
		return nil, existing, err
	}
	sess, err = s.startSession(dir, nil)
	return sess, nil, err
}

// joinable returns the open session a start for probe joins: the one on
// that probe or, with no probe, the only one. It returns nil when a new
// session should start, and refuses a new session on a probe one holds,
// or a start without probe or new_session among several.
func (m *Manager) joinable(probe string, forceNew bool) (*Session, error) {
	live := m.Live()
	if probe != "" {
		for _, s := range live {
			if s.Info().Probe != "" && strings.EqualFold(s.Info().Probe, probe) {
				if forceNew {
					return nil, fmt.Errorf("%s holds probe %s: debug_stop it first, or debug it there", s.label(), probe)
				}
				return s, nil
			}
		}
		return nil, nil
	}
	if forceNew {
		return nil, nil
	}
	switch len(live) {
	case 0:
		return nil, nil
	case 1:
		return live[0], nil
	}
	return nil, fmt.Errorf("several debug sessions are open: give probe to join or start the one on that board, or new_session%s", m.openList())
}

// startSession starts a 'sigoc dap' child in dir as a session, or as
// session prev started again.
func (s *Server) startSession(dir string, prev *Session) (*Session, error) {
	proc, err := startAdapter(s.opts.Sigoc, dir, s.opts.Env)
	if err != nil {
		return nil, err
	}
	return newSession(s.mgr, proc.stdout, proc.stdin, proc, dir, prev), nil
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
	sessionArg
	Detach bool `json:"detach,omitempty" jsonschema:"leave the target running instead of stopping it"`
}

type sessionOut struct {
	Session SessionInfo `json:"session"`
}

func (s *Server) debugStop(ctx context.Context, _ *mcp.CallToolRequest, in debugStopIn) (*mcp.CallToolResult, sessionOut, error) {
	sess, err := s.stateSession(in.Session)
	if err != nil {
		return nil, sessionOut{}, err
	}
	if sess == nil || sess.State() == stateEnded {
		return nil, sessionOut{Session: s.noSessionInfo(in.Session)}, nil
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
	sessionArg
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
	sess, err := s.stateSession(in.Session)
	if err != nil {
		return nil, debugStateOut{}, err
	}
	if sess == nil {
		return nil, debugStateOut{Session: s.noSessionInfo(0)}, nil
	}
	if in.WaitMs > 0 {
		sess.waitChange(ctx, min(time.Duration(in.WaitMs)*time.Millisecond, maxStateWait))
	}
	ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
	defer cancel()
	out := debugStateOut{Session: sess.Describe(ctx)}
	if out.Session.State == stateEnded {
		if next := s.mgr.successor(sess); next != nil {
			out.Session.ReplacedBy = next.ID
		}
	}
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

// groupArg names several sessions for coordinated run control.
type groupArg struct {
	sessionArg
	Sessions []int `json:"sessions,omitempty" jsonschema:"several debug sessions to act on together (instead of session)"`
	All      bool  `json:"all,omitempty" jsonschema:"act on every open debug session together"`
}

// group returns the sessions g names, and whether it named several.
func (s *Server) group(g groupArg) ([]*Session, bool, error) {
	if !g.All && len(g.Sessions) == 0 {
		sess, err := s.activeSession(g.Session)
		if err != nil {
			return nil, false, err
		}
		return []*Session{sess}, false, nil
	}
	if g.Session != 0 {
		return nil, false, errors.New("give session, or sessions or all, not both")
	}
	if g.All {
		if len(g.Sessions) > 0 {
			return nil, false, errors.New("give sessions or all, not both")
		}
		live := s.mgr.Live()
		if len(live) == 0 {
			return nil, false, errNoSession
		}
		return live, true, nil
	}
	var out []*Session
	seen := map[int]bool{}
	for _, id := range g.Sessions {
		if seen[id] {
			continue
		}
		seen[id] = true
		sess, err := s.activeSession(id)
		if err != nil {
			return nil, false, err
		}
		out = append(out, sess)
	}
	return out, true, nil
}

// runOut is the result of run control on one session or several.
type runOut struct {
	// Session is the one session acted on; with several, the first to
	// stop.
	Session SessionInfo `json:"session"`
	// Sessions: each session's state, when acting on several.
	Sessions []SessionInfo `json:"sessions,omitempty" jsonschema:"each session's state, when acting on several"`
}

type debugContinueIn struct {
	groupArg
	TimeoutMs        int   `json:"timeout_ms,omitempty" jsonschema:"how long to wait for a stop before pausing (default 10000)"`
	HaltOthersOnStop bool  `json:"halt_others_on_stop,omitempty" jsonschema:"with several sessions: pause the others as soon as one stops"`
	Wait             *bool `json:"wait,omitempty" jsonschema:"false: resume and answer at once, leaving the target running (default true)"`
}

func (s *Server) waitFor(ms int, def time.Duration) time.Duration {
	d := def
	if ms > 0 {
		d = time.Duration(ms) * time.Millisecond
	}
	return min(d, s.opts.MaxTimeout)
}

func (s *Server) debugContinue(ctx context.Context, _ *mcp.CallToolRequest, in debugContinueIn) (*mcp.CallToolResult, runOut, error) {
	sessions, several, err := s.group(in.groupArg)
	if err != nil {
		return nil, runOut{}, err
	}
	timeout := s.waitFor(in.TimeoutMs, debugContinueTimeout)
	if in.Wait != nil && !*in.Wait {
		infos := make([]SessionInfo, len(sessions))
		for i, sess := range sessions {
			if infos[i], err = sess.Continue(ctx, s.agent, 0); err != nil {
				return nil, runOut{}, err
			}
		}
		if !several {
			return nil, runOut{Session: infos[0]}, nil
		}
		return nil, runOut{Session: infos[0], Sessions: infos}, nil
	}
	if !several {
		info, err := sessions[0].Continue(ctx, s.agent, timeout)
		if err != nil {
			return nil, runOut{}, err
		}
		return nil, runOut{Session: info}, nil
	}
	infos, first := continueGroup(ctx, s.agent, sessions, timeout, in.HaltOthersOnStop)
	return nil, runOut{Session: infos[first], Sessions: infos}, nil
}

type debugPauseIn struct {
	groupArg
}

func (s *Server) debugPause(ctx context.Context, _ *mcp.CallToolRequest, in debugPauseIn) (*mcp.CallToolResult, runOut, error) {
	sessions, several, err := s.group(in.groupArg)
	if err != nil {
		return nil, runOut{}, err
	}
	ctx, cancel := s.timeout(ctx, 0, debugCallTimeout)
	defer cancel()
	if !several {
		info, err := sessions[0].Pause(ctx, s.agent)
		if err != nil {
			return nil, runOut{}, err
		}
		return nil, runOut{Session: info}, nil
	}
	infos := pauseGroup(ctx, s.agent, sessions)
	return nil, runOut{Session: infos[0], Sessions: infos}, nil
}

type debugStepIn struct {
	sessionArg
	Mode      string `json:"mode,omitempty" jsonschema:"over (default), into, out or instruction"`
	Count     int    `json:"count,omitempty" jsonschema:"steps to take (default 1, at most 100)"`
	TimeoutMs int    `json:"timeout_ms,omitempty" jsonschema:"how long each step may take before it is paused (default 10000)"`
}

func (s *Server) debugStep(ctx context.Context, _ *mcp.CallToolRequest, in debugStepIn) (*mcp.CallToolResult, sessionOut, error) {
	sess, err := s.activeSession(in.Session)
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
	sessionArg
	Halt *bool `json:"halt,omitempty" jsonschema:"stay stopped at the reset vector (default true)"`
}

func (s *Server) targetReset(ctx context.Context, _ *mcp.CallToolRequest, in targetResetIn) (*mcp.CallToolResult, sessionOut, error) {
	sess, err := s.activeSession(in.Session)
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
	Session      int    `json:"session,omitempty" jsonschema:"only in this debug session (see debug_sessions); omitted: every session. In clear, omitted clears it in every session"`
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
	// Sessions: every open session's state, when several are open.
	Sessions []SessionInfo `json:"sessions,omitempty" jsonschema:"every open session's state, when several are open"`
}

func (s *Server) breakpoint(spec breakpointSpec, forClear bool) (Breakpoint, error) {
	b := Breakpoint{Function: spec.Function, Address: spec.Address, Line: spec.Line,
		Condition: spec.Condition, HitCondition: spec.HitCondition, LogMessage: spec.LogMessage, Session: spec.Session}
	if spec.Session < 0 {
		return b, errors.New("session: want a session id from 1, or none for every session")
	}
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
	out := debugBreakpointsOut{Breakpoints: bps, Exceptions: exc, Others: s.agent.Others(), RemovedByIDE: s.agent.TakeRemovedByIDE(), Session: s.noSessionInfo(0)}
	switch live := s.mgr.Live(); len(live) {
	case 0:
	case 1:
		out.Session = live[0].Info()
	default:
		out.Session = live[0].Info()
		for _, sess := range live {
			out.Sessions = append(out.Sessions, sess.Info())
		}
	}
	if err != nil {
		return nil, out, err
	}
	return nil, out, nil
}
