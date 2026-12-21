// Package mcpserver is 'sigoc mcp': a Model Context Protocol server that
// lets AI agents build, flash and test SiGo firmware through structured tool
// calls. Each tool runs sigoc itself as a child process, in the project.
//
// Plan: .local/sigoc_mcp_server_plan.md.
package mcpserver

import (
	"context"
	"errors"
	"os"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// Options configure a server.
type Options struct {
	// Sigoc is the sigoc executable the tools run.
	Sigoc string
	// Project is the directory every path argument must stay in.
	Project string
	// AllowFlash allows tools that program a board: flash, and test on
	// hardware.
	AllowFlash bool
	// AllowWrites allows writing target memory: peripheral registers,
	// variables and RAM.
	AllowWrites bool
	// MaxTimeout caps every tool's timeout; 0 means 30 minutes.
	MaxTimeout time.Duration
	// Env is the environment of the sigoc processes; nil means this
	// process's.
	Env []string
	// Version is reported to clients.
	Version string
}

// Server holds the tools' state.
type Server struct {
	opts    Options
	project *project
	run     *runner
	mgr     *Manager
	logs    *Logs
	serial  serialMonitor
	// agent is the MCP client's place in the session core.
	agent *Client
	mcp   *mcp.Server
}

// New returns the server with its tools.
func New(opts Options) (*Server, error) {
	if opts.Sigoc == "" {
		return nil, errors.New("no sigoc executable")
	}
	if opts.Project == "" {
		opts.Project = "."
	}
	if opts.MaxTimeout <= 0 {
		opts.MaxTimeout = 30 * time.Minute
	}
	if opts.Env == nil {
		opts.Env = os.Environ()
	}
	proj, err := newProject(opts.Project)
	if err != nil {
		return nil, err
	}
	s := &Server{opts: opts, project: proj, run: &runner{sigoc: opts.Sigoc, env: opts.Env}, mgr: newManager(), logs: newLogs()}
	s.mgr.output = func(sess int, l string) { s.logs.sessionLine(sourceConsole, sess, l) }
	s.agent = s.mgr.AddClient("agent", nil)
	s.mcp = mcp.NewServer(&mcp.Implementation{Name: "sigoc", Title: "SiGo", Version: opts.Version}, &mcp.ServerOptions{
		Instructions: instructions,
	})
	s.addTools(s.mcp)
	s.addDebugTools(s.mcp)
	s.addInspectTools(s.mcp)
	s.addLogTools(s.mcp)
	s.addWriteTools(s.mcp)
	return s, nil
}

// MCP returns the MCP server, to connect transports to.
func (s *Server) MCP() *mcp.Server { return s.mcp }

// Close ends the debug session, if any, and the serial monitor.
func (s *Server) Close() {
	s.mgr.Shutdown()
	s.stopSerial()
}

// Run serves MCP on stdin and stdout until the client disconnects or ctx
// ends, then ends the debug session.
func Run(ctx context.Context, opts Options) error {
	s, err := New(opts)
	if err != nil {
		return err
	}
	defer s.Close()
	return s.mcp.Run(ctx, &mcp.StdioTransport{})
}

// instructions is what a client tells its model about the server.
const instructions = `SiGo is a Go compiler and runtime for bare-metal microcontrollers. These tools run sigoc, the SiGo toolchain, in the user's project: inspect the project and its target (project_info), list supported CPUs and boards (targets_list) and attached probes and boards (devices_list), build firmware with structured compiler diagnostics (build), report memory use (size), program a board (flash), run Go tests in QEMU or on a board (test), and debug the firmware on the board or in QEMU (debug_start, debug_breakpoints, debug_continue, debug_step, debug_state, debug_pause, target_reset, debug_stop) inspect it while stopped (debug_evaluate, debug_variables, debug_goroutines, heap_stats, peripherals_read, debug_memory, debug_fault) and, if the user allowed writes, change it (peripherals_write, debug_set_variable, debug_memory_write). Output is read by cursor with logs_read: the board's serial port (serial_monitor), the debugger's console, and sigoc's build and flash log.

A project's target is described by target.yaml (CPU, build tags, programmer, cores). Paths are relative to the project directory; dir selects a subdirectory to run in. Build, flash and test results report ok=false with diagnostics and the end of the log rather than failing the call; a call fails only when its arguments are wrong or the user disallowed it.

A typical loop: project_info, then build (fix diagnostics) and test; to see the firmware run, debug_start (flash: false attaches without programming), set breakpoints with debug_breakpoints, debug_continue until a stop, inspect, then fix the code and flash, which restarts the open session on the new firmware. When the target stops with reason "exception", debug_state already holds the decoded panic or fault. Read the board's output with logs_read (source serial) using the next cursor of the previous read.

Several boards (two nodes on a bus, a sender and a receiver) are debugged as several sessions, one per board: debug_start each with its probe (devices_list), or new_session: true for another QEMU instance. debug_sessions lists them. With more than one open, the debug and inspection tools, flash and logs_read's console take session; breakpoints apply to every session unless given one; debug_continue and debug_pause take sessions or all: true to run or stop the boards together, and debug_continue's halt_others_on_stop stops the rest when one stops.

Every call that waits has a limit: debug_continue and debug_step pause a target that doesn't stop in time and say so (reason "timeout"), and build, flash and test stop sigoc after timeout_seconds. Large results are bounded: values have depth and max_children with refs to expand later, lists have max, memory reads at most 4096 bytes.`

// timeout returns the context for a tool call: seconds (0 for def),
// capped by the server's maximum.
func (s *Server) timeout(ctx context.Context, seconds int, def time.Duration) (context.Context, context.CancelFunc) {
	d := def
	if seconds > 0 {
		d = time.Duration(seconds) * time.Second
	}
	if d > s.opts.MaxTimeout {
		d = s.opts.MaxTimeout
	}
	return context.WithTimeout(ctx, d)
}
