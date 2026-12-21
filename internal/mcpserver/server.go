// Package mcpserver is 'sigoc mcp': a Model Context Protocol server that
// lets AI agents build, flash and test SiGo firmware through structured tool
// calls. Each tool runs sigoc itself as a child process, in the project.
//
// Plan: .local/sigoc_mcp_server_plan.md (Phase 1: stateless tools).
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
}

// New returns the MCP server with its tools.
func New(opts Options) (*mcp.Server, error) {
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
	s := &Server{opts: opts, project: proj, run: &runner{sigoc: opts.Sigoc, env: opts.Env}}
	server := mcp.NewServer(&mcp.Implementation{Name: "sigoc", Title: "SiGo", Version: opts.Version}, &mcp.ServerOptions{
		Instructions: instructions,
	})
	s.addTools(server)
	return server, nil
}

// Run serves MCP on stdin and stdout until the client disconnects or ctx
// ends.
func Run(ctx context.Context, opts Options) error {
	server, err := New(opts)
	if err != nil {
		return err
	}
	return server.Run(ctx, &mcp.StdioTransport{})
}

// instructions is what a client tells its model about the server.
const instructions = `SiGo is a Go compiler and runtime for bare-metal microcontrollers. These tools run sigoc, the SiGo toolchain, in the user's project: inspect the project and its target (project_info), list supported CPUs and boards (targets_list) and attached probes and boards (devices_list), build firmware with structured compiler diagnostics (build), report memory use (size), program a board (flash), and run Go tests in QEMU or on a board (test).

A project's target is described by target.yaml (CPU, build tags, programmer, cores). Paths are relative to the project directory; dir selects a subdirectory to run in. Build, flash and test results report ok=false with diagnostics and the end of the log rather than failing the call; a call fails only when its arguments are wrong.`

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
