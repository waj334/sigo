package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/internal/mcpserver"
	"pkg.si-go.dev/sigo/internal/version"
)

var mcpOpts struct {
	project     string
	allowFlash  bool
	allowWrites bool
	maxTimeout  time.Duration
	connect     bool
}

var mcpCmd = &cobra.Command{
	Use:   "mcp",
	Short: "Model Context Protocol server on stdin/stdout, for AI agents",
	Long: `Serve the Model Context Protocol on stdin and stdout, so AI coding agents
(Claude Code, Cursor, Codex, JetBrains AI Assistant, ...) can build, flash and
test SiGo firmware through tool calls: build, size, flash and test; debug
it on the board or in QEMU (breakpoints, stepping, Go values, goroutines,
peripheral registers, memory, decoded panics and faults); and read the
board's serial port and the debugger's console. Each tool runs sigoc in the
project, as a separate process.

Every path a tool is given must stay inside --project (default: the
directory sigoc mcp starts in). Programming boards is allowed unless
--allow-flash=false. Writing target memory (peripheral registers, variables,
RAM) is refused unless --allow-writes is given: the person configuring the
server decides, not the agent.

Register it with an agent, for example:
  claude mcp add sigo -- sigoc mcp --project .

With --connect, the tools are served by the project's 'sigoc daemon'
(started if none runs), so the agent shares the debug session with the IDE
debugging through 'sigoc dap --connect'. The flags then configure the daemon
it starts; a running daemon keeps its own.`,
	Args: cobra.NoArgs,
	Run: func(cmd *cobra.Command, args []string) {
		if err := runMCP(); err != nil {
			fmt.Fprintf(os.Stderr, "sigoc mcp: %v\n", err)
			os.Exit(1)
		}
	},
}

func init() {
	mcpCmd.Flags().StringVar(&mcpOpts.project, "project", ".", "project directory: tools run in it and paths may not leave it")
	mcpCmd.Flags().BoolVar(&mcpOpts.allowFlash, "allow-flash", true, "allow tools that program a board (flash, test on hardware)")
	mcpCmd.Flags().BoolVar(&mcpOpts.allowWrites, "allow-writes", false, "allow tools that write target memory while debugging (peripheral registers, variables, RAM)")
	mcpCmd.Flags().DurationVar(&mcpOpts.maxTimeout, "max-timeout", 30*time.Minute, "longest any tool call may run")
	mcpCmd.Flags().BoolVar(&mcpOpts.connect, "connect", false, "serve through the project's sigoc daemon, sharing its debug session with the IDE")
	sigoCmd.AddCommand(mcpCmd)
}

func runMCP() error {
	if mcpOpts.connect {
		return connectDaemon(mcpOpts.project, "mcp", []string{
			fmt.Sprintf("--allow-flash=%t", mcpOpts.allowFlash),
			fmt.Sprintf("--allow-writes=%t", mcpOpts.allowWrites),
			"--max-timeout", mcpOpts.maxTimeout.String(),
		})
	}
	sigoc, err := os.Executable()
	if err != nil {
		return err
	}
	// The protocol owns stdout: nothing else may write to it. The server
	// only runs sigoc as child processes, which get their own pipes.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	return mcpserver.Run(ctx, mcpserver.Options{
		Sigoc:       sigoc,
		Project:     mcpOpts.project,
		AllowFlash:  mcpOpts.allowFlash,
		AllowWrites: mcpOpts.allowWrites,
		MaxTimeout:  mcpOpts.maxTimeout,
		Version:     version.Short(),
	})
}
