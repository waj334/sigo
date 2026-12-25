package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/internal/mcpserver"
	"pkg.si-go.dev/sigo/internal/version"
)

var daemonOpts struct {
	project     string
	stateDir    string
	allowFlash  bool
	allowWrites bool
	maxTimeout  time.Duration
	idleTimeout time.Duration
	httpAddr    string
	json        bool
}

var daemonCmd = &cobra.Command{
	Use:   "daemon",
	Short: "Share one debug session between an IDE and AI agents",
	Long: `Run a long-lived server for one project that holds the debug session,
the logs and the probe, shared by an IDE's debugger and AI agents:

  - 'sigoc dap --connect' is the IDE's debug adapter: it launches or joins
    the daemon's session.
  - 'sigoc mcp --connect' serves an agent over stdio through the daemon.
  - Agents that take a URL use MCP over HTTP on 127.0.0.1, with the bearer
    token from 'sigoc daemon status' (requests from web pages are refused).

Both see the same stops, breakpoints and console. The IDE always wins: while
the user steps or pauses there, agent run control is refused until they
continue, and an IDE command cuts short an agent's waiting continue.

Both --connect commands start the daemon when none runs. It exits when it
has had no clients and no debug session for --idle-timeout. The write gates
(--allow-flash, --allow-writes) apply to the agents' tools.

  sigoc daemon start     start one in the background
  sigoc daemon status    where it serves, with the token
  sigoc daemon watch     its sessions and clients, as JSON lines
  sigoc daemon stop      end it and its debug session`,
	Args: cobra.NoArgs,
	Run: func(cmd *cobra.Command, args []string) {
		if err := runDaemon(); err != nil {
			fmt.Fprintf(os.Stderr, "sigoc daemon: %v\n", err)
			os.Exit(1)
		}
	},
}

var daemonStartCmd = &cobra.Command{
	Use:   "start",
	Short: "Start the project's daemon in the background",
	Args:  cobra.NoArgs,
	Run: func(cmd *cobra.Command, args []string) {
		exitOn(daemonStart())
	},
}

var daemonStatusCmd = &cobra.Command{
	Use:   "status",
	Short: "Show where the project's daemon serves, with its token",
	Args:  cobra.NoArgs,
	Run: func(cmd *cobra.Command, args []string) {
		d, err := mcpserver.FindDaemon(daemonOpts.project, daemonOpts.stateDir)
		exitOn(err)
		printDiscovery(d)
	},
}

var daemonWatchOnce bool

var daemonWatchCmd = &cobra.Command{
	Use:   "watch",
	Short: "Print the project's daemon's status as JSON lines, as it changes",
	Long: `Print the status of the project's daemon as a JSON line, then another at
each change: its debug sessions (each board's state, why it stopped, who
drives it), the agents and IDEs connected, the GDB servers it keeps and its
serial monitor. While no daemon runs it prints {"running":false} and waits
for one; it doesn't start one. --once prints the status and exits.`,
	Args: cobra.NoArgs,
	Run: func(cmd *cobra.Command, args []string) {
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer stop()
		if daemonWatchOnce {
			ctx2, cancel := context.WithCancel(ctx)
			defer cancel()
			ctx = ctx2
			stop = cancel
		}
		enc := json.NewEncoder(os.Stdout)
		err := mcpserver.WatchDaemon(ctx, daemonOpts.project, daemonOpts.stateDir, func(st mcpserver.DaemonStatus) {
			_ = enc.Encode(st)
			if daemonWatchOnce {
				stop()
			}
		})
		exitOn(err)
	},
}

var daemonStopCmd = &cobra.Command{
	Use:   "stop",
	Short: "Stop the project's daemon and its debug session",
	Args:  cobra.NoArgs,
	Run: func(cmd *cobra.Command, args []string) {
		d, err := mcpserver.StopDaemon(daemonOpts.project, daemonOpts.stateDir)
		exitOn(err)
		fmt.Printf("stopped the sigoc daemon (pid %d) for %s\n", d.PID, d.Project)
	},
}

func exitOn(err error) {
	if err != nil {
		fmt.Fprintf(os.Stderr, "sigoc daemon: %v\n", err)
		os.Exit(1)
	}
}

func init() {
	pf := daemonCmd.PersistentFlags()
	pf.StringVar(&daemonOpts.project, "project", ".", "project directory: tools run in it and paths may not leave it")
	pf.StringVar(&daemonOpts.stateDir, "state-dir", "", "directory for the discovery file and socket (default: the user cache directory)")
	pf.BoolVar(&daemonOpts.json, "json", false, "print the discovery as JSON (start, status)")
	_ = pf.MarkHidden("state-dir")
	addDaemonServeFlags(daemonCmd)
	addDaemonServeFlags(daemonStartCmd)
	daemonWatchCmd.Flags().BoolVar(&daemonWatchOnce, "once", false, "print the status once and exit")
	daemonCmd.AddCommand(daemonStartCmd, daemonStatusCmd, daemonStopCmd, daemonWatchCmd)
	sigoCmd.AddCommand(daemonCmd)
}

func addDaemonServeFlags(c *cobra.Command) {
	f := c.Flags()
	f.BoolVar(&daemonOpts.allowFlash, "allow-flash", true, "allow agents' tools that program a board (flash, test on hardware)")
	f.BoolVar(&daemonOpts.allowWrites, "allow-writes", false, "allow agents' tools that write target memory while debugging")
	f.DurationVar(&daemonOpts.maxTimeout, "max-timeout", 30*time.Minute, "longest any agent tool call may run")
	f.DurationVar(&daemonOpts.idleTimeout, "idle-timeout", 2*time.Minute, "exit after this long with no clients and no debug session")
	f.StringVar(&daemonOpts.httpAddr, "http", "127.0.0.1:0", "loopback address for MCP over HTTP")
}

// daemonServeArgs are the flags a started daemon gets.
func daemonServeArgs() []string {
	return []string{
		fmt.Sprintf("--allow-flash=%t", daemonOpts.allowFlash),
		fmt.Sprintf("--allow-writes=%t", daemonOpts.allowWrites),
		"--max-timeout", daemonOpts.maxTimeout.String(),
		"--idle-timeout", daemonOpts.idleTimeout.String(),
		"--http", daemonOpts.httpAddr,
	}
}

func runDaemon() error {
	sigoc, err := os.Executable()
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	return mcpserver.RunDaemon(ctx, mcpserver.DaemonOptions{
		Options: mcpserver.Options{
			Sigoc:       sigoc,
			Project:     daemonOpts.project,
			AllowFlash:  daemonOpts.allowFlash,
			AllowWrites: daemonOpts.allowWrites,
			MaxTimeout:  daemonOpts.maxTimeout,
			Version:     version.Short(),
		},
		IdleTimeout: daemonOpts.idleTimeout,
		HTTPAddr:    daemonOpts.httpAddr,
		StateDir:    daemonOpts.stateDir,
	})
}

func daemonStart() error {
	if d, err := mcpserver.FindDaemon(daemonOpts.project, daemonOpts.stateDir); err == nil {
		fmt.Fprintf(os.Stderr, "sigoc daemon: already running (pid %d)\n", d.PID)
		printDiscovery(d)
		return nil
	} else if !errors.Is(err, mcpserver.ErrNoDaemon) {
		return err
	}
	sigoc, err := os.Executable()
	if err != nil {
		return err
	}
	d, err := mcpserver.StartDaemon(sigoc, daemonOpts.project, daemonOpts.stateDir, daemonServeArgs())
	if err != nil {
		return err
	}
	printDiscovery(d)
	return nil
}

func printDiscovery(d *mcpserver.Discovery) {
	if daemonOpts.json {
		data, _ := json.MarshalIndent(d, "", "  ")
		fmt.Println(string(data))
		return
	}
	fmt.Printf("sigoc daemon (pid %d) for %s\n", d.PID, d.Project)
	fmt.Printf("  MCP over HTTP: %s\n  token: %s\n  socket: %s\n  log: %s\n", d.URL, d.Token, d.Socket, d.Log)
	fmt.Printf("  agents may flash: %t, write memory: %t\n", d.AllowFlash, d.AllowWrites)
}

// connectDaemon bridges stdio to project's daemon for kind, starting the
// daemon with args if none runs.
// connectDaemonGates bridges an IDE's DAP to the project's daemon: gates
// (its start flags) when the IDE gave them, then set on the daemon, running
// or started.
func connectDaemonGates(project string, gates []string, flash, writes bool, keep *bool) error {
	sigoc, err := os.Executable()
	if err != nil {
		return err
	}
	conn, d, err := mcpserver.ConnectDaemon(sigoc, project, "", "dap", gates)
	if err != nil {
		return err
	}
	if len(gates) > 0 {
		if err := mcpserver.SetDaemonGates(d, flash, writes); err != nil {
			conn.Close()
			return fmt.Errorf("setting the agents' write gates: %w", err)
		}
	}
	if keep != nil {
		if err := mcpserver.SetDaemonKeep(d, *keep); err != nil {
			conn.Close()
			return fmt.Errorf("keeping GDB servers: %w", err)
		}
	}
	return mcpserver.Bridge(conn, os.Stdin, os.Stdout)
}

func connectDaemon(project, kind string, args []string) error {
	sigoc, err := os.Executable()
	if err != nil {
		return err
	}
	conn, d, err := mcpserver.ConnectDaemon(sigoc, project, "", kind, args)
	if err != nil {
		return err
	}
	if kind == "mcp" && d != nil {
		fmt.Fprintf(os.Stderr, "sigoc mcp: connected to the sigoc daemon (pid %d) for %s\n", d.PID, d.Project)
	}
	return mcpserver.Bridge(conn, os.Stdin, os.Stdout)
}
