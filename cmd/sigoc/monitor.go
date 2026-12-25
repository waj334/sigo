package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/internal/mcpserver"
	"pkg.si-go.dev/sigo/programmer"
)

var (
	monitorOpts struct {
		port        string
		baud        int
		noReconnect bool
		wait        bool
		eol         string
		connect     bool
		project     string
	}

	monitorCmd = &cobra.Command{
		Use:   "monitor",
		Short: "Connect the terminal to a board's serial port",
		Long: `Copy a serial port to stdout and stdin to the port, byte for byte, until
stdin ends or the command is interrupted. Status lines go to stderr, each
starting with "sigoc monitor: ".

The port stays monitored while a board is flashed or re-enumerates: when it
goes away the monitor waits and reopens it, finding a USB port again by its
serial number even if it comes back under another name. Stop the monitor
before flashing over the same port (esptool, bossac, nrfdfu).

With --connect, the project's sigoc daemon (started if none runs) monitors
the port, and this command shows its output from the oldest line it kept:
an AI agent reads the same output, and the daemon closes the port itself
while it, an agent or 'sigoc flash' programs the board.`,
		Args: cobra.NoArgs,
		Run: func(cmd *cobra.Command, args []string) {
			eol, ok := map[string]string{"lf": "", "cr": "\r", "crlf": "\r\n"}[strings.ToLower(monitorOpts.eol)]
			if !ok {
				fmt.Fprintf(os.Stderr, "sigoc monitor: --eol must be lf, cr or crlf, not %q\n", monitorOpts.eol)
				os.Exit(2)
			}
			if monitorOpts.connect {
				if err := connectMonitor(cmd); err != nil {
					fmt.Fprintf(os.Stderr, "sigoc monitor: %v\n", err)
					os.Exit(1)
				}
				return
			}
			ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
			defer stop()
			err := programmer.Monitor(ctx, programmer.MonitorOptions{
				Port:      monitorOpts.port,
				Baud:      monitorOpts.baud,
				Reconnect: !monitorOpts.noReconnect,
				Wait:      monitorOpts.wait,
				EOL:       eol,
				In:        os.Stdin,
				Out:       os.Stdout,
				Status: func(format string, args ...any) {
					fmt.Fprintf(os.Stderr, "sigoc monitor: "+format+"\n", args...)
				},
			})
			if err != nil {
				fmt.Fprintf(os.Stderr, "sigoc monitor: %v\n", err)
				os.Exit(1)
			}
		},
	}
)

func init() {
	monitorCmd.Flags().StringVarP(&monitorOpts.port, "port", "d", "", "serial port: device path, USB serial number or VID:PID (default: the only USB serial port)")
	monitorCmd.Flags().IntVarP(&monitorOpts.baud, "baud", "b", 115200, "baud rate")
	monitorCmd.Flags().BoolVar(&monitorOpts.noReconnect, "no-reconnect", false, "exit when the port goes away instead of waiting for it")
	monitorCmd.Flags().BoolVar(&monitorOpts.wait, "wait", false, "wait for the port to appear instead of failing when it's missing")
	monitorCmd.Flags().StringVar(&monitorOpts.eol, "eol", "lf", "line ending sent for each newline read from stdin (lf, cr, crlf)")
	monitorCmd.Flags().BoolVar(&monitorOpts.connect, "connect", false, "monitor through the project's sigoc daemon (started if none runs), shared with AI agents")
	monitorCmd.Flags().StringVar(&monitorOpts.project, "project", ".", "the daemon's project, with --connect")
	sigoCmd.AddCommand(monitorCmd)
}

// connectMonitor shows the port through the project's daemon. Settings
// left at their defaults take what the daemon's monitor already uses.
func connectMonitor(cmd *cobra.Command) error {
	sigoc, err := os.Executable()
	if err != nil {
		return err
	}
	conn, _, err := mcpserver.ConnectDaemon(sigoc, monitorOpts.project, "", "serial", nil)
	if err != nil {
		return err
	}
	defer conn.Close()
	opts := mcpserver.SerialConsoleOptions{Port: monitorOpts.port}
	if cmd.Flags().Changed("baud") {
		opts.Baud = monitorOpts.baud
	}
	if cmd.Flags().Changed("eol") {
		opts.EOL = strings.ToLower(monitorOpts.eol)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	context.AfterFunc(ctx, func() { conn.Close() })
	err = mcpserver.SerialConsole(conn, opts, os.Stdin, os.Stdout, os.Stderr)
	if ctx.Err() != nil {
		return nil
	}
	return err
}
