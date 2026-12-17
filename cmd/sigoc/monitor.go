package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/spf13/cobra"

	"pkg.si-go.dev/sigo/programmer"
)

var (
	monitorOpts struct {
		port        string
		baud        int
		noReconnect bool
		wait        bool
		eol         string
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
before flashing over the same port (esptool, bossac, nrfdfu).`,
		Args: cobra.NoArgs,
		Run: func(cmd *cobra.Command, args []string) {
			eol, ok := map[string]string{"lf": "", "cr": "\r", "crlf": "\r\n"}[strings.ToLower(monitorOpts.eol)]
			if !ok {
				fmt.Fprintf(os.Stderr, "sigoc monitor: --eol must be lf, cr or crlf, not %q\n", monitorOpts.eol)
				os.Exit(2)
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
	sigoCmd.AddCommand(monitorCmd)
}
