package main

import (
	"context"
	"fmt"
	"os"

	"pkg.si-go.dev/sigo/internal/mcpserver"
	"pkg.si-go.dev/sigo/programmer"
)

// programHeld programs a board as programmer.PrepareAndProgram does, with
// the project's sigoc daemon, if one runs, holding off meanwhile: it closes
// the serial port it monitors and frees the probes its kept GDB servers
// hold, which the programmer may need.
func programHeld(ctx context.Context, req *programmer.Request) (*programmer.Plan, error) {
	if !req.DryRun {
		dir, _ := os.Getwd()
		release, err := mcpserver.HoldDaemonFor(dir)
		if err != nil {
			fmt.Fprintf(os.Stderr, "sigoc: the sigoc daemon didn't free the board: %v\n", err)
		}
		defer release()
	}
	return programmer.PrepareAndProgram(ctx, req)
}
