//go:build !unix

package mcpserver

import (
	"os/exec"
	"time"
)

// setProcessGroup: without process groups, cancelling kills sigoc itself.
func setProcessGroup(cmd *exec.Cmd, exited <-chan struct{}) {
	cmd.WaitDelay = 10 * time.Second
}
