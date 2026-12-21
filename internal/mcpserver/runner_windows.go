//go:build windows

package mcpserver

import (
	"os/exec"
	"syscall"
)

// detach starts cmd without a console, in its own process group, so it
// outlives the process that started it.
func detach(cmd *exec.Cmd) {
	const detachedProcess = 0x00000008
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: syscall.CREATE_NEW_PROCESS_GROUP | detachedProcess}
}
