//go:build unix

package mcpserver

import (
	"os/exec"
	"syscall"
	"time"
)

// setProcessGroup starts cmd in its own process group and makes cancelling
// it stop the whole group: sigoc's build, flash and test commands don't
// handle signals, so killing sigoc alone would leave the programmer, GDB
// server or QEMU it started running. The group gets SIGTERM, then SIGKILL
// if sigoc hasn't exited a few seconds later (exited closes when it has:
// after that its group ID may be reused).
func setProcessGroup(cmd *exec.Cmd, exited <-chan struct{}) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error { return killGroup(cmd, exited) }
	cmd.WaitDelay = 10 * time.Second
}

// killGroup sends cmd's process group SIGTERM, then SIGKILL if cmd hasn't
// exited 3 seconds later.
func killGroup(cmd *exec.Cmd, exited <-chan struct{}) error {
	pgid := -cmd.Process.Pid
	err := syscall.Kill(pgid, syscall.SIGTERM)
	go func() {
		select {
		case <-exited:
		case <-time.After(3 * time.Second):
			_ = syscall.Kill(pgid, syscall.SIGKILL)
		}
	}()
	return err
}

// detach starts cmd in its own session, so it outlives the terminal and the
// process that started it.
func detach(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
}
