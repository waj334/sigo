//go:build windows

package forward

import "os/exec"

func setProcessGroup(_ *exec.Cmd) {}
