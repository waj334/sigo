package langtest

import "golang.org/x/sys/unix"

// limitBuildMemory caps the data segment of a running sigoc build so a
// runaway compile fails with an out-of-memory error instead of exhausting the
// host. Errors are ignored: the build then just runs without the cap.
func limitBuildMemory(pid int) {
	limit := &unix.Rlimit{Cur: qemuBuildMemLimit, Max: qemuBuildMemLimit}
	_ = unix.Prlimit(pid, unix.RLIMIT_DATA, limit, nil)
}
