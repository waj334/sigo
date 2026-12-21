//go:build unix

package mcpserver

import (
	"os"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestTimeoutStopsProcessGroup(t *testing.T) {
	f := newFake(t, "hang", true)
	start := time.Now()
	var r OpResult
	if e := call(t, f.session, "build", map[string]any{"timeout_seconds": 1}, &r); e != "" {
		t.Fatal(e)
	}
	if r.OK || !strings.Contains(r.Error, "timed out") {
		t.Errorf("result %+v: want a timeout", r)
	}
	if took := time.Since(start); took > 15*time.Second {
		t.Errorf("took %v", took)
	}
	pidText, err := os.ReadFile(f.log + ".grandchild")
	if err != nil {
		t.Fatal(err)
	}
	pid, _ := strconv.Atoi(string(pidText))
	deadline := time.Now().Add(5 * time.Second)
	for syscall.Kill(pid, 0) == nil {
		if time.Now().After(deadline) {
			_ = syscall.Kill(pid, syscall.SIGKILL)
			t.Fatalf("sigoc's child %d outlived the timeout", pid)
		}
		time.Sleep(50 * time.Millisecond)
	}
}
