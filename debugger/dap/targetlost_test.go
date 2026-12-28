package dap

import (
	"strings"
	"testing"
)

// TestProxyEndsOnTargetLostChannel checks that when Backend.TargetLost
// delivers a reason, the proxy reports the lost target connection in stderr
// and terminates the session cleanly.
func TestProxyEndsOnTargetLostChannel(t *testing.T) {
	lostCh := make(chan string, 1)
	s := startFakeSession(t, func(b *Backend) {
		b.TargetLost = lostCh
	})

	lostCh <- "the probe returned 0xFFFFFFFF for all core registers"

	var stderr strings.Builder
	s.await("terminated", func(m *Message) bool {
		if m.Type == "event" && m.Event == "output" {
			stderr.Write(m.Body)
		}
		return m.Type == "event" && m.Event == "terminated"
	})
	if !strings.Contains(stderr.String(), "Lost connection to the target") {
		t.Errorf("stderr output = %q, want Lost connection to the target", stderr.String())
	}
}

// TestConsoleWriterDetectsFatalBreakpointRemoval checks that GDB's fatal
// breakpoint-removal stderr triggers target-loss shutdown end-to-end without
// deadlocking cmd.Wait, even without middleware (e.g. --no-goroutines).
func TestConsoleWriterDetectsFatalBreakpointRemoval(t *testing.T) {
	if !isFatalTargetLossLine("Cannot remove breakpoints because program is no longer writable.") {
		t.Error("expected Cannot remove breakpoints line to match")
	}
	if !isFatalTargetLossLine("Further execution is probably impossible.") {
		t.Error("expected Further execution line to match")
	}
	if isFatalTargetLossLine("warning: ARM M in lockup state, stack unwinding terminated.") {
		t.Error("did not expect lockup warning alone to trigger fatal match")
	}

	s := startFakeSession(t, nil)
	evalSeq := s.send("evaluate", map[string]any{"expression": "__test_fatal_stderr__", "context": "repl"})

	var stderr strings.Builder
	var failedEval bool
	var terminated bool
	for !terminated {
		m := s.await("terminated or failed evaluate", func(m *Message) bool {
			if m.Type == "event" && m.Event == "output" {
				stderr.Write(m.Body)
			}
			if m.Type == "response" && m.RequestSeq == evalSeq {
				failedEval = m.Success != nil && !*m.Success
				return false
			}
			return m.Type == "event" && m.Event == "terminated"
		})
		if m.Event == "terminated" {
			terminated = true
		}
	}
	if !strings.Contains(stderr.String(), "Lost connection to the target") {
		t.Errorf("stderr output = %q, want Lost connection to the target", stderr.String())
	}
	if !failedEval {
		t.Log("note: evaluate response arrived after terminated or was already drained")
	}
}
