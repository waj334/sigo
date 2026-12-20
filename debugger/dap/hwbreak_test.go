package dap

import (
	"slices"
	"strings"
	"testing"
	"time"
)

// TestExceptionBreakpointsGiveWay checks that with a few hardware
// breakpoints (an ESP32 under upstream OpenOCD), the exception breakpoints
// are disabled while the IDE's own breakpoints need the room, one kept free
// for stepping, and come back once it's free again.
func TestExceptionBreakpointsGiveWay(t *testing.T) {
	s := startFakeSession(t, func(b *Backend) { b.HardwareBreakpoints = 2 })
	send, await := s.send, s.await
	console := func(want string) {
		t.Helper()
		await("console: "+want, func(m *Message) bool {
			return m.Type == "event" && m.Event == "output" && strings.Contains(string(m.Body), want)
		})
	}

	// Two slots, one kept for stepping: only the panic breakpoint fits.
	// The proxy fits them before it answers.
	exc := send("setExceptionBreakpoints", map[string]any{"filters": []string{"panic", "hardfault"}})
	console("the Hard faults exception breakpoints are off")
	await("setExceptionBreakpoints", response(exc))
	// Breakpoints 1 (panic) and 2 (hardfault) from 'break'.
	if !slices.Contains(s.commands(), "evaluate:disable_2") || slices.Contains(s.commands(), "evaluate:disable_1") {
		t.Fatalf("GDB got %v, want hard faults (2) disabled and panics (1) not", s.commands())
	}

	// A line breakpoint takes the last free slot from the panic breakpoint.
	src := map[string]any{"path": "/p/main.go"}
	r := await("setBreakpoints", response(send("setBreakpoints", map[string]any{"source": src, "breakpoints": []map[string]any{{"line": 18}}})))
	if !strings.Contains(string(r.Body), `"verified":true`) {
		t.Errorf("setBreakpoints answered %s", r.Body)
	}
	console("the Runtime panics and Hard faults exception breakpoints are off")
	s.waitFor("evaluate:disable_1")

	// Clearing it gives the panic breakpoint its slot back.
	await("setBreakpoints", response(send("setBreakpoints", map[string]any{"source": src, "breakpoints": []map[string]any{}})))
	console("the Hard faults exception breakpoints are off")
	s.waitFor("evaluate:enable_1")
	if slices.Contains(s.commands(), "evaluate:enable_2") {
		t.Errorf("hard faults enabled without room: %v", s.commands())
	}
}

// TestExceptionBreakpointsWithoutLimit checks that without a hardware
// breakpoint limit, no exception breakpoint is disabled.
func TestExceptionBreakpointsWithoutLimit(t *testing.T) {
	s := startFakeSession(t, nil)
	s.await("setExceptionBreakpoints", response(s.send("setExceptionBreakpoints", map[string]any{"filters": []string{"panic", "hardfault"}})))
	s.await("setBreakpoints", response(s.send("setBreakpoints", map[string]any{"source": map[string]any{"path": "/p/main.go"}, "breakpoints": []map[string]any{{"line": 18}, {"line": 19}}})))
	time.Sleep(100 * time.Millisecond)
	for _, c := range s.commands() {
		if strings.HasPrefix(c, "evaluate:disable") {
			t.Errorf("GDB got %s", c)
		}
	}
}

// TestBreakpointsWhileRunning checks that changing breakpoints on a running
// target interrupts it, makes the change and continues it, without the IDE
// seeing the stop: GDB changes breakpoints only on a stopped target.
func TestBreakpointsWhileRunning(t *testing.T) {
	s := startFakeSession(t, nil)
	before := len(s.commands())
	r := s.await("setBreakpoints", response(s.send("setBreakpoints", map[string]any{"source": map[string]any{"path": "/p/main.go"}, "breakpoints": []map[string]any{{"line": 18}}})))
	if !strings.Contains(string(r.Body), `"verified":true`) {
		t.Errorf("setBreakpoints answered %s", r.Body)
	}
	s.waitFor("continue")
	deadline := time.Now().Add(15 * time.Second)
	var got []string
	for time.Now().Before(deadline) {
		got = nil
		for _, c := range s.commands()[before:] {
			if c == "pause" || c == "setBreakpoints" || c == "continue" {
				got = append(got, c)
			}
		}
		if len(got) >= 3 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if strings.Join(got, " ") != "pause setBreakpoints continue" {
		t.Errorf("GDB got %v, want pause setBreakpoints continue", got)
	}
	// The IDE sees no stop.
	select {
	case m := <-s.msgs:
		if m.Type == "event" && m.Event == "stopped" {
			t.Errorf("the IDE got a stop: %s", m.Body)
		}
	case <-time.After(200 * time.Millisecond):
	}

	// Stopped already, the change goes to GDB alone.
	s.send("pause", map[string]any{"threadId": 1})
	s.await("stopped", func(m *Message) bool { return m.Type == "event" && m.Event == "stopped" })
	before = len(s.commands())
	s.await("setBreakpoints", response(s.send("setBreakpoints", map[string]any{"source": map[string]any{"path": "/p/main.go"}, "breakpoints": []map[string]any{}})))
	time.Sleep(100 * time.Millisecond)
	if !slices.Equal(s.commands()[before:], []string{"pause", "setBreakpoints"}) && !slices.Equal(s.commands()[before:], []string{"setBreakpoints"}) {
		t.Errorf("stopped: GDB got %v, want setBreakpoints alone", s.commands()[before:])
	}
}
