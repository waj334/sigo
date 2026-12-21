package mcpserver

import (
	"context"
	"errors"
	"time"
)

// Run control between clients (plan 12.3): the IDE always wins.
//
//   - An IDE's run-control command runs at once. An agent call waiting on
//     the target (a continue waiting for a stop, a step) returns with
//     preempted "ide".
//   - The user holds control from their first pause, step or reset until
//     they continue. Meanwhile agent run control is refused with
//     errIDEHasControl; reading the target still works.
//   - An agent can't end a session an IDE is debugging: the user ends it.
//
// Waits don't hold opMu, so another client's breakpoints and run control
// never queue behind an agent's continue.

// errIDEHasControl refuses agent run control while the user drives.
var errIDEHasControl = errors.New("busy: ide-has-control: the user is debugging in the IDE and holds run control until they continue there. Read-only tools still work; debug_state with wait_ms waits for a change")

// errIDEDebugging refuses an agent's debug_stop with an IDE attached.
var errIDEDebugging = errors.New("busy: the user is debugging this session in the IDE: they end it there")

// claim checks that c may run op ("continue", "pause", "step", "reset",
// "stop", "flash") now, and records who controls the target. A nil client
// (the server itself) may always.
func (s *Session) claim(c *Client, op string) error {
	if c == nil {
		return nil
	}
	ideAttached := !c.ide && op == "stop" && s.mgr.hasIDE()
	s.mu.Lock()
	defer s.mu.Unlock()
	if c.ide {
		switch op {
		case "continue", "stop":
			s.controller = ""
		default:
			s.controller = "ide"
		}
		// An agent call waiting on the target returns now.
		s.preempts++
		s.notify()
		return nil
	}
	if s.controller == "ide" {
		return errIDEHasControl
	}
	if ideAttached {
		return errIDEDebugging
	}
	if op != "stop" {
		s.controller = "agent"
	}
	return nil
}

// begin claims op for c and returns the preemption mark its waits watch.
func (s *Session) begin(c *Client, op string) (int, error) {
	if err := s.claim(c, op); err != nil {
		return 0, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.preempts, nil
}

// finish ends an agent call's control of the target, in the call's result
// too.
func (s *Session) finish(c *Client, info *SessionInfo) {
	if c == nil || c.ide {
		return
	}
	if info.Controller == "agent" {
		info.Controller = ""
	}
	s.mu.Lock()
	if s.controller == "agent" {
		s.controller = ""
		s.notify()
	}
	s.mu.Unlock()
}

// releaseIDE drops an IDE's control, when it disconnects.
func (s *Session) releaseIDE() {
	s.mu.Lock()
	if s.controller == "ide" {
		s.controller = ""
		s.notify()
	}
	s.mu.Unlock()
}

// noPreempt is the mark of a wait no IDE command cuts short.
const noPreempt = -1

// waitFor waits until the session stops after the stop count before, or
// ends (stopped true), an IDE command came after mark (preempted true), or
// timeout passes (both false).
func (s *Session) waitFor(ctx context.Context, before, mark int, timeout time.Duration) (stopped, preempted bool) {
	deadline := time.NewTimer(timeout)
	defer deadline.Stop()
	for {
		s.mu.Lock()
		done := s.state == stateEnded || (s.state == stateStopped && s.stops > before)
		pre := mark != noPreempt && s.preempts > mark
		ch := s.changed
		s.mu.Unlock()
		if done {
			return true, false
		}
		if pre {
			return false, true
		}
		select {
		case <-ch:
		case <-deadline.C:
			return false, false
		case <-ctx.Done():
			return false, false
		}
	}
}

// preempted reports whether an IDE command came after mark.
func (s *Session) preempted(mark int) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return mark != noPreempt && s.preempts > mark
}

// preemptedInfo is a call's result when the IDE took over.
func (s *Session) preemptedInfo() SessionInfo {
	info := s.Info()
	info.Preempted = "ide"
	return info
}

// maxStateWait bounds debug_state's wait_ms.
const maxStateWait = 30 * time.Second

// waitChange waits up to d for any change to the session.
func (s *Session) waitChange(ctx context.Context, d time.Duration) {
	s.mu.Lock()
	ch := s.changed
	s.mu.Unlock()
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ch:
	case <-t.C:
	case <-ctx.Done():
	}
}
