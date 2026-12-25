package mcpserver

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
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
	ideAttached := !c.ide && op == "stop" && s.mgr.hasIDEIn(s.ID)
	s.mu.Lock()
	defer s.unlockControl(s.controller)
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
	defer s.unlockControl(s.controller)
	if s.controller == "agent" {
		s.controller = ""
		s.notify()
	}
}

// releaseIDE drops an IDE's control: when it disconnects, or the user
// hands control to the agent (sigo/handControl).
func (s *Session) releaseIDE() {
	s.mu.Lock()
	defer s.unlockControl(s.controller)
	if s.controller == "ide" {
		s.controller = ""
		s.notify()
	}
}

// unlockControl unlocks s.mu and tells the clients when the controller
// changed from before (a "control" event).
func (s *Session) unlockControl(before string) {
	after := s.controller
	s.mu.Unlock()
	if after != before {
		s.mgr.broadcast(Event{Kind: "control", Info: s.Info()})
	}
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

// Coordinated run control over several sessions (plan 14.3): commands go
// out back to back, a few milliseconds apart at best; boards sharing a
// trigger line are out of scope.

// groupMember is one session in a group call.
type groupMember struct {
	s       *Session
	mark    int
	before  int
	begun   bool
	resumed bool
	stopped bool
	pre     bool
	err     error
	info    SessionInfo
}

// together runs fn for each member at once and waits for them.
func together(ms []*groupMember, fn func(*groupMember)) {
	start := make(chan struct{})
	var wg sync.WaitGroup
	for _, m := range ms {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			fn(m)
		}()
	}
	close(start)
	wg.Wait()
}

// continueGroup resumes sessions together and waits up to timeout for each
// to stop; those that don't are paused (reason "timeout"), or with
// haltOthers, as soon as one stops (reason "halted"). It returns each
// session's state and the index of the first to stop (0 if none did).
func continueGroup(ctx context.Context, actor *Client, sessions []*Session, timeout time.Duration, haltOthers bool) ([]SessionInfo, int) {
	ms := make([]*groupMember, len(sessions))
	for i, sess := range sessions {
		m := &groupMember{s: sess}
		ms[i] = m
		if m.mark, m.err = sess.begin(actor, "continue"); m.err == nil {
			m.begun = true
		}
	}
	var begun []*groupMember
	for _, m := range ms {
		if m.begun {
			begun = append(begun, m)
		}
	}
	together(begun, func(m *groupMember) {
		m.s.opMu.Lock()
		m.before, m.err = m.s.resume(ctx, actor, "continue", nil)
		m.s.opMu.Unlock()
		m.resumed = m.err == nil
	})

	waitCtx, cancelWait := context.WithCancel(ctx)
	defer cancelWait()
	var mu sync.Mutex
	first, haltedBy := -1, 0
	var resumed []*groupMember
	for _, m := range ms {
		if m.resumed {
			resumed = append(resumed, m)
		}
	}
	together(resumed, func(m *groupMember) {
		m.stopped, m.pre = m.s.waitFor(waitCtx, m.before, m.mark, timeout)
		if !m.stopped {
			return
		}
		mu.Lock()
		defer mu.Unlock()
		if first < 0 {
			first = slices.Index(ms, m)
			if haltOthers {
				haltedBy = m.s.ID
				cancelWait()
			}
		}
	})

	together(resumed, func(m *groupMember) {
		switch {
		case m.pre:
			m.info = m.s.preemptedInfo()
		case m.stopped:
			m.info = m.s.Describe(ctx)
		case ctx.Err() != nil:
			m.info, m.err = m.s.Info(), ctx.Err()
		default:
			m.s.opMu.Lock()
			m.info, m.err = m.s.pauseLocked(ctx, actor, m.mark)
			m.s.opMu.Unlock()
			if m.err == nil && m.info.Preempted == "" && m.info.State == stateStopped {
				if haltedBy != 0 {
					m.info.Reason = "halted"
					m.info.Description = fmt.Sprintf("paused when session %d stopped", haltedBy)
				} else {
					m.info.Reason = "timeout"
					m.info.Description = fmt.Sprintf("continue didn't stop within %v: paused", timeout)
				}
			}
		}
	})
	return groupResults(actor, ms), max(first, 0)
}

// pauseGroup pauses sessions together.
func pauseGroup(ctx context.Context, actor *Client, sessions []*Session) []SessionInfo {
	ms := make([]*groupMember, len(sessions))
	var begun []*groupMember
	for i, sess := range sessions {
		m := &groupMember{s: sess}
		ms[i] = m
		if m.mark, m.err = sess.begin(actor, "pause"); m.err == nil {
			m.begun = true
			begun = append(begun, m)
		}
	}
	together(begun, func(m *groupMember) {
		m.s.opMu.Lock()
		m.info, m.err = m.s.pauseLocked(ctx, actor, m.mark)
		m.s.opMu.Unlock()
	})
	return groupResults(actor, ms)
}

// groupResults ends the members' calls and returns their states, with
// each failure in its Error.
func groupResults(actor *Client, ms []*groupMember) []SessionInfo {
	out := make([]SessionInfo, len(ms))
	for i, m := range ms {
		info := m.info
		if m.err != nil {
			info = m.s.Info()
			info.Error = m.err.Error()
		}
		if m.begun {
			m.s.finish(actor, &info)
		}
		out[i] = info
	}
	return out
}
