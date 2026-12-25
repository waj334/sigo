package mcpserver

import (
	"context"
	"fmt"
	"slices"
	"strings"
)

// Flashing with a debug session open (plan section 8): the session holds
// the probe, so flash ends it, programs the board and starts it again,
// attached to the new firmware. Breakpoints and exception filters belong
// to the clients, not the session, so the new session gets them back.
// The serial monitor is closed while the board is programmed.
//
// Under QEMU there is no board to program: flash rebuilds and starts the
// session again, which loads the new firmware into a new QEMU.

// flashOut is flash's result.
type flashOut struct {
	OpResult
	// Session is the debug session that was open, started again after
	// programming.
	Session *SessionInfo `json:"session,omitempty" jsonschema:"the debug session that was open, restarted on the new firmware"`
	// SessionError says why the session wasn't started again.
	SessionError string `json:"session_error,omitempty"`
}

// flashSession returns the open session whose board a flash programs: the
// one named, the one on its probe, or the only one; nil for none (another
// board, or no session open).
func (s *Server) flashSession(in flashIn) (*Session, error) {
	if in.Session != 0 {
		sess, err := s.mgr.Pick(in.Session)
		if err != nil {
			return nil, err
		}
		if sess.State() == stateEnded {
			return nil, s.mgr.endedError(sess)
		}
		return sess, nil
	}
	live := s.mgr.Live()
	probe := in.Probe
	if probe == "" {
		probe = in.DeviceID
	}
	if probe != "" {
		for _, sess := range live {
			if p := sess.Info().Probe; p != "" && strings.EqualFold(p, probe) {
				return sess, nil
			}
		}
		if len(live) == 1 && live[0].Info().Probe == "" {
			// Started without naming its probe: assume it's this board.
			return live[0], nil
		}
		return nil, nil
	}
	switch len(live) {
	case 0:
		return nil, nil
	case 1:
		return live[0], nil
	}
	return nil, fmt.Errorf("several debug sessions are open: give session (or probe) to say which board to program%s", s.mgr.openList())
}

// sessionFlash runs flash's command (args, in dir) with sess open.
func (s *Server) sessionFlash(ctx context.Context, sess *Session, in flashIn, dir string, args []string) flashOut {
	sess.mu.Lock()
	launch := sess.launch
	sessDir := sess.dir
	sess.mu.Unlock()
	qemu := sess.Backend() == "qemu"
	// Through a kept GDB server, the restarted session programs the board
	// (GDB's load) itself: no programmer run, which the server's probe
	// would refuse.
	kept := !qemu && s.keptFor(launch.Args) != nil

	// Restarting the session is run control: refused while the user holds
	// it in the IDE. An IDE stays connected and rejoins the new session.
	if err := sess.claim(s.agent, "flash"); err != nil {
		return flashOut{OpResult: OpResult{Error: err.Error()}}
	}
	s.mgr.setRestarting(sess.ID, true)
	defer func() {
		s.mgr.setRestarting(sess.ID, false)
		if cur := s.mgr.Get(sess.ID); cur == nil || cur.State() == stateEnded {
			// Not restarted: the clients hear the session is over.
			s.mgr.broadcast(Event{Kind: "ended", Info: s.noSessionInfo(sess.ID)})
		}
	}()
	s.logs.line(sourceSigoc, "sigoc mcp: ending the debug session to program the board")
	sess.setEndReason("ended by agent to program the board; it restarts on the new firmware")
	stopCtx, cancel := s.timeout(ctx, 0, debugCallTimeout)
	err := sess.Stop(stopCtx, nil, false)
	cancel()
	if err != nil {
		return flashOut{OpResult: OpResult{Error: "ending the debug session before programming: " + err.Error()}}
	}

	var out flashOut
	// diagnose builds for the diagnostics, when the restarted session (which
	// builds itself) didn't start.
	diagnose := func() {}
	if qemu || kept {
		// The session's launch builds, with the session's flags, and
		// programs the firmware: one compile.
		out.OK = true
		build := []string{"build", "--json"}
		for _, f := range []string{"--config", "--output"} {
			if v := flagValue(args, f); v != "" {
				build = append(build, f, v)
			}
		}
		if in.Image == "" && flagValue(args, "--output") != "" {
			// A named output: build it there, and the session programs it.
			out.OpResult = s.runOp(ctx, in.opArgs, buildTimeout, dir, build)
		} else if in.Image == "" {
			diagnose = func() {
				if res := s.runOp(ctx, in.opArgs, buildTimeout, dir, build); !res.OK {
					out.OpResult = res
				}
			}
		}
	} else {
		resume := s.pauseSerial()
		out.OpResult = s.runOp(ctx, in.opArgs, flashTimeout, dir, args)
		resume()
	}
	if !out.OK {
		out.SessionError = "not restarted, as programming failed: debug_start starts a session again"
		return out
	}

	cfg := launch
	// A session started by attaching to what ran (--last-image) debugs
	// what was just programmed from now on.
	cfg.Args = slices.DeleteFunc(slices.Clone(launch.Args), func(a string) bool {
		return a == "--last-image" || strings.HasPrefix(a, "--last-image=")
	})
	if in.Image == "" {
		// Built again: not the image an earlier flash or start named.
		cfg.Args = removeFlag(cfg.Args, "--image")
	}
	if in.Image != "" {
		cfg.Args = replaceFlag(cfg.Args, "--image", imageArg(args))
	} else if built := builtImage(out.OpResult, in.Core); built != "" && (!(qemu || kept) || flagValue(args, "--output") != "") {
		// Debug what was just flashed, without compiling it again.
		cfg.Args = replaceFlag(cfg.Args, "--image", built)
	}
	restartReset := false
	if kept {
		cfg.Command = "launch"
		cfg.Args = slices.DeleteFunc(cfg.Args, func(a string) bool { return strings.HasPrefix(a, "--flash") })
	} else if !qemu {
		// Attach to what was just programmed, halted, then reset with the
		// breakpoints in place so none before the first attach are missed.
		cfg.Command = "attach"
		cfg.Args = slices.DeleteFunc(cfg.Args, func(a string) bool { return strings.HasPrefix(a, "--flash") })
		cfg.Args = append([]string{"--flash=false"}, cfg.Args...)
		restartReset = true
	}
	stopOnEntry := launch.StopOnEntry
	cfg.StopOnEntry = stopOnEntry || restartReset

	next, err := s.startSession(sessDir, sess)
	if err != nil {
		out.SessionError = err.Error()
		return out
	}
	startCtx, cancel := s.timeout(ctx, 0, debugStartTimeout)
	defer cancel()
	if err := next.start(startCtx, s.agent, cfg); err != nil {
		diagnose()
		console := next.Console(10)
		next.setEndReason("failed to restart after programming: " + firstLine(err.Error()))
		_ = next.Stop(context.Background(), nil, false)
		out.SessionError = err.Error()
		if len(console) > 0 {
			out.SessionError += "\nconsole:\n" + joinLines(console)
		}
		return out
	}
	if cfg.StopOnEntry {
		next.waitStop(startCtx, 0, pauseGrace)
	}
	if restartReset {
		if _, err := next.Reset(startCtx, s.agent, stopOnEntry); err != nil {
			out.SessionError = fmt.Sprintf("restarted, but resetting the target failed: %v", err)
		}
	}
	info := next.Describe(startCtx)
	out.Session = &info
	// The debugger compares the target's code with the image it debugs.
	for _, line := range next.Console(50) {
		if strings.Contains(line, "the target isn't running") {
			out.SessionError = "restarted, but the board doesn't run what was built: " + line
		}
	}
	return out
}

// imageArg returns the --image value in a flash command.
func imageArg(args []string) string { return flagValue(args, "--image") }

// flagValue is flag's value in args ("flag value"), or "".
func flagValue(args []string, flag string) string {
	for i, a := range args {
		if a == flag && i+1 < len(args) {
			return args[i+1]
		}
	}
	return ""
}

// removeFlag removes flag and its value from args.
func removeFlag(args []string, flag string) []string {
	out := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		switch {
		case args[i] == flag:
			i++
		case strings.HasPrefix(args[i], flag+"="):
		default:
			out = append(out, args[i])
		}
	}
	return out
}

// replaceFlag sets flag's value in args (as "flag value"), adding it if
// it's missing.
func replaceFlag(args []string, flag, value string) []string {
	for i, a := range args {
		if a == flag && i+1 < len(args) {
			args[i+1] = value
			return args
		}
		if strings.HasPrefix(a, flag+"=") {
			args[i] = flag + "=" + value
			return args
		}
	}
	return append([]string{flag, value}, args...)
}
