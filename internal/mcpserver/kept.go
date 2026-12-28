package mcpserver

import (
	"bufio"
	"context"
	"encoding/json"
	"os/exec"
	"slices"
	"strings"
	"sync"
	"time"
)

// Kept GDB servers (plan P8, warm debug starts): with keeping on (the
// IDE's setting), a board's GDB server (OpenOCD, J-Link) outlives its
// debug session: 'sigoc gdb --server-only --keep', started by the daemon,
// holds the probe, and each session's 'sigoc dap' connects to it with
// --remote and programs through it (GDB's load). A debug start then
// skips starting the server and the separate programmer run.
//
// Only backends that program flash through GDB qualify; sigoc gdb --keep
// refuses the others, and the board's launches stay cold.
//
// The probe is the server's while it runs: flashing outside a debug
// session (an agent's flash or test, 'sigoc flash' through the daemon's
// "hold" socket kind) stops the board's kept servers first, and none
// starts while a hold lasts. One left unused for keptIdle stops.

// keptIdle is how long a kept server outlives its last session.
const keptIdle = 10 * time.Minute

// keptStartTimeout bounds starting a kept server (it builds the firmware
// first, to know the target).
const keptStartTimeout = 3 * time.Minute

type keptServer struct {
	key     string
	label   string
	probe   string
	cmd     *exec.Cmd
	exited  chan struct{}
	addr    string
	backend string
	// sessions are the debug sessions that used it; idle since: none of
	// them live.
	sessions map[int]bool
	idle     time.Time
}

type keptServers struct {
	mu      sync.Mutex
	enabled bool
	holds   int
	servers map[string]*keptServer
	// cold: launches whose board can't be kept, and why.
	cold map[string]string
	// starting serializes starts.
	starting sync.Mutex
}

// KeptServerInfo describes a kept server, for status.
type KeptServerInfo struct {
	Board   string `json:"board"`
	Backend string `json:"backend"`
	InUse   bool   `json:"inUse"`
}

// SetKeepServers turns keeping GDB servers between sessions on or off; off
// stops the kept ones not in use.
func (s *Server) SetKeepServers(on bool) {
	s.kept.mu.Lock()
	s.kept.enabled = on
	s.kept.mu.Unlock()
	if !on {
		s.reapKept(true)
	}
}

// keptArgs are a launch's 'sigoc gdb' arguments that say which board and
// firmware it debugs: what a kept server is started with, and its key.
func keptArgs(args []string) []string {
	var out []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		name, _, hasValue := strings.Cut(a, "=")
		switch name {
		case "--flash", "--server-only", "--keep", "--no-goroutines", "--halt", "--dry-run", "--last-image":
			continue
		case "--remote", "--listen", "--port", "--gdb", "--ex":
			if !hasValue {
				i++
			}
			continue
		}
		out = append(out, a)
	}
	return out
}

// keptConfig returns cfg for session id, set to debug through the board's
// kept server, started if needed; cfg unchanged if keeping is off or the
// board can't be kept. A launch then programs through the server.
func (s *Server) keptConfig(ctx context.Context, id int, dir string, cfg launchConfig) launchConfig {
	s.kept.mu.Lock()
	enabled, held := s.kept.enabled, s.kept.holds > 0
	s.kept.mu.Unlock()
	if !enabled || held || slices.ContainsFunc(cfg.Args, func(a string) bool { return a == "--remote" || strings.HasPrefix(a, "--remote=") }) {
		return cfg
	}
	args := keptArgs(cfg.Args)
	key := dir + "\x00" + strings.Join(args, "\x00")
	ks := s.keptServer(ctx, key, dir, args)
	if ks == nil {
		return cfg
	}
	s.kept.mu.Lock()
	ks.sessions[id] = true
	ks.idle = time.Time{}
	s.kept.mu.Unlock()
	out := cfg
	out.Args = append(slices.Clone(cfg.Args), "--remote", ks.addr, "-p", ks.backend)
	return out
}

// keptServer returns the running kept server for key, starting it if
// there is none; nil if the board can't be kept.
func (s *Server) keptServer(ctx context.Context, key, dir string, args []string) *keptServer {
	s.kept.starting.Lock()
	defer s.kept.starting.Unlock()
	s.kept.mu.Lock()
	if why, ok := s.kept.cold[key]; ok {
		s.kept.mu.Unlock()
		_ = why
		return nil
	}
	if ks := s.kept.servers[key]; ks != nil {
		select {
		case <-ks.exited:
			delete(s.kept.servers, key)
		default:
			s.kept.mu.Unlock()
			return ks
		}
	}
	s.kept.mu.Unlock()

	label, probe := launchLabel(dir, args)
	// Stop any idle kept server holding the same probe (for example switching
	// cores on a dual-core MCU with one J-Link) before spawning a new one.
	s.reapKeptForProbe(probe)
	cmdArgs := append([]string{"gdb", "--server-only", "--keep", "--no-goroutines", "--flash=false", "--listen", "127.0.0.1:0"}, args...)
	cmd := exec.Command(s.opts.Sigoc, cmdArgs...)
	cmd.Dir = dir
	cmd.Env = s.opts.Env
	exited := make(chan struct{})
	setProcessGroup(cmd, exited)
	cmd.Cancel = nil
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		return nil
	}
	s.logs.line(sourceSigoc, "sigoc: starting a GDB server to keep for "+label)
	type kept struct{ Addr, Backend string }
	ready := make(chan kept, 1)
	var tail []string
	var tailMu sync.Mutex
	go func() {
		sc := bufio.NewScanner(stdout)
		sent := false
		for sc.Scan() {
			line := sc.Text()
			if rest, ok := strings.CutPrefix(line, "SIGO-KEPT "); ok && !sent {
				var k kept
				if json.Unmarshal([]byte(rest), &k) == nil {
					ready <- k
					sent = true
				}
				continue
			}
			s.logs.line(sourceSigoc, line)
			tailMu.Lock()
			tail = append(tail, line)
			if len(tail) > 5 {
				tail = tail[1:]
			}
			tailMu.Unlock()
		}
	}()
	go func() {
		_ = cmd.Wait()
		close(exited)
	}()
	fail := func(why string, cold bool) *keptServer {
		_ = killGroup(cmd, exited)
		if cold {
			s.kept.mu.Lock()
			s.kept.cold[key] = why
			s.kept.mu.Unlock()
		}
		s.logs.line(sourceSigoc, "sigoc: not keeping a GDB server for "+label+": "+why)
		return nil
	}
	select {
	case k := <-ready:
		ks := &keptServer{key: key, label: label, probe: probe, cmd: cmd, exited: exited, addr: k.Addr, backend: k.Backend, sessions: map[int]bool{}}
		s.kept.mu.Lock()
		s.kept.servers[key] = ks
		s.kept.mu.Unlock()
		return ks
	case <-exited:
		tailMu.Lock()
		why := strings.Join(tail, "; ")
		tailMu.Unlock()
		// sigoc gdb --keep refuses a board it can't keep: don't ask
		// again. Other failures (no probe yet) may pass.
		return fail(strings.TrimPrefix(why, "Error: "), strings.Contains(why, "not kept between sessions"))
	case <-time.After(keptStartTimeout):
		return fail("its server didn't start in time", false)
	case <-ctx.Done():
		return fail(ctx.Err().Error(), false)
	}
}

// reapKeptForProbe stops idle kept servers that may hold the same probe
// (matching probe serial, or either side unnamed) so another target/core on
// the same probe can open it cleanly.
func (s *Server) reapKeptForProbe(probe string) {
	s.kept.mu.Lock()
	var stop []*keptServer
	for key, ks := range s.kept.servers {
		select {
		case <-ks.exited:
			delete(s.kept.servers, key)
			continue
		default:
		}
		if probe != "" && ks.probe != "" && !strings.EqualFold(probe, ks.probe) {
			continue
		}
		inUse := false
		for id := range ks.sessions {
			if sess := s.mgr.Get(id); sess != nil && sess.State() != stateEnded {
				inUse = true
			} else if !s.mgr.isRestarting(id) {
				delete(ks.sessions, id)
			}
		}
		if !inUse {
			delete(s.kept.servers, key)
			stop = append(stop, ks)
		}
	}
	s.kept.mu.Unlock()
	for _, ks := range stop {
		s.logs.line(sourceSigoc, "sigoc: stopping the idle GDB server kept for "+ks.label+" (reusing probe)")
		_ = killGroup(ks.cmd, ks.exited)
	}
}

// reapKept stops kept servers unused for keptIdle, or every one not in use
// with all.
func (s *Server) reapKept(all bool) {
	s.kept.mu.Lock()
	var stop []*keptServer
	now := time.Now()
	for key, ks := range s.kept.servers {
		select {
		case <-ks.exited:
			delete(s.kept.servers, key)
			continue
		default:
		}
		inUse := false
		for id := range ks.sessions {
			if sess := s.mgr.Get(id); sess != nil && sess.State() != stateEnded {
				inUse = true
			} else if !s.mgr.isRestarting(id) {
				delete(ks.sessions, id)
			}
		}
		if inUse {
			ks.idle = time.Time{}
			continue
		}
		if ks.idle.IsZero() {
			ks.idle = now
		}
		if all || now.Sub(ks.idle) >= keptIdle {
			delete(s.kept.servers, key)
			stop = append(stop, ks)
		}
	}
	s.kept.mu.Unlock()
	for _, ks := range stop {
		s.logs.line(sourceSigoc, "sigoc: stopping the GDB server kept for "+ks.label)
		_ = killGroup(ks.cmd, ks.exited)
	}
}

// stopKept stops every kept server, in use or not: closing down, or a
// programmer needs the probe.
func (s *Server) stopKept() {
	s.kept.mu.Lock()
	servers := s.kept.servers
	s.kept.servers = map[string]*keptServer{}
	s.kept.mu.Unlock()
	for _, ks := range servers {
		_ = killGroup(ks.cmd, ks.exited)
	}
}

// keptInfo lists the kept servers.
func (s *Server) keptInfo() []KeptServerInfo {
	s.kept.mu.Lock()
	defer s.kept.mu.Unlock()
	var out []KeptServerInfo
	for _, ks := range s.kept.servers {
		inUse := false
		for id := range ks.sessions {
			if sess := s.mgr.Get(id); sess != nil && sess.State() != stateEnded {
				inUse = true
			}
		}
		out = append(out, KeptServerInfo{Board: ks.label, Backend: ks.backend, InUse: inUse})
	}
	slices.SortFunc(out, func(a, b KeptServerInfo) int { return strings.Compare(a.Board, b.Board) })
	return out
}

// holdBoards is for programming a board outside a debug session: it
// closes the serial port and stops the kept servers no session uses (a
// session's board is programmed through it), and keeps them so until the
// returned function is called.
func (s *Server) holdBoards() func() {
	s.kept.mu.Lock()
	s.kept.holds++
	s.kept.mu.Unlock()
	s.reapKept(true)
	release := s.holdSerial()
	var once sync.Once
	return func() {
		once.Do(func() {
			release()
			s.kept.mu.Lock()
			s.kept.holds--
			s.kept.mu.Unlock()
		})
	}
}

// keptFor returns the live kept server a session's launch args connect
// to, or nil.
func (s *Server) keptFor(args []string) *keptServer {
	addr := ""
	for i, a := range args {
		if a == "--remote" && i+1 < len(args) {
			addr = args[i+1]
		}
	}
	if addr == "" {
		return nil
	}
	s.kept.mu.Lock()
	defer s.kept.mu.Unlock()
	for _, ks := range s.kept.servers {
		if ks.addr != addr {
			continue
		}
		select {
		case <-ks.exited:
			return nil
		default:
			return ks
		}
	}
	return nil
}

// DaemonStatus is the daemon's state as an IDE shows it: 'sigoc daemon
// status --json', and the watch socket kind's lines.
type DaemonStatus struct {
	// Running: a daemon serves the project (false: none, and the rest is
	// empty).
	Running     bool   `json:"running"`
	PID         int    `json:"pid,omitempty"`
	Project     string `json:"project,omitempty"`
	Version     string `json:"version,omitempty"`
	Log         string `json:"log,omitempty"`
	AllowFlash  bool   `json:"allowFlash"`
	AllowWrites bool   `json:"allowWrites"`
	KeepServers bool   `json:"keepServers"`
	// Agents are the MCP clients connected; IDEs the debug adapters.
	Agents   int              `json:"agents"`
	IDEs     int              `json:"ides"`
	Sessions []SessionInfo    `json:"sessions,omitempty"`
	Kept     []KeptServerInfo `json:"kept,omitempty"`
	Serial   *serialStatus    `json:"serial,omitempty"`
}

// Status reports the server's state.
func (s *Server) Status() DaemonStatus {
	st := DaemonStatus{Running: true, Project: s.project.root, Version: s.opts.Version,
		AllowFlash: s.allowFlash(), AllowWrites: s.allowWrites()}
	s.kept.mu.Lock()
	st.KeepServers = s.kept.enabled
	s.kept.mu.Unlock()
	for range s.mcp.Sessions() {
		st.Agents++
	}
	s.mgr.mu.Lock()
	for _, c := range s.mgr.clients {
		if c.ide {
			st.IDEs++
		}
	}
	s.mgr.mu.Unlock()
	for _, sess := range s.mgr.Live() {
		info := sess.Info()
		info.Console = nil
		st.Sessions = append(st.Sessions, info)
	}
	st.Kept = s.keptInfo()
	if running, cfg, status := s.serialState(); running || status != "" {
		st.Serial = &serialStatus{Running: running, Port: cfg.Port, Baud: cfg.Baud, Status: status}
	}
	return st
}
