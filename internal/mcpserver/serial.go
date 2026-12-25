package mcpserver

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// The serial log source: a 'sigoc monitor' child copying the board's
// serial port into the serial ring. The monitor reopens the port when the
// board re-enumerates (a reset, a USB CDC board flashed over SWD); the
// server still closes it around flashing (a hold), since some programmers
// (esptool, bossac, nrfdfu) flash through that same port, and opens it
// again after.
//
// Who runs the monitor:
//   - an agent: serial_monitor, or logs_read on the serial source;
//   - IDE consoles (the daemon's "serial" socket kind): each attaches; a
//     monitor they started stops when the last one leaves. They get the
//     ring from its oldest line, then follow it, and what the user types
//     goes to the board.
//
// Holds (agents' flashes, and the "serial-hold" socket kind the IDE takes
// while it programs the board) close the port until the last is released;
// a start meanwhile is remembered and happens then.

// serialConfig is what the monitor was started with.
type serialConfig struct {
	Port string `json:"port,omitempty"`
	Baud int    `json:"baud,omitempty"`
	// EOL is what Enter sends: lf, cr or crlf (sigoc monitor --eol).
	EOL string `json:"eol,omitempty"`
}

type serialMonitor struct {
	// op serializes starting and stopping; mu guards the fields.
	op      sync.Mutex
	mu      sync.Mutex
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	exited  chan struct{}
	cfg     serialConfig
	running bool
	// status is the monitor's last status line ("sigoc monitor: ...").
	status string
	// consoles are the IDE consoles attached; byConsoles: they started it.
	consoles   int
	byConsoles bool
	// holds close the port; want: start it when they're released.
	holds int
	want  bool
}

// startSerial starts the monitor with cfg, stopping one already running:
// an agent's start.
func (s *Server) startSerial(cfg serialConfig) error {
	if strings.HasPrefix(cfg.Port, "-") {
		return fmt.Errorf("port %q: not a port", cfg.Port)
	}
	s.serial.op.Lock()
	defer s.serial.op.Unlock()
	s.serial.mu.Lock()
	s.serial.byConsoles = false
	s.serial.mu.Unlock()
	return s.startSerialOp(cfg)
}

// startSerialOp starts the monitor with cfg; serial.op is held. While the
// port is held, it starts when the holds are released.
func (s *Server) startSerialOp(cfg serialConfig) error {
	s.serial.mu.Lock()
	if s.serial.holds > 0 {
		s.serial.cfg, s.serial.want = cfg, true
		s.serial.mu.Unlock()
		return nil
	}
	s.stopSerialLocked()
	err := s.spawnSerialLocked(cfg)
	exited := s.serial.exited
	s.serial.mu.Unlock()
	if err != nil {
		return err
	}
	// A monitor that can't start (no such port, several candidates) exits
	// at once: report why.
	select {
	case <-exited:
		s.serial.mu.Lock()
		status := s.serial.status
		s.serial.mu.Unlock()
		if status == "" {
			status = "sigoc monitor exited"
		}
		return errors.New(strings.TrimPrefix(status, "sigoc monitor: "))
	case <-time.After(300 * time.Millisecond):
	}
	return nil
}

// spawnSerialLocked starts the monitor child.
func (s *Server) spawnSerialLocked(cfg serialConfig) error {
	args := []string{"monitor", "--wait"}
	if cfg.Port != "" {
		args = append(args, "--port", cfg.Port)
	}
	if cfg.Baud != 0 {
		args = append(args, "--baud", strconv.Itoa(cfg.Baud))
	}
	if cfg.EOL != "" {
		args = append(args, "--eol", cfg.EOL)
	}
	cmd := exec.Command(s.opts.Sigoc, args...)
	cmd.Dir = s.project.root
	cmd.Env = s.opts.Env
	exited := make(chan struct{})
	setProcessGroup(cmd, exited)
	cmd.Cancel = nil
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return err
	}
	// What consoles type goes to the board; an ended stdin ends the
	// monitor, so it stays open.
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("starting sigoc monitor: %w", err)
	}
	s.serial.cmd, s.serial.stdin, s.serial.exited, s.serial.cfg, s.serial.running = cmd, stdin, exited, cfg, true
	s.serial.status, s.serial.want = "", false
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		buf := make([]byte, 4096)
		for {
			n, err := stdout.Read(buf)
			if n > 0 {
				s.logs.write(sourceSerial, string(buf[:n]))
			}
			if err != nil {
				return
			}
		}
	}()
	go func() {
		defer wg.Done()
		sc := bufio.NewScanner(stderr)
		for sc.Scan() {
			line := sc.Text()
			s.serial.mu.Lock()
			s.serial.status = line
			s.serial.mu.Unlock()
			// Status lines go to the ring too, marked, so a reader sees a
			// port closing and reopening among the output.
			s.logs.status(sourceSerial, "["+line+"]")
		}
	}()
	go func() {
		wg.Wait()
		err := cmd.Wait()
		_ = stdin.Close()
		s.serial.mu.Lock()
		if s.serial.cmd == cmd {
			s.serial.running = false
			if err != nil && s.serial.status == "" {
				s.serial.status = "sigoc monitor: " + err.Error()
			}
		}
		s.serial.mu.Unlock()
		close(exited)
	}()
	return nil
}

func (s *Server) stopSerialLocked() {
	if s.serial.cmd == nil {
		return
	}
	cmd, exited := s.serial.cmd, s.serial.exited
	s.serial.cmd, s.serial.stdin, s.serial.running = nil, nil, false
	s.serial.mu.Unlock()
	select {
	case <-exited:
	default:
		_ = killGroup(cmd, exited)
		select {
		case <-exited:
		case <-time.After(10 * time.Second):
		}
	}
	s.serial.mu.Lock()
}

// stopSerial stops the monitor.
func (s *Server) stopSerial() {
	s.serial.op.Lock()
	defer s.serial.op.Unlock()
	s.serial.mu.Lock()
	defer s.serial.mu.Unlock()
	s.serial.want = false
	s.stopSerialLocked()
}

// pauseSerial closes the port, and frees probes kept by GDB servers, for
// a programmer (a flash); the returned function releases them.
func (s *Server) pauseSerial() func() { return s.holdBoards() }

// holdSerial closes the port until the returned function is called, and
// for as long as any other hold lasts: then the monitor starts again if it
// was running or a start came meanwhile.
func (s *Server) holdSerial() func() {
	s.serial.op.Lock()
	s.serial.mu.Lock()
	s.serial.holds++
	if s.serial.holds == 1 && s.serial.running {
		s.serial.want = true
		s.logs.status(sourceSerial, "[sigoc: closing the port while the board is programmed]")
		s.stopSerialLocked()
	}
	s.serial.mu.Unlock()
	s.serial.op.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			s.serial.op.Lock()
			defer s.serial.op.Unlock()
			s.serial.mu.Lock()
			s.serial.holds--
			start := s.serial.holds == 0 && s.serial.want
			cfg := s.serial.cfg
			s.serial.mu.Unlock()
			if !start {
				return
			}
			if err := s.startSerialOp(cfg); err != nil {
				s.logs.status(sourceSerial, "[sigoc: reopening the port failed: "+err.Error()+"]")
			}
		})
	}
}

// serialState reports the monitor's state.
func (s *Server) serialState() (bool, serialConfig, string) {
	s.serial.mu.Lock()
	defer s.serial.mu.Unlock()
	return s.serial.running, s.serial.cfg, s.serial.status
}

// attachSerialConsole attaches an IDE console wanting cfg: the monitor
// starts if it isn't running, or starts again with cfg if it runs with
// other settings; settings cfg leaves empty are the monitor's last. The returned function detaches the console.
func (s *Server) attachSerialConsole(cfg serialConfig) (func(), error) {
	if strings.HasPrefix(cfg.Port, "-") {
		return nil, fmt.Errorf("port %q: not a port", cfg.Port)
	}
	s.serial.op.Lock()
	defer s.serial.op.Unlock()
	s.serial.mu.Lock()
	active := s.serial.running || s.serial.want
	cur := s.serial.cfg
	s.serial.consoles++
	if !active {
		s.serial.byConsoles = true
	}
	s.serial.mu.Unlock()
	detach := func() {
		s.serial.op.Lock()
		defer s.serial.op.Unlock()
		s.serial.mu.Lock()
		defer s.serial.mu.Unlock()
		s.serial.consoles--
		if s.serial.consoles == 0 && s.serial.byConsoles {
			s.serial.want = false
			s.stopSerialLocked()
		}
	}
	differs := (cfg.Port != "" && cfg.Port != cur.Port) || (cfg.Baud != 0 && cfg.Baud != cur.Baud) || (cfg.EOL != "" && cfg.EOL != cur.EOL)
	// What the console leaves out is what the monitor used last: a console
	// opened again without a port gets the same board's.
	if cfg.Port == "" {
		cfg.Port = cur.Port
	}
	if cfg.Baud == 0 {
		cfg.Baud = cur.Baud
	}
	if cfg.EOL == "" {
		cfg.EOL = cur.EOL
	}
	if active && !differs {
		return detach, nil
	}
	if active {
		s.logs.status(sourceSerial, "[sigoc: the IDE's console opened "+orName(cfg.Port, "the board's port")+"]")
	}
	if err := s.startSerialOp(cfg); err != nil {
		detach()
		return nil, err
	}
	return detach, nil
}

// writeSerial sends what a console typed to the board.
func (s *Server) writeSerial(b []byte) error {
	s.serial.mu.Lock()
	w := s.serial.stdin
	s.serial.mu.Unlock()
	if w == nil {
		return errors.New("the port is closed")
	}
	_, err := w.Write(b)
	return err
}

// serialMessage is a line of the "serial" socket kind's stream: output to
// show as is ("out"), a status line ("status") or why the console can't
// start ("error").
type serialMessage struct {
	Type string `json:"t"`
	Text string `json:"text"`
}

// ServeSerialConsole serves an IDE console on rw: it reads a JSON
// serialConfig line, then sends serialMessage lines from the oldest kept
// line on; what the console sends after its config line goes to the board.
func (s *Server) ServeSerialConsole(ctx context.Context, rw io.ReadWriter) error {
	in := bufio.NewReader(rw)
	line, err := in.ReadString('\n')
	if err != nil {
		return err
	}
	var cfg serialConfig
	if err := json.Unmarshal([]byte(line), &cfg); err != nil {
		return fmt.Errorf("serial console config: %w", err)
	}
	enc := json.NewEncoder(rw)
	detach, err := s.attachSerialConsole(cfg)
	if err != nil {
		_ = enc.Encode(serialMessage{Type: "error", Text: err.Error()})
		return err
	}
	defer detach()
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	go func() {
		defer cancel()
		buf := make([]byte, 1024)
		for {
			n, err := in.Read(buf)
			if n > 0 {
				if werr := s.writeSerial(buf[:n]); werr != nil {
					s.logs.status(sourceSerial, "[sigoc: not sent: "+werr.Error()+"]")
				}
			}
			if err != nil {
				return
			}
		}
	}()
	return streamSerial(ctx, s.logs.rings[sourceSerial], enc)
}

// streamSerial sends r's lines from the oldest kept, then follows it, as
// text a console prints: an unfinished line as it grows, the rest of it
// once it ends.
func streamSerial(ctx context.Context, r *ring, enc *json.Encoder) error {
	cursor, shown := 0, ""
	var out strings.Builder
	flush := func() error {
		if out.Len() == 0 {
			return nil
		}
		err := enc.Encode(serialMessage{Type: "out", Text: out.String()})
		out.Reset()
		return err
	}
	// show prints text as the line now shown, continuing what is shown of
	// it already, or after a line break if it isn't the same line.
	show := func(text string) {
		if strings.HasPrefix(text, shown) {
			out.WriteString(text[len(shown):])
			return
		}
		out.WriteString("\n")
		out.WriteString(text)
	}
	for {
		lines, next, partial, changed := r.snapshot(cursor)
		cursor = next
		for _, l := range lines {
			if l.status {
				if shown != "" {
					out.WriteString("\n")
					shown = ""
				}
				if err := flush(); err != nil {
					return err
				}
				if err := enc.Encode(serialMessage{Type: "status", Text: l.text}); err != nil {
					return err
				}
				continue
			}
			show(l.text)
			out.WriteString("\n")
			shown = ""
		}
		if partial != shown {
			show(partial)
			shown = partial
		}
		if err := flush(); err != nil {
			return err
		}
		select {
		case <-changed:
		case <-ctx.Done():
			return nil
		}
	}
}
