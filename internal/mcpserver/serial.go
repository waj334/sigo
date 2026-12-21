package mcpserver

import (
	"bufio"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// The serial log source: a 'sigoc monitor' child copying the board's
// serial port into the serial ring. The monitor reopens the port when the
// board re-enumerates (a reset, a USB CDC board flashed over SWD); the
// server still stops it around flashing, since some programmers (esptool,
// bossac, nrfdfu) flash through that same port, and starts it again after.

// serialConfig is what the monitor was started with.
type serialConfig struct {
	Port string `json:"port,omitempty"`
	Baud int    `json:"baud,omitempty"`
}

type serialMonitor struct {
	// op serializes starting and stopping; mu guards the fields.
	op      sync.Mutex
	mu      sync.Mutex
	cmd     *exec.Cmd
	exited  chan struct{}
	cfg     serialConfig
	running bool
	// status is the monitor's last status line ("sigoc monitor: ...").
	status string
}

// start starts the monitor with cfg, stopping one already running.
func (s *Server) startSerial(cfg serialConfig) error {
	if strings.HasPrefix(cfg.Port, "-") {
		return fmt.Errorf("port %q: not a port", cfg.Port)
	}
	s.serial.op.Lock()
	defer s.serial.op.Unlock()
	s.serial.mu.Lock()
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
	// Nothing is sent to the board: stdin stays open and empty, as an
	// ended stdin ends the monitor.
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("starting sigoc monitor: %w", err)
	}
	s.serial.cmd, s.serial.exited, s.serial.cfg, s.serial.running = cmd, exited, cfg, true
	s.serial.status = ""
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
			s.logs.line(sourceSerial, "["+line+"]")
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
	s.serial.cmd, s.serial.running = nil, false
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
	s.stopSerialLocked()
}

// pauseSerial stops the monitor for something that needs the port (a
// flash); the returned function starts it again if it was running.
func (s *Server) pauseSerial() func() {
	s.serial.op.Lock()
	defer s.serial.op.Unlock()
	s.serial.mu.Lock()
	running, cfg := s.serial.running, s.serial.cfg
	if running {
		s.logs.line(sourceSerial, "[sigoc mcp: closing the port while the board is programmed]")
		s.stopSerialLocked()
	}
	s.serial.mu.Unlock()
	if !running {
		return func() {}
	}
	return func() {
		if err := s.startSerial(cfg); err != nil {
			s.logs.line(sourceSerial, "[sigoc mcp: reopening the port failed: "+err.Error()+"]")
		}
	}
}

// serialState reports the monitor's state.
func (s *Server) serialState() (bool, serialConfig, string) {
	s.serial.mu.Lock()
	defer s.serial.mu.Unlock()
	return s.serial.running, s.serial.cfg, s.serial.status
}
