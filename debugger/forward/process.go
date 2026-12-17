package forward

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"time"

	"pkg.si-go.dev/sigo/programmer"
)

// ChildProcess represents a locally spawned external GDB server bound to an
// ephemeral TCP address.
type ChildProcess interface {
	Addr() string
	CommandLine() string
	Logs() string
	Done() <-chan error
	Stop() error
}

// Spawner prepares and launches a local external GDB server on an ephemeral
// loopback TCP port.
type Spawner interface {
	Name() string
	PlanCommand(port int) (programmer.CommandStep, error)
	Start(ctx context.Context) (ChildProcess, error)
}

// AllocEphemeralPort reserves and immediately releases a free loopback TCP port
// suitable for passing to a child GDB server process.
func AllocEphemeralPort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()
	return port, nil
}

// AllocDistinctEphemeralPorts reserves n distinct loopback TCP ports before
// releasing all listeners, avoiding duplicate ephemeral port selection when a
// server (such as J-Link) takes multiple auxiliary port flags.
func AllocDistinctEphemeralPorts(n int) ([]int, error) {
	listeners := make([]net.Listener, 0, n)
	ports := make([]int, 0, n)
	defer func() {
		for _, ln := range listeners {
			_ = ln.Close()
		}
	}()
	for range n {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			return nil, err
		}
		listeners = append(listeners, ln)
		ports = append(ports, ln.Addr().(*net.TCPAddr).Port)
	}
	return ports, nil
}

type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
	max int
}

func newSyncBuffer(maxBytes int) *syncBuffer {
	if maxBytes <= 0 {
		maxBytes = 256 * 1024
	}
	return &syncBuffer{max: maxBytes}
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.buf.Len()+len(p) > b.max {
		drop := (b.buf.Len() + len(p)) - b.max
		if drop >= b.buf.Len() {
			b.buf.Reset()
		} else {
			rem := append([]byte(nil), b.buf.Bytes()[drop:]...)
			b.buf.Reset()
			_, _ = b.buf.Write(rem)
		}
	}
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// ManagedProcess wraps an os/exec.Cmd for an external GDB server with buffered
// log capture, process lifecycle monitoring, and graceful shutdown.
type ManagedProcess struct {
	addr    string
	step    programmer.CommandStep
	cmd     *exec.Cmd
	logs    *syncBuffer
	doneCh  chan error
	stopMu  sync.Mutex
	stopped bool
	onStop  func()
}

// StartProcess launches step bound to addr, capturing stdout/stderr into an
// internal diagnostic buffer (and optionally teeing to logOut).
func StartProcess(step programmer.CommandStep, addr string, logOut io.Writer, onStop func()) (*ManagedProcess, error) {
	cmd := exec.Command(step.Binary, step.Args...)
	if len(step.Env) > 0 {
		cmd.Env = step.Env
	}
	// Put child GDB server in its own process group on Unix so terminal Ctrl-C
	// sent during interactive GDB sessions does not kill the server mid-debug.
	setProcessGroup(cmd)

	logs := newSyncBuffer(512 * 1024)
	var out io.Writer = logs
	if logOut != nil {
		out = io.MultiWriter(logs, logOut)
	}
	cmd.Stdout = out
	cmd.Stderr = out

	if err := cmd.Start(); err != nil {
		return nil, err
	}

	mp := &ManagedProcess{
		addr:   addr,
		step:   step,
		cmd:    cmd,
		logs:   logs,
		doneCh: make(chan error, 1),
		onStop: onStop,
	}
	go func() {
		mp.doneCh <- cmd.Wait()
		close(mp.doneCh)
	}()
	return mp, nil
}

func (p *ManagedProcess) Addr() string        { return p.addr }
func (p *ManagedProcess) CommandLine() string { return p.step.String() }
func (p *ManagedProcess) Logs() string        { return strings.TrimSpace(p.logs.String()) }
func (p *ManagedProcess) Done() <-chan error  { return p.doneCh }

// Stop terminates the child process cleanly (SIGTERM followed by SIGKILL after
// 1 second if still alive).
func (p *ManagedProcess) Stop() error {
	p.stopMu.Lock()
	if p.stopped {
		p.stopMu.Unlock()
		return nil
	}
	p.stopped = true
	p.stopMu.Unlock()

	if p.onStop != nil {
		p.onStop()
	}

	if p.cmd == nil || p.cmd.Process == nil {
		return nil
	}

	// Check if already exited.
	select {
	case <-p.doneCh:
		return nil
	default:
	}

	if runtime.GOOS == "windows" {
		_ = p.cmd.Process.Kill()
		<-p.doneCh
		return nil
	}

	if err := p.cmd.Process.Signal(syscall.SIGTERM); err != nil {
		_ = p.cmd.Process.Kill()
		<-p.doneCh
		return nil
	}

	select {
	case <-p.doneCh:
		return nil
	case <-time.After(1 * time.Second):
		_ = p.cmd.Process.Kill()
		<-p.doneCh
		return nil
	}
}

// WaitAndDial polls child.Addr() until a TCP connection succeeds, child exits
// prematurely, ctx is cancelled, or timeout elapses. The established net.Conn
// is returned open so single-session servers do not experience a spurious
// connect/disconnect cycle during readiness probing.
func WaitAndDial(ctx context.Context, child ChildProcess, timeout time.Duration) (net.Conn, error) {
	if timeout <= 0 {
		timeout = 10 * time.Second
	}
	deadline := time.Now().Add(timeout)

	for {
		select {
		case err, ok := <-child.Done():
			logs := child.Logs()
			if !ok || err == nil {
				return nil, formatChildFailure(fmt.Errorf("GDB server on %s exited before accepting connections", child.Addr()), logs)
			}
			return nil, formatChildFailure(fmt.Errorf("GDB server on %s exited early: %w", child.Addr(), err), logs)
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}

		dialer := net.Dialer{Timeout: 150 * time.Millisecond}
		conn, err := dialer.DialContext(ctx, "tcp", child.Addr())
		if err == nil {
			return conn, nil
		}

		if time.Now().After(deadline) {
			return nil, formatChildFailure(
				fmt.Errorf("timed out waiting for GDB server on %s", child.Addr()),
				child.Logs(),
			)
		}

		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(75 * time.Millisecond):
		}
	}
}

func formatChildFailure(baseErr error, logs string) error {
	if logs == "" {
		return baseErr
	}
	return fmt.Errorf("%w\n--- GDB server log ---\n%s", baseErr, logs)
}
