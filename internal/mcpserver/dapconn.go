package mcpserver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
	"time"

	"pkg.si-go.dev/sigo/debugger/dap"
)

// dapConn is a DAP client: requests matched to their responses by seq,
// events delivered in order to a handler.
type dapConn struct {
	w       *dap.Writer
	onEvent func(*dap.Message)

	mu      sync.Mutex
	seq     int
	pending map[int]chan *dap.Message
	closed  bool
	err     error
	done    chan struct{}
}

// errAdapterGone: the adapter ended while a request waited.
var errAdapterGone = errors.New("the debug adapter ended")

// requestError is a request the adapter answered with success: false.
type requestError struct {
	command string
	message string
}

func (e *requestError) Error() string {
	if e.message == "" {
		return e.command + " failed"
	}
	return e.command + ": " + e.message
}

// newDAPConn reads messages from r until it ends; onEvent is called on the
// reading goroutine and must not wait for responses.
func newDAPConn(r io.Reader, w io.Writer, onEvent func(*dap.Message)) *dapConn {
	c := &dapConn{w: dap.NewWriter(w), onEvent: onEvent, pending: map[int]chan *dap.Message{}, done: make(chan struct{})}
	go c.read(dap.NewReader(r))
	return c
}

func (c *dapConn) read(r *dap.Reader) {
	var err error
	for {
		var m *dap.Message
		m, err = r.ReadMessage()
		if err != nil {
			break
		}
		switch m.Type {
		case "response":
			c.mu.Lock()
			ch := c.pending[m.RequestSeq]
			delete(c.pending, m.RequestSeq)
			c.mu.Unlock()
			if ch != nil {
				ch <- m
			}
		case "event":
			c.onEvent(m)
		case "request":
			// Reverse requests (runInTerminal, startDebugging): not supported.
			_ = c.w.Write(&dap.Message{Type: "response", RequestSeq: m.Seq, Command: m.Command, Success: dap.Bool(false), Message: "not supported"})
		}
	}
	c.mu.Lock()
	c.closed = true
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrClosedPipe) {
		err = nil
	}
	c.err = err
	for seq, ch := range c.pending {
		close(ch)
		delete(c.pending, seq)
	}
	c.mu.Unlock()
	close(c.done)
}

// send sends a request; the returned channel delivers its response, or is
// closed if the adapter ends first.
func (c *dapConn) send(command string, args any) (<-chan *dap.Message, error) {
	m := &dap.Message{Type: "request", Command: command}
	if args != nil {
		raw, err := json.Marshal(args)
		if err != nil {
			return nil, err
		}
		m.Arguments = raw
	}
	ch := make(chan *dap.Message, 1)
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil, errAdapterGone
	}
	c.seq++
	m.Seq = c.seq
	c.pending[m.Seq] = ch
	c.mu.Unlock()
	if err := c.w.Write(m); err != nil {
		c.mu.Lock()
		delete(c.pending, m.Seq)
		c.mu.Unlock()
		return nil, fmt.Errorf("%s: %w", command, errAdapterGone)
	}
	return ch, nil
}

// call sends a request and waits for its response; body, if not nil,
// receives the response's body.
func (c *dapConn) call(ctx context.Context, command string, args any, body any) error {
	ch, err := c.send(command, args)
	if err != nil {
		return err
	}
	return c.await(ctx, command, ch, body)
}

func (c *dapConn) await(ctx context.Context, command string, ch <-chan *dap.Message, body any) error {
	select {
	case r, ok := <-ch:
		if !ok {
			return fmt.Errorf("%s: %w", command, errAdapterGone)
		}
		if r.Success == nil || !*r.Success {
			return &requestError{command: command, message: r.Message}
		}
		if body != nil && len(r.Body) > 0 {
			if err := json.Unmarshal(r.Body, body); err != nil {
				return fmt.Errorf("%s: %w", command, err)
			}
		}
		return nil
	case <-ctx.Done():
		return fmt.Errorf("%s: %w", command, ctx.Err())
	}
}

// adapterProc is a child 'sigoc dap' in its own process group.
type adapterProc struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout io.ReadCloser
	stderr *tailBuffer
	exited chan struct{}
	err    error
}

func startAdapter(sigoc, dir string, env []string) (*adapterProc, error) {
	cmd := exec.Command(sigoc, "dap")
	cmd.Dir = dir
	cmd.Env = env
	p := &adapterProc{cmd: cmd, stderr: &tailBuffer{max: stderrTail}, exited: make(chan struct{})}
	// Its own process group, for stop; stop kills it, not a context.
	setProcessGroup(cmd, p.exited)
	cmd.Cancel = nil
	var err error
	if p.stdin, err = cmd.StdinPipe(); err != nil {
		return nil, err
	}
	// Not StdoutPipe: Wait closes that when sigoc exits, possibly before
	// its last messages are read. This pipe ends when every writer is gone.
	r, w, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	cmd.Stdout = w
	p.stdout = r
	cmd.Stderr = p.stderr
	err = cmd.Start()
	w.Close()
	if err != nil {
		r.Close()
		return nil, fmt.Errorf("starting sigoc dap: %w", err)
	}
	go func() {
		p.err = cmd.Wait()
		close(p.exited)
	}()
	return p, nil
}

// stop closes the adapter's stdin, which ends a 'sigoc dap' that has
// disconnected, and stops its process group if it hasn't exited within
// grace.
func (p *adapterProc) stop(grace time.Duration) {
	_ = p.stdin.Close()
	select {
	case <-p.exited:
		return
	case <-time.After(grace):
	}
	killGroup(p.cmd, p.exited)
	select {
	case <-p.exited:
	case <-time.After(10 * time.Second):
	}
}
