package mcpserver

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strings"
	"sync"
)

// The tools run sigoc itself, one child process per call, in the directory
// the call is about: each command keeps its own working directory, flags
// and stdout, and a crash in the compiler or a programmer fails that call
// instead of the server.

// maxEventLine is the longest JSON event line read from a child: a size
// report with every section can be large.
const maxEventLine = 16 << 20

// stderrTail is how much of a child's stderr is kept for error messages.
const stderrTail = 8 << 10

// runner starts sigoc child processes.
type runner struct {
	sigoc string
	env   []string
}

// run runs sigoc with args in dir and calls onLine for each line of its
// stdout. It returns the tail of stderr, and the exit error, if any.
func (r *runner) run(ctx context.Context, dir string, args []string, onLine func(line []byte)) (stderr string, err error) {
	cmd := exec.CommandContext(ctx, r.sigoc, args...)
	cmd.Dir = dir
	cmd.Env = r.env
	exited := make(chan struct{})
	defer close(exited)
	setProcessGroup(cmd, exited)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return "", err
	}
	tail := &tailBuffer{max: stderrTail}
	cmd.Stderr = tail
	if err := cmd.Start(); err != nil {
		return "", fmt.Errorf("starting sigoc: %w", err)
	}
	s := bufio.NewScanner(stdout)
	s.Buffer(make([]byte, 64<<10), maxEventLine)
	for s.Scan() {
		onLine(s.Bytes())
	}
	scanErr := s.Err()
	// Drain whatever a too-long line left, so the child doesn't block.
	_, _ = io.Copy(io.Discard, stdout)
	err = cmd.Wait()
	if ctx.Err() != nil {
		return tail.String(), ctx.Err()
	}
	if err == nil && scanErr != nil {
		err = scanErr
	}
	return tail.String(), err
}

// runJSON runs a sigoc command that prints one JSON document, or
// {"error": "..."} on failure, and decodes it into v.
func (r *runner) runJSON(ctx context.Context, dir string, args []string, v any) error {
	var out bytes.Buffer
	stderr, err := r.run(ctx, dir, args, func(line []byte) {
		out.Write(line)
		out.WriteByte('\n')
	})
	if ctx.Err() != nil {
		return ctx.Err()
	}
	var failure struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(out.Bytes(), &failure) == nil && failure.Error != "" {
		return errors.New(failure.Error)
	}
	if err != nil {
		return commandError(args, err, stderr)
	}
	if err := json.Unmarshal(out.Bytes(), v); err != nil {
		return fmt.Errorf("sigoc %s: unreadable output: %w", args[0], err)
	}
	return nil
}

// commandError describes a failed sigoc command, with the end of what it
// printed to stderr.
func commandError(args []string, err error, stderr string) error {
	msg := fmt.Sprintf("sigoc %s: %v", strings.Join(args, " "), err)
	if s := strings.TrimSpace(stderr); s != "" {
		msg += "\n" + s
	}
	return errors.New(msg)
}

// tailBuffer keeps the last max bytes written to it.
type tailBuffer struct {
	mu  sync.Mutex
	max int
	buf []byte
}

func (t *tailBuffer) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.buf = append(t.buf, p...)
	if over := len(t.buf) - t.max; over > 0 {
		t.buf = append(t.buf[:0], t.buf[over:]...)
	}
	return len(p), nil
}

func (t *tailBuffer) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return string(t.buf)
}
