package mcpserver

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"time"
)

// Clients of a running daemon, for sigoc's commands: the IDE's settings,
// a programmer run that needs the board, the IDE's serial console and its
// status display.

// NoHoldEnv, set in the environment, makes HoldDaemonFor do nothing: the
// daemon sets it for its own children, which it holds the board for
// itself.
const NoHoldEnv = "SIGO_DAEMON_CHILD"

// SetDaemonKeep turns keeping boards' GDB servers between debug sessions
// on or off in a running daemon.
func SetDaemonKeep(d *Discovery, on bool) error {
	conn, err := DialDaemon(d, fmt.Sprintf("keep %t", on))
	if err != nil {
		return err
	}
	return conn.Close()
}

// FindDaemonFor returns the daemon serving dir: the project's whose
// directory is dir or holds it.
func FindDaemonFor(dir string) (*Discovery, error) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	if real, err := filepath.EvalSymlinks(abs); err == nil {
		abs = real
	}
	for {
		d, err := FindDaemon(abs, "")
		if err == nil {
			return d, nil
		}
		if !errors.Is(err, ErrNoDaemon) {
			return nil, err
		}
		parent := filepath.Dir(abs)
		if parent == abs {
			return nil, ErrNoDaemon
		}
		abs = parent
	}
}

// HoldDaemonFor asks the daemon serving dir, if one runs, to free the
// board for a programmer: it closes its serial monitor and stops the GDB
// servers it keeps, until release is called. With no daemon, or as the
// daemon's own child, release does nothing.
func HoldDaemonFor(dir string) (release func(), err error) {
	if os.Getenv(NoHoldEnv) != "" {
		return func() {}, nil
	}
	d, err := FindDaemonFor(dir)
	if errors.Is(err, ErrNoDaemon) {
		return func() {}, nil
	}
	if err != nil {
		return func() {}, err
	}
	conn, err := DialDaemon(d, "hold")
	if err != nil {
		return func() {}, err
	}
	_ = conn.SetDeadline(time.Time{})
	return func() { _ = conn.Close() }, nil
}

// WatchDaemon reports the status of project's daemon to out: at once, then
// at each change, and {running: false} while none runs, until ctx ends.
// It doesn't start a daemon.
func WatchDaemon(ctx context.Context, project, stateDir string, out func(DaemonStatus)) error {
	var last *DaemonStatus
	report := func(st DaemonStatus) {
		if last != nil && !last.Running && !st.Running {
			return
		}
		last = &st
		out(st)
	}
	for ctx.Err() == nil {
		d, err := FindDaemon(project, stateDir)
		if err != nil {
			if !errors.Is(err, ErrNoDaemon) {
				return err
			}
			report(DaemonStatus{})
			select {
			case <-ctx.Done():
			case <-time.After(2 * time.Second):
			}
			continue
		}
		conn, err := DialDaemon(d, "watch")
		if err != nil {
			report(DaemonStatus{})
			select {
			case <-ctx.Done():
			case <-time.After(2 * time.Second):
			}
			continue
		}
		_ = conn.SetDeadline(time.Time{})
		stop := context.AfterFunc(ctx, func() { conn.Close() })
		dec := json.NewDecoder(conn)
		for {
			var st DaemonStatus
			if err := dec.Decode(&st); err != nil {
				break
			}
			report(st)
		}
		stop()
		conn.Close()
	}
	return nil
}

// SerialConsoleOptions are an IDE console's port settings.
type SerialConsoleOptions struct {
	Port string
	Baud int
	EOL  string
}

// SerialConsole runs a console on conn, a daemon connection of kind
// serial: what the board prints goes to stdout, status lines to stderr,
// and stdin goes to the board. It returns when the daemon or stdin ends.
func SerialConsole(conn net.Conn, opts SerialConsoleOptions, stdin io.Reader, stdout, stderr io.Writer) error {
	_ = conn.SetDeadline(time.Time{})
	cfg, _ := json.Marshal(serialConfig{Port: opts.Port, Baud: opts.Baud, EOL: opts.EOL})
	if _, err := conn.Write(append(cfg, '\n')); err != nil {
		return err
	}
	go func() {
		_, _ = io.Copy(conn, stdin)
		if c, ok := conn.(interface{ CloseWrite() error }); ok {
			_ = c.CloseWrite()
		}
	}()
	r := bufio.NewReaderSize(conn, 64*1024)
	dec := json.NewDecoder(r)
	for {
		var m serialMessage
		if err := dec.Decode(&m); err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return err
		}
		switch m.Type {
		case "out":
			_, _ = io.WriteString(stdout, m.Text)
		case "status":
			fmt.Fprintln(stderr, m.Text)
		case "error":
			return errors.New(m.Text)
		}
	}
}
