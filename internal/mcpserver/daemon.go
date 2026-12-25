package mcpserver

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// sigoc daemon (plan 12): one long-lived process per project holding the
// session core, the logs and the probe, shared by an IDE (DAP) and agents
// (MCP). It serves:
//
//   - a local socket, user-only, for 'sigoc dap --connect' and
//     'sigoc mcp --connect': stdio bridges for an IDE's debug adapter and
//     for agents that start MCP servers as commands;
//   - MCP over Streamable HTTP on 127.0.0.1, for agents configured with a
//     URL, behind a bearer token, refusing requests from web pages.
//
// The discovery file in the user's cache directory names both, with the
// token; only the user can read it.

// DaemonOptions configure 'sigoc daemon'.
type DaemonOptions struct {
	Options
	// IdleTimeout: the daemon exits when it has had no clients and no
	// debug session this long.
	IdleTimeout time.Duration
	// HTTPAddr is where MCP over HTTP listens; empty means 127.0.0.1 on
	// any free port.
	HTTPAddr string
	// StateDir holds discovery files; empty means DaemonStateDir().
	StateDir string
	// Ready, if set, is called with the discovery once the daemon serves.
	Ready func(*Discovery)
}

// Discovery is the daemon's discovery file.
type Discovery struct {
	PID         int    `json:"pid"`
	Project     string `json:"project"`
	URL         string `json:"url"`
	Socket      string `json:"socket"`
	Token       string `json:"token"`
	Version     string `json:"version,omitempty"`
	AllowFlash  bool   `json:"allowFlash"`
	AllowWrites bool   `json:"allowWrites"`
	Log         string `json:"log,omitempty"`
}

// DaemonStateDir is where daemons keep their files: $SIGO_DAEMON_DIR, or
// sigo/daemon in the user's cache directory.
func DaemonStateDir() (string, error) {
	if dir := os.Getenv("SIGO_DAEMON_DIR"); dir != "" {
		return dir, nil
	}
	cache, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(cache, "sigo", "daemon"), nil
}

// daemonPaths are a project's daemon files.
type daemonPaths struct {
	discovery, socket, lock, log string
}

func pathsFor(stateDir, root string) daemonPaths {
	sum := sha256.Sum256([]byte(root))
	base := filepath.Join(stateDir, hex.EncodeToString(sum[:8]))
	return daemonPaths{discovery: base + ".json", socket: base + ".sock", lock: base + ".lock", log: base + ".log"}
}

// projectRoot is how a daemon names its project: absolute, links resolved.
func projectRoot(dir string) (string, error) {
	p, err := newProject(dir)
	if err != nil {
		return "", err
	}
	return p.root, nil
}

func stateDirOr(dir string) (string, error) {
	if dir != "" {
		return dir, nil
	}
	return DaemonStateDir()
}

// --- the handshake on the local socket ---

// A client's first line on the socket is "SIGO1 <token> <kind>"; the
// daemon answers "OK" or "ERR <why>". Kinds:
//   - dap, mcp: a debug adapter (the IDE's) or an MCP client (an agent);
//   - ping, stop;
//   - "gates <flash> <writes>" (true or false each): the agents' write
//     gates, the IDE's settings;
//   - "keep <on>": keep boards' GDB servers between debug sessions;
//   - hold: programming a board outside the daemon ('sigoc flash'): the
//     serial port is closed and the probes of kept GDB servers no session
//     uses are freed, until the connection closes;
//   - serial: an IDE's serial console (ServeSerialConsole);
//   - watch: the daemon's status (DaemonStatus), a JSON line at once and
//     another at each change.
//
// hold and watch connections don't keep an idle daemon running.
const handshakeMagic = "SIGO1"

// DialDaemon connects to d's socket for kind.
func DialDaemon(d *Discovery, kind string) (net.Conn, error) {
	conn, err := net.DialTimeout("unix", d.Socket, 5*time.Second)
	if err != nil {
		return nil, err
	}
	_ = conn.SetDeadline(time.Now().Add(10 * time.Second))
	if _, err := fmt.Fprintf(conn, "%s %s %s\n", handshakeMagic, d.Token, kind); err != nil {
		conn.Close()
		return nil, err
	}
	line, err := readLine(conn)
	if err != nil {
		conn.Close()
		return nil, err
	}
	if line != "OK" {
		conn.Close()
		return nil, fmt.Errorf("sigoc daemon: %s", strings.TrimPrefix(line, "ERR "))
	}
	_ = conn.SetDeadline(time.Time{})
	return conn, nil
}

// readLine reads one line a byte at a time, leaving what follows unread.
func readLine(r io.Reader) (string, error) {
	var b [1]byte
	var line []byte
	for len(line) < 512 {
		if _, err := r.Read(b[:]); err != nil {
			return "", err
		}
		if b[0] == '\n' {
			return strings.TrimRight(string(line), "\r"), nil
		}
		line = append(line, b[0])
	}
	return "", errors.New("handshake line too long")
}

// --- finding and starting a daemon ---

// ErrNoDaemon: no daemon serves the project.
var ErrNoDaemon = errors.New("no sigoc daemon is running for this project")

// FindDaemon returns the discovery of the daemon serving project, after
// checking it answers; a discovery file no daemon answers for is removed.
func FindDaemon(project, stateDir string) (*Discovery, error) {
	root, err := projectRoot(project)
	if err != nil {
		return nil, err
	}
	stateDir, err = stateDirOr(stateDir)
	if err != nil {
		return nil, err
	}
	paths := pathsFor(stateDir, root)
	d, err := readDiscovery(paths.discovery)
	if errors.Is(err, os.ErrNotExist) {
		return nil, ErrNoDaemon
	}
	if err != nil {
		return nil, err
	}
	if conn, err := DialDaemon(d, "ping"); err == nil {
		conn.Close()
		return d, nil
	}
	// Stale: the daemon died without cleaning up. Its lock may belong to a
	// daemon starting now; that one writes its own discovery.
	_ = os.Remove(paths.discovery)
	return nil, ErrNoDaemon
}

func readDiscovery(path string) (*Discovery, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var d Discovery
	if err := json.Unmarshal(data, &d); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &d, nil
}

// StartDaemon starts 'sigoc daemon' for project in the background, with
// args (its flags), and waits for it to serve.
func StartDaemon(sigoc, project, stateDir string, args []string) (*Discovery, error) {
	root, err := projectRoot(project)
	if err != nil {
		return nil, err
	}
	stateDir, err = stateDirOr(stateDir)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(stateDir, 0o700); err != nil {
		return nil, err
	}
	paths := pathsFor(stateDir, root)
	logFile, err := os.OpenFile(paths.log, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return nil, err
	}
	defer logFile.Close()
	full := append([]string{"daemon", "--project", root, "--state-dir", stateDir}, args...)
	cmd := exec.Command(sigoc, full...)
	cmd.Dir = root
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	detach(cmd)
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("starting sigoc daemon: %w", err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	deadline := time.After(20 * time.Second)
	for {
		if d, err := FindDaemon(root, stateDir); err == nil {
			return d, nil
		}
		select {
		case err := <-exited:
			// Another daemon may have won the race to start.
			if d, ferr := FindDaemon(root, stateDir); ferr == nil {
				return d, nil
			}
			tail, _ := os.ReadFile(paths.log)
			return nil, fmt.Errorf("sigoc daemon exited (%v): %s", err, strings.TrimSpace(string(tail)))
		case <-deadline:
			return nil, fmt.Errorf("sigoc daemon didn't start within 20s; its log: %s", paths.log)
		case <-time.After(100 * time.Millisecond):
		}
	}
}

// ConnectDaemon connects to project's daemon for kind, starting one with
// startArgs if none runs.
func ConnectDaemon(sigoc, project, stateDir, kind string, startArgs []string) (net.Conn, *Discovery, error) {
	d, err := FindDaemon(project, stateDir)
	if errors.Is(err, ErrNoDaemon) {
		d, err = StartDaemon(sigoc, project, stateDir, startArgs)
	}
	if err != nil {
		return nil, nil, err
	}
	conn, err := DialDaemon(d, kind)
	return conn, d, err
}

// Bridge copies stdin to conn and conn to stdout until conn closes.
func Bridge(conn net.Conn, stdin io.Reader, stdout io.Writer) error {
	go func() {
		_, _ = io.Copy(conn, stdin)
		if c, ok := conn.(interface{ CloseWrite() error }); ok {
			_ = c.CloseWrite()
		}
	}()
	_, err := io.Copy(stdout, conn)
	conn.Close()
	return err
}

// --- the daemon ---

type daemon struct {
	opts    DaemonOptions
	srv     *Server
	paths   daemonPaths
	disc    Discovery
	conns   atomic.Int64
	ides    atomic.Int64
	mu      sync.Mutex
	last    time.Time // last activity
	stop    chan struct{}
	stopped sync.Once
}

func (d *daemon) touch() {
	d.mu.Lock()
	d.last = time.Now()
	d.mu.Unlock()
}

func (d *daemon) shutdown() { d.stopped.Do(func() { close(d.stop) }) }

// setGates sets the agents' write gates, and says so in the discovery file.
func (d *daemon) setGates(flash, writes bool) {
	d.srv.SetGates(flash, writes)
	d.mu.Lock()
	defer d.mu.Unlock()
	d.disc.AllowFlash, d.disc.AllowWrites = flash, writes
	_ = writePrivate(d.paths.discovery, d.disc)
}

func fieldAt(fields []string, i int) string {
	if i < len(fields) {
		return fields[i]
	}
	return ""
}

// SetDaemonGates sets a running daemon's write gates.
func SetDaemonGates(d *Discovery, flash, writes bool) error {
	conn, err := DialDaemon(d, fmt.Sprintf("gates %t %t", flash, writes))
	if err != nil {
		return err
	}
	return conn.Close()
}

// RunDaemon serves a project until ctx ends, 'sigoc daemon stop', or it
// has been idle for IdleTimeout.
func RunDaemon(ctx context.Context, opts DaemonOptions) error {
	if opts.IdleTimeout <= 0 {
		opts.IdleTimeout = 2 * time.Minute
	}
	srv, err := New(opts.Options)
	if err != nil {
		return err
	}
	defer srv.Close()
	stateDir, err := stateDirOr(opts.StateDir)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(stateDir, 0o700); err != nil {
		return err
	}
	d := &daemon{opts: opts, srv: srv, paths: pathsFor(stateDir, srv.project.root), last: time.Now(), stop: make(chan struct{})}

	unlock, err := d.lock()
	if err != nil {
		return err
	}
	defer unlock()

	_ = os.Remove(d.paths.socket)
	sock, err := net.Listen("unix", d.paths.socket)
	if err != nil {
		return err
	}
	defer os.Remove(d.paths.socket)
	defer sock.Close()
	_ = os.Chmod(d.paths.socket, 0o600)

	httpAddr := opts.HTTPAddr
	if httpAddr == "" {
		httpAddr = "127.0.0.1:0"
	}
	if host, _, err := net.SplitHostPort(httpAddr); err != nil || !isLoopback(host) {
		return fmt.Errorf("--http %q: MCP over HTTP listens on a loopback address only", httpAddr)
	}
	hl, err := net.Listen("tcp", httpAddr)
	if err != nil {
		return err
	}
	token := make([]byte, 32)
	if _, err := rand.Read(token); err != nil {
		return err
	}
	d.disc = Discovery{PID: os.Getpid(), Project: srv.project.root, URL: "http://" + hl.Addr().String() + "/mcp",
		Socket: d.paths.socket, Token: hex.EncodeToString(token), Version: opts.Version,
		AllowFlash: opts.AllowFlash, AllowWrites: opts.AllowWrites, Log: d.paths.log}

	httpSrv := &http.Server{Handler: d.httpHandler(), ReadHeaderTimeout: 10 * time.Second}
	go func() { _ = httpSrv.Serve(hl) }()
	defer httpSrv.Close()

	if err := writePrivate(d.paths.discovery, d.disc); err != nil {
		return err
	}
	defer os.Remove(d.paths.discovery)

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	go d.accept(ctx, sock)
	fmt.Fprintf(os.Stderr, "sigoc daemon: serving %s (pid %d)\n  MCP over HTTP: %s\n  socket: %s\n", d.disc.Project, d.disc.PID, d.disc.URL, d.disc.Socket)
	if opts.Ready != nil {
		opts.Ready(&d.disc)
	}

	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-d.stop:
			return nil
		case <-tick.C:
			d.srv.reapKept(false)
			if d.idle() {
				fmt.Fprintf(os.Stderr, "sigoc daemon: idle for %v, exiting\n", opts.IdleTimeout)
				return nil
			}
		}
	}
}

// idle: no clients, no debug session, for the idle timeout.
func (d *daemon) idle() bool {
	busy := d.conns.Load() > 0 || len(d.srv.mgr.Live()) > 0
	if !busy {
		for range d.srv.mcp.Sessions() {
			busy = true
			break
		}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if busy {
		d.last = time.Now()
		return false
	}
	return time.Since(d.last) >= d.opts.IdleTimeout
}

// lock makes the daemon the project's only one. A lock left by a daemon
// that died is taken over once its socket stops answering.
func (d *daemon) lock() (func(), error) {
	deadline := time.Now().Add(15 * time.Second)
	for {
		f, err := os.OpenFile(d.paths.lock, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err == nil {
			fmt.Fprintf(f, "%d\n", os.Getpid())
			f.Close()
			return func() { _ = os.Remove(d.paths.lock) }, nil
		}
		if !errors.Is(err, os.ErrExist) {
			return nil, err
		}
		if disc, err := FindDaemon(d.srv.project.root, filepath.Dir(d.paths.lock)); err == nil {
			return nil, fmt.Errorf("a sigoc daemon (pid %d) already serves %s", disc.PID, disc.Project)
		}
		// Starting now, or dead: a starting daemon serves within seconds.
		if info, err := os.Stat(d.paths.lock); err == nil && time.Since(info.ModTime()) > 10*time.Second {
			_ = os.Remove(d.paths.lock)
			continue
		}
		if time.Now().After(deadline) {
			return nil, fmt.Errorf("%s is held by a daemon that doesn't answer", d.paths.lock)
		}
		time.Sleep(200 * time.Millisecond)
	}
}

func (d *daemon) accept(ctx context.Context, l net.Listener) {
	for {
		conn, err := l.Accept()
		if err != nil {
			return
		}
		go d.serveConn(ctx, conn)
	}
}

func (d *daemon) serveConn(ctx context.Context, conn net.Conn) {
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(10 * time.Second))
	line, err := readLine(conn)
	if err != nil {
		return
	}
	fields := strings.Fields(line)
	if len(fields) < 3 || fields[0] != handshakeMagic || (fields[2] != "gates" && fields[2] != "keep" && len(fields) != 3) {
		fmt.Fprintf(conn, "ERR bad handshake\n")
		return
	}
	if subtle.ConstantTimeCompare([]byte(fields[1]), []byte(d.disc.Token)) != 1 {
		fmt.Fprintf(conn, "ERR bad token\n")
		return
	}
	kind := fields[2]
	switch kind {
	case "ping":
		fmt.Fprintf(conn, "OK\n")
		return
	case "stop":
		fmt.Fprintf(conn, "OK\n")
		d.shutdown()
		return
	case "gates":
		flash, err1 := strconv.ParseBool(fieldAt(fields, 3))
		writes, err2 := strconv.ParseBool(fieldAt(fields, 4))
		if err1 != nil || err2 != nil || len(fields) != 5 {
			fmt.Fprintf(conn, "ERR gates: want gates <flash> <writes>\n")
			return
		}
		d.setGates(flash, writes)
		fmt.Fprintf(conn, "OK\n")
		return
	case "keep":
		on, err := strconv.ParseBool(fieldAt(fields, 3))
		if err != nil || len(fields) != 4 {
			fmt.Fprintf(conn, "ERR keep: want keep <on>\n")
			return
		}
		d.srv.SetKeepServers(on)
		fmt.Fprintf(conn, "OK\n")
		return
	case "hold":
		_ = conn.SetDeadline(time.Time{})
		release := d.srv.holdBoards()
		defer release()
		fmt.Fprintf(conn, "OK\n")
		// Until the client closes the connection, or the daemon ends.
		done := make(chan struct{})
		go func() {
			_, _ = io.Copy(io.Discard, conn)
			close(done)
		}()
		select {
		case <-done:
		case <-ctx.Done():
		}
		return
	case "watch":
		_ = conn.SetDeadline(time.Time{})
		fmt.Fprintf(conn, "OK\n")
		d.watch(ctx, conn)
		return
	case "dap", "mcp", "serial":
	default:
		fmt.Fprintf(conn, "ERR unknown kind %q\n", kind)
		return
	}
	_ = conn.SetDeadline(time.Time{})
	fmt.Fprintf(conn, "OK\n")
	d.conns.Add(1)
	defer func() {
		d.conns.Add(-1)
		d.touch()
	}()
	switch kind {
	case "dap":
		// Numbered only while another IDE connection is open: a restart
		// is "ide" again.
		name := "ide"
		if n := d.ides.Add(1); n > 1 {
			name = fmt.Sprintf("ide %d", n)
		}
		defer d.ides.Add(-1)
		d.srv.ServeDAP(ctx, conn, conn, name)
	case "mcp":
		ss, err := d.srv.mcp.Connect(ctx, &mcp.IOTransport{Reader: conn, Writer: conn}, nil)
		if err != nil {
			return
		}
		go func() {
			<-ctx.Done()
			ss.Close()
		}()
		_ = ss.Wait()
	case "serial":
		_ = d.srv.ServeSerialConsole(ctx, conn)
	}
}

// status is the daemon's state.
func (d *daemon) status() DaemonStatus {
	st := d.srv.Status()
	st.PID, st.Log = d.disc.PID, d.disc.Log
	return st
}

// watch sends the daemon's status on conn, then again whenever it
// changes, until the client goes or the daemon ends.
func (d *daemon) watch(ctx context.Context, conn net.Conn) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	go func() {
		_, _ = io.Copy(io.Discard, conn)
		cancel()
	}()
	enc := json.NewEncoder(conn)
	var last []byte
	tick := time.NewTicker(500 * time.Millisecond)
	defer tick.Stop()
	for {
		b, _ := json.Marshal(d.status())
		if !bytes.Equal(b, last) {
			_ = conn.SetWriteDeadline(time.Now().Add(10 * time.Second))
			if err := enc.Encode(json.RawMessage(b)); err != nil {
				return
			}
			last = b
		}
		select {
		case <-tick.C:
		case <-ctx.Done():
			return
		}
	}
}

// httpHandler is MCP over Streamable HTTP, for clients with the token and
// not from a web page.
func (d *daemon) httpHandler() http.Handler {
	h := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return d.srv.mcp },
		&mcp.StreamableHTTPOptions{SessionTimeout: 30 * time.Minute})
	want := "Bearer " + d.disc.Token
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// A browser names the page's origin: no web page may drive the
		// debugger (DNS rebinding, cross-site requests).
		if r.Header.Get("Origin") != "" || r.Header.Get("Sec-Fetch-Site") != "" {
			http.Error(w, "requests from web pages are refused", http.StatusForbidden)
			return
		}
		if subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte(want)) != 1 {
			w.Header().Set("WWW-Authenticate", `Bearer realm="sigoc"`)
			http.Error(w, "missing or wrong bearer token: see sigoc daemon status", http.StatusUnauthorized)
			return
		}
		d.touch()
		h.ServeHTTP(w, r)
	})
}

func isLoopback(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// writePrivate writes v as JSON readable by the user only, replacing path
// atomically.
func writePrivate(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(data, '\n'), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// StopDaemon asks project's daemon to exit and waits for it to.
func StopDaemon(project, stateDir string) (*Discovery, error) {
	d, err := FindDaemon(project, stateDir)
	if err != nil {
		return nil, err
	}
	conn, err := DialDaemon(d, "stop")
	if err != nil {
		return d, err
	}
	conn.Close()
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(d.Socket); errors.Is(err, os.ErrNotExist) {
			return d, nil
		}
		time.Sleep(100 * time.Millisecond)
	}
	return d, errors.New("the daemon didn't exit within 30s")
}
