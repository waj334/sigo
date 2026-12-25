// Package forward implements a TCP GDB Remote Serial Protocol (RSP) listener
// and forwarder that either auto-spawns a local GDB server on an ephemeral
// port or attaches directly to an existing `--remote <host:port>` server.
package forward

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"sync"
	"time"

	"pkg.si-go.dev/sigo/debugger/rsp"
)

// SessionHandler bridges one GDB client RSP connection to an upstream GDB
// server RSP connection (for example, raw passthrough or SiGo goroutine
// middleware).
type SessionHandler interface {
	ServeSession(ctx context.Context, client, upstream *rsp.Conn) error
}

// PassthroughHandler forwards RSP packets and Ctrl-C interrupts transparently
// between client and upstream without inspecting target memory or symbols
// (`--no-goroutines` mode).
type PassthroughHandler struct{}

type connEvent struct {
	ev  rsp.Event
	err error
}

// ServeSession runs raw full-duplex RSP passthrough, tracking QStartNoAckMode
// across both legs.
func (PassthroughHandler) ServeSession(ctx context.Context, client, upstream *rsp.Conn) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	clientCh := make(chan connEvent, 4)
	upCh := make(chan connEvent, 4)

	go readLoop(ctx, client, clientCh)
	go readLoop(ctx, upstream, upCh)

	pendingNoAck := false
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()

		case cev := <-clientCh:
			if cev.err != nil {
				if errors.Is(cev.err, io.EOF) || errors.Is(cev.err, net.ErrClosed) {
					return nil
				}
				return cev.err
			}
			switch cev.ev.Kind {
			case rsp.EventInterrupt:
				if err := upstream.SendInterrupt(); err != nil {
					return err
				}
			case rsp.EventPacket:
				if string(cev.ev.Payload) == "QStartNoAckMode" {
					pendingNoAck = true
				}
				if err := upstream.SendPacket(cev.ev.Payload); err != nil {
					return err
				}
			}

		case uev := <-upCh:
			if uev.err != nil {
				if errors.Is(uev.err, io.EOF) || errors.Is(uev.err, net.ErrClosed) {
					return nil
				}
				return uev.err
			}
			switch uev.ev.Kind {
			case rsp.EventInterrupt:
				if err := client.SendInterrupt(); err != nil {
					return err
				}
			case rsp.EventPacket:
				if pendingNoAck {
					pendingNoAck = false
					if string(uev.ev.Payload) == "OK" {
						upstream.SetNoAck(true)
						if err := client.SendPacket(uev.ev.Payload); err != nil {
							return err
						}
						client.SetNoAck(true)
						continue
					}
				}
				if err := client.SendPacket(uev.ev.Payload); err != nil {
					return err
				}
			}
		}
	}
}

func readLoop(ctx context.Context, c *rsp.Conn, out chan<- connEvent) {
	for {
		ev, err := c.ReadEvent()
		select {
		case out <- connEvent{ev: ev, err: err}:
		case <-ctx.Done():
			return
		}
		if err != nil {
			return
		}
	}
}

// Config configures a forward.Server.
type Config struct {
	// ListenAddr is the TCP address for sigoc's user-facing RSP server
	// (e.g. "127.0.0.1:2331" or "127.0.0.1:0").
	ListenAddr string

	// RemoteAddr, when non-empty, instructs Server to dial an already-running
	// GDB server at host:port rather than invoking Spawner.
	RemoteAddr string

	// Spawner launches a managed local GDB server when RemoteAddr is empty.
	Spawner Spawner

	// RespawnOnDisconnect restarts Spawner when a subsequent GDB client connects
	// after a single-session child server exited on the previous disconnect.
	RespawnOnDisconnect bool

	// StartupTimeout bounds how long Start waits for the upstream GDB server
	// to accept TCP connections (default: 10s).
	StartupTimeout time.Duration

	// HandlerFactory returns a fresh SessionHandler for each connected GDB
	// client. If nil, PassthroughHandler is used.
	HandlerFactory func() SessionHandler

	// Logf optionally receives informational server lifecycle events (such as
	// client connect/disconnect in --server-only mode).
	Logf func(format string, args ...any)
}

// Server listens for GDB RSP clients on ListenAddr and bridges each session to
// either a managed ChildProcess or a RemoteAddr endpoint.
type Server struct {
	cfg      Config
	listener net.Listener

	mu       sync.Mutex
	child    ChildProcess
	warmConn net.Conn
	active   map[io.Closer]struct{}
	closed   bool
	// closeDone closes when the first Close has stopped the child: a
	// later Close waits for it, so the process doesn't exit first.
	closeDone chan struct{}
	// When the last client session ended.
	sessionEnded time.Time
}

// Start launches the managed child server (unless Config.RemoteAddr is set),
// verifies upstream TCP readiness, and binds the user-facing ListenAddr TCP
// listener.
func Start(ctx context.Context, cfg Config) (*Server, error) {
	if cfg.RemoteAddr == "" && cfg.Spawner == nil {
		return nil, errors.New("forward: either RemoteAddr or Spawner must be configured")
	}
	if cfg.ListenAddr == "" {
		cfg.ListenAddr = "127.0.0.1:3333"
	}
	if cfg.StartupTimeout <= 0 {
		cfg.StartupTimeout = 10 * time.Second
	}
	if cfg.HandlerFactory == nil {
		cfg.HandlerFactory = func() SessionHandler { return PassthroughHandler{} }
	}

	var child ChildProcess
	var warmConn net.Conn
	var err error

	if cfg.RemoteAddr != "" {
		dialer := net.Dialer{Timeout: minDuration(cfg.StartupTimeout, 5*time.Second)}
		warmConn, err = dialer.DialContext(ctx, "tcp", cfg.RemoteAddr)
		if err != nil {
			return nil, fmt.Errorf("connecting to remote GDB server %s: %w", cfg.RemoteAddr, err)
		}
	} else {
		child, err = cfg.Spawner.Start(ctx)
		if err != nil {
			return nil, err
		}
		warmConn, err = WaitAndDial(ctx, child, cfg.StartupTimeout)
		if err != nil {
			_ = child.Stop()
			return nil, err
		}
	}

	// GDB opens a connection with a '+' ack. OpenOCD waits a second for it and
	// then rejects the connection, while this one may sit idle until a client
	// arrives, so send it now; servers skip acks outside a packet.
	_, _ = warmConn.Write([]byte{'+'})

	ln, err := net.Listen("tcp", cfg.ListenAddr)
	if err != nil {
		if warmConn != nil {
			_ = warmConn.Close()
		}
		if child != nil {
			_ = child.Stop()
		}
		return nil, fmt.Errorf("listening on %s: %w", cfg.ListenAddr, err)
	}

	return &Server{
		cfg:      cfg,
		listener: ln,
		child:    child,
		warmConn: warmConn,
		active:   make(map[io.Closer]struct{}),
	}, nil
}

// ListenAddr returns the concrete bound TCP address (resolving port 0).
func (s *Server) ListenAddr() string {
	return s.listener.Addr().String()
}

// ClientConnectAddr returns a host:port suitable for a local GDB client to dial
// (mapping wildcard bind addresses like 0.0.0.0 or :: to 127.0.0.1).
func (s *Server) ClientConnectAddr() string {
	tcpAddr, ok := s.listener.Addr().(*net.TCPAddr)
	if !ok {
		return s.ListenAddr()
	}
	if tcpAddr.IP == nil || tcpAddr.IP.IsUnspecified() {
		return fmt.Sprintf("127.0.0.1:%d", tcpAddr.Port)
	}
	return tcpAddr.String()
}

// UpstreamAddr returns the remote or ephemeral child TCP address.
func (s *Server) UpstreamAddr() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cfg.RemoteAddr != "" {
		return s.cfg.RemoteAddr
	}
	if s.child != nil {
		return s.child.Addr()
	}
	return ""
}

// ChildLogs returns any diagnostic stdout/stderr captured from the local child
// GDB server.
func (s *Server) ChildLogs() string {
	s.mu.Lock()
	c := s.child
	s.mu.Unlock()
	if c == nil {
		return ""
	}
	return c.Logs()
}

// ChildDone is closed (after sending its exit error) when the local child
// GDB server exits; nil when there is none.
func (s *Server) ChildDone() <-chan error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.child == nil {
		return nil
	}
	return s.child.Done()
}

// Serve accepts incoming GDB client connections sequentially and bridges each
// session to the upstream server until ctx is cancelled or Close is called.
func (s *Server) Serve(ctx context.Context) error {
	go func() {
		<-ctx.Done()
		_ = s.Close()
	}()

	for {
		clientNetConn, err := s.listener.Accept()
		if err != nil {
			s.mu.Lock()
			closed := s.closed
			s.mu.Unlock()
			if closed || ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return nil
			}
			return err
		}

		if s.cfg.Logf != nil {
			s.cfg.Logf("GDB client connected from %s", clientNetConn.RemoteAddr())
		}

		if tcpConn, ok := clientNetConn.(*net.TCPConn); ok {
			_ = tcpConn.SetNoDelay(true)
		}

		upNetConn, err := s.acquireUpstream(ctx)
		if err != nil {
			_ = clientNetConn.Close()
			s.mu.Lock()
			closed := s.closed
			s.mu.Unlock()
			if closed || ctx.Err() != nil {
				return nil
			}
			if s.cfg.Logf != nil {
				s.cfg.Logf("Upstream connection failed: %v", err)
			}
			return err
		}
		if tcpConn, ok := upNetConn.(*net.TCPConn); ok {
			_ = tcpConn.SetNoDelay(true)
		}

		s.trackConn(clientNetConn, true)
		s.trackConn(upNetConn, true)

		handler := s.cfg.HandlerFactory()
		sessErr := handler.ServeSession(ctx, rsp.NewConn(clientNetConn), rsp.NewConn(upNetConn))

		s.trackConn(clientNetConn, false)
		s.trackConn(upNetConn, false)
		_ = clientNetConn.Close()
		_ = upNetConn.Close()
		s.mu.Lock()
		s.sessionEnded = time.Now()
		s.mu.Unlock()

		if s.cfg.Logf != nil {
			if sessErr != nil && ctx.Err() == nil {
				s.cfg.Logf("GDB client session ended: %v", sessErr)
			} else {
				s.cfg.Logf("GDB client disconnected")
			}
		}

		s.mu.Lock()
		closed := s.closed
		s.mu.Unlock()
		if closed || ctx.Err() != nil {
			return nil
		}
	}
}

// childExitSettle is how long a single-session server is given to exit
// after its session, before it is taken to be serving another.
const childExitSettle = 150 * time.Millisecond

func (s *Server) acquireUpstream(ctx context.Context) (net.Conn, error) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, net.ErrClosed
	}
	if s.warmConn != nil {
		c := s.warmConn
		s.warmConn = nil
		s.mu.Unlock()
		return c, nil
	}
	remoteAddr := s.cfg.RemoteAddr
	child := s.child
	sessionEnded := s.sessionEnded
	s.mu.Unlock()

	dialer := net.Dialer{Timeout: minDuration(s.cfg.StartupTimeout, 5*time.Second)}

	if remoteAddr != "" {
		return dialer.DialContext(ctx, "tcp", remoteAddr)
	}

	// A server that serves one session exits once it ends, but its
	// listening socket can still take a connection for a moment, which is
	// then dropped: right after a session, give the child that moment to
	// exit before connecting to it again.
	if child != nil && s.cfg.RespawnOnDisconnect && !sessionEnded.IsZero() {
		if wait := childExitSettle - time.Since(sessionEnded); wait > 0 {
			select {
			case <-child.Done():
			case <-time.After(wait):
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
	}

	// Check if existing child process is still running.
	if child != nil {
		select {
		case <-child.Done():
			child = nil
		default:
			if conn, err := dialer.DialContext(ctx, "tcp", child.Addr()); err == nil {
				return conn, nil
			}
			// Give single-run servers a brief moment to settle their exit state.
			select {
			case <-child.Done():
				child = nil
			case <-time.After(childExitSettle):
				if conn, err := dialer.DialContext(ctx, "tcp", child.Addr()); err == nil {
					return conn, nil
				}
			}
		}
	}

	if !s.cfg.RespawnOnDisconnect {
		logs := ""
		if s.child != nil {
			logs = s.child.Logs()
		}
		return nil, formatChildFailure(errors.New("upstream GDB server has exited"), logs)
	}

	// Respawn managed child server for the new session.
	newChild, err := s.cfg.Spawner.Start(ctx)
	if err != nil {
		return nil, err
	}
	conn, err := WaitAndDial(ctx, newChild, s.cfg.StartupTimeout)
	if err != nil {
		_ = newChild.Stop()
		return nil, err
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		_ = conn.Close()
		_ = newChild.Stop()
		return nil, net.ErrClosed
	}
	oldChild := s.child
	s.child = newChild
	s.mu.Unlock()

	if oldChild != nil {
		_ = oldChild.Stop()
	}
	return conn, nil
}

func (s *Server) trackConn(c io.Closer, add bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if add {
		s.active[c] = struct{}{}
	} else {
		delete(s.active, c)
	}
}

// Close stops accepting connections, closes any active RSP sockets, and
// terminates any locally spawned child GDB server cleanly.
func (s *Server) Close() error {
	s.mu.Lock()
	if s.closeDone == nil {
		s.closeDone = make(chan struct{})
	}
	done := s.closeDone
	if s.closed {
		s.mu.Unlock()
		<-done
		return nil
	}
	s.closed = true
	defer close(done)
	warm := s.warmConn
	s.warmConn = nil
	child := s.child
	conns := make([]io.Closer, 0, len(s.active))
	for c := range s.active {
		conns = append(conns, c)
	}
	s.active = map[io.Closer]struct{}{}
	sessionEnded := s.sessionEnded
	s.mu.Unlock()

	_ = s.listener.Close()
	if warm != nil {
		_ = warm.Close()
	}
	for _, c := range conns {
		_ = c.Close()
	}
	if child != nil {
		// Let the server act on GDB going away before stopping it: J-Link
		// resumes the target then, and stopped first, it leaves the target
		// halted.
		grace := time.Duration(0)
		if len(conns) > 0 || warm != nil {
			grace = childDisconnectGrace
		} else if !sessionEnded.IsZero() {
			grace = childDisconnectGrace - time.Since(sessionEnded)
		}
		if grace > 0 {
			select {
			case <-child.Done():
			case <-time.After(grace):
			}
		}
		return child.Stop()
	}
	return nil
}

// childDisconnectGrace is how long Close waits after closing the sockets
// before stopping a local server.
var childDisconnectGrace = 500 * time.Millisecond

func minDuration(a, b time.Duration) time.Duration {
	if a < b {
		return a
	}
	return b
}
