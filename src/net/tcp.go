package net

import (
	"sync"
	"time"
)

// TCPConn is an implementation of the Conn interface for TCP network
// connections backed by an opaque uint32 stack handle.
type TCPConn struct {
	h          uint32
	localAddr  TCPAddr
	remoteAddr TCPAddr

	stateMu sync.Mutex
	closed  bool
	closeCh chan struct{}

	readMu  sync.Mutex
	readErr error // latched terminal read error (io.EOF or transport error)

	// Deadlines and change-notification channels. Updating or clearing a
	// deadline closes the current channel and replaces it so any blocked
	// Read or Write wakes immediately and re-evaluates the new deadline.
	deadlineMu      sync.Mutex
	readDeadline    time.Time
	writeDeadline   time.Time
	readDeadlineCh  chan struct{}
	writeDeadlineCh chan struct{}
}

func newTCPConn(h uint32, local, remote TCPAddr) *TCPConn {
	return &TCPConn{
		h:               h,
		localAddr:       local,
		remoteAddr:      remote,
		closeCh:         make(chan struct{}),
		readDeadlineCh:  make(chan struct{}),
		writeDeadlineCh: make(chan struct{}),
	}
}

func (conn *TCPConn) isClosed() bool {
	conn.stateMu.Lock()
	closed := conn.closed
	conn.stateMu.Unlock()
	return closed
}

func (conn *TCPConn) readDeadlineState() (time.Time, <-chan struct{}) {
	conn.deadlineMu.Lock()
	d := conn.readDeadline
	ch := conn.readDeadlineCh
	if ch == nil {
		ch = make(chan struct{})
		conn.readDeadlineCh = ch
	}
	conn.deadlineMu.Unlock()
	return d, ch
}

func (conn *TCPConn) writeDeadlineState() (time.Time, <-chan struct{}) {
	conn.deadlineMu.Lock()
	d := conn.writeDeadline
	ch := conn.writeDeadlineCh
	if ch == nil {
		ch = make(chan struct{})
		conn.writeDeadlineCh = ch
	}
	conn.deadlineMu.Unlock()
	return d, ch
}

func (conn *TCPConn) Read(b []byte) (int, error) {
	if conn.isClosed() {
		return 0, ErrClosed
	}

	conn.readMu.Lock()
	defer conn.readMu.Unlock()

	for {
		if conn.isClosed() {
			return 0, ErrClosed
		}

		deadline, deadlineCh := conn.readDeadlineState()
		if !deadline.IsZero() && time.Until(deadline) <= 0 {
			return 0, errDeadlineExceeded
		}

		if conn.readErr != nil {
			return 0, conn.readErr
		}

		if len(b) == 0 {
			return 0, nil
		}

		waitCh := NotifySnapshot()
		n, err := stackTCPRead(conn.h, b, deadline)
		if n > 0 {
			if err != nil && err != errWouldBlock && !isTimeoutErr(err) {
				conn.readErr = err
			}
			return n, nil
		}

		if err == errWouldBlock {
			if conn.isClosed() {
				return 0, ErrClosed
			}
			stackWake()
			werr := Wait(waitCh, conn.closeCh, deadline, deadlineCh)
			if werr == ErrClosed {
				return 0, ErrClosed
			}
			if werr == errDeadlineExceeded {
				d, _ := conn.readDeadlineState()
				if !d.IsZero() && time.Until(d) <= 0 {
					return 0, errDeadlineExceeded
				}
			}
			continue
		}

		if conn.isClosed() {
			return 0, ErrClosed
		}
		if err != nil && !isTimeoutErr(err) {
			conn.readErr = err
		}
		return 0, err
	}
}

func (conn *TCPConn) Write(b []byte) (int, error) {
	if conn.isClosed() {
		return 0, ErrClosed
	}

	if len(b) == 0 {
		deadline, _ := conn.writeDeadlineState()
		if !deadline.IsZero() && time.Until(deadline) <= 0 {
			return 0, errDeadlineExceeded
		}
		return 0, nil
	}

	written := 0
	for written < len(b) {
		if conn.isClosed() {
			return written, ErrClosed
		}

		deadline, deadlineCh := conn.writeDeadlineState()
		if !deadline.IsZero() && time.Until(deadline) <= 0 {
			return written, errDeadlineExceeded
		}

		waitCh := NotifySnapshot()
		n, err := stackTCPWrite(conn.h, b[written:], deadline)
		if n > 0 {
			written += n
		}
		if written >= len(b) && (err == nil || err == errWouldBlock) {
			return written, nil
		}

		if err == errWouldBlock || (err == nil && n == 0) {
			if conn.isClosed() {
				return written, ErrClosed
			}
			stackWake()
			werr := Wait(waitCh, conn.closeCh, deadline, deadlineCh)
			if werr == ErrClosed {
				return written, ErrClosed
			}
			if werr == errDeadlineExceeded {
				d, _ := conn.writeDeadlineState()
				if !d.IsZero() && time.Until(d) <= 0 {
					return written, errDeadlineExceeded
				}
			}
			continue
		}

		if err != nil {
			if conn.isClosed() {
				return written, ErrClosed
			}
			return written, err
		}
	}
	return written, nil
}

func (conn *TCPConn) Close() error {
	conn.stateMu.Lock()
	if conn.closed {
		conn.stateMu.Unlock()
		return nil
	}
	conn.closed = true
	if conn.closeCh != nil {
		close(conn.closeCh)
	}
	h := conn.h
	conn.stateMu.Unlock()

	err := stackTCPClose(h)
	notify()
	stackWake()
	return err
}

func (conn *TCPConn) LocalAddr() Addr {
	return &conn.localAddr
}

func (conn *TCPConn) RemoteAddr() Addr {
	return &conn.remoteAddr
}

func (conn *TCPConn) SetDeadline(t time.Time) error {
	conn.deadlineMu.Lock()
	conn.readDeadline = t
	conn.writeDeadline = t
	if conn.readDeadlineCh != nil {
		close(conn.readDeadlineCh)
	}
	conn.readDeadlineCh = make(chan struct{})
	if conn.writeDeadlineCh != nil {
		close(conn.writeDeadlineCh)
	}
	conn.writeDeadlineCh = make(chan struct{})
	conn.deadlineMu.Unlock()
	return nil
}

func (conn *TCPConn) SetReadDeadline(t time.Time) error {
	conn.deadlineMu.Lock()
	conn.readDeadline = t
	if conn.readDeadlineCh != nil {
		close(conn.readDeadlineCh)
	}
	conn.readDeadlineCh = make(chan struct{})
	conn.deadlineMu.Unlock()
	return nil
}

func (conn *TCPConn) SetWriteDeadline(t time.Time) error {
	conn.deadlineMu.Lock()
	conn.writeDeadline = t
	if conn.writeDeadlineCh != nil {
		close(conn.writeDeadlineCh)
	}
	conn.writeDeadlineCh = make(chan struct{})
	conn.deadlineMu.Unlock()
	return nil
}

// TCPListener is a TCP network listener backed by an opaque uint32 stack handle.
type TCPListener struct {
	h         uint32
	localAddr TCPAddr

	stateMu sync.Mutex
	closed  bool
	closeCh chan struct{}

	deadlineMu sync.Mutex
	deadline   time.Time
	deadlineCh chan struct{}
}

func newTCPListener(h uint32, local TCPAddr) *TCPListener {
	return &TCPListener{
		h:          h,
		localAddr:  local,
		closeCh:    make(chan struct{}),
		deadlineCh: make(chan struct{}),
	}
}

func (l *TCPListener) isClosed() bool {
	l.stateMu.Lock()
	closed := l.closed
	l.stateMu.Unlock()
	return closed
}

func (l *TCPListener) deadlineState() (time.Time, <-chan struct{}) {
	l.deadlineMu.Lock()
	d := l.deadline
	ch := l.deadlineCh
	if ch == nil {
		ch = make(chan struct{})
		l.deadlineCh = ch
	}
	l.deadlineMu.Unlock()
	return d, ch
}

// AcceptTCP accepts the next incoming call and returns the new connection.
func (l *TCPListener) AcceptTCP() (*TCPConn, error) {
	for {
		if l.isClosed() {
			return nil, ErrClosed
		}

		deadline, deadlineCh := l.deadlineState()
		if !deadline.IsZero() && time.Until(deadline) <= 0 {
			return nil, errDeadlineExceeded
		}

		waitCh := NotifySnapshot()
		ch, local, remote, err := stackTCPAccept(l.h, deadline)
		if err == nil {
			if local == (TCPAddr{}) {
				local = l.localAddr
			}
			return newTCPConn(ch, local, remote), nil
		}

		if err == errWouldBlock {
			if l.isClosed() {
				return nil, ErrClosed
			}
			stackWake()
			werr := Wait(waitCh, l.closeCh, deadline, deadlineCh)
			if werr == ErrClosed {
				return nil, ErrClosed
			}
			if werr == errDeadlineExceeded {
				d, _ := l.deadlineState()
				if !d.IsZero() && time.Until(d) <= 0 {
					return nil, errDeadlineExceeded
				}
			}
			continue
		}

		if l.isClosed() {
			return nil, ErrClosed
		}
		return nil, err
	}
}

// Accept implements the Listener interface.
func (l *TCPListener) Accept() (Conn, error) {
	c, err := l.AcceptTCP()
	if err != nil {
		return nil, err
	}
	return c, nil
}

// Close stops listening on the TCP address.
func (l *TCPListener) Close() error {
	l.stateMu.Lock()
	if l.closed {
		l.stateMu.Unlock()
		return nil
	}
	l.closed = true
	if l.closeCh != nil {
		close(l.closeCh)
	}
	h := l.h
	l.stateMu.Unlock()

	err := stackTCPClose(h)
	notify()
	stackWake()
	return err
}

// Addr returns the listener's network address, a *TCPAddr.
func (l *TCPListener) Addr() Addr {
	return &l.localAddr
}

// SetDeadline sets the deadline associated with the listener. A zero time
// value disables the deadline.
func (l *TCPListener) SetDeadline(t time.Time) error {
	l.deadlineMu.Lock()
	l.deadline = t
	if l.deadlineCh != nil {
		close(l.deadlineCh)
	}
	l.deadlineCh = make(chan struct{})
	l.deadlineMu.Unlock()
	return nil
}
