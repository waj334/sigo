package tls

import (
	"net"
	"sync"
	"time"
)

type stringAddr struct {
	network string
	addr    string
}

func (a stringAddr) Network() string { return a.network }
func (a stringAddr) String() string  { return a.addr }

// Conn represents a secured TLS client connection implementing net.Conn and
// backed by an opaque uint32 backend handle.
type Conn struct {
	h          uint32
	initErr    error
	rawConn    net.Conn
	remoteAddr net.Addr

	stateMu sync.Mutex
	closed  bool

	deadlineMu    sync.Mutex
	readDeadline  time.Time
	writeDeadline time.Time
}

// Client returns a new TLS client connection using conn as the underlying
// transport.
func Client(conn net.Conn, config *Config) *Conn {
	if config == nil {
		config = &Config{}
	}
	h, err := implClient(conn, config)
	var raddr net.Addr
	if conn != nil {
		raddr = conn.RemoteAddr()
	}
	return &Conn{
		h:          h,
		initErr:    err,
		rawConn:    conn,
		remoteAddr: raddr,
	}
}

func (c *Conn) isClosed() bool {
	c.stateMu.Lock()
	closed := c.closed
	c.stateMu.Unlock()
	return closed
}

func (c *Conn) getReadDeadline() time.Time {
	c.deadlineMu.Lock()
	d := c.readDeadline
	c.deadlineMu.Unlock()
	return d
}

func (c *Conn) getWriteDeadline() time.Time {
	c.deadlineMu.Lock()
	d := c.writeDeadline
	c.deadlineMu.Unlock()
	return d
}

func (c *Conn) handshakeDeadline() time.Time {
	c.deadlineMu.Lock()
	rd := c.readDeadline
	wd := c.writeDeadline
	c.deadlineMu.Unlock()
	if rd.IsZero() {
		return wd
	}
	if wd.IsZero() || rd.Before(wd) {
		return rd
	}
	return wd
}

// Handshake runs the client handshake protocol if it has not yet completed.
func (c *Conn) Handshake() error {
	if c.initErr != nil {
		return c.initErr
	}
	if c.isClosed() {
		return ErrClosed
	}
	return implHandshake(c.h, c.handshakeDeadline())
}

// Read reads decrypted application data from the TLS connection.
func (c *Conn) Read(b []byte) (int, error) {
	if c.initErr != nil {
		return 0, c.initErr
	}
	if c.isClosed() {
		return 0, ErrClosed
	}
	return implRead(c.h, b, c.getReadDeadline())
}

// Write encrypts and writes application data to the TLS connection.
func (c *Conn) Write(b []byte) (int, error) {
	if c.initErr != nil {
		return 0, c.initErr
	}
	if c.isClosed() {
		return 0, ErrClosed
	}
	return implWrite(c.h, b, c.getWriteDeadline())
}

// Close closes the TLS connection and releases its backend handle.
func (c *Conn) Close() error {
	if c.initErr != nil {
		c.stateMu.Lock()
		already := c.closed
		c.closed = true
		c.stateMu.Unlock()
		if already {
			return nil
		}
		if c.rawConn != nil {
			_ = c.rawConn.Close()
		}
		return c.initErr
	}

	c.stateMu.Lock()
	if c.closed {
		c.stateMu.Unlock()
		return nil
	}
	c.closed = true
	h := c.h
	c.stateMu.Unlock()

	return implClose(h)
}

// LocalAddr returns the local network address if known.
func (c *Conn) LocalAddr() net.Addr {
	if c.rawConn != nil {
		return c.rawConn.LocalAddr()
	}
	return nil
}

// RemoteAddr returns the remote network address if known.
func (c *Conn) RemoteAddr() net.Addr {
	if c.rawConn != nil {
		return c.rawConn.RemoteAddr()
	}
	return c.remoteAddr
}

// SetDeadline sets the read and write deadlines associated with the connection.
func (c *Conn) SetDeadline(t time.Time) error {
	if c.initErr != nil {
		return c.initErr
	}
	if c.isClosed() {
		return ErrClosed
	}
	c.deadlineMu.Lock()
	c.readDeadline = t
	c.writeDeadline = t
	c.deadlineMu.Unlock()
	if c.rawConn != nil {
		return c.rawConn.SetDeadline(t)
	}
	return nil
}

// SetReadDeadline sets the read deadline on the connection.
func (c *Conn) SetReadDeadline(t time.Time) error {
	if c.initErr != nil {
		return c.initErr
	}
	if c.isClosed() {
		return ErrClosed
	}
	c.deadlineMu.Lock()
	c.readDeadline = t
	c.deadlineMu.Unlock()
	if c.rawConn != nil {
		return c.rawConn.SetReadDeadline(t)
	}
	return nil
}

// SetWriteDeadline sets the write deadline on the connection.
func (c *Conn) SetWriteDeadline(t time.Time) error {
	if c.initErr != nil {
		return c.initErr
	}
	if c.isClosed() {
		return ErrClosed
	}
	c.deadlineMu.Lock()
	c.writeDeadline = t
	c.deadlineMu.Unlock()
	if c.rawConn != nil {
		return c.rawConn.SetWriteDeadline(t)
	}
	return nil
}

// ConnectionState returns basic TLS details about the connection.
func (c *Conn) ConnectionState() ConnectionState {
	if c.initErr != nil {
		return ConnectionState{}
	}
	return implState(c.h)
}
