//go:build enable_tls

package tls

import (
	"io"
	"net"
	"os"
	"sync"
	"time"
	"unsafe"
)

// Conn represents a secured TLS client connection implementing net.Conn.
type Conn struct {
	conn       net.Conn
	config     *Config
	serverName string
	sessionKey string

	// ioMu serializes Mbed TLS ssl_context calls (Handshake, Read, Write, Close).
	ioMu sync.Mutex

	// stateMu guards lightweight metadata accessible without blocking on I/O.
	stateMu           sync.Mutex
	closed            bool
	handshakeComplete bool
	handshakeErr      error
	connState         ConnectionState

	compiled  *compiledConfig
	raw       unsafe.Pointer
	bioErr    error
	verifyErr error
	peerCerts [][]byte
}

// Client returns a new TLS client side connection using conn as the underlying
// transport. The config cannot be modified after calling Client; if config is
// nil, a default Config is used.
func Client(conn net.Conn, config *Config) *Conn {
	if config == nil {
		config = &Config{}
	}
	sessionKey := config.ServerName
	if conn != nil && conn.RemoteAddr() != nil {
		remote := conn.RemoteAddr().String()
		if sessionKey != "" {
			sessionKey = sessionKey + "@" + remote
		} else {
			sessionKey = remote
		}
	}
	return newClientConn(conn, config, config.ServerName, sessionKey)
}

func newClientConn(conn net.Conn, config *Config, serverName, sessionKey string) *Conn {
	return &Conn{
		conn:       conn,
		config:     config,
		serverName: serverName,
		sessionKey: sessionKey,
	}
}

func (c *Conn) isClosed() bool {
	c.stateMu.Lock()
	closed := c.closed
	c.stateMu.Unlock()
	return closed
}

func (c *Conn) isHandshakeComplete() bool {
	c.stateMu.Lock()
	done := c.handshakeComplete
	c.stateMu.Unlock()
	return done
}

// Handshake runs the client handshake protocol if it has not yet been run.
// Most uses of this package need not call Handshake explicitly: the first
// Read or Write will call it automatically.
func (c *Conn) Handshake() error {
	c.ioMu.Lock()
	defer c.ioMu.Unlock()

	if c.isClosed() {
		return ErrClosed
	}

	c.stateMu.Lock()
	if c.handshakeComplete {
		c.stateMu.Unlock()
		return nil
	}
	if c.handshakeErr != nil {
		err := c.handshakeErr
		c.stateMu.Unlock()
		return err
	}
	c.stateMu.Unlock()

	if c.conn == nil {
		err := ErrClosed
		c.setHandshakeErr(err)
		return err
	}

	// Fail closed with ErrNoEntropySource if SetEntropySource has not been set.
	if rc := sigoEnsureSeeded(); rc != sigoTLSOK {
		err := mapTLSError(rc, 0, 0, true)
		c.setHandshakeErr(err)
		return err
	}

	cc, err := c.config.acquireCompiled(c.serverName)
	if err != nil {
		c.setHandshakeErr(err)
		return err
	}
	c.compiled = cc

	raw := sigoConnNew(cc.raw, c.serverName, unsafe.Pointer(c))
	if raw == nil {
		c.compiled.release()
		c.compiled = nil
		err = mapTLSError(sigoTLSErrAlloc, 0, 0, true)
		c.setHandshakeErr(err)
		return err
	}
	c.raw = raw

	// Load cached session ticket/ID for resumption if available.
	if c.config.SessionCache != nil && c.sessionKey != "" {
		if cs, ok := c.config.SessionCache.Get(c.sessionKey); ok && cs != nil && len(cs.ticket) > 0 {
			_ = sigoSessionLoad(c.raw, cs.ticket)
		}
	}

	// Honor per-Config Time override for certificate date verification.
	var timeToken uint64
	if c.config.Time != nil {
		timeToken = pushTimeOverride(c.config.Time)
		defer popTimeOverride(timeToken)
	}

	c.bioErr = nil
	c.verifyErr = nil
	c.peerCerts = nil

	var rc int32
	for {
		rc = sigoHandshake(c.raw)
		if rc != sigoTLSErrWantRead && rc != sigoTLSErrWantWrite {
			break
		}
	}

	// Release transient DER copies accumulated during peer verification.
	c.peerCerts = nil

	if rc != sigoTLSOK {
		var herr error
		if c.verifyErr != nil {
			herr = c.verifyErr
		} else if (rc == sigoTLSErrTimeout || rc == sigoTLSErrIO) && c.bioErr != nil {
			herr = c.bioErr
		} else {
			herr = mapTLSError(rc, sigoLastError(c.raw), sigoVerifyResult(c.raw), true)
		}
		c.setHandshakeErr(herr)
		return herr
	}

	state := ConnectionState{
		Version:            sigoVersion(c.raw),
		HandshakeComplete:  true,
		CipherSuite:        sigoCipherSuite(c.raw),
		NegotiatedProtocol: sigoALPN(c.raw),
		ServerName:         c.serverName,
	}

	c.stateMu.Lock()
	c.handshakeComplete = true
	c.connState = state
	c.stateMu.Unlock()

	// Best-effort save session for TLS 1.2 resumption (TLS 1.3 tickets arrive
	// post-handshake and are captured during Read).
	c.saveSessionLocked()

	return nil
}

func (c *Conn) setHandshakeErr(err error) {
	c.stateMu.Lock()
	c.handshakeErr = err
	c.stateMu.Unlock()
}

func (c *Conn) saveSessionLocked() {
	if c.config == nil || c.config.SessionCache == nil || c.sessionKey == "" || c.raw == nil {
		return
	}
	if data, ok := sigoSessionSave(c.raw); ok && len(data) > 0 {
		c.config.SessionCache.Put(c.sessionKey, &ClientSessionState{ticket: data})
	}
}

// Read reads decrypted application data from the TLS connection.
//
// If a read deadline is exceeded, Read returns an error wrapping
// os.ErrDeadlineExceeded without corrupting the TLS session; callers may
// refresh the deadline via SetReadDeadline and continue reading.
func (c *Conn) Read(b []byte) (int, error) {
	if !c.isHandshakeComplete() {
		if err := c.Handshake(); err != nil {
			return 0, err
		}
	}

	if len(b) == 0 {
		if c.isClosed() {
			return 0, ErrClosed
		}
		return 0, nil
	}

	c.ioMu.Lock()
	defer c.ioMu.Unlock()

	if c.isClosed() || c.raw == nil {
		return 0, ErrClosed
	}

	for {
		c.bioErr = nil
		n, rc := sigoRead(c.raw, b)

		if sigoTakeNewSessionTicket(c.raw) {
			c.saveSessionLocked()
		}

		switch rc {
		case sigoTLSOK:
			return n, nil
		case sigoTLSErrWantRead, sigoTLSErrWantWrite:
			continue
		case sigoTLSEOF:
			return 0, io.EOF
		case sigoTLSErrTimeout:
			if c.bioErr != nil {
				return 0, c.bioErr
			}
			return 0, os.ErrDeadlineExceeded
		case sigoTLSErrIO:
			if c.bioErr != nil {
				return 0, c.bioErr
			}
			return 0, mapTLSError(rc, sigoLastError(c.raw), 0, false)
		default:
			return 0, mapTLSError(rc, sigoLastError(c.raw), 0, false)
		}
	}
}

// Write encrypts and writes data to the TLS connection, looping across TLS
// records until all bytes in b are written or an error occurs.
func (c *Conn) Write(b []byte) (int, error) {
	if !c.isHandshakeComplete() {
		if err := c.Handshake(); err != nil {
			return 0, err
		}
	}

	if len(b) == 0 {
		if c.isClosed() {
			return 0, ErrClosed
		}
		return 0, nil
	}

	c.ioMu.Lock()
	defer c.ioMu.Unlock()

	if c.isClosed() || c.raw == nil {
		return 0, ErrClosed
	}

	total := 0
	for total < len(b) {
		c.bioErr = nil
		n, rc := sigoWrite(c.raw, b[total:])

		switch rc {
		case sigoTLSOK:
			total += n
			if n == 0 {
				return total, io.ErrShortWrite
			}
		case sigoTLSErrWantRead, sigoTLSErrWantWrite:
			continue
		case sigoTLSErrTimeout:
			if c.bioErr != nil {
				return total, c.bioErr
			}
			return total, os.ErrDeadlineExceeded
		case sigoTLSErrIO:
			if c.bioErr != nil {
				return total, c.bioErr
			}
			return total, mapTLSError(rc, sigoLastError(c.raw), 0, false)
		default:
			return total, mapTLSError(rc, sigoLastError(c.raw), 0, false)
		}
	}

	return total, nil
}

// Close closes the TLS connection, sending a close_notify alert when idle,
// freeing native Mbed TLS resources deterministically, and closing the
// underlying net.Conn. Close is safe to call concurrently with a blocked Read
// or Write and is idempotent.
func (c *Conn) Close() error {
	c.stateMu.Lock()
	if c.closed {
		c.stateMu.Unlock()
		return nil
	}
	c.closed = true
	completed := c.handshakeComplete
	c.stateMu.Unlock()

	if c.ioMu.TryLock() {
		// No concurrent TLS operation in flight: send close_notify cleanly
		// before tearing down the underlying transport.
		if c.raw != nil && completed {
			_ = sigoCloseNotify(c.raw)
		}
		c.freeNativeLocked()
		c.ioMu.Unlock()

		if c.conn != nil {
			return c.conn.Close()
		}
		return nil
	}

	// Another goroutine is currently inside Read/Write/Handshake holding ioMu.
	// Close the underlying transport first to wake the blocked BIO callback so
	// it unwinds out of Mbed TLS, then acquire ioMu to free native state safely.
	var closeErr error
	if c.conn != nil {
		closeErr = c.conn.Close()
	}

	c.ioMu.Lock()
	c.freeNativeLocked()
	c.ioMu.Unlock()

	return closeErr
}

func (c *Conn) freeNativeLocked() {
	if c.raw != nil {
		sigoConnFree(c.raw)
		c.raw = nil
	}
	if c.compiled != nil {
		c.compiled.release()
		c.compiled = nil
	}
	c.peerCerts = nil
}

// LocalAddr returns the local network address of the underlying connection.
func (c *Conn) LocalAddr() net.Addr {
	if c.conn == nil {
		return nil
	}
	return c.conn.LocalAddr()
}

// RemoteAddr returns the remote network address of the underlying connection.
func (c *Conn) RemoteAddr() net.Addr {
	if c.conn == nil {
		return nil
	}
	return c.conn.RemoteAddr()
}

// SetDeadline sets the read and write deadlines associated with the connection.
func (c *Conn) SetDeadline(t time.Time) error {
	if c.conn == nil {
		return ErrClosed
	}
	return c.conn.SetDeadline(t)
}

// SetReadDeadline sets the read deadline on the underlying connection.
// A blocked Read wakes immediately when the deadline expires or is shortened.
func (c *Conn) SetReadDeadline(t time.Time) error {
	if c.conn == nil {
		return ErrClosed
	}
	return c.conn.SetReadDeadline(t)
}

// SetWriteDeadline sets the write deadline on the underlying connection.
func (c *Conn) SetWriteDeadline(t time.Time) error {
	if c.conn == nil {
		return ErrClosed
	}
	return c.conn.SetWriteDeadline(t)
}

// ConnectionState returns basic TLS details about the connection.
func (c *Conn) ConnectionState() ConnectionState {
	c.stateMu.Lock()
	state := c.connState
	c.stateMu.Unlock()
	return state
}
