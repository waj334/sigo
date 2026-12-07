package net

import (
	"errors"
	"sync"
	"time"
)

// UDPConn is an implementation of the Conn and PacketConn interfaces for UDP
// network connections backed by an opaque uint32 stack handle.
type UDPConn struct {
	h          uint32
	localAddr  UDPAddr
	remoteAddr UDPAddr
	hasRemote  bool

	stateMu sync.Mutex
	closed  bool
	closeCh chan struct{}

	deadlineMu      sync.Mutex
	readDeadline    time.Time
	writeDeadline   time.Time
	readDeadlineCh  chan struct{}
	writeDeadlineCh chan struct{}
}

func newUDPConn(h uint32, local UDPAddr, remote *UDPAddr) *UDPConn {
	c := &UDPConn{
		h:               h,
		localAddr:       local,
		closeCh:         make(chan struct{}),
		readDeadlineCh:  make(chan struct{}),
		writeDeadlineCh: make(chan struct{}),
	}
	if remote != nil {
		c.remoteAddr = *remote
		c.hasRemote = true
	}
	return c
}

func (conn *UDPConn) isClosed() bool {
	conn.stateMu.Lock()
	closed := conn.closed
	conn.stateMu.Unlock()
	return closed
}

func (conn *UDPConn) readDeadlineState() (time.Time, <-chan struct{}) {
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

func (conn *UDPConn) writeDeadlineState() (time.Time, <-chan struct{}) {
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

// ReadFromUDP acts like ReadFrom but returns a *UDPAddr.
func (conn *UDPConn) ReadFromUDP(b []byte) (int, *UDPAddr, error) {
	for {
		if conn.isClosed() {
			return 0, nil, ErrClosed
		}

		deadline, deadlineCh := conn.readDeadlineState()
		if !deadline.IsZero() && time.Until(deadline) <= 0 {
			return 0, nil, errDeadlineExceeded
		}

		waitCh := NotifySnapshot()
		n, from, err := stackUDPReadFrom(conn.h, b, deadline)
		if err == nil {
			if conn.hasRemote && from == (UDPAddr{}) {
				from = conn.remoteAddr
			}
			addrCopy := from
			return n, &addrCopy, nil
		}

		if err == errWouldBlock {
			if conn.isClosed() {
				return 0, nil, ErrClosed
			}
			stackWake()
			werr := Wait(waitCh, conn.closeCh, deadline, deadlineCh)
			if werr == ErrClosed {
				return 0, nil, ErrClosed
			}
			if werr == errDeadlineExceeded {
				d, _ := conn.readDeadlineState()
				if !d.IsZero() && time.Until(d) <= 0 {
					return 0, nil, errDeadlineExceeded
				}
			}
			continue
		}

		if conn.isClosed() {
			return 0, nil, ErrClosed
		}
		return 0, nil, err
	}
}

// ReadFrom implements the PacketConn interface.
func (conn *UDPConn) ReadFrom(b []byte) (int, Addr, error) {
	n, addr, err := conn.ReadFromUDP(b)
	if err != nil {
		return 0, nil, err
	}
	return n, addr, nil
}

// Read implements the Conn Read method.
func (conn *UDPConn) Read(b []byte) (int, error) {
	n, _, err := conn.ReadFromUDP(b)
	return n, err
}

// WriteToUDP acts like WriteTo but takes a *UDPAddr.
func (conn *UDPConn) WriteToUDP(b []byte, addr *UDPAddr) (int, error) {
	if addr == nil {
		if !conn.hasRemote {
			return 0, errors.New("net: missing destination UDP address")
		}
		addr = &conn.remoteAddr
	}

	for {
		if conn.isClosed() {
			return 0, ErrClosed
		}

		deadline, deadlineCh := conn.writeDeadlineState()
		if !deadline.IsZero() && time.Until(deadline) <= 0 {
			return 0, errDeadlineExceeded
		}

		waitCh := NotifySnapshot()
		n, err := stackUDPWriteTo(conn.h, b, addr, deadline)
		if err == nil {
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
				d, _ := conn.writeDeadlineState()
				if !d.IsZero() && time.Until(d) <= 0 {
					return 0, errDeadlineExceeded
				}
			}
			continue
		}

		if conn.isClosed() {
			return 0, ErrClosed
		}
		return n, err
	}
}

// WriteTo implements the PacketConn interface.
func (conn *UDPConn) WriteTo(b []byte, addr Addr) (int, error) {
	uaddr, ok := addr.(*UDPAddr)
	if !ok || uaddr == nil {
		return 0, errors.New("net: invalid UDP destination address")
	}
	return conn.WriteToUDP(b, uaddr)
}

// Write implements the Conn Write method for connected UDP sockets.
func (conn *UDPConn) Write(b []byte) (int, error) {
	if !conn.hasRemote {
		return 0, errors.New("net: write on unconnected UDP connection")
	}
	return conn.WriteToUDP(b, &conn.remoteAddr)
}

func (conn *UDPConn) Close() error {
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

	err := stackUDPClose(h)
	notify()
	stackWake()
	return err
}

func (conn *UDPConn) LocalAddr() Addr {
	return &conn.localAddr
}

func (conn *UDPConn) RemoteAddr() Addr {
	if !conn.hasRemote {
		return nil
	}
	return &conn.remoteAddr
}

func (conn *UDPConn) SetDeadline(t time.Time) error {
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

func (conn *UDPConn) SetReadDeadline(t time.Time) error {
	conn.deadlineMu.Lock()
	conn.readDeadline = t
	if conn.readDeadlineCh != nil {
		close(conn.readDeadlineCh)
	}
	conn.readDeadlineCh = make(chan struct{})
	conn.deadlineMu.Unlock()
	return nil
}

func (conn *UDPConn) SetWriteDeadline(t time.Time) error {
	conn.deadlineMu.Lock()
	conn.writeDeadline = t
	if conn.writeDeadlineCh != nil {
		close(conn.writeDeadlineCh)
	}
	conn.writeDeadlineCh = make(chan struct{})
	conn.deadlineMu.Unlock()
	return nil
}
