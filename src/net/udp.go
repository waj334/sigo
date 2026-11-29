package net

import "C"
import (
	"sync"
	"time"
	"unsafe"
)

type UDPConn struct {
	// pcb points at lwIP's real udp_pcb. Same reasoning as TCPConn.pcb:
	// the pcb is owned by lwIP and a Go-side value copy would diverge.
	pcb        *udpControlBlock
	rxBuf      chan []byte
	rxErr      chan error
	readErr    error
	closed     bool
	localAddr  *UDPAddr
	remoteAddr *UDPAddr

	// Deadlines and change-notification channels, matching TCPConn.
	deadlineMu      sync.Mutex
	readDeadline    time.Time
	writeDeadline   time.Time
	readDeadlineCh  chan struct{}
	writeDeadlineCh chan struct{}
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

func (conn *UDPConn) Read(b []byte) (n int, err error) {
	for {
		deadline, deadlineCh := conn.readDeadlineState()
		var rem time.Duration
		if !deadline.IsZero() {
			rem = time.Until(deadline)
			if rem <= 0 {
				return 0, errDeadlineExceeded
			}
		}

		if conn.readErr != nil {
			return 0, conn.readErr
		}

		// Deliver any already-queued datagram before blocking or reporting
		// a pending error. Each Read consumes one datagram.
		select {
		case data := <-conn.rxBuf:
			return copy(b, data), nil
		default:
		}

		var ticker *time.Ticker
		var timerC <-chan time.Time
		if !deadline.IsZero() {
			ticker = time.NewTicker(rem)
			timerC = ticker.C
		}

		select {
		case data := <-conn.rxBuf:
			if ticker != nil {
				ticker.Stop()
			}
			return copy(b, data), nil
		case err := <-conn.rxErr:
			if ticker != nil {
				ticker.Stop()
			}
			conn.readErr = err
			return 0, err
		case <-timerC:
			ticker.Stop()
			// Re-check in case the deadline was extended or cleared concurrently.
			d, _ := conn.readDeadlineState()
			if !d.IsZero() && time.Until(d) <= 0 {
				return 0, errDeadlineExceeded
			}
		case <-deadlineCh:
			if ticker != nil {
				ticker.Stop()
			}
		}
	}
}

func (conn *UDPConn) Write(b []byte) (n int, err error) {
	deadline, _ := conn.writeDeadlineState()
	if !deadline.IsZero() && time.Until(deadline) <= 0 {
		return 0, errDeadlineExceeded
	}

	queueOperation(func() {
		if conn.closed || conn.pcb == nil {
			err = ErrClosed
			return
		}
		err = conn.pcb.Send(b)
		if err == nil {
			n = len(b)
		}
	})
	return
}

func (conn *UDPConn) Close() error {
	queueOperation(func() {
		if conn.pcb == nil {
			conn.closed = true
			return
		}
		conn.pcb.Recv(nil, nil)
		conn.pcb.Remove()
		conn.pcb = nil
		conn.closed = true
	})

	// Wake any reader parked waiting for a datagram.
	select {
	case conn.rxErr <- ErrClosed:
	default:
	}

	return nil
}

func (conn *UDPConn) LocalAddr() Addr {
	if conn.localAddr != nil {
		return conn.localAddr
	}
	return nil
}

func (conn *UDPConn) RemoteAddr() Addr {
	if conn.remoteAddr != nil {
		return conn.remoteAddr
	}
	return nil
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

//go:export udpRecvCallback udp_recv_callback
func udpRecvCallback(arg unsafe.Pointer, pcb *udpControlBlock, pbuf *packetBuffer, addr *ipAddr, port uint16) {
	conn := (*UDPConn)(arg)
	if pbuf == nil {
		return
	}

	length := pbuf.TotalLen()
	buf := make([]byte, length)
	if length > 0 {
		pbuf.CopyPartial(unsafe.Pointer(&buf[0]), length, 0)
	}
	pbuf.Free()

	// Never block the Poll goroutine; UDP is unreliable, so drop if the
	// receiver queue is full.
	select {
	case conn.rxBuf <- buf:
	default:
	}
}
