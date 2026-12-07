package lwip

import (
	"errors"
	"io"
	"net"
	"nonstandard"
	"sync"
	"time"
	"unsafe"
)

const maxTCPConns = 16

type lwipTCPConn struct {
	mu          sync.Mutex
	inUse       bool
	closed      bool
	gen         uint16
	pcb         *tcpControlBlock
	connectDone chan error
	rxQueue     [][]byte
	pending     []byte
	rxErr       error
}

var (
	tcpTableMu sync.Mutex
	tcpConns   [maxTCPConns]lwipTCPConn
)

func packHandle(slot int, gen uint16) uint32 {
	// Keep bit 31 clear (< 1 << 31) so net/backend/mux can use the top bit.
	return (uint32(gen&0x7FFF) << 16) | uint32(slot&0xFFFF)
}

func unpackHandle(h uint32) (slot int, gen uint16, ok bool) {
	if h > net.MaxStackHandle {
		return 0, 0, false
	}
	return int(h & 0xFFFF), uint16((h >> 16) & 0x7FFF), true
}

func allocTCPSlot() (int, uint16, *lwipTCPConn, error) {
	tcpTableMu.Lock()
	defer tcpTableMu.Unlock()
	for i := 0; i < maxTCPConns; i++ {
		c := &tcpConns[i]
		c.mu.Lock()
		if !c.inUse {
			c.gen = (c.gen + 1) & 0x7FFF
			if c.gen == 0 {
				c.gen = 1
			}
			c.inUse = true
			c.closed = false
			c.pcb = nil
			c.rxQueue = c.rxQueue[:0]
			c.pending = nil
			c.rxErr = nil
			if c.connectDone == nil {
				c.connectDone = make(chan error, 1)
			} else {
				select {
				case <-c.connectDone:
				default:
				}
			}
			gen := c.gen
			c.mu.Unlock()
			return i, gen, c, nil
		}
		c.mu.Unlock()
	}
	return -1, 0, nil, errors.New("lwip: TCP connection table full")
}

func lookupTCPSlot(h uint32) (*lwipTCPConn, uint16, bool) {
	idx, gen, ok := unpackHandle(h)
	if !ok || idx < 0 || idx >= maxTCPConns {
		return nil, 0, false
	}
	return &tcpConns[idx], gen, true
}

// TCPDial initiates a TCP handshake to raddr through lwIP.
func TCPDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	ensureInit()
	if raddr == nil {
		return 0, net.TCPAddr{}, errors.New("lwip: nil remote TCP address")
	}
	if !deadline.IsZero() && time.Until(deadline) <= 0 {
		return 0, net.TCPAddr{}, net.ErrDeadlineExceeded
	}

	idx, gen, slot, err := allocTCPSlot()
	if err != nil {
		return 0, net.TCPAddr{}, err
	}

	var issueErr error
	queueOperation(func() {
		pcb := tcpNew()
		if pcb == nil {
			issueErr = errors.New("lwip: failed to allocate TCP PCB")
			return
		}

		if laddr != nil {
			addr := newIP4Addr(laddr.IP[0], laddr.IP[1], laddr.IP[2], laddr.IP[3])
			if berr := pcb.Bind(&addr, uint16(laddr.Port)); berr != nil {
				pcb.Abort()
				issueErr = errors.New("lwip: bind failed: " + berr.Error())
				return
			}
		}

		slot.mu.Lock()
		slot.pcb = pcb
		slot.mu.Unlock()

		pcb.Arg(unsafe.Pointer(slot))
		pcb.SetRecv(nonstandard.PointerOf(tcpRecv))
		pcb.SetSent(nonstandard.PointerOf(tcpSent))
		pcb.SetErr(nonstandard.PointerOf(tcpDialErr))

		rip := newIP4Addr(raddr.IP[0], raddr.IP[1], raddr.IP[2], raddr.IP[3])
		if cerr := pcb.Connect(&rip, uint16(raddr.Port), nonstandard.PointerOf(tcpConnected)); cerr != nil {
			pcb.Abort()
			slot.mu.Lock()
			slot.pcb = nil
			slot.inUse = false
			slot.closed = true
			slot.mu.Unlock()
			issueErr = errors.New("lwip: connect failed: " + cerr.Error())
			return
		}
	})

	if issueErr != nil {
		slot.mu.Lock()
		slot.inUse = false
		slot.closed = true
		slot.mu.Unlock()
		return 0, net.TCPAddr{}, issueErr
	}

	if !deadline.IsZero() {
		rem := time.Until(deadline)
		if rem <= 0 {
			abortDialSlot(slot)
			return 0, net.TCPAddr{}, net.ErrDeadlineExceeded
		}
		timer := time.NewTimer(rem)
		select {
		case cerr := <-slot.connectDone:
			timer.Stop()
			if cerr != nil {
				freeDialSlot(slot)
				return 0, net.TCPAddr{}, cerr
			}
		case <-timer.C:
			abortDialSlot(slot)
			return 0, net.TCPAddr{}, net.ErrDeadlineExceeded
		}
	} else {
		if cerr := <-slot.connectDone; cerr != nil {
			freeDialSlot(slot)
			return 0, net.TCPAddr{}, cerr
		}
	}

	var local net.TCPAddr
	queueOperation(func() {
		slot.mu.Lock()
		if slot.pcb != nil {
			slot.pcb.SetErr(nonstandard.PointerOf(tcpConnErr))
			local.IP = slot.pcb.LocalIP4()
			local.Port = slot.pcb.LocalPort()
		}
		slot.mu.Unlock()
	})

	return packHandle(idx, gen), local, nil
}

func freeDialSlot(slot *lwipTCPConn) {
	queueOperation(func() {
		slot.mu.Lock()
		if slot.pcb != nil {
			slot.pcb.Arg(nil)
			slot.pcb.Abort()
			slot.pcb = nil
		}
		slot.inUse = false
		slot.closed = true
		slot.mu.Unlock()
	})
}

func abortDialSlot(slot *lwipTCPConn) {
	freeDialSlot(slot)
}

// TCPListen is not yet implemented for lwIP.
func TCPListen(laddr *net.TCPAddr) (uint32, net.TCPAddr, error) {
	_ = laddr
	return 0, net.TCPAddr{}, net.ErrUnsupported
}

// TCPAccept is not yet implemented for lwIP.
func TCPAccept(lh uint32, deadline time.Time) (uint32, net.TCPAddr, net.TCPAddr, error) {
	_, _ = lh, deadline
	return 0, net.TCPAddr{}, net.TCPAddr{}, net.ErrUnsupported
}

// TCPRead copies buffered TCP stream bytes into b without blocking. When no
// bytes are currently queued and no terminal error has arrived, it returns
// net.ErrWouldBlock.
func TCPRead(h uint32, b []byte, deadline time.Time) (int, error) {
	_ = deadline
	slot, gen, ok := lookupTCPSlot(h)
	if !ok {
		return 0, net.ErrClosed
	}

	slot.mu.Lock()
	defer slot.mu.Unlock()

	if !slot.inUse || slot.gen != gen || slot.closed {
		return 0, net.ErrClosed
	}

	if len(slot.pending) > 0 {
		n := copy(b, slot.pending)
		slot.pending = slot.pending[n:]
		return n, nil
	}

	if len(slot.rxQueue) > 0 {
		data := slot.rxQueue[0]
		slot.rxQueue[0] = nil
		slot.rxQueue = slot.rxQueue[1:]
		n := copy(b, data)
		if n < len(data) {
			slot.pending = data[n:]
		}
		return n, nil
	}

	if slot.rxErr != nil {
		return 0, slot.rxErr
	}

	return 0, net.ErrWouldBlock
}

// TCPWrite queues as many bytes from b as fit in lwIP's send buffer without
// blocking. If the send buffer is full, it returns (0, net.ErrWouldBlock).
func TCPWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	_ = deadline
	slot, gen, ok := lookupTCPSlot(h)
	if !ok {
		return 0, net.ErrClosed
	}

	var wrote int
	var werr error
	queueOperation(func() {
		slot.mu.Lock()
		if !slot.inUse || slot.gen != gen || slot.closed {
			slot.mu.Unlock()
			werr = net.ErrClosed
			return
		}
		pcb := slot.pcb
		rxErr := slot.rxErr
		slot.mu.Unlock()

		if pcb == nil {
			if rxErr != nil && rxErr != io.EOF {
				werr = rxErr
			} else {
				werr = net.ErrClosed
			}
			return
		}

		chunk := b
		if sndbuf := int(pcb.SndBuf()); len(chunk) > sndbuf {
			chunk = chunk[:sndbuf]
		}
		if len(chunk) == 0 {
			if e := pcb.Output(); e != errOk && e != errMem {
				werr = e
				return
			}
			werr = net.ErrWouldBlock
			return
		}

		if err := pcb.Write(chunk, tcpWriteFlagCopy); err != nil {
			if le, ok := err.(lwipError); ok && le == errMem {
				if e := pcb.Output(); e != errOk && e != errMem {
					werr = e
					return
				}
				werr = net.ErrWouldBlock
				return
			}
			werr = err
			return
		}
		wrote = len(chunk)

		if e := pcb.Output(); e != errOk && e != errMem {
			werr = e
		}
	})

	return wrote, werr
}

// TCPClose closes the lwIP TCP PCB and releases its slot.
func TCPClose(h uint32) error {
	slot, gen, ok := lookupTCPSlot(h)
	if !ok {
		return net.ErrClosed
	}

	var err error
	queueOperation(func() {
		slot.mu.Lock()
		if !slot.inUse || slot.gen != gen {
			slot.mu.Unlock()
			return
		}
		pcb := slot.pcb
		slot.pcb = nil
		slot.closed = true
		slot.inUse = false
		slot.rxQueue = nil
		slot.pending = nil
		slot.mu.Unlock()

		if pcb != nil {
			pcb.Arg(nil)
			pcb.SetRecv(nil)
			pcb.SetSent(nil)
			pcb.SetErr(nil)
			err = pcb.Close()
			if err != nil {
				pcb.Abort()
			}
		}
	})

	net.Notify()
	return err
}

//go:export tcpConnected tcp_connected_callback
func tcpConnected(arg unsafe.Pointer, pcb *tcpControlBlock, err lwipError) lwipError {
	_ = pcb
	if arg == nil {
		return errOk
	}
	slot := (*lwipTCPConn)(arg)
	var cerr error
	if err != errOk {
		cerr = errors.New("lwip: connect callback error: " + err.Error())
	}
	select {
	case slot.connectDone <- cerr:
	default:
	}
	return errOk
}

//go:export tcpDialErr tcp_dial_err_callback
func tcpDialErr(arg unsafe.Pointer, err lwipError) {
	if arg == nil {
		return
	}
	slot := (*lwipTCPConn)(arg)
	slot.mu.Lock()
	slot.pcb = nil
	slot.mu.Unlock()
	select {
	case slot.connectDone <- errors.New("lwip: connection error: " + err.Error()):
	default:
	}
}

//go:export tcpConnErr tcp_conn_err_callback
func tcpConnErr(arg unsafe.Pointer, err lwipError) {
	if arg == nil {
		return
	}
	slot := (*lwipTCPConn)(arg)
	slot.mu.Lock()
	slot.pcb = nil
	if slot.rxErr == nil {
		slot.rxErr = errors.New("lwip: connection error: " + err.Error())
	}
	slot.mu.Unlock()
	net.Notify()
}

//go:export tcpRecv tcp_recv_callback
func tcpRecv(arg unsafe.Pointer, pcb *tcpControlBlock, pbuf *packetBuffer, err lwipError) lwipError {
	_ = err
	if arg == nil {
		if pbuf != nil {
			pbuf.Free()
		}
		return errOk
	}
	slot := (*lwipTCPConn)(arg)
	if pbuf == nil {
		slot.mu.Lock()
		if slot.rxErr == nil {
			slot.rxErr = io.EOF
		}
		slot.mu.Unlock()
		net.Notify()
		return errOk
	}

	length := pbuf.TotalLen()
	buf := make([]byte, length)
	if length > 0 {
		pbuf.CopyPartial(unsafe.Pointer(&buf[0]), length, 0)
	}
	pbuf.Free()
	pcb.Recved(length)

	if length > 0 {
		slot.mu.Lock()
		if slot.inUse && !slot.closed {
			slot.rxQueue = append(slot.rxQueue, buf)
		}
		slot.mu.Unlock()
		net.Notify()
	}
	return errOk
}

//go:export tcpSent tcp_sent_callback
func tcpSent(arg unsafe.Pointer, pcb *tcpControlBlock, length uint16) lwipError {
	_, _ = pcb, length
	if arg != nil {
		net.Notify()
	}
	return errOk
}
