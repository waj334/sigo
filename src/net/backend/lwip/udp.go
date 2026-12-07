package lwip

import (
	"errors"
	"net"
	"nonstandard"
	"sync"
	"time"
	"unsafe"
)

const (
	maxUDPConns = 16
	maxUDPQueue = 16
)

type udpDatagram struct {
	from net.UDPAddr
	data []byte
}

type lwipUDPConn struct {
	mu        sync.Mutex
	inUse     bool
	closed    bool
	gen       uint16
	connected bool
	remote    net.UDPAddr
	pcb       *udpControlBlock
	rxQueue   []udpDatagram
}

var (
	udpTableMu sync.Mutex
	udpConns   [maxUDPConns]lwipUDPConn
)

func allocUDPSlot() (int, uint16, *lwipUDPConn, error) {
	udpTableMu.Lock()
	defer udpTableMu.Unlock()
	for i := 0; i < maxUDPConns; i++ {
		c := &udpConns[i]
		c.mu.Lock()
		if !c.inUse {
			c.gen = (c.gen + 1) & 0x7FFF
			if c.gen == 0 {
				c.gen = 1
			}
			c.inUse = true
			c.closed = false
			c.connected = false
			c.remote = net.UDPAddr{}
			c.pcb = nil
			c.rxQueue = c.rxQueue[:0]
			gen := c.gen
			c.mu.Unlock()
			return i, gen, c, nil
		}
		c.mu.Unlock()
	}
	return -1, 0, nil, errors.New("lwip: UDP connection table full")
}

func lookupUDPSlot(h uint32) (*lwipUDPConn, uint16, bool) {
	idx, gen, ok := unpackHandle(h)
	if !ok || idx < 0 || idx >= maxUDPConns {
		return nil, 0, false
	}
	return &udpConns[idx], gen, true
}

// UDPOpen allocates an lwIP UDP PCB, optionally binds it to laddr, and
// optionally connects it to raddr.
func UDPOpen(raddr, laddr *net.UDPAddr) (uint32, net.UDPAddr, error) {
	ensureInit()
	idx, gen, slot, err := allocUDPSlot()
	if err != nil {
		return 0, net.UDPAddr{}, err
	}

	var local net.UDPAddr
	var openErr error
	queueOperation(func() {
		pcb := newUDPControlBlock()
		if pcb == nil {
			openErr = errors.New("lwip: failed to allocate UDP PCB")
			return
		}

		if laddr != nil || raddr == nil {
			var lip [4]byte
			var lport uint16
			if laddr != nil {
				lip = laddr.IP
				lport = uint16(laddr.Port)
			}
			addr := newIP4Addr(lip[0], lip[1], lip[2], lip[3])
			if berr := pcb.Bind(&addr, lport); berr != nil {
				pcb.Remove()
				openErr = errors.New("lwip: UDP bind failed: " + berr.Error())
				return
			}
		}

		pcb.Recv(nonstandard.PointerOf(udpRecvCallback), unsafe.Pointer(slot))

		if raddr != nil {
			rip := newIP4Addr(raddr.IP[0], raddr.IP[1], raddr.IP[2], raddr.IP[3])
			if cerr := pcb.Connect(&rip, uint16(raddr.Port)); cerr != nil {
				pcb.Recv(nil, nil)
				pcb.Remove()
				openErr = errors.New("lwip: UDP connect failed: " + cerr.Error())
				return
			}
		}

		local.IP = pcb.LocalIP4()
		local.Port = pcb.LocalPort()

		slot.mu.Lock()
		slot.pcb = pcb
		if raddr != nil {
			slot.connected = true
			slot.remote = *raddr
		}
		slot.mu.Unlock()
	})

	if openErr != nil {
		slot.mu.Lock()
		slot.inUse = false
		slot.closed = true
		slot.mu.Unlock()
		return 0, net.UDPAddr{}, openErr
	}

	return packHandle(idx, gen), local, nil
}

// UDPReadFrom pops one received UDP datagram into b or returns net.ErrWouldBlock.
func UDPReadFrom(h uint32, b []byte, deadline time.Time) (int, net.UDPAddr, error) {
	_ = deadline
	slot, gen, ok := lookupUDPSlot(h)
	if !ok {
		return 0, net.UDPAddr{}, net.ErrClosed
	}

	slot.mu.Lock()
	defer slot.mu.Unlock()

	if !slot.inUse || slot.gen != gen || slot.closed {
		return 0, net.UDPAddr{}, net.ErrClosed
	}
	if len(slot.rxQueue) == 0 {
		return 0, net.UDPAddr{}, net.ErrWouldBlock
	}

	pkt := slot.rxQueue[0]
	slot.rxQueue[0] = udpDatagram{}
	slot.rxQueue = slot.rxQueue[1:]
	n := copy(b, pkt.data)
	return n, pkt.from, nil
}

// UDPWriteTo transmits b as a UDP datagram to the destination address.
func UDPWriteTo(h uint32, b []byte, to *net.UDPAddr, deadline time.Time) (int, error) {
	_ = deadline
	if to == nil {
		return 0, errors.New("lwip: nil UDP destination")
	}
	slot, gen, ok := lookupUDPSlot(h)
	if !ok {
		return 0, net.ErrClosed
	}

	var werr error
	queueOperation(func() {
		slot.mu.Lock()
		if !slot.inUse || slot.gen != gen || slot.closed || slot.pcb == nil {
			slot.mu.Unlock()
			werr = net.ErrClosed
			return
		}
		pcb := slot.pcb
		connected := slot.connected
		remote := slot.remote
		slot.mu.Unlock()

		if connected && *to == remote {
			werr = pcb.Send(b)
		} else {
			rip := newIP4Addr(to.IP[0], to.IP[1], to.IP[2], to.IP[3])
			werr = pcb.Sendto(b, &rip, uint16(to.Port))
		}
	})

	if werr != nil {
		return 0, werr
	}
	return len(b), nil
}

// UDPClose removes the lwIP UDP PCB and frees its slot.
func UDPClose(h uint32) error {
	slot, gen, ok := lookupUDPSlot(h)
	if !ok {
		return net.ErrClosed
	}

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
		slot.mu.Unlock()

		if pcb != nil {
			pcb.Recv(nil, nil)
			pcb.Remove()
		}
	})

	net.Notify()
	return nil
}

//go:export udpRecvCallback udp_recv_callback
func udpRecvCallback(arg unsafe.Pointer, pcb *udpControlBlock, pbuf *packetBuffer, addr *ipAddr, port uint16) {
	_ = pcb
	if pbuf == nil {
		return
	}
	if arg == nil {
		pbuf.Free()
		return
	}

	length := pbuf.TotalLen()
	buf := make([]byte, length)
	if length > 0 {
		pbuf.CopyPartial(unsafe.Pointer(&buf[0]), length, 0)
	}
	from := net.UDPAddr{
		IP:   ipAddrGetV4(addr),
		Port: int(port),
	}
	pbuf.Free()

	slot := (*lwipUDPConn)(arg)
	slot.mu.Lock()
	if slot.inUse && !slot.closed && len(slot.rxQueue) < maxUDPQueue {
		slot.rxQueue = append(slot.rxQueue, udpDatagram{from: from, data: buf})
	}
	slot.mu.Unlock()
	net.Notify()
}
