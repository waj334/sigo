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

const (
	maxTCPConns       = 16 // Includes listeners and children awaiting Accept.
	maxTCPAcceptQueue = 4
	maxTCPRecvQueue   = 8
)

// All socket state and raw lwIP calls belong to the core polling goroutine.
// Fixed rings retain pbuf ownership instead of allocating Go receive buffers.
type lwipTCPConn struct {
	inUse                   bool
	gen                     uint16
	pcb                     *tcpControlBlock
	listener                bool
	local, remote           net.TCPAddr
	connectDone             chan error // Created only for outbound dials, then reused.
	acceptQueue             [maxTCPAcceptQueue]uint32
	acceptHead, acceptCount int
	queued                  bool
	parent                  uint32
	rxQueue                 [maxTCPRecvQueue]*packetBuffer
	rxHead, rxCount         int
	rxOffset                uint16
	rxErr                   error
}

var (
	tcpConns        [maxTCPConns]lwipTCPConn
	errTCPTableFull = errors.New("lwip: TCP socket table full")
	errTCPPCB       = errors.New("lwip: failed to allocate TCP PCB")
	errTCPAddress   = errors.New("lwip: invalid TCP address")
)

type tcpOperationKind uint8

const (
	tcpOpListen tcpOperationKind = iota
	tcpOpAccept
	tcpOpRead
	tcpOpWrite
	tcpOpClose
	tcpOpDial
	tcpOpDialFinish
)

type tcpOperation struct {
	kind          tcpOperationKind
	handle        uint32
	local, remote net.TCPAddr
	data          []byte
	n             int
	err           error
	connected     chan error
	ip            ipAddr // Scratch address for synchronous C calls on the core.
}

var (
	tcpOperationMu   sync.Mutex
	tcpRequest       tcpOperation
	tcpOperationDone chan struct{}
)

// Reuse one request and completion channel. Raw lwIP calls must serialize on
// the core anyway; this avoids a captured closure and fresh channel per call.
func runTCPOperation(request tcpOperation) tcpOperation {
	EnsureStartPoll()
	tcpOperationMu.Lock()
	tcpRequest = request
	opChan <- operation{tcp: &tcpRequest, done: tcpOperationDone}
	<-tcpOperationDone
	result := tcpRequest
	tcpRequest = tcpOperation{} // Do not retain the caller's buffers.
	tcpOperationMu.Unlock()
	return result
}

func packHandle(slot int, gen uint16) uint32 {
	// Bit 31 belongs to net/backend/mux.
	return uint32(gen&0x7fff)<<16 | uint32(slot&0xffff)
}

func unpackHandle(h uint32) (slot int, gen uint16, ok bool) {
	if h > net.MaxStackHandle {
		return 0, 0, false
	}
	return int(h & 0xffff), uint16(h >> 16 & 0x7fff), true
}

func allocTCPSlot() (uint32, *lwipTCPConn, error) {
	for i := range tcpConns {
		slot := &tcpConns[i]
		if !slot.inUse {
			gen := (slot.gen + 1) & 0x7fff
			if gen == 0 {
				gen = 1
			}
			done := slot.connectDone
			*slot = lwipTCPConn{inUse: true, gen: gen, connectDone: done}
			return packHandle(i, gen), slot, nil
		}
	}
	return 0, nil, errTCPTableFull
}

func lookupTCPSlot(h uint32) *lwipTCPConn {
	idx, gen, ok := unpackHandle(h)
	if !ok || idx >= len(tcpConns) {
		return nil
	}
	slot := &tcpConns[idx]
	if !slot.inUse || slot.gen != gen {
		return nil
	}
	return slot
}

func validTCPAddress(addr net.TCPAddr) bool { return addr.Port >= 0 && addr.Port <= 65535 }

// TCPListen binds an IPv4 listener. A nil address binds all interfaces and
// port zero selects a free port. Each listener queues at most four completed
// connections; listeners and children share the 16-slot socket table.
func TCPListen(laddr *net.TCPAddr) (uint32, net.TCPAddr, error) {
	var local net.TCPAddr
	if laddr != nil {
		local = *laddr
	}
	if !validTCPAddress(local) {
		return 0, net.TCPAddr{}, errTCPAddress
	}
	op := runTCPOperation(tcpOperation{kind: tcpOpListen, local: local})
	if op.err != nil {
		return 0, net.TCPAddr{}, op.err
	}
	return op.handle, op.local, nil
}

// TCPAccept removes one completed connection without blocking. The net package
// waits for Notify and implements deadlines when ErrWouldBlock is returned.
func TCPAccept(h uint32, deadline time.Time) (uint32, net.TCPAddr, net.TCPAddr, error) {
	_ = deadline
	op := runTCPOperation(tcpOperation{kind: tcpOpAccept, handle: h})
	if op.err != nil {
		return 0, net.TCPAddr{}, net.TCPAddr{}, op.err
	}
	return op.handle, op.local, op.remote, nil
}

// TCPRead copies from retained pbufs. Receive-window space is returned only as
// the application consumes data, providing bounded receive backpressure.
func TCPRead(h uint32, b []byte, deadline time.Time) (int, error) {
	_ = deadline
	op := runTCPOperation(tcpOperation{kind: tcpOpRead, handle: h, data: b})
	return op.n, op.err
}

// TCPWrite queues as much as fits in lwIP's send buffer without blocking.
func TCPWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	_ = deadline
	op := runTCPOperation(tcpOperation{kind: tcpOpWrite, handle: h, data: b})
	return op.n, op.err
}

// TCPClose closes a socket. A listener aborts only children still awaiting
// Accept; already accepted connections remain independent of the listener.
func TCPClose(h uint32) error {
	return runTCPOperation(tcpOperation{kind: tcpOpClose, handle: h}).err
}

// TCPDial initiates a TCP handshake to raddr through lwIP.
func TCPDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	if raddr == nil || !validTCPAddress(*raddr) || raddr.Port == 0 {
		return 0, net.TCPAddr{}, errTCPAddress
	}
	if !deadline.IsZero() && time.Until(deadline) <= 0 {
		return 0, net.TCPAddr{}, net.ErrDeadlineExceeded
	}
	request := tcpOperation{kind: tcpOpDial, remote: *raddr}
	if laddr != nil {
		request.local = *laddr
	}
	if !validTCPAddress(request.local) {
		return 0, net.TCPAddr{}, errTCPAddress
	}
	op := runTCPOperation(request)
	if op.err != nil {
		return 0, net.TCPAddr{}, op.err
	}
	var err error
	if deadline.IsZero() {
		err = <-op.connected
	} else {
		timer := time.NewTimer(time.Until(deadline))
		select {
		case err = <-op.connected:
		case <-timer.C:
			err = net.ErrDeadlineExceeded
		}
		timer.Stop()
	}
	if err != nil {
		TCPClose(op.handle)
		return 0, net.TCPAddr{}, err
	}
	op = runTCPOperation(tcpOperation{kind: tcpOpDialFinish, handle: op.handle})
	if op.err != nil {
		TCPClose(op.handle)
		return 0, net.TCPAddr{}, op.err
	}
	return op.handle, op.local, nil
}

func executeTCPOperation(op *tcpOperation) {
	if op.kind == tcpOpListen || op.kind == tcpOpDial {
		openTCPSocket(op)
		return
	}
	slot := lookupTCPSlot(op.handle)
	if slot == nil {
		op.err = net.ErrClosed
		return
	}
	switch op.kind {
	case tcpOpClose:
		op.err = closeTCPSlot(slot, false)
		net.Notify()
	case tcpOpAccept:
		if !slot.listener {
			op.err = net.ErrClosed
			return
		}
		if slot.acceptCount == 0 {
			op.err = net.ErrWouldBlock
			return
		}
		h := slot.acceptQueue[slot.acceptHead]
		slot.acceptQueue[slot.acceptHead] = 0
		slot.acceptHead = (slot.acceptHead + 1) % maxTCPAcceptQueue
		slot.acceptCount--
		child := lookupTCPSlot(h)
		child.queued, child.parent = false, 0
		if child.pcb != nil {
			child.pcb.BacklogAccepted()
		}
		op.handle, op.local, op.remote = h, child.local, child.remote
	case tcpOpRead:
		if slot.listener {
			op.err = net.ErrClosed
			return
		}
		readTCP(slot, op)
	case tcpOpWrite:
		if slot.listener {
			op.err = net.ErrClosed
			return
		}
		writeTCP(slot, op)
	case tcpOpDialFinish:
		if slot.pcb == nil {
			op.err = slot.rxErr
			if op.err == nil {
				op.err = net.ErrClosed
			}
			return
		}
		op.local = net.TCPAddr{IP: slot.pcb.LocalIP4(), Port: slot.pcb.LocalPort()}
	}
}

func openTCPSocket(op *tcpOperation) {
	h, slot, err := allocTCPSlot()
	if err != nil {
		op.err = err
		return
	}
	op.handle = h
	pcb := tcpNew()
	if pcb == nil {
		slot.inUse = false
		op.err = errTCPPCB
		return
	}
	op.ip = newIP4Addr(op.local.IP[0], op.local.IP[1], op.local.IP[2], op.local.IP[3])
	if err := pcb.Bind(&op.ip, uint16(op.local.Port)); err != nil {
		pcb.Abort()
		slot.inUse = false
		op.err = err
		return
	}
	if op.kind == tcpOpListen {
		listener, err := pcb.Listen(maxTCPAcceptQueue)
		if listener == nil {
			pcb.Abort()
			slot.inUse = false
			op.err = err
			if op.err == nil {
				op.err = errTCPPCB
			}
			return
		}
		slot.listener, slot.pcb = true, listener
		slot.local = net.TCPAddr{IP: listener.LocalIP4(), Port: listener.LocalPort()}
		listener.Arg(unsafe.Pointer(slot))
		listener.SetAccept(nonstandard.PointerOf(tcpAccepted))
		op.local = slot.local
		return
	}
	if slot.connectDone == nil {
		slot.connectDone = make(chan error, 1)
	}
	select {
	case <-slot.connectDone:
	default:
	}
	op.connected = slot.connectDone
	slot.pcb, slot.remote = pcb, op.remote
	installTCPCallbacks(slot)
	pcb.SetErr(nonstandard.PointerOf(tcpDialErr))
	op.ip = newIP4Addr(op.remote.IP[0], op.remote.IP[1], op.remote.IP[2], op.remote.IP[3])
	if err := pcb.Connect(&op.ip, uint16(op.remote.Port), nonstandard.PointerOf(tcpConnected)); err != nil {
		closeTCPSlot(slot, true)
		op.err = err
	}
}

func installTCPCallbacks(slot *lwipTCPConn) {
	pcb := slot.pcb
	pcb.Arg(unsafe.Pointer(slot))
	pcb.SetRecv(nonstandard.PointerOf(tcpRecv))
	pcb.SetSent(nonstandard.PointerOf(tcpSent))
	pcb.SetErr(nonstandard.PointerOf(tcpConnErr))
}

func releaseTCPReceive(slot *lwipTCPConn) {
	for slot.rxCount > 0 {
		p := slot.rxQueue[slot.rxHead]
		slot.rxQueue[slot.rxHead] = nil
		slot.rxHead = (slot.rxHead + 1) % maxTCPRecvQueue
		slot.rxCount--
		p.Free()
	}
	slot.rxOffset = 0
}

func closeTCPSlot(slot *lwipTCPConn, abort bool) error {
	if slot.queued {
		unlinkPendingTCP(slot)
	}
	pcb := slot.pcb
	slot.pcb = nil
	if slot.listener {
		for slot.acceptCount > 0 {
			h := slot.acceptQueue[slot.acceptHead]
			slot.acceptQueue[slot.acceptHead] = 0
			slot.acceptHead = (slot.acceptHead + 1) % maxTCPAcceptQueue
			slot.acceptCount--
			if child := lookupTCPSlot(h); child != nil {
				child.queued = false
				closeTCPSlot(child, true)
			}
		}
	}
	slot.inUse = false
	releaseTCPReceive(slot)
	if pcb == nil {
		return nil
	}
	pcb.Arg(nil)
	if slot.listener {
		// Listen PCBs are smaller: never call recv/sent/err/abort on them.
		pcb.SetAccept(nil)
		return pcb.Close()
	}
	pcb.SetRecv(nil)
	pcb.SetSent(nil)
	pcb.SetErr(nil)
	if abort {
		pcb.Abort()
		return nil
	}
	if err := pcb.Close(); err != nil {
		pcb.Abort()
		return err
	}
	return nil
}

func readTCP(slot *lwipTCPConn, op *tcpOperation) {
	if len(op.data) == 0 {
		return
	}
	for op.n < len(op.data) && slot.rxCount > 0 {
		p := slot.rxQueue[slot.rxHead]
		remaining := int(p.TotalLen() - slot.rxOffset)
		length := len(op.data) - op.n
		if length > remaining {
			length = remaining
		}
		n := p.CopyPartial(unsafe.Pointer(&op.data[op.n]), uint16(length), slot.rxOffset)
		if n == 0 {
			op.err = errBuf
			return
		}
		op.n += int(n)
		slot.rxOffset += n
		if slot.rxOffset == p.TotalLen() {
			slot.rxQueue[slot.rxHead] = nil
			slot.rxHead = (slot.rxHead + 1) % maxTCPRecvQueue
			slot.rxCount--
			slot.rxOffset = 0
			p.Free()
		}
		if slot.pcb != nil {
			slot.pcb.Recved(n)
		}
	}
	if op.n > 0 {
		return
	}
	op.err = slot.rxErr
	if op.err == nil {
		op.err = net.ErrWouldBlock
	}
}

func writeTCP(slot *lwipTCPConn, op *tcpOperation) {
	pcb := slot.pcb
	if pcb == nil {
		op.err = slot.rxErr
		if op.err == nil || op.err == io.EOF {
			op.err = net.ErrClosed
		}
		return
	}
	if len(op.data) == 0 {
		return
	}
	chunk := op.data
	if n := int(pcb.SndBuf()); len(chunk) > n {
		chunk = chunk[:n]
	}
	if len(chunk) == 0 {
		op.err = net.ErrWouldBlock
	} else if err := pcb.Write(chunk, tcpWriteFlagCopy); err != nil {
		op.err = err
		if err == errMem {
			op.err = net.ErrWouldBlock
		}
	} else {
		op.n = len(chunk)
	}
	if err := pcb.Output(); err != errOk && err != errMem {
		op.err = err
	}
}

//go:export tcpAccepted tcp_accept_callback
func tcpAccepted(arg unsafe.Pointer, pcb *tcpControlBlock, err lwipError) lwipError {
	if pcb == nil {
		return errValue
	}
	if err != errOk || arg == nil {
		pcb.Arg(nil)
		pcb.Abort()
		return errConnectionAborted
	}
	listener := (*lwipTCPConn)(arg)
	if !listener.inUse || !listener.listener || listener.acceptCount == maxTCPAcceptQueue {
		pcb.Arg(nil)
		pcb.Abort()
		return errConnectionAborted
	}
	h, child, allocErr := allocTCPSlot()
	if allocErr != nil {
		pcb.Arg(nil)
		pcb.Abort()
		return errConnectionAborted
	}
	child.pcb, child.queued = pcb, true
	for i := range tcpConns {
		if &tcpConns[i] == listener {
			child.parent = packHandle(i, listener.gen)
			break
		}
	}
	child.local = net.TCPAddr{IP: pcb.LocalIP4(), Port: pcb.LocalPort()}
	child.remote = net.TCPAddr{IP: pcb.RemoteIP4(), Port: pcb.RemotePort()}
	installTCPCallbacks(child)
	pcb.BacklogDelayed()
	tail := (listener.acceptHead + listener.acceptCount) % maxTCPAcceptQueue
	listener.acceptQueue[tail] = h
	listener.acceptCount++
	net.Notify()
	return errOk
}

//go:export tcpConnected tcp_connected_callback
func tcpConnected(arg unsafe.Pointer, pcb *tcpControlBlock, err lwipError) lwipError {
	if arg == nil {
		return errOk
	}
	slot := (*lwipTCPConn)(arg)
	pcb.SetErr(nonstandard.PointerOf(tcpConnErr))
	select {
	case slot.connectDone <- unwrapLwipError(err):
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
	slot.pcb, slot.rxErr = nil, err
	select {
	case slot.connectDone <- err:
	default:
	}
}

func unlinkPendingTCP(slot *lwipTCPConn) {
	if parent := lookupTCPSlot(slot.parent); parent != nil {
		// Remove the child before its socket slot can be recycled.
		for i := 0; i < parent.acceptCount; i++ {
			idx := (parent.acceptHead + i) % maxTCPAcceptQueue
			if lookupTCPSlot(parent.acceptQueue[idx]) == slot {
				for j := i; j+1 < parent.acceptCount; j++ {
					parent.acceptQueue[(parent.acceptHead+j)%maxTCPAcceptQueue] = parent.acceptQueue[(parent.acceptHead+j+1)%maxTCPAcceptQueue]
				}
				parent.acceptQueue[(parent.acceptHead+parent.acceptCount-1)%maxTCPAcceptQueue] = 0
				parent.acceptCount--
				break
			}
		}
	}
	slot.queued, slot.parent = false, 0
}

//go:export tcpConnErr tcp_conn_err_callback
func tcpConnErr(arg unsafe.Pointer, err lwipError) {
	if arg == nil {
		return
	}
	slot := (*lwipTCPConn)(arg)
	slot.pcb = nil // lwIP freed the PCB before invoking errf.
	if slot.rxErr == nil || slot.rxErr == io.EOF {
		slot.rxErr = err
	}
	if slot.queued {
		unlinkPendingTCP(slot)
		slot.queued, slot.inUse = false, false
		releaseTCPReceive(slot)
	}
	net.Notify()
}

//go:export tcpRecv tcp_recv_callback
func tcpRecv(arg unsafe.Pointer, pcb *tcpControlBlock, pbuf *packetBuffer, err lwipError) lwipError {
	if arg == nil {
		if pbuf != nil {
			pbuf.Free()
		}
		return errOk
	}
	slot := (*lwipTCPConn)(arg)
	if pbuf == nil {
		if slot.rxErr == nil {
			slot.rxErr = io.EOF
		}
		net.Notify()
		return errOk
	}
	if !slot.inUse || slot.listener || pbuf.TotalLen() == 0 {
		pbuf.Free()
		return errOk
	}
	if slot.rxCount == maxTCPRecvQueue {
		// ERR_MEM leaves ownership with lwIP, which retries refused_data.
		return errMem
	}
	slot.rxQueue[(slot.rxHead+slot.rxCount)%maxTCPRecvQueue] = pbuf
	slot.rxCount++
	net.Notify()
	return errOk
}

//go:export tcpSent tcp_sent_callback
func tcpSent(arg unsafe.Pointer, pcb *tcpControlBlock, length uint16) lwipError {
	if arg != nil {
		net.Notify()
	}
	return errOk
}
