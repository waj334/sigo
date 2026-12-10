package lwip

import (
	"bytes"
	"io"
	"net"
	"net/backend/lwip/testdata/loopback"
	"runtime"
	"testing"
	"time"
	"unsafe"
)

// Synthetic accepted PCBs exercise the raw callbacks and ownership rules with
// the real lwIP pools, without a physical NIC. The loopback integration test
// covers handshakes; hardware echo tests cover net/backend/lwip/bind entry points.
func incomingTCP(t *testing.T, listener uint32) uint32 {
	t.Helper()
	var handle uint32
	var callbackErr lwipError
	queueOperation(func() {
		parent := lookupTCPSlot(listener)
		pcb := tcpNew()
		if parent == nil || pcb == nil {
			callbackErr = errMem
			return
		}
		callbackErr = tcpAccepted(unsafe.Pointer(parent), pcb, errOk)
		if callbackErr == errOk {
			handle = parent.acceptQueue[(parent.acceptHead+parent.acceptCount-1)%maxTCPAcceptQueue]
		}
	})
	if callbackErr != errOk {
		t.Fatalf("incoming callback: %v", callbackErr)
	}
	return handle
}

func TestTCPHandshakeAndWindowedTransfer(t *testing.T) {
	var ready bool
	queueOperation(func() { ready = loopback.Setup() })
	if !ready {
		t.Fatal("loopback setup failed")
	}
	defer queueOperation(loopback.Cleanup)
	listener, local, err := TCPListen(&net.TCPAddr{IP: [4]byte{10, 0, 0, 1}})
	if err != nil {
		t.Fatal(err)
	}
	defer TCPClose(listener)
	deadline := time.Now().Add(10 * time.Second)
	var client uint32
	var clientAddr net.TCPAddr
	dialDone := make(chan error, 1)
	go func() {
		var err error
		client, clientAddr, err = TCPDial(&local, nil, deadline)
		dialDone <- err
	}()
	dialing := true
	for dialing && time.Now().Before(deadline) {
		queueOperation(loopback.Poll)
		select {
		case err = <-dialDone:
			dialing = false
		default:
			time.Sleep(time.Millisecond)
		}
	}
	if dialing {
		t.Fatal("TCP handshake timed out")
	}
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	defer TCPClose(client)
	server, serverLocal, peer, err := TCPAccept(listener, time.Time{})
	if err != nil {
		t.Fatalf("accept: %v", err)
	}
	defer TCPClose(server)
	if serverLocal != local || peer != clientAddr || peer.Port == 0 {
		t.Fatalf("endpoints: listener %+v, accepted %+v, peer %+v, dial %+v", local, serverLocal, peer, clientAddr)
	}
	// Accepted sockets must keep working after the listener closes.
	if err := TCPClose(listener); err != nil {
		t.Fatal(err)
	}
	var payload [12013]byte // More than twice the configured receive window.
	for i := range payload {
		payload[i] = byte(i*31 + 7)
	}
	var buffer [377]byte
	for direction := 0; direction < 2; direction++ {
		writer, reader := client, server
		if direction == 1 {
			writer, reader = server, client
		}
		sent, received := 0, 0
		for received < len(payload) && time.Now().Before(deadline) {
			if sent < len(payload) {
				n, err := TCPWrite(writer, payload[sent:], time.Time{})
				if err != nil && err != net.ErrWouldBlock {
					t.Fatalf("write: %d %v", n, err)
				}
				sent += n
			}
			queueOperation(loopback.Poll)
			n, err := TCPRead(reader, buffer[:], time.Time{})
			if err != nil && err != net.ErrWouldBlock {
				t.Fatalf("read: %d %v", n, err)
			}
			if n > len(payload)-received || !bytes.Equal(buffer[:n], payload[received:received+n]) {
				t.Fatalf("stream data mismatch at %d", received)
			}
			received += n
			time.Sleep(time.Millisecond)
		}
		if sent != len(payload) || received != len(payload) {
			t.Fatalf("windowed transfer: sent %d, received %d", sent, received)
		}
	}
	if err := TCPClose(client); err != nil {
		t.Fatal(err)
	}
	for time.Now().Before(deadline) {
		queueOperation(loopback.Poll)
		_, err = TCPRead(server, buffer[:], time.Time{})
		if err == io.EOF {
			return
		}
		if err != net.ErrWouldBlock {
			t.Fatalf("FIN: %v", err)
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("FIN timed out")
}

func listenTCPTest(t *testing.T) uint32 {
	t.Helper()
	h, local, err := TCPListen(nil)
	if err != nil {
		t.Fatal(err)
	}
	if local.Port <= 0 || local.Port > 65535 || local.IP != ([4]byte{}) {
		t.Fatalf("wildcard/ephemeral address: %+v", local)
	}
	t.Cleanup(func() { TCPClose(h) })
	return h
}

func TestTCPListenBindAndHandleReuse(t *testing.T) {
	h, local, err := TCPListen(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer TCPClose(h)
	if _, _, err := TCPListen(&local); err != errAddressInUse {
		t.Fatalf("duplicate bind: %v", err)
	}
	if _, _, _, err := TCPAccept(h, time.Time{}); err != net.ErrWouldBlock {
		t.Fatalf("empty accept: %v", err)
	}
	if err := TCPClose(h); err != nil {
		t.Fatal(err)
	}
	reused, _, err := TCPListen(&local)
	if err != nil {
		t.Fatalf("rebind after close: %v", err)
	}
	defer TCPClose(reused)
	if reused == h {
		t.Fatal("reused a stale generation")
	}
	if _, _, _, err := TCPAccept(h, time.Time{}); err != net.ErrClosed {
		t.Fatalf("stale accept: %v", err)
	}
	if err := TCPClose(h); err != net.ErrClosed {
		t.Fatalf("stale close: %v", err)
	}
	if _, _, _, err := TCPAccept(reused|1<<31, time.Time{}); err != net.ErrClosed {
		t.Fatalf("mux bit accepted: %v", err)
	}
	for _, port := range []int{-1, 65536} {
		if _, _, err := TCPListen(&net.TCPAddr{Port: port}); err != errTCPAddress {
			t.Fatalf("port %d: %v", port, err)
		}
	}
}

func TestTCPAcceptFIFOAndListenerClose(t *testing.T) {
	listener := listenTCPTest(t)
	first, second := incomingTCP(t, listener), incomingTCP(t, listener)
	h, _, _, err := TCPAccept(listener, time.Time{})
	if err != nil || h != first {
		t.Fatalf("first accept: %#x, %v", h, err)
	}
	defer TCPClose(h)
	if err := TCPClose(listener); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := TCPAccept(listener, time.Time{}); err != net.ErrClosed {
		t.Fatalf("closed listener: %v", err)
	}
	if _, err := TCPRead(second, nil, time.Time{}); err != net.ErrClosed {
		t.Fatalf("unaccepted child survived: %v", err)
	}
	if n, err := TCPRead(first, nil, time.Time{}); n != 0 || err != nil {
		t.Fatalf("accepted child closed with listener: %d %v", n, err)
	}
	if _, _, _, err := TCPAccept(first, time.Time{}); err != net.ErrClosed {
		t.Fatalf("accepted a connection as a listener: %v", err)
	}
}

func TestTCPAcceptQueueOverflowAndReset(t *testing.T) {
	listener := listenTCPTest(t)
	var handles [maxTCPAcceptQueue]uint32
	for i := range handles {
		handles[i] = incomingTCP(t, listener)
	}
	var callbackErr lwipError
	queueOperation(func() {
		pcb := tcpNew()
		if pcb == nil {
			callbackErr = errMem
			return
		}
		callbackErr = tcpAccepted(unsafe.Pointer(lookupTCPSlot(listener)), pcb, errOk)
	})
	if callbackErr != errConnectionAborted {
		t.Fatalf("overflow: %v", callbackErr)
	}
	queueOperation(func() { lookupTCPSlot(handles[1]).pcb.Abort() })
	if _, err := TCPRead(handles[1], nil, time.Time{}); err != net.ErrClosed {
		t.Fatalf("reset child still present: %v", err)
	}
	handles[1] = incomingTCP(t, listener) // Recycle the slot after a reset.
	want := [maxTCPAcceptQueue]uint32{handles[0], handles[2], handles[3], handles[1]}
	for _, expected := range want {
		h, _, _, err := TCPAccept(listener, time.Time{})
		if err != nil || h != expected {
			t.Fatalf("accept FIFO: %#x want %#x, %v", h, expected, err)
		}
		if err := TCPClose(h); err != nil {
			t.Fatal(err)
		}
	}
	if _, _, _, err := TCPAccept(listener, time.Time{}); err != net.ErrWouldBlock {
		t.Fatalf("queue not drained: %v", err)
	}
}

func TestTCPReceiveBackpressurePartialReadAndEOF(t *testing.T) {
	listener := listenTCPTest(t)
	incomingTCP(t, listener)
	h, _, _, err := TCPAccept(listener, time.Time{})
	if err != nil {
		t.Fatal(err)
	}
	defer TCPClose(h)
	var data [2000]byte // Larger than one pool pbuf: exercise chained copies.
	for i := range data {
		data[i] = byte(i)
	}
	var received lwipError
	queueOperation(func() {
		slot := lookupTCPSlot(h)
		p := newPacketBuffer(packetBufferLayerRaw, uint16(len(data)), packetBufferTypePool)
		if p == nil {
			received = errMem
			return
		}
		p.Take(unsafe.Pointer(&data[0]), uint16(len(data)))
		received = tcpRecv(unsafe.Pointer(slot), slot.pcb, p, errOk)
	})
	if received != errOk {
		t.Fatalf("receive: %v", received)
	}
	var got [2000]byte
	n, err := TCPRead(h, got[:17], time.Time{})
	if err != nil || n != 17 {
		t.Fatalf("partial read: %d %v", n, err)
	}
	n, err = TCPRead(h, got[17:], time.Time{})
	if err != nil || n != len(got)-17 || !bytes.Equal(data[:], got[:]) {
		t.Fatalf("chained read: %d %v", n, err)
	}
	var rejected *packetBuffer
	queueOperation(func() {
		slot := lookupTCPSlot(h)
		for i := 0; i <= maxTCPRecvQueue; i++ {
			p := newPacketBuffer(packetBufferLayerRaw, 1, packetBufferTypeRam)
			if p == nil {
				received = errBuf
				return
			}
			p.Take(unsafe.Pointer(&data[i]), 1)
			received = tcpRecv(unsafe.Pointer(slot), slot.pcb, p, errOk)
			if i == maxTCPRecvQueue {
				rejected = p
			}
		}
	})
	if received != errMem || rejected == nil {
		t.Fatalf("full receive queue: %v", received)
	}
	n, err = TCPRead(h, got[:1], time.Time{})
	if n != 1 || err != nil || got[0] != data[0] {
		t.Fatalf("ring head: %d %v", n, err)
	}
	queueOperation(func() {
		slot := lookupTCPSlot(h)
		// Emulate lwIP retrying refused_data: ownership was retained on ERR_MEM.
		received = tcpRecv(unsafe.Pointer(slot), slot.pcb, rejected, errOk)
		tcpRecv(unsafe.Pointer(slot), slot.pcb, nil, errOk)
	})
	if received != errOk {
		t.Fatalf("retry after consumption: %v", received)
	}
	n, err = TCPRead(h, got[:], time.Time{})
	if err != nil || n != maxTCPRecvQueue || !bytes.Equal(got[:n], data[1:maxTCPRecvQueue+1]) {
		t.Fatalf("drain before EOF: %d %v", n, err)
	}
	if _, err := TCPRead(h, got[:], time.Time{}); err != io.EOF {
		t.Fatalf("EOF: %v", err)
	}
}

func TestTCPListenAndAcceptBookkeepingNoAlloc(t *testing.T) {
	// Warm up poller/channel/goroutine state before measuring heap growth.
	h := listenTCPTest(t)
	TCPAccept(h, time.Time{})
	TCPClose(h)
	var before, after, phase runtime.MemStats
	var listenAlloc, acceptAlloc, closeAlloc uint64
	runtime.ReadMemStats(&before)
	for i := 0; i < 100; i++ {
		runtime.ReadMemStats(&phase)
		start := phase.TotalAlloc
		h, _, err := TCPListen(nil)
		runtime.ReadMemStats(&phase)
		listenAlloc += phase.TotalAlloc - start
		start = phase.TotalAlloc
		if err != nil {
			t.Fatal(err)
		}
		if _, _, _, err := TCPAccept(h, time.Time{}); err != net.ErrWouldBlock {
			t.Fatal(err)
		}
		runtime.ReadMemStats(&phase)
		acceptAlloc += phase.TotalAlloc - start
		start = phase.TotalAlloc
		if err := TCPClose(h); err != nil {
			t.Fatal(err)
		}
		runtime.ReadMemStats(&phase)
		closeAlloc += phase.TotalAlloc - start
	}
	runtime.ReadMemStats(&after)
	if after.TotalAlloc != before.TotalAlloc {
		t.Errorf("listen/accept/close allocated %d bytes (listen %d, accept %d, close %d)", after.TotalAlloc-before.TotalAlloc, listenAlloc, acceptAlloc, closeAlloc)
	}
	// Test completed accept callbacks and receive ownership on the core. The
	// test's one-off closure/completion channel is outside the measured region.
	var delta uint64
	var loopErr error
	queueOperation(func() {
		var start, end runtime.MemStats
		var data [1]byte
		var open, accept, read tcpOperation
		runtime.ReadMemStats(&start)
		for i := 0; i < 100; i++ {
			open = tcpOperation{kind: tcpOpListen}
			executeTCPOperation(&open)
			if open.err != nil {
				loopErr = open.err
				return
			}
			parent := lookupTCPSlot(open.handle)
			pcb := tcpNew()
			if pcb == nil {
				loopErr = errMem
				return
			}
			if e := tcpAccepted(unsafe.Pointer(parent), pcb, errOk); e != errOk {
				loopErr = e
				return
			}
			accept = tcpOperation{kind: tcpOpAccept, handle: open.handle}
			executeTCPOperation(&accept)
			if accept.err != nil {
				loopErr = accept.err
				return
			}
			child := lookupTCPSlot(accept.handle)
			p := newPacketBuffer(packetBufferLayerRaw, 1, packetBufferTypeRam)
			if p == nil {
				loopErr = errMem
				return
			}
			tcpRecv(unsafe.Pointer(child), pcb, p, errOk)
			read = tcpOperation{kind: tcpOpRead, handle: accept.handle, data: data[:]}
			executeTCPOperation(&read)
			if read.n != 1 || read.err != nil {
				loopErr = errBuf
				return
			}
			closeTCPSlot(child, true)
			closeTCPSlot(parent, false)
		}
		runtime.ReadMemStats(&end)
		delta = end.TotalAlloc - start.TotalAlloc
	})
	if loopErr != nil {
		t.Fatal(loopErr)
	}
	if delta != 0 {
		t.Fatalf("completed accept/receive bookkeeping allocated %d bytes", delta)
	}
}
