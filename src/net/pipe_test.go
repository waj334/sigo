//go:build net_pipetest

package net_test

import (
	"bytes"
	"errors"
	"io"
	"net"
	"os"
	"sync"
	"testing"
	"time"
)

//sigo:extern netNotify net.notify
func netNotify()

const (
	maxPipeConns = 16
	pipeBufCap   = 32
	maxUDPConns  = 8
)

type pipeStream struct {
	mu     sync.Mutex
	buf    [pipeBufCap]byte
	head   int
	count  int
	closed bool
}

func (p *pipeStream) read(dst []byte) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.count == 0 {
		if p.closed {
			return 0, io.EOF
		}
		return 0, net.ErrWouldBlock
	}
	n := 0
	for n < len(dst) && p.count > 0 {
		dst[n] = p.buf[p.head]
		p.head = (p.head + 1) % pipeBufCap
		p.count--
		n++
	}
	return n, nil
}

func (p *pipeStream) write(src []byte) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return 0, net.ErrClosed
	}
	if p.count == pipeBufCap {
		return 0, net.ErrWouldBlock
	}
	n := 0
	for n < len(src) && p.count < pipeBufCap {
		tail := (p.head + p.count) % pipeBufCap
		p.buf[tail] = src[n]
		p.count++
		n++
	}
	return n, nil
}

func (p *pipeStream) closeWrite() {
	p.mu.Lock()
	p.closed = true
	p.mu.Unlock()
}

type tcpSlot struct {
	inUse      bool
	isListener bool
	closed     bool
	local      net.TCPAddr
	remote     net.TCPAddr
	rx         *pipeStream
	tx         *pipeStream
	acceptQ    []uint32
}

type udpPacket struct {
	from net.UDPAddr
	data []byte
}

type udpSlot struct {
	inUse  bool
	closed bool
	local  net.UDPAddr
	remote net.UDPAddr
	hasRem bool
	rxQ    []udpPacket
}

var (
	pipeMu           sync.Mutex
	tcpSlots         [maxPipeConns]tcpSlot
	udpSlots         [maxUDPConns]udpSlot
	nextEphPort      = 40000
	ensurePollCalls  int
	fakeHosts        = map[string][4]byte{"pipe.local": {127, 0, 0, 1}}
	resetBackend     = func() {
		pipeMu.Lock()
		for i := range tcpSlots {
			tcpSlots[i] = tcpSlot{}
		}
		for i := range udpSlots {
			udpSlots[i] = udpSlot{}
		}
		nextEphPort = 40000
		ensurePollCalls = 0
		pipeMu.Unlock()
	}
)

func allocTCPSlotLocked() (uint32, bool) {
	// Deliberately allocate starting at slot 0 so handle 0 is exercised.
	for i := 0; i < maxPipeConns; i++ {
		if !tcpSlots[i].inUse {
			tcpSlots[i] = tcpSlot{inUse: true}
			return uint32(i), true
		}
	}
	return 0, false
}

//sigo:export net.stackTCPListen
func stackTCPListen(laddr *net.TCPAddr) (uint32, net.TCPAddr, error) {
	pipeMu.Lock()
	defer pipeMu.Unlock()
	h, ok := allocTCPSlotLocked()
	if !ok {
		return 0, net.TCPAddr{}, errors.New("pipetest: no free tcp slots")
	}
	local := *laddr
	if local.IP == ([4]byte{}) {
		local.IP = [4]byte{127, 0, 0, 1}
	}
	if local.Port == 0 {
		nextEphPort++
		local.Port = nextEphPort
	}
	tcpSlots[h].isListener = true
	tcpSlots[h].local = local
	return h, local, nil
}

//sigo:export net.stackTCPDial
func stackTCPDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	_ = deadline
	pipeMu.Lock()
	listenerIdx := -1
	for i := range tcpSlots {
		s := &tcpSlots[i]
		if s.inUse && s.isListener && !s.closed && s.local.Port == raddr.Port {
			listenerIdx = i
			break
		}
	}
	if listenerIdx < 0 {
		pipeMu.Unlock()
		return 0, net.TCPAddr{}, errors.New("pipetest: connection refused")
	}

	ch, ok1 := allocTCPSlotLocked()
	if !ok1 {
		pipeMu.Unlock()
		return 0, net.TCPAddr{}, errors.New("pipetest: no client slot")
	}
	sh, ok2 := allocTCPSlotLocked()
	if !ok2 {
		tcpSlots[ch] = tcpSlot{}
		pipeMu.Unlock()
		return 0, net.TCPAddr{}, errors.New("pipetest: no server slot")
	}

	clientLocal := net.TCPAddr{IP: [4]byte{127, 0, 0, 1}}
	if laddr != nil && laddr.Port != 0 {
		clientLocal = *laddr
	} else {
		nextEphPort++
		clientLocal.Port = nextEphPort
	}

	c2s := &pipeStream{}
	s2c := &pipeStream{}

	tcpSlots[ch].local = clientLocal
	tcpSlots[ch].remote = *raddr
	tcpSlots[ch].tx = c2s
	tcpSlots[ch].rx = s2c

	tcpSlots[sh].local = tcpSlots[listenerIdx].local
	tcpSlots[sh].remote = clientLocal
	tcpSlots[sh].tx = s2c
	tcpSlots[sh].rx = c2s

	tcpSlots[listenerIdx].acceptQ = append(tcpSlots[listenerIdx].acceptQ, sh)
	pipeMu.Unlock()

	netNotify()
	return ch, clientLocal, nil
}

//sigo:export net.stackTCPAccept
func stackTCPAccept(lh uint32, deadline time.Time) (uint32, net.TCPAddr, net.TCPAddr, error) {
	_ = deadline
	pipeMu.Lock()
	defer pipeMu.Unlock()
	if lh >= maxPipeConns || !tcpSlots[lh].inUse || !tcpSlots[lh].isListener || tcpSlots[lh].closed {
		return 0, net.TCPAddr{}, net.TCPAddr{}, net.ErrClosed
	}
	if len(tcpSlots[lh].acceptQ) == 0 {
		return 0, net.TCPAddr{}, net.TCPAddr{}, net.ErrWouldBlock
	}
	sh := tcpSlots[lh].acceptQ[0]
	tcpSlots[lh].acceptQ = tcpSlots[lh].acceptQ[1:]
	return sh, tcpSlots[sh].local, tcpSlots[sh].remote, nil
}

//sigo:export net.stackTCPRead
func stackTCPRead(h uint32, b []byte, deadline time.Time) (int, error) {
	_ = deadline
	pipeMu.Lock()
	if h >= maxPipeConns || !tcpSlots[h].inUse || tcpSlots[h].closed || tcpSlots[h].rx == nil {
		pipeMu.Unlock()
		return 0, net.ErrClosed
	}
	rx := tcpSlots[h].rx
	pipeMu.Unlock()

	n, err := rx.read(b)
	if n > 0 {
		netNotify()
	}
	return n, err
}

//sigo:export net.stackTCPWrite
func stackTCPWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	_ = deadline
	pipeMu.Lock()
	if h >= maxPipeConns || !tcpSlots[h].inUse || tcpSlots[h].closed || tcpSlots[h].tx == nil {
		pipeMu.Unlock()
		return 0, net.ErrClosed
	}
	tx := tcpSlots[h].tx
	pipeMu.Unlock()

	n, err := tx.write(b)
	if n > 0 {
		netNotify()
	}
	return n, err
}

//sigo:export net.stackTCPClose
func stackTCPClose(h uint32) error {
	pipeMu.Lock()
	if h >= maxPipeConns || !tcpSlots[h].inUse {
		pipeMu.Unlock()
		return net.ErrClosed
	}
	s := tcpSlots[h]
	tcpSlots[h] = tcpSlot{}
	pipeMu.Unlock()

	if s.tx != nil {
		s.tx.closeWrite()
	}
	netNotify()
	return nil
}

//sigo:export net.stackUDPOpen
func stackUDPOpen(raddr, laddr *net.UDPAddr) (uint32, net.UDPAddr, error) {
	pipeMu.Lock()
	defer pipeMu.Unlock()
	idx := -1
	for i := 0; i < maxUDPConns; i++ {
		if !udpSlots[i].inUse {
			idx = i
			break
		}
	}
	if idx < 0 {
		return 0, net.UDPAddr{}, errors.New("pipetest: no free udp slots")
	}
	var local net.UDPAddr
	if laddr != nil {
		local = *laddr
	}
	if local.IP == ([4]byte{}) {
		local.IP = [4]byte{127, 0, 0, 1}
	}
	if local.Port == 0 {
		nextEphPort++
		local.Port = nextEphPort
	}
	slot := udpSlot{
		inUse: true,
		local: local,
	}
	if raddr != nil {
		slot.remote = *raddr
		slot.hasRem = true
	}
	udpSlots[idx] = slot
	return uint32(idx), local, nil
}

//sigo:export net.stackUDPReadFrom
func stackUDPReadFrom(h uint32, b []byte, deadline time.Time) (int, net.UDPAddr, error) {
	_ = deadline
	pipeMu.Lock()
	defer pipeMu.Unlock()
	if h >= maxUDPConns || !udpSlots[h].inUse || udpSlots[h].closed {
		return 0, net.UDPAddr{}, net.ErrClosed
	}
	if len(udpSlots[h].rxQ) == 0 {
		return 0, net.UDPAddr{}, net.ErrWouldBlock
	}
	pkt := udpSlots[h].rxQ[0]
	udpSlots[h].rxQ = udpSlots[h].rxQ[1:]
	n := copy(b, pkt.data)
	return n, pkt.from, nil
}

//sigo:export net.stackUDPWriteTo
func stackUDPWriteTo(h uint32, b []byte, to *net.UDPAddr, deadline time.Time) (int, error) {
	_ = deadline
	if to == nil {
		return 0, errors.New("pipetest: nil destination")
	}
	pipeMu.Lock()
	if h >= maxUDPConns || !udpSlots[h].inUse || udpSlots[h].closed {
		pipeMu.Unlock()
		return 0, net.ErrClosed
	}
	sender := udpSlots[h].local
	copied := make([]byte, len(b))
	copy(copied, b)
	for i := range udpSlots {
		dst := &udpSlots[i]
		if dst.inUse && !dst.closed && dst.local.Port == to.Port {
			dst.rxQ = append(dst.rxQ, udpPacket{from: sender, data: copied})
		}
	}
	pipeMu.Unlock()
	netNotify()
	return len(b), nil
}

//sigo:export net.stackUDPClose
func stackUDPClose(h uint32) error {
	pipeMu.Lock()
	if h < maxUDPConns && udpSlots[h].inUse {
		udpSlots[h] = udpSlot{}
	}
	pipeMu.Unlock()
	netNotify()
	return nil
}

//sigo:export net.stackLookupIPv4
func stackLookupIPv4(name string, deadline time.Time) ([4]byte, error) {
	_ = deadline
	if ip, ok := fakeHosts[name]; ok {
		return ip, nil
	}
	return [4]byte{}, net.ErrDNSNotFound
}

//sigo:export net.stackEnsureStartPoll
func stackEnsureStartPoll() {
	pipeMu.Lock()
	ensurePollCalls++
	pipeMu.Unlock()
}

//sigo:export net.stackWake
func stackWake() {}

func TestTCPListenAcceptAndPartialReads(t *testing.T) {
	resetBackend()

	ln, err := net.Listen("tcp", ":9100")
	if err != nil {
		t.Fatalf("Listen: %v", err)
	}
	defer ln.Close()

	pipeMu.Lock()
	polls := ensurePollCalls
	pipeMu.Unlock()
	if polls == 0 {
		t.Fatal("expected net.Listen to invoke net.stackEnsureStartPoll")
	}

	payload := make([]byte, 100)
	for i := range payload {
		payload[i] = byte(i + 1)
	}

	serverErr := make(chan error, 1)
	go func() {
		srv, aerr := ln.Accept()
		if aerr != nil {
			serverErr <- aerr
			return
		}
		// Write 100 bytes across the 32-byte bounded pipe buffer.
		n, werr := srv.Write(payload)
		if werr != nil {
			_ = srv.Close()
			serverErr <- werr
			return
		}
		if n != len(payload) {
			_ = srv.Close()
			serverErr <- io.ErrShortWrite
			return
		}
		serverErr <- srv.Close()
	}()

	// Dial by hostname so stackLookupIPv4 is exercised too.
	cli, err := net.Dial("tcp", "pipe.local:9100")
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer cli.Close()

	var got []byte
	chunk := make([]byte, 13)
	for {
		n, rerr := cli.Read(chunk)
		if n > 0 {
			got = append(got, chunk[:n]...)
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			t.Fatalf("Read: %v", rerr)
		}
	}

	if !bytes.Equal(got, payload) {
		t.Fatalf("payload mismatch: got %d bytes, want %d", len(got), len(payload))
	}

	// Second Read after EOF must return latched io.EOF without blocking.
	if n, rerr := cli.Read(chunk); n != 0 || rerr != io.EOF {
		t.Fatalf("post-EOF Read: got (%d, %v), want (0, io.EOF)", n, rerr)
	}

	if serr := <-serverErr; serr != nil {
		t.Fatalf("server goroutine: %v", serr)
	}
}

func TestTCPDeadlinesAndRefresh(t *testing.T) {
	resetBackend()

	ln, err := net.ListenTCP("tcp", &net.TCPAddr{Port: 9101})
	if err != nil {
		t.Fatalf("ListenTCP: %v", err)
	}
	defer ln.Close()

	// Listener Accept deadline.
	_ = ln.SetDeadline(time.Now().Add(30 * time.Millisecond))
	if _, err := ln.Accept(); !errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatalf("Accept deadline: got %v, want os.ErrDeadlineExceeded", err)
	}
	_ = ln.SetDeadline(time.Time{})

	accepted := make(chan net.Conn, 1)
	go func() {
		c, aerr := ln.Accept()
		if aerr == nil {
			accepted <- c
		}
	}()

	cli, err := net.Dial("tcp", "127.0.0.1:9101")
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer cli.Close()
	srv := <-accepted
	defer srv.Close()

	// Read deadline expiry.
	_ = cli.SetReadDeadline(time.Now().Add(30 * time.Millisecond))
	buf := make([]byte, 16)
	_, err = cli.Read(buf)
	if !errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatalf("Read deadline: got %v, want os.ErrDeadlineExceeded", err)
	}
	var ne net.Error
	if !errors.As(err, &ne) || !ne.Timeout() {
		t.Fatalf("Read deadline error does not satisfy net.Error Timeout(): %v", err)
	}

	// Refresh deadline and confirm connection remains usable.
	_ = cli.SetReadDeadline(time.Now().Add(time.Second))
	if _, err := srv.Write([]byte("hello")); err != nil {
		t.Fatalf("srv.Write: %v", err)
	}
	n, err := cli.Read(buf)
	if err != nil || string(buf[:n]) != "hello" {
		t.Fatalf("post-timeout Read: got (%q, %v), want (\"hello\", nil)", buf[:n], err)
	}

	// Fill the 32-byte pipe and check Write deadline expiry.
	_ = cli.SetWriteDeadline(time.Now().Add(30 * time.Millisecond))
	n, err = cli.Write(make([]byte, 64))
	if !errors.Is(err, os.ErrDeadlineExceeded) || n != pipeBufCap {
		t.Fatalf("Write deadline: got (%d, %v), want (%d, os.ErrDeadlineExceeded)", n, err, pipeBufCap)
	}
}

func TestTCPConcurrentClose(t *testing.T) {
	resetBackend()

	ln, err := net.Listen("tcp", ":9102")
	if err != nil {
		t.Fatalf("Listen: %v", err)
	}

	accepted := make(chan net.Conn, 1)
	go func() {
		c, aerr := ln.Accept()
		if aerr == nil {
			accepted <- c
		}
	}()

	cli, err := net.Dial("tcp", "127.0.0.1:9102")
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	srv := <-accepted
	defer srv.Close()

	readDone := make(chan error, 1)
	go func() {
		var b [8]byte
		_, rerr := cli.Read(b[:])
		readDone <- rerr
	}()

	time.Sleep(15 * time.Millisecond)
	if err := cli.Close(); err != nil {
		t.Fatalf("cli.Close: %v", err)
	}
	if rerr := <-readDone; !errors.Is(rerr, net.ErrClosed) {
		t.Fatalf("blocked Read after Close: got %v, want net.ErrClosed", rerr)
	}

	// Also verify Listener.Close wakes a blocked Accept.
	acceptDone := make(chan error, 1)
	go func() {
		_, aerr := ln.Accept()
		acceptDone <- aerr
	}()
	time.Sleep(15 * time.Millisecond)
	_ = ln.Close()
	if aerr := <-acceptDone; !errors.Is(aerr, net.ErrClosed) {
		t.Fatalf("blocked Accept after Close: got %v, want net.ErrClosed", aerr)
	}
}

func TestUDPReadWriteDeadlinesAndClose(t *testing.T) {
	resetBackend()

	srv, err := net.ListenUDP("udp", &net.UDPAddr{Port: 9200})
	if err != nil {
		t.Fatalf("ListenUDP: %v", err)
	}

	cli, err := net.Dial("udp", "127.0.0.1:9200")
	if err != nil {
		t.Fatalf("Dial udp: %v", err)
	}
	defer cli.Close()

	if _, err := cli.Write([]byte("ping")); err != nil {
		t.Fatalf("cli.Write: %v", err)
	}

	var buf [32]byte
	n, from, err := srv.ReadFromUDP(buf[:])
	if err != nil || string(buf[:n]) != "ping" {
		t.Fatalf("srv.ReadFromUDP: got (%q, %v)", buf[:n], err)
	}
	if _, err := srv.WriteToUDP([]byte("pong"), from); err != nil {
		t.Fatalf("srv.WriteToUDP: %v", err)
	}

	n, err = cli.Read(buf[:])
	if err != nil || string(buf[:n]) != "pong" {
		t.Fatalf("cli.Read: got (%q, %v)", buf[:n], err)
	}

	_ = srv.SetReadDeadline(time.Now().Add(25 * time.Millisecond))
	if _, _, err := srv.ReadFromUDP(buf[:]); !errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatalf("UDP Read deadline: got %v, want os.ErrDeadlineExceeded", err)
	}
	_ = srv.SetReadDeadline(time.Time{})

	closeDone := make(chan error, 1)
	go func() {
		_, _, rerr := srv.ReadFromUDP(buf[:])
		closeDone <- rerr
	}()
	time.Sleep(15 * time.Millisecond)
	_ = srv.Close()
	if rerr := <-closeDone; !errors.Is(rerr, net.ErrClosed) {
		t.Fatalf("UDP blocked Read after Close: got %v, want net.ErrClosed", rerr)
	}
}
