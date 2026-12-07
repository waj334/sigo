//go:build mux_slot0only || mux_twoslots

package mux_test

import (
	"io"
	"net"
	"sync"
	"time"
)

//sigo:extern netNotify net.notify
func netNotify()

const (
	fakeStreamCap = 64
	maxFakeConns  = 16
	maxFakeUDP    = 8
)

type fakePipe struct {
	mu     sync.Mutex
	buf    [fakeStreamCap]byte
	head   int
	count  int
	closed bool
}

func (p *fakePipe) read(dst []byte) (int, error) {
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
		p.head = (p.head + 1) % fakeStreamCap
		p.count--
		n++
	}
	return n, nil
}

func (p *fakePipe) write(src []byte) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return 0, net.ErrClosed
	}
	if p.count == fakeStreamCap {
		return 0, net.ErrWouldBlock
	}
	n := 0
	for n < len(src) && p.count < fakeStreamCap {
		tail := (p.head + p.count) % fakeStreamCap
		p.buf[tail] = src[n]
		p.count++
		n++
	}
	return n, nil
}

func (p *fakePipe) closeWrite() {
	p.mu.Lock()
	p.closed = true
	p.mu.Unlock()
}

type fakeTCPEntry struct {
	inUse      bool
	isListener bool
	closed     bool
	local      net.TCPAddr
	remote     net.TCPAddr
	rx         *fakePipe
	tx         *fakePipe
	acceptQ    []uint32
}

type fakeUDPDgram struct {
	from net.UDPAddr
	data []byte
}

type fakeUDPEntry struct {
	inUse  bool
	closed bool
	local  net.UDPAddr
	rxQ    []fakeUDPDgram
}

type fakeNetBackend struct {
	mu               sync.Mutex
	localIP          [4]byte
	tcp              [maxFakeConns]fakeTCPEntry
	udp              [maxFakeUDP]fakeUDPEntry
	nextPort         int
	hosts            map[string][4]byte
	forceBit31Next   bool
	closedBit31Count int
	dialCount        int
	listenCount      int
	udpOpenCount     int
	lookupCount      int
	ensurePolls      int
	wakes            int
}

func newFakeNetBackend(ip [4]byte, dnsHost string, dnsIP [4]byte) *fakeNetBackend {
	b := &fakeNetBackend{
		localIP:  ip,
		nextPort: 45000,
		hosts:    map[string][4]byte{dnsHost: dnsIP},
	}
	return b
}

func (b *fakeNetBackend) reset() {
	b.mu.Lock()
	for i := range b.tcp {
		b.tcp[i] = fakeTCPEntry{}
	}
	for i := range b.udp {
		b.udp[i] = fakeUDPEntry{}
	}
	b.nextPort = 45000
	b.forceBit31Next = false
	b.closedBit31Count = 0
	b.dialCount = 0
	b.listenCount = 0
	b.udpOpenCount = 0
	b.lookupCount = 0
	b.ensurePolls = 0
	b.wakes = 0
	b.mu.Unlock()
}

func (b *fakeNetBackend) allocTCPLocked() (uint32, bool) {
	if b.forceBit31Next {
		b.forceBit31Next = false
		return (1 << 31) | 5, true
	}
	for i := 0; i < maxFakeConns; i++ {
		if !b.tcp[i].inUse {
			b.tcp[i] = fakeTCPEntry{inUse: true}
			return uint32(i), true
		}
	}
	return 0, false
}

func (b *fakeNetBackend) tcpListen(laddr *net.TCPAddr) (uint32, net.TCPAddr, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.listenCount++
	h, ok := b.allocTCPLocked()
	if !ok {
		return 0, net.TCPAddr{}, net.ErrClosed
	}
	var bind net.TCPAddr
	if laddr != nil {
		bind = *laddr
	}
	if bind.IP == ([4]byte{}) {
		bind.IP = b.localIP
	}
	if bind.Port == 0 {
		b.nextPort++
		bind.Port = b.nextPort
	}
	if h&(1<<31) == 0 {
		b.tcp[h].isListener = true
		b.tcp[h].local = bind
	}
	return h, bind, nil
}

func (b *fakeNetBackend) tcpDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	_ = deadline
	b.mu.Lock()
	b.dialCount++
	if b.forceBit31Next {
		b.forceBit31Next = false
		b.mu.Unlock()
		return (1 << 31) | 6, net.TCPAddr{IP: b.localIP, Port: 50000}, nil
	}

	// Find matching listener in this backend ONLY.
	listenIdx := -1
	for i := range b.tcp {
		s := &b.tcp[i]
		if s.inUse && !s.closed && s.isListener && s.local.Port == raddr.Port {
			listenIdx = i
			break
		}
	}
	if listenIdx < 0 {
		b.mu.Unlock()
		return 0, net.TCPAddr{}, net.ErrClosed
	}

	ch, ok1 := b.allocTCPLocked()
	sh, ok2 := b.allocTCPLocked()
	if !ok1 || !ok2 {
		b.mu.Unlock()
		return 0, net.TCPAddr{}, net.ErrClosed
	}

	var cliLocal net.TCPAddr
	if laddr != nil && laddr.Port != 0 {
		cliLocal = *laddr
	} else {
		b.nextPort++
		cliLocal = net.TCPAddr{IP: b.localIP, Port: b.nextPort}
	}
	if cliLocal.IP == ([4]byte{}) {
		cliLocal.IP = b.localIP
	}

	c2s := &fakePipe{}
	s2c := &fakePipe{}

	b.tcp[ch].local = cliLocal
	b.tcp[ch].remote = *raddr
	b.tcp[ch].tx = c2s
	b.tcp[ch].rx = s2c

	b.tcp[sh].local = *raddr
	b.tcp[sh].remote = cliLocal
	b.tcp[sh].tx = s2c
	b.tcp[sh].rx = c2s

	b.tcp[listenIdx].acceptQ = append(b.tcp[listenIdx].acceptQ, sh)
	b.mu.Unlock()

	netNotify()
	return ch, cliLocal, nil
}

func (b *fakeNetBackend) tcpAccept(lh uint32, deadline time.Time) (uint32, net.TCPAddr, net.TCPAddr, error) {
	_ = deadline
	b.mu.Lock()
	if b.forceBit31Next {
		b.forceBit31Next = false
		b.mu.Unlock()
		return (1 << 31) | 7, net.TCPAddr{}, net.TCPAddr{}, nil
	}
	if lh >= maxFakeConns || !b.tcp[lh].inUse || b.tcp[lh].closed || !b.tcp[lh].isListener {
		b.mu.Unlock()
		return 0, net.TCPAddr{}, net.TCPAddr{}, net.ErrClosed
	}
	ls := &b.tcp[lh]
	if len(ls.acceptQ) == 0 {
		b.mu.Unlock()
		return 0, net.TCPAddr{}, net.TCPAddr{}, net.ErrWouldBlock
	}
	sh := ls.acceptQ[0]
	ls.acceptQ = ls.acceptQ[1:]
	local := b.tcp[sh].local
	remote := b.tcp[sh].remote
	b.mu.Unlock()
	return sh, local, remote, nil
}

func (b *fakeNetBackend) tcpRead(h uint32, dst []byte, deadline time.Time) (int, error) {
	_ = deadline
	b.mu.Lock()
	if h >= maxFakeConns || !b.tcp[h].inUse || b.tcp[h].closed || b.tcp[h].rx == nil {
		b.mu.Unlock()
		return 0, net.ErrClosed
	}
	rx := b.tcp[h].rx
	b.mu.Unlock()

	n, err := rx.read(dst)
	if n > 0 {
		netNotify()
	}
	return n, err
}

func (b *fakeNetBackend) tcpWrite(h uint32, src []byte, deadline time.Time) (int, error) {
	_ = deadline
	b.mu.Lock()
	if h >= maxFakeConns || !b.tcp[h].inUse || b.tcp[h].closed || b.tcp[h].tx == nil {
		b.mu.Unlock()
		return 0, net.ErrClosed
	}
	tx := b.tcp[h].tx
	b.mu.Unlock()

	n, err := tx.write(src)
	if n > 0 {
		netNotify()
	}
	return n, err
}

func (b *fakeNetBackend) tcpClose(h uint32) error {
	b.mu.Lock()
	if h&(1<<31) != 0 {
		b.closedBit31Count++
		b.mu.Unlock()
		return nil
	}
	if h >= maxFakeConns || !b.tcp[h].inUse || b.tcp[h].closed {
		b.mu.Unlock()
		return nil
	}
	tx := b.tcp[h].tx
	b.tcp[h] = fakeTCPEntry{}
	b.mu.Unlock()

	if tx != nil {
		tx.closeWrite()
	}
	netNotify()
	return nil
}

func (b *fakeNetBackend) udpOpen(raddr, laddr *net.UDPAddr) (uint32, net.UDPAddr, error) {
	_ = raddr
	b.mu.Lock()
	defer b.mu.Unlock()
	b.udpOpenCount++
	if b.forceBit31Next {
		b.forceBit31Next = false
		return (1 << 31) | 4, net.UDPAddr{}, nil
	}
	for i := 0; i < maxFakeUDP; i++ {
		if !b.udp[i].inUse {
			var local net.UDPAddr
			if laddr != nil {
				local = *laddr
			}
			if local.IP == ([4]byte{}) {
				local.IP = b.localIP
			}
			if local.Port == 0 {
				b.nextPort++
				local.Port = b.nextPort
			}
			b.udp[i] = fakeUDPEntry{
				inUse: true,
				local: local,
			}
			return uint32(i), local, nil
		}
	}
	return 0, net.UDPAddr{}, net.ErrClosed
}

func (b *fakeNetBackend) udpReadFrom(h uint32, dst []byte, deadline time.Time) (int, net.UDPAddr, error) {
	_ = deadline
	b.mu.Lock()
	defer b.mu.Unlock()
	if h >= maxFakeUDP || !b.udp[h].inUse || b.udp[h].closed {
		return 0, net.UDPAddr{}, net.ErrClosed
	}
	u := &b.udp[h]
	if len(u.rxQ) == 0 {
		return 0, net.UDPAddr{}, net.ErrWouldBlock
	}
	pkt := u.rxQ[0]
	u.rxQ = u.rxQ[1:]
	n := copy(dst, pkt.data)
	return n, pkt.from, nil
}

func (b *fakeNetBackend) udpWriteTo(h uint32, src []byte, to *net.UDPAddr, deadline time.Time) (int, error) {
	_ = deadline
	b.mu.Lock()
	if h >= maxFakeUDP || !b.udp[h].inUse || b.udp[h].closed || to == nil {
		b.mu.Unlock()
		return 0, net.ErrClosed
	}
	from := b.udp[h].local
	cp := make([]byte, len(src))
	copy(cp, src)
	for i := range b.udp {
		if b.udp[i].inUse && !b.udp[i].closed && b.udp[i].local.Port == to.Port {
			b.udp[i].rxQ = append(b.udp[i].rxQ, fakeUDPDgram{from: from, data: cp})
			break
		}
	}
	b.mu.Unlock()
	netNotify()
	return len(src), nil
}

func (b *fakeNetBackend) udpClose(h uint32) error {
	b.mu.Lock()
	if h&(1<<31) != 0 {
		b.closedBit31Count++
		b.mu.Unlock()
		return nil
	}
	if h < maxFakeUDP {
		b.udp[h] = fakeUDPEntry{}
	}
	b.mu.Unlock()
	netNotify()
	return nil
}

func (b *fakeNetBackend) lookupIPv4(name string, deadline time.Time) ([4]byte, error) {
	_ = deadline
	b.mu.Lock()
	b.lookupCount++
	ip, ok := b.hosts[name]
	b.mu.Unlock()
	if !ok {
		return [4]byte{}, net.ErrDNSNotFound
	}
	return ip, nil
}

func (b *fakeNetBackend) ensureStartPoll() {
	b.mu.Lock()
	b.ensurePolls++
	b.mu.Unlock()
}

func (b *fakeNetBackend) wake() {
	b.mu.Lock()
	b.wakes++
	b.mu.Unlock()
}

var slot0Backend = newFakeNetBackend([4]byte{192, 168, 1, 10}, "slot0.local", [4]byte{192, 168, 1, 50})

//sigo:export mux.slot0TCPDial
func testSlot0TCPDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	return slot0Backend.tcpDial(raddr, laddr, deadline)
}

//sigo:export mux.slot0TCPListen
func testSlot0TCPListen(laddr *net.TCPAddr) (uint32, net.TCPAddr, error) {
	return slot0Backend.tcpListen(laddr)
}

//sigo:export mux.slot0TCPAccept
func testSlot0TCPAccept(lh uint32, deadline time.Time) (uint32, net.TCPAddr, net.TCPAddr, error) {
	return slot0Backend.tcpAccept(lh, deadline)
}

//sigo:export mux.slot0TCPRead
func testSlot0TCPRead(h uint32, b []byte, deadline time.Time) (int, error) {
	return slot0Backend.tcpRead(h, b, deadline)
}

//sigo:export mux.slot0TCPWrite
func testSlot0TCPWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	return slot0Backend.tcpWrite(h, b, deadline)
}

//sigo:export mux.slot0TCPClose
func testSlot0TCPClose(h uint32) error {
	return slot0Backend.tcpClose(h)
}

//sigo:export mux.slot0UDPOpen
func testSlot0UDPOpen(raddr, laddr *net.UDPAddr) (uint32, net.UDPAddr, error) {
	return slot0Backend.udpOpen(raddr, laddr)
}

//sigo:export mux.slot0UDPReadFrom
func testSlot0UDPReadFrom(h uint32, b []byte, deadline time.Time) (int, net.UDPAddr, error) {
	return slot0Backend.udpReadFrom(h, b, deadline)
}

//sigo:export mux.slot0UDPWriteTo
func testSlot0UDPWriteTo(h uint32, b []byte, to *net.UDPAddr, deadline time.Time) (int, error) {
	return slot0Backend.udpWriteTo(h, b, to, deadline)
}

//sigo:export mux.slot0UDPClose
func testSlot0UDPClose(h uint32) error {
	return slot0Backend.udpClose(h)
}

//sigo:export mux.slot0LookupIPv4
func testSlot0LookupIPv4(name string, deadline time.Time) ([4]byte, error) {
	return slot0Backend.lookupIPv4(name, deadline)
}

//sigo:export mux.slot0EnsureStartPoll
func testSlot0EnsureStartPoll() {
	slot0Backend.ensureStartPoll()
}

//sigo:export mux.slot0Wake
func testSlot0Wake() {
	slot0Backend.wake()
}
