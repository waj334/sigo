//go:build mux_twoslots

package mux_test

import (
	"errors"
	"net"
	"net/backend/mux"
	"os"
	"testing"
	"time"
)

var slot1Backend = newFakeNetBackend([4]byte{10, 77, 0, 1}, "slot1.local", [4]byte{10, 77, 0, 50})

//sigo:export mux.slot1TCPDial
func testSlot1TCPDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	return slot1Backend.tcpDial(raddr, laddr, deadline)
}

//sigo:export mux.slot1TCPListen
func testSlot1TCPListen(laddr *net.TCPAddr) (uint32, net.TCPAddr, error) {
	return slot1Backend.tcpListen(laddr)
}

//sigo:export mux.slot1TCPAccept
func testSlot1TCPAccept(lh uint32, deadline time.Time) (uint32, net.TCPAddr, net.TCPAddr, error) {
	return slot1Backend.tcpAccept(lh, deadline)
}

//sigo:export mux.slot1TCPRead
func testSlot1TCPRead(h uint32, b []byte, deadline time.Time) (int, error) {
	return slot1Backend.tcpRead(h, b, deadline)
}

//sigo:export mux.slot1TCPWrite
func testSlot1TCPWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	return slot1Backend.tcpWrite(h, b, deadline)
}

//sigo:export mux.slot1TCPClose
func testSlot1TCPClose(h uint32) error {
	return slot1Backend.tcpClose(h)
}

//sigo:export mux.slot1UDPOpen
func testSlot1UDPOpen(raddr, laddr *net.UDPAddr) (uint32, net.UDPAddr, error) {
	return slot1Backend.udpOpen(raddr, laddr)
}

//sigo:export mux.slot1UDPReadFrom
func testSlot1UDPReadFrom(h uint32, b []byte, deadline time.Time) (int, net.UDPAddr, error) {
	return slot1Backend.udpReadFrom(h, b, deadline)
}

//sigo:export mux.slot1UDPWriteTo
func testSlot1UDPWriteTo(h uint32, b []byte, to *net.UDPAddr, deadline time.Time) (int, error) {
	return slot1Backend.udpWriteTo(h, b, to, deadline)
}

//sigo:export mux.slot1UDPClose
func testSlot1UDPClose(h uint32) error {
	return slot1Backend.udpClose(h)
}

//sigo:export mux.slot1LookupIPv4
func testSlot1LookupIPv4(name string, deadline time.Time) ([4]byte, error) {
	return slot1Backend.lookupIPv4(name, deadline)
}

//sigo:export mux.slot1EnsureStartPoll
func testSlot1EnsureStartPoll() {
	slot1Backend.ensureStartPoll()
}

//sigo:export mux.slot1Wake
func testSlot1Wake() {
	slot1Backend.wake()
}

func TestTwoSlotsSubnetRoutingAndCollidingRawHandles(t *testing.T) {
	if customRouteLinked {
		t.Skip("subnet routing test runs without custom mux.route override")
	}
	slot0Backend.reset()
	slot1Backend.reset()
	mux.SetSlot1Subnet([4]byte{10, 77, 0, 0}, [4]byte{255, 255, 0, 0})
	defer mux.ClearSlot1Subnet()

	// Both listeners allocate raw handle 0 in their respective backends!
	ln0, err := net.Listen("tcp", "0.0.0.0:9100") // unspecified -> slot 0
	if err != nil {
		t.Fatalf("ln0 Listen: %v", err)
	}
	defer ln0.Close()

	ln1, err := net.Listen("tcp", "10.77.0.1:9100") // matches slot 1 subnet -> slot 1
	if err != nil {
		t.Fatalf("ln1 Listen: %v", err)
	}
	defer ln1.Close()

	if slot0Backend.listenCount != 1 || slot1Backend.listenCount != 1 {
		t.Fatalf("listen counts = (%d, %d), want (1, 1)", slot0Backend.listenCount, slot1Backend.listenCount)
	}
	if slot0Backend.ensurePolls == 0 || slot1Backend.ensurePolls == 0 {
		t.Fatalf("ensurePolls = (%d, %d), want both > 0", slot0Backend.ensurePolls, slot1Backend.ensurePolls)
	}

	errCh := make(chan error, 2)
	serveOnce := func(ln net.Listener, prefix string) {
		c, aerr := ln.Accept()
		if aerr != nil {
			errCh <- aerr
			return
		}
		defer c.Close()
		var b [64]byte
		n, rerr := c.Read(b[:])
		if rerr != nil {
			errCh <- rerr
			return
		}
		_, werr := c.Write([]byte(prefix + string(b[:n])))
		errCh <- werr
	}
	go serveOnce(ln0, "S0:")
	go serveOnce(ln1, "S1:")

	// Dial both slots simultaneously (both get raw client handle 1 & server handle 2).
	c0, err := net.Dial("tcp", "192.168.1.10:9100")
	if err != nil {
		t.Fatalf("Dial slot0: %v", err)
	}
	defer c0.Close()

	c1, err := net.Dial("tcp", "10.77.0.1:9100")
	if err != nil {
		t.Fatalf("Dial slot1: %v", err)
	}
	defer c1.Close()

	if slot0Backend.dialCount != 1 || slot1Backend.dialCount != 1 {
		t.Fatalf("dial counts = (%d, %d), want (1, 1)", slot0Backend.dialCount, slot1Backend.dialCount)
	}

	if _, err := c0.Write([]byte("pingA")); err != nil {
		t.Fatalf("c0 Write: %v", err)
	}
	if _, err := c1.Write([]byte("pingB")); err != nil {
		t.Fatalf("c1 Write: %v", err)
	}

	var r0, r1 [64]byte
	n0, err := c0.Read(r0[:])
	if err != nil || string(r0[:n0]) != "S0:pingA" {
		t.Fatalf("c0 Read = (%q, %v), want S0:pingA", string(r0[:n0]), err)
	}
	n1, err := c1.Read(r1[:])
	if err != nil || string(r1[:n1]) != "S1:pingB" {
		t.Fatalf("c1 Read = (%q, %v), want S1:pingB", string(r1[:n1]), err)
	}

	for i := 0; i < 2; i++ {
		if err := <-errCh; err != nil {
			t.Fatalf("server err: %v", err)
		}
	}

	// UDP on both slots simultaneously (raw handle 0 in each backend).
	u0, err := net.ListenUDP("udp", &net.UDPAddr{IP: [4]byte{192, 168, 1, 10}, Port: 9200})
	if err != nil {
		t.Fatalf("u0 ListenUDP: %v", err)
	}
	defer u0.Close()

	u1, err := net.ListenUDP("udp", &net.UDPAddr{IP: [4]byte{10, 77, 0, 1}, Port: 9200})
	if err != nil {
		t.Fatalf("u1 ListenUDP: %v", err)
	}
	defer u1.Close()

	uc0, err := net.Dial("udp", "192.168.1.10:9200")
	if err != nil {
		t.Fatalf("uc0 Dial: %v", err)
	}
	defer uc0.Close()

	uc1, err := net.Dial("udp", "10.77.0.1:9200")
	if err != nil {
		t.Fatalf("uc1 Dial: %v", err)
	}
	defer uc1.Close()

	_, _ = uc0.Write([]byte("udp0"))
	_, _ = uc1.Write([]byte("udp1"))

	n0, _, err = u0.ReadFromUDP(r0[:])
	if err != nil || string(r0[:n0]) != "udp0" {
		t.Fatalf("u0 ReadFromUDP = (%q, %v)", string(r0[:n0]), err)
	}
	n1, _, err = u1.ReadFromUDP(r1[:])
	if err != nil || string(r1[:n1]) != "udp1" {
		t.Fatalf("u1 ReadFromUDP = (%q, %v)", string(r1[:n1]), err)
	}
}

func TestBit31HandleOverflowRejectedAndClosed(t *testing.T) {
	if customRouteLinked {
		t.Skip("handle overflow test runs without custom mux.route override")
	}
	slot0Backend.reset()
	slot1Backend.reset()
	mux.SetSlot1Subnet([4]byte{10, 77, 0, 0}, [4]byte{255, 255, 0, 0})
	defer mux.ClearSlot1Subnet()

	// Slot 0 returning bit-31 handle on Listen, Dial, Accept, and UDPOpen must fail and close raw handle.
	slot0Backend.forceBit31Next = true
	if _, err := net.Listen("tcp", "0.0.0.0:9300"); !errors.Is(err, mux.ErrHandleOverflow) {
		t.Fatalf("slot0 Listen overflow = %v, want ErrHandleOverflow", err)
	}
	slot0Backend.forceBit31Next = true
	if _, err := net.Dial("tcp", "192.168.1.10:9300"); !errors.Is(err, mux.ErrHandleOverflow) {
		t.Fatalf("slot0 Dial overflow = %v, want ErrHandleOverflow", err)
	}
	slot0Backend.forceBit31Next = true
	if _, err := net.ListenUDP("udp", &net.UDPAddr{Port: 9301}); !errors.Is(err, mux.ErrHandleOverflow) {
		t.Fatalf("slot0 UDPOpen overflow = %v, want ErrHandleOverflow", err)
	}
	ln0, err := net.Listen("tcp", "0.0.0.0:9302")
	if err != nil {
		t.Fatalf("slot0 valid Listen: %v", err)
	}
	slot0Backend.forceBit31Next = true
	if _, err := ln0.Accept(); !errors.Is(err, mux.ErrHandleOverflow) {
		t.Fatalf("slot0 Accept overflow = %v, want ErrHandleOverflow", err)
	}
	_ = ln0.Close()
	if slot0Backend.closedBit31Count != 4 {
		t.Fatalf("slot0 closedBit31Count = %d, want 4", slot0Backend.closedBit31Count)
	}

	// Slot 1 returning bit-31 handle on Listen, Dial, Accept, and UDPOpen must also fail and close raw handle.
	slot1Backend.forceBit31Next = true
	if _, err := net.Listen("tcp", "10.77.0.1:9400"); !errors.Is(err, mux.ErrHandleOverflow) {
		t.Fatalf("slot1 Listen overflow = %v, want ErrHandleOverflow", err)
	}
	slot1Backend.forceBit31Next = true
	if _, err := net.Dial("tcp", "10.77.0.1:9400"); !errors.Is(err, mux.ErrHandleOverflow) {
		t.Fatalf("slot1 Dial overflow = %v, want ErrHandleOverflow", err)
	}
	slot1Backend.forceBit31Next = true
	if _, err := net.Dial("udp", "10.77.0.1:9401"); !errors.Is(err, mux.ErrHandleOverflow) {
		t.Fatalf("slot1 UDPOpen overflow = %v, want ErrHandleOverflow", err)
	}
	ln1, err := net.Listen("tcp", "10.77.0.1:9402")
	if err != nil {
		t.Fatalf("slot1 valid Listen: %v", err)
	}
	slot1Backend.forceBit31Next = true
	if _, err := ln1.Accept(); !errors.Is(err, mux.ErrHandleOverflow) {
		t.Fatalf("slot1 Accept overflow = %v, want ErrHandleOverflow", err)
	}
	_ = ln1.Close()
	if slot1Backend.closedBit31Count != 4 {
		t.Fatalf("slot1 closedBit31Count = %d, want 4", slot1Backend.closedBit31Count)
	}
}

func TestDeadlinesAndCloseOnBothSlots(t *testing.T) {
	if customRouteLinked {
		t.Skip("deadlines test runs without custom mux.route override")
	}
	slot0Backend.reset()
	slot1Backend.reset()
	mux.SetSlot1Subnet([4]byte{10, 77, 0, 0}, [4]byte{255, 255, 0, 0})
	defer mux.ClearSlot1Subnet()

	checkSlot := func(name, listenAddr, dialAddr string) {
		t.Helper()
		ln, err := net.Listen("tcp", listenAddr)
		if err != nil {
			t.Fatalf("%s Listen: %v", name, err)
		}
		defer ln.Close()

		srvReady := make(chan net.Conn, 1)
		go func() {
			sc, aerr := ln.Accept()
			if aerr == nil {
				srvReady <- sc
			}
		}()

		cli, err := net.Dial("tcp", dialAddr)
		if err != nil {
			t.Fatalf("%s Dial: %v", name, err)
		}
		srv := <-srvReady
		defer srv.Close()

		// 1. Read deadline expires.
		_ = cli.SetReadDeadline(time.Now().Add(30 * time.Millisecond))
		var b [16]byte
		_, rerr := cli.Read(b[:])
		if !errors.Is(rerr, os.ErrDeadlineExceeded) {
			t.Fatalf("%s Read timeout = %v, want ErrDeadlineExceeded", name, rerr)
		}

		// 2. Concurrent Close unblocks parked Read with net.ErrClosed.
		_ = cli.SetReadDeadline(time.Time{})
		closedErr := make(chan error, 1)
		go func() {
			_, cerr := cli.Read(b[:])
			closedErr <- cerr
		}()
		time.Sleep(20 * time.Millisecond)
		_ = cli.Close()
		if cerr := <-closedErr; !errors.Is(cerr, net.ErrClosed) {
			t.Fatalf("%s Read after Close = %v, want net.ErrClosed", name, cerr)
		}
	}

	checkSlot("slot0", "0.0.0.0:9500", "192.168.1.10:9500")
	checkSlot("slot1", "10.77.0.1:9501", "10.77.0.1:9501")
}
