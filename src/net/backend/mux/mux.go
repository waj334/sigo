// Package mux multiplexes two link-time network backends behind net's stack*
// entry points without interface or function-pointer dispatch.
//
// Import net/backend/mux in place of a single backend's bind package when a
// board has two network stacks (for example, two TCP/IP offload controllers on
// a microcontroller with too little RAM for lwIP):
//
//	import "net/backend/mux"
//
// The board or application supplies strong definitions of mux.slot0* and/or
// mux.slot1* (each taking and returning raw 31-bit backend handles < 1<<31).
// Handles returned by slot 1 are tagged with bit 31; every handle-taking
// net.stack* function tests bit 31, clears it, and calls the corresponding slot
// symbol directly.
//
// Outbound operations (TCP dial, UDP open, and DNS lookup) select a slot via
// the weak symbol mux.route(raddr [4]byte) int. By default, addresses matching
// the subnet configured by SetSlot1Subnet route to slot 1 and all other
// addresses route to slot 0. Applications may override mux.route at link time
// with a strong definition.
package mux

import (
	"errors"
	"net"
	"sync/atomic"
	"time"
)

const slot1Bit uint32 = 1 << 31

// ErrHandleOverflow is returned when a slot backend returns a raw handle with
// bit 31 already set, violating net.MaxStackHandle.
var ErrHandleOverflow = errors.New("mux: slot handle uses reserved bit 31")

var (
	slot1Subnet    atomic.Uint64 // high 32: (ip & mask), low 32: mask
	slot1SubnetSet atomic.Uint32
)

func ipToUint32(ip [4]byte) uint32 {
	return uint32(ip[0])<<24 | uint32(ip[1])<<16 | uint32(ip[2])<<8 | uint32(ip[3])
}

// SetSlot1Subnet configures the default mux.route policy to direct IPv4
// addresses matching ip/mask to slot 1 and all other addresses to slot 0.
func SetSlot1Subnet(ip, mask [4]byte) {
	m := ipToUint32(mask)
	n := ipToUint32(ip) & m
	slot1Subnet.Store((uint64(n) << 32) | uint64(m))
	slot1SubnetSet.Store(1)
}

// ClearSlot1Subnet disables subnet routing to slot 1 so the default mux.route
// directs all traffic to slot 0.
func ClearSlot1Subnet() {
	slot1SubnetSet.Store(0)
	slot1Subnet.Store(0)
}

// route chooses slot 0 or slot 1 for an IPv4 target address. Applications may
// replace this weak definition with a strong //sigo:export mux.route function.
//
//sigo:export mux.route
//sigo:linkage weak
func route(raddr [4]byte) int {
	if raddr == ([4]byte{}) || slot1SubnetSet.Load() == 0 {
		return 0
	}
	packed := slot1Subnet.Load()
	net32 := uint32(packed >> 32)
	mask32 := uint32(packed)
	if (ipToUint32(raddr) & mask32) == net32 {
		return 1
	}
	return 0
}

func pickSlot(ip [4]byte) int {
	if route(ip) == 1 {
		return 1
	}
	return 0
}

// --- Strong net.stack* exports ---

//sigo:export net.stackTCPDial
func stackTCPDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	var dst [4]byte
	if raddr != nil {
		dst = raddr.IP
	}
	if pickSlot(dst) == 1 {
		h, local, err := slot1TCPDial(raddr, laddr, deadline)
		if err != nil {
			return 0, net.TCPAddr{}, err
		}
		if h&slot1Bit != 0 {
			_ = slot1TCPClose(h)
			return 0, net.TCPAddr{}, ErrHandleOverflow
		}
		return h | slot1Bit, local, nil
	}
	h, local, err := slot0TCPDial(raddr, laddr, deadline)
	if err != nil {
		return 0, net.TCPAddr{}, err
	}
	if h&slot1Bit != 0 {
		_ = slot0TCPClose(h)
		return 0, net.TCPAddr{}, ErrHandleOverflow
	}
	return h, local, nil
}

//sigo:export net.stackTCPListen
func stackTCPListen(laddr *net.TCPAddr) (uint32, net.TCPAddr, error) {
	slot := 0
	if laddr != nil && laddr.IP != ([4]byte{}) {
		slot = pickSlot(laddr.IP)
	}
	if slot == 1 {
		h, local, err := slot1TCPListen(laddr)
		if err != nil {
			return 0, net.TCPAddr{}, err
		}
		if h&slot1Bit != 0 {
			_ = slot1TCPClose(h)
			return 0, net.TCPAddr{}, ErrHandleOverflow
		}
		return h | slot1Bit, local, nil
	}
	h, local, err := slot0TCPListen(laddr)
	if err != nil {
		return 0, net.TCPAddr{}, err
	}
	if h&slot1Bit != 0 {
		_ = slot0TCPClose(h)
		return 0, net.TCPAddr{}, ErrHandleOverflow
	}
	return h, local, nil
}

//sigo:export net.stackTCPAccept
func stackTCPAccept(lh uint32, deadline time.Time) (uint32, net.TCPAddr, net.TCPAddr, error) {
	if lh&slot1Bit != 0 {
		h, local, remote, err := slot1TCPAccept(lh&^slot1Bit, deadline)
		if err != nil {
			return 0, net.TCPAddr{}, net.TCPAddr{}, err
		}
		if h&slot1Bit != 0 {
			_ = slot1TCPClose(h)
			return 0, net.TCPAddr{}, net.TCPAddr{}, ErrHandleOverflow
		}
		return h | slot1Bit, local, remote, nil
	}
	h, local, remote, err := slot0TCPAccept(lh, deadline)
	if err != nil {
		return 0, net.TCPAddr{}, net.TCPAddr{}, err
	}
	if h&slot1Bit != 0 {
		_ = slot0TCPClose(h)
		return 0, net.TCPAddr{}, net.TCPAddr{}, ErrHandleOverflow
	}
	return h, local, remote, nil
}

//sigo:export net.stackTCPRead
func stackTCPRead(h uint32, b []byte, deadline time.Time) (int, error) {
	if h&slot1Bit != 0 {
		return slot1TCPRead(h&^slot1Bit, b, deadline)
	}
	return slot0TCPRead(h, b, deadline)
}

//sigo:export net.stackTCPWrite
func stackTCPWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	if h&slot1Bit != 0 {
		return slot1TCPWrite(h&^slot1Bit, b, deadline)
	}
	return slot0TCPWrite(h, b, deadline)
}

//sigo:export net.stackTCPClose
func stackTCPClose(h uint32) error {
	if h&slot1Bit != 0 {
		return slot1TCPClose(h &^ slot1Bit)
	}
	return slot0TCPClose(h)
}

//sigo:export net.stackUDPOpen
func stackUDPOpen(raddr, laddr *net.UDPAddr) (uint32, net.UDPAddr, error) {
	var target [4]byte
	if raddr != nil && raddr.IP != ([4]byte{}) {
		target = raddr.IP
	} else if laddr != nil && laddr.IP != ([4]byte{}) {
		target = laddr.IP
	}
	if pickSlot(target) == 1 {
		h, local, err := slot1UDPOpen(raddr, laddr)
		if err != nil {
			return 0, net.UDPAddr{}, err
		}
		if h&slot1Bit != 0 {
			_ = slot1UDPClose(h)
			return 0, net.UDPAddr{}, ErrHandleOverflow
		}
		return h | slot1Bit, local, nil
	}
	h, local, err := slot0UDPOpen(raddr, laddr)
	if err != nil {
		return 0, net.UDPAddr{}, err
	}
	if h&slot1Bit != 0 {
		_ = slot0UDPClose(h)
		return 0, net.UDPAddr{}, ErrHandleOverflow
	}
	return h, local, nil
}

//sigo:export net.stackUDPReadFrom
func stackUDPReadFrom(h uint32, b []byte, deadline time.Time) (int, net.UDPAddr, error) {
	if h&slot1Bit != 0 {
		return slot1UDPReadFrom(h&^slot1Bit, b, deadline)
	}
	return slot0UDPReadFrom(h, b, deadline)
}

//sigo:export net.stackUDPWriteTo
func stackUDPWriteTo(h uint32, b []byte, to *net.UDPAddr, deadline time.Time) (int, error) {
	if h&slot1Bit != 0 {
		return slot1UDPWriteTo(h&^slot1Bit, b, to, deadline)
	}
	return slot0UDPWriteTo(h, b, to, deadline)
}

//sigo:export net.stackUDPClose
func stackUDPClose(h uint32) error {
	if h&slot1Bit != 0 {
		return slot1UDPClose(h &^ slot1Bit)
	}
	return slot0UDPClose(h)
}

//sigo:export net.stackLookupIPv4
func stackLookupIPv4(name string, deadline time.Time) ([4]byte, error) {
	if pickSlot([4]byte{}) == 1 {
		return slot1LookupIPv4(name, deadline)
	}
	return slot0LookupIPv4(name, deadline)
}

//sigo:export net.stackEnsureStartPoll
func stackEnsureStartPoll() {
	slot0EnsureStartPoll()
	slot1EnsureStartPoll()
}

//sigo:export net.stackWake
func stackWake() {
	slot0Wake()
	slot1Wake()
}

// --- Weak slot 0 entry points ---

//sigo:export mux.slot0TCPDial
//sigo:linkage weak
func slot0TCPDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	_, _, _ = raddr, laddr, deadline
	return 0, net.TCPAddr{}, net.ErrNoStack
}

//sigo:export mux.slot0TCPListen
//sigo:linkage weak
func slot0TCPListen(laddr *net.TCPAddr) (uint32, net.TCPAddr, error) {
	_ = laddr
	return 0, net.TCPAddr{}, net.ErrNoStack
}

//sigo:export mux.slot0TCPAccept
//sigo:linkage weak
func slot0TCPAccept(lh uint32, deadline time.Time) (uint32, net.TCPAddr, net.TCPAddr, error) {
	_, _ = lh, deadline
	return 0, net.TCPAddr{}, net.TCPAddr{}, net.ErrNoStack
}

//sigo:export mux.slot0TCPRead
//sigo:linkage weak
func slot0TCPRead(h uint32, b []byte, deadline time.Time) (int, error) {
	_, _, _ = h, b, deadline
	return 0, net.ErrNoStack
}

//sigo:export mux.slot0TCPWrite
//sigo:linkage weak
func slot0TCPWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	_, _, _ = h, b, deadline
	return 0, net.ErrNoStack
}

//sigo:export mux.slot0TCPClose
//sigo:linkage weak
func slot0TCPClose(h uint32) error {
	_ = h
	return net.ErrNoStack
}

//sigo:export mux.slot0UDPOpen
//sigo:linkage weak
func slot0UDPOpen(raddr, laddr *net.UDPAddr) (uint32, net.UDPAddr, error) {
	_, _ = raddr, laddr
	return 0, net.UDPAddr{}, net.ErrNoStack
}

//sigo:export mux.slot0UDPReadFrom
//sigo:linkage weak
func slot0UDPReadFrom(h uint32, b []byte, deadline time.Time) (int, net.UDPAddr, error) {
	_, _, _ = h, b, deadline
	return 0, net.UDPAddr{}, net.ErrNoStack
}

//sigo:export mux.slot0UDPWriteTo
//sigo:linkage weak
func slot0UDPWriteTo(h uint32, b []byte, to *net.UDPAddr, deadline time.Time) (int, error) {
	_, _, _, _ = h, b, to, deadline
	return 0, net.ErrNoStack
}

//sigo:export mux.slot0UDPClose
//sigo:linkage weak
func slot0UDPClose(h uint32) error {
	_ = h
	return net.ErrNoStack
}

//sigo:export mux.slot0LookupIPv4
//sigo:linkage weak
func slot0LookupIPv4(name string, deadline time.Time) ([4]byte, error) {
	_, _ = name, deadline
	return [4]byte{}, net.ErrNoStack
}

//sigo:export mux.slot0EnsureStartPoll
//sigo:linkage weak
func slot0EnsureStartPoll() {}

//sigo:export mux.slot0Wake
//sigo:linkage weak
func slot0Wake() {}

// --- Weak slot 1 entry points ---

//sigo:export mux.slot1TCPDial
//sigo:linkage weak
func slot1TCPDial(raddr, laddr *net.TCPAddr, deadline time.Time) (uint32, net.TCPAddr, error) {
	_, _, _ = raddr, laddr, deadline
	return 0, net.TCPAddr{}, net.ErrNoStack
}

//sigo:export mux.slot1TCPListen
//sigo:linkage weak
func slot1TCPListen(laddr *net.TCPAddr) (uint32, net.TCPAddr, error) {
	_ = laddr
	return 0, net.TCPAddr{}, net.ErrNoStack
}

//sigo:export mux.slot1TCPAccept
//sigo:linkage weak
func slot1TCPAccept(lh uint32, deadline time.Time) (uint32, net.TCPAddr, net.TCPAddr, error) {
	_, _ = lh, deadline
	return 0, net.TCPAddr{}, net.TCPAddr{}, net.ErrNoStack
}

//sigo:export mux.slot1TCPRead
//sigo:linkage weak
func slot1TCPRead(h uint32, b []byte, deadline time.Time) (int, error) {
	_, _, _ = h, b, deadline
	return 0, net.ErrNoStack
}

//sigo:export mux.slot1TCPWrite
//sigo:linkage weak
func slot1TCPWrite(h uint32, b []byte, deadline time.Time) (int, error) {
	_, _, _ = h, b, deadline
	return 0, net.ErrNoStack
}

//sigo:export mux.slot1TCPClose
//sigo:linkage weak
func slot1TCPClose(h uint32) error {
	_ = h
	return net.ErrNoStack
}

//sigo:export mux.slot1UDPOpen
//sigo:linkage weak
func slot1UDPOpen(raddr, laddr *net.UDPAddr) (uint32, net.UDPAddr, error) {
	_, _ = raddr, laddr
	return 0, net.UDPAddr{}, net.ErrNoStack
}

//sigo:export mux.slot1UDPReadFrom
//sigo:linkage weak
func slot1UDPReadFrom(h uint32, b []byte, deadline time.Time) (int, net.UDPAddr, error) {
	_, _, _ = h, b, deadline
	return 0, net.UDPAddr{}, net.ErrNoStack
}

//sigo:export mux.slot1UDPWriteTo
//sigo:linkage weak
func slot1UDPWriteTo(h uint32, b []byte, to *net.UDPAddr, deadline time.Time) (int, error) {
	_, _, _, _ = h, b, to, deadline
	return 0, net.ErrNoStack
}

//sigo:export mux.slot1UDPClose
//sigo:linkage weak
func slot1UDPClose(h uint32) error {
	_ = h
	return net.ErrNoStack
}

//sigo:export mux.slot1LookupIPv4
//sigo:linkage weak
func slot1LookupIPv4(name string, deadline time.Time) ([4]byte, error) {
	_, _ = name, deadline
	return [4]byte{}, net.ErrNoStack
}

//sigo:export mux.slot1EnsureStartPoll
//sigo:linkage weak
func slot1EnsureStartPoll() {}

//sigo:export mux.slot1Wake
//sigo:linkage weak
func slot1Wake() {}
