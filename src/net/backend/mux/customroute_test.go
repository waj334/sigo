//go:build mux_twoslots && mux_customroute

package mux_test

import (
	"net"
	"net/backend/mux"
	"testing"
)

const customRouteLinked = true

// Strong mux.route replacement: sends unspecified/DNS ([4]byte{}) and odd last
// octets to slot 1, and even non-zero last octets to slot 0, ignoring
// SetSlot1Subnet.
//
//sigo:export mux.route
func customMuxRoute(raddr [4]byte) int {
	if raddr == ([4]byte{}) || raddr[3]%2 == 1 {
		return 1
	}
	return 0
}

func TestReplacedMuxRoute(t *testing.T) {
	slot0Backend.reset()
	slot1Backend.reset()
	// Configure a subnet that would normally send 192.168.1.x to slot 1, to
	// prove our strong mux.route completely replaces the default implementation.
	mux.SetSlot1Subnet([4]byte{192, 168, 1, 0}, [4]byte{255, 255, 255, 0})
	defer mux.ClearSlot1Subnet()

	// LookupIPv4 passes [4]byte{} -> customMuxRoute returns slot 1!
	ip, err := net.LookupIPv4("slot1.local")
	if err != nil || ip != ([4]byte{10, 77, 0, 50}) {
		t.Fatalf("LookupIPv4(slot1.local) = (%v, %v), want 10.77.0.50", ip, err)
	}
	if slot1Backend.lookupCount != 1 || slot0Backend.lookupCount != 0 {
		t.Fatalf("lookup counts = (slot0=%d, slot1=%d), want (0, 1)", slot0Backend.lookupCount, slot1Backend.lookupCount)
	}

	// Even last octet (192.168.1.10) -> customMuxRoute returns slot 0!
	ln0, err := net.Listen("tcp", "192.168.1.10:9600")
	if err != nil {
		t.Fatalf("ln0 Listen: %v", err)
	}
	defer ln0.Close()

	// Odd last octet (172.16.0.3) -> customMuxRoute returns slot 1!
	ln1, err := net.Listen("tcp", "172.16.0.3:9600")
	if err != nil {
		t.Fatalf("ln1 Listen: %v", err)
	}
	defer ln1.Close()

	if slot0Backend.listenCount != 1 || slot1Backend.listenCount != 1 {
		t.Fatalf("listen counts = (%d, %d), want (1, 1)", slot0Backend.listenCount, slot1Backend.listenCount)
	}
}
