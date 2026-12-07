//go:build !mux_slot0only && !mux_twoslots

package mux_test

import (
	"errors"
	"net"
	"net/backend/mux"
	"testing"
)

func TestEmptySlotsReturnErrNoStack(t *testing.T) {
	mux.ClearSlot1Subnet()

	if _, err := net.Dial("tcp", "192.168.1.1:80"); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("slot0 Dial tcp = %v, want ErrNoStack", err)
	}
	if _, err := net.Listen("tcp", "0.0.0.0:8080"); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("slot0 Listen tcp = %v, want ErrNoStack", err)
	}
	if _, err := net.ListenUDP("udp", &net.UDPAddr{Port: 9000}); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("slot0 ListenUDP = %v, want ErrNoStack", err)
	}
	if _, err := net.LookupIPv4("host.invalid"); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("slot0 LookupIPv4 = %v, want ErrNoStack", err)
	}

	mux.SetSlot1Subnet([4]byte{10, 0, 0, 0}, [4]byte{255, 0, 0, 0})
	defer mux.ClearSlot1Subnet()

	if _, err := net.Dial("tcp", "10.1.2.3:80"); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("slot1 Dial tcp = %v, want ErrNoStack", err)
	}
	if _, err := net.Listen("tcp", "10.1.2.3:8080"); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("slot1 Listen tcp = %v, want ErrNoStack", err)
	}
	if _, err := net.Dial("udp", "10.1.2.3:9000"); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("slot1 Dial udp = %v, want ErrNoStack", err)
	}
}
