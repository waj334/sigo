//go:build mux_slot0only

package mux_test

import (
	"errors"
	"net"
	"net/backend/mux"
	"testing"
)

func TestSlot0BoundSlot1Empty(t *testing.T) {
	slot0Backend.reset()
	mux.SetSlot1Subnet([4]byte{10, 99, 0, 0}, [4]byte{255, 255, 0, 0})
	defer mux.ClearSlot1Subnet()

	// Slot 1 remains unbound -> ErrNoStack.
	if _, err := net.Dial("tcp", "10.99.1.2:80"); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("empty slot1 Dial = %v, want ErrNoStack", err)
	}
	if _, err := net.Listen("tcp", "10.99.0.1:8080"); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("empty slot1 Listen = %v, want ErrNoStack", err)
	}
	if _, err := net.Dial("udp", "10.99.1.2:53"); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("empty slot1 Dial udp = %v, want ErrNoStack", err)
	}

	// Slot 0 works normally.
	ln, err := net.Listen("tcp", ":7001")
	if err != nil {
		t.Fatalf("slot0 Listen: %v", err)
	}
	defer ln.Close()

	done := make(chan error, 1)
	go func() {
		c, aerr := ln.Accept()
		if aerr != nil {
			done <- aerr
			return
		}
		defer c.Close()
		var buf [32]byte
		n, rerr := c.Read(buf[:])
		if rerr != nil {
			done <- rerr
			return
		}
		_, werr := c.Write(buf[:n])
		done <- werr
	}()

	cli, err := net.Dial("tcp", "192.168.1.10:7001")
	if err != nil {
		t.Fatalf("slot0 Dial: %v", err)
	}
	if _, err := cli.Write([]byte("slot0-ok")); err != nil {
		t.Fatalf("slot0 Write: %v", err)
	}
	var rx [32]byte
	n, err := cli.Read(rx[:])
	if err != nil || string(rx[:n]) != "slot0-ok" {
		t.Fatalf("slot0 Read = (%q, %v)", string(rx[:n]), err)
	}
	_ = cli.Close()
	if err := <-done; err != nil {
		t.Fatalf("slot0 server: %v", err)
	}
}
