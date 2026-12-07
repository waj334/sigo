//go:build !net_pipetest

package net

import (
	"errors"
	"os"
	"testing"
	"time"
)

func TestWeakDefaultsReturnErrNoStack(t *testing.T) {
	if _, err := Dial("tcp", "10.0.0.1:80"); !errors.Is(err, ErrNoStack) {
		t.Fatalf("Dial tcp: got %v, want ErrNoStack", err)
	}
	if _, err := Listen("tcp", ":8080"); !errors.Is(err, ErrNoStack) {
		t.Fatalf("Listen tcp: got %v, want ErrNoStack", err)
	}
	if _, err := Dial("udp", "10.0.0.1:53"); !errors.Is(err, ErrNoStack) {
		t.Fatalf("Dial udp: got %v, want ErrNoStack", err)
	}
	if _, err := ListenPacket("udp", ":5353"); !errors.Is(err, ErrNoStack) {
		t.Fatalf("ListenPacket udp: got %v, want ErrNoStack", err)
	}
	if _, err := LookupIPv4("example.com"); !errors.Is(err, ErrNoStack) {
		t.Fatalf("LookupIPv4 hostname: got %v, want ErrNoStack", err)
	}

	// Literal IPv4 fast path does not touch the backend.
	ip, err := LookupIPv4("192.168.4.1")
	if err != nil {
		t.Fatalf("LookupIPv4 literal: unexpected error %v", err)
	}
	if ip != ([4]byte{192, 168, 4, 1}) {
		t.Fatalf("LookupIPv4 literal: got %v", ip)
	}

	// Expired dial deadline fails before calling the backend.
	d := Dialer{Deadline: time.Now().Add(-time.Second)}
	_, err = d.Dial("tcp", "10.0.0.1:80")
	if !errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatalf("expired Dial: got %v, want os.ErrDeadlineExceeded", err)
	}
}
