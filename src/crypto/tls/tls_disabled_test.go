//go:build !enable_tls

package tls

import (
	"errors"
	"testing"
)

func TestDisabledWeakDefaults(t *testing.T) {
	if _, err := Dial("tcp", "10.0.0.1:443", nil); !errors.Is(err, ErrTLSDisabled) {
		t.Fatalf("Dial: got %v, want ErrTLSDisabled", err)
	}
	c := Client(nil, nil)
	if err := c.Handshake(); !errors.Is(err, ErrTLSDisabled) {
		t.Fatalf("Handshake: got %v, want ErrTLSDisabled", err)
	}
	var b [8]byte
	if _, err := c.Read(b[:]); !errors.Is(err, ErrTLSDisabled) {
		t.Fatalf("Read: got %v, want ErrTLSDisabled", err)
	}
	if _, err := c.Write(b[:]); !errors.Is(err, ErrTLSDisabled) {
		t.Fatalf("Write: got %v, want ErrTLSDisabled", err)
	}
	_ = c.ConnectionState()
	if err := c.Close(); !errors.Is(err, ErrTLSDisabled) {
		t.Fatalf("Close: got %v, want ErrTLSDisabled", err)
	}
}
