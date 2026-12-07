//go:build enable_tls

package tls

import (
	"errors"
	"io"
	"net"
	"sync"
	"testing"
	"time"
)

type captureConn struct {
	mu     sync.Mutex
	tx     []byte
	closed bool
}

func (c *captureConn) Read(b []byte) (int, error) {
	_ = b
	return 0, io.EOF
}

func (c *captureConn) Write(b []byte) (int, error) {
	c.mu.Lock()
	c.tx = append(c.tx, b...)
	c.mu.Unlock()
	return len(b), nil
}

func (c *captureConn) Close() error {
	c.mu.Lock()
	c.closed = true
	c.mu.Unlock()
	return nil
}

func (c *captureConn) LocalAddr() net.Addr                { return &net.TCPAddr{IP: [4]byte{127, 0, 0, 1}, Port: 50000} }
func (c *captureConn) RemoteAddr() net.Addr               { return &net.TCPAddr{IP: [4]byte{93, 184, 216, 34}, Port: 443} }
func (c *captureConn) SetDeadline(t time.Time) error      { _ = t; return nil }
func (c *captureConn) SetReadDeadline(t time.Time) error  { _ = t; return nil }
func (c *captureConn) SetWriteDeadline(t time.Time) error { _ = t; return nil }

func TestMbedTLSWeakDefaults(t *testing.T) {
	// 1. implDial reaches mbedTLS default -> net.Dial -> net.ErrNoStack (no net backend linked).
	if _, err := Dial("tcp", "10.0.0.1:443", nil); !errors.Is(err, net.ErrNoStack) {
		t.Fatalf("Dial without net stack: got %v, want net.ErrNoStack", err)
	}

	// 2. implClient + implHandshake fail closed without entropy source.
	SetEntropySource(nil)
	raw1 := &captureConn{}
	c1 := Client(raw1, &Config{ServerName: "example.com", InsecureSkipVerify: true})
	if err := c1.Handshake(); !errors.Is(err, ErrNoEntropySource) {
		t.Fatalf("Handshake without entropy: got %v, want ErrNoEntropySource", err)
	}
	_ = c1.Close()

	// 3. With deterministic entropy source, implRead / implWrite / implHandshake
	// reach mbedTLS and emit an authentic TLS ClientHello record (0x16 0x03 ...).
	var seed byte = 1
	SetEntropySource(func(dst []byte) error {
		for i := range dst {
			dst[i] = seed
			seed += 17
		}
		return nil
	})
	defer SetEntropySource(nil)

	raw2 := &captureConn{}
	cfg := &Config{
		ServerName:         "example.com",
		InsecureSkipVerify: true,
		MinVersion:         VersionTLS12,
		MaxVersion:         VersionTLS12,
	}
	defer cfg.Close()

	c2 := Client(raw2, cfg)
	var buf [32]byte
	_, err := c2.Read(buf[:])
	if err == nil {
		t.Fatal("Read on EOF transport unexpectedly succeeded")
	}
	if len(raw2.tx) < 5 || raw2.tx[0] != 0x16 || raw2.tx[1] != 0x03 {
		t.Fatalf("expected TLS Handshake record (0x16 0x03), got %d bytes: % x", len(raw2.tx), raw2.tx)
	}

	// Exercise implWrite, implState, and implClose as well so all 7 symbols are referenced.
	_, _ = c2.Write([]byte("ping"))
	st := c2.ConnectionState()
	if st.HandshakeComplete {
		t.Fatalf("unexpected HandshakeComplete on aborted handshake")
	}
	if err := c2.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if !raw2.closed {
		t.Fatalf("expected underlying transport to be closed")
	}
}
