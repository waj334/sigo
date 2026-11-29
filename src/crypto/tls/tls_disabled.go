//go:build !enable_tls

package tls

import (
	"net"
	"time"
)

type compiledConfig struct{}

// Close releases any cached native state associated with c.
func (c *Config) Close() error {
	return nil
}

// Conn represents a secured connection. When built without -tags=enable_tls,
// all operations return ErrTLSNotEnabled.
type Conn struct{}

func (c *Conn) Read(b []byte) (int, error)         { return 0, ErrTLSNotEnabled }
func (c *Conn) Write(b []byte) (int, error)        { return 0, ErrTLSNotEnabled }
func (c *Conn) Close() error                       { return ErrTLSNotEnabled }
func (c *Conn) LocalAddr() net.Addr                { return nil }
func (c *Conn) RemoteAddr() net.Addr               { return nil }
func (c *Conn) SetDeadline(t time.Time) error      { return ErrTLSNotEnabled }
func (c *Conn) SetReadDeadline(t time.Time) error  { return ErrTLSNotEnabled }
func (c *Conn) SetWriteDeadline(t time.Time) error { return ErrTLSNotEnabled }

// Handshake runs the client handshake protocol.
func (c *Conn) Handshake() error { return ErrTLSNotEnabled }

// ConnectionState returns basic TLS details about the connection.
func (c *Conn) ConnectionState() ConnectionState { return ConnectionState{} }

// Client returns a new TLS client side connection using conn as the underlying transport.
func Client(conn net.Conn, config *Config) *Conn {
	return &Conn{}
}

// Dial connects to the given network address using net.Dial and initiates a TLS handshake.
func Dial(network, addr string, config *Config) (*Conn, error) {
	return nil, ErrTLSNotEnabled
}

// DialWithDialer connects to the given network address using dialer.Dial and
// initiates a TLS handshake, honoring dialer.Timeout and dialer.Deadline.
func DialWithDialer(dialer *net.Dialer, network, addr string, config *Config) (*Conn, error) {
	return nil, ErrTLSNotEnabled
}
