//go:build enable_tls

package tls

import (
	"net"
	"time"
)

// Dial connects to the given network address using net.Dial and then initiates
// a TLS handshake, returning the resulting TLS connection.
func Dial(network, addr string, config *Config) (*Conn, error) {
	return DialWithDialer(new(net.Dialer), network, addr, config)
}

// DialWithDialer connects to the given network address using dialer.Dial and
// then initiates a TLS handshake, returning the resulting TLS connection.
//
// Any Timeout or Deadline specified in dialer is applied as a single budget
// across both the TCP dial and the TLS handshake, and cleared once the
// handshake succeeds.
func DialWithDialer(dialer *net.Dialer, network, addr string, config *Config) (*Conn, error) {
	if dialer == nil {
		dialer = new(net.Dialer)
	}

	var deadline time.Time
	if dialer.Timeout > 0 {
		deadline = time.Now().Add(dialer.Timeout)
	}
	if !dialer.Deadline.IsZero() && (deadline.IsZero() || dialer.Deadline.Before(deadline)) {
		deadline = dialer.Deadline
	}

	// Copy the dialer with an absolute Deadline so the TCP dial and TLS
	// handshake share one timeout budget without double-counting Timeout.
	d := *dialer
	if !deadline.IsZero() {
		d.Timeout = 0
		d.Deadline = deadline
	}

	rawConn, err := d.Dial(network, addr)
	if err != nil {
		return nil, err
	}

	if config == nil {
		config = &Config{}
	}

	serverName := config.ServerName
	if serverName == "" {
		serverName = extractHost(addr)
	}

	c := newClientConn(rawConn, config, serverName, addr)

	if !deadline.IsZero() {
		if err := rawConn.SetDeadline(deadline); err != nil {
			_ = rawConn.Close()
			return nil, err
		}
	}

	if err := c.Handshake(); err != nil {
		_ = c.Close()
		return nil, err
	}

	if !deadline.IsZero() {
		if err := rawConn.SetDeadline(time.Time{}); err != nil {
			_ = c.Close()
			return nil, err
		}
	}

	return c, nil
}

// extractHost returns the host portion of a "host:port" (or "[ipv6]:port") address.
func extractHost(addr string) string {
	if len(addr) == 0 {
		return ""
	}
	if addr[0] == '[' {
		for i := 1; i < len(addr); i++ {
			if addr[i] == ']' {
				return addr[1:i]
			}
		}
		return addr
	}
	for i := len(addr) - 1; i >= 0; i-- {
		if addr[i] == ':' {
			return addr[:i]
		}
	}
	return addr
}
