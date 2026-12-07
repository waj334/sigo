package tls

import (
	"net"
	"time"
)

// Dial connects to the given network address and initiates a TLS handshake,
// returning the resulting TLS connection.
func Dial(network, addr string, config *Config) (*Conn, error) {
	return DialWithDialer(nil, network, addr, config)
}

// DialWithDialer connects to the given network address honoring dialer's
// Timeout or Deadline across the dial and TLS handshake.
func DialWithDialer(dialer *net.Dialer, network, addr string, config *Config) (*Conn, error) {
	var deadline time.Time
	if dialer != nil {
		if dialer.Timeout > 0 {
			deadline = time.Now().Add(dialer.Timeout)
		}
		if !dialer.Deadline.IsZero() && (deadline.IsZero() || dialer.Deadline.Before(deadline)) {
			deadline = dialer.Deadline
		}
		if !deadline.IsZero() && time.Until(deadline) <= 0 {
			return nil, net.ErrDeadlineExceeded
		}
	}

	cfg := config
	if cfg == nil {
		cfg = &Config{ServerName: extractHost(addr)}
	} else if cfg.ServerName == "" {
		cfg = cfg.Clone()
		cfg.ServerName = extractHost(addr)
	}

	h, err := implDial(network, addr, cfg, deadline)
	if err != nil {
		return nil, err
	}

	return &Conn{
		h:          h,
		remoteAddr: stringAddr{network: network, addr: addr},
	}, nil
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
