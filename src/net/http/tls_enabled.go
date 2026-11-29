//go:build enable_tls

package http

import (
	"crypto/tls"
	"net"
	"time"
)

// Client is the HTTP/HTTPS client. A zero Client is usable and uses the
// default dialer and connection pool settings.
type Client struct {
	// Dial is the function used to create new connections.
	// If nil, net.Dial is used.
	Dial DialFunc

	// IdleTTL is the maximum time a pooled idle conn may sit before
	// it's discarded on next access. Zero means defaultIdleTTL (30s).
	// Negative means no expiry (not recommended — eventually you'll
	// race with a server-side timeout).
	IdleTTL time.Duration

	// MaxRetries is the number of times Do will retry a request that
	// fails on a stale pooled connection. Only idempotent methods are
	// retried. Default is 1, which is sufficient — if a freshly dialed
	// conn also fails, the issue is not staleness.
	MaxRetries int

	// MaxIdleTLSConns caps the number of idle HTTPS (TLS) connections
	// retained in the connection pool. Zero uses defaultMaxIdleTLSConns (1)
	// to bound idle TLS buffer SRAM; negative disables TLS pooling.
	MaxIdleTLSConns int

	// TLSConfig specifies the TLS configuration to use for https requests.
	// If nil, a default configuration is used.
	TLSConfig *tls.Config

	// DialTLS, if non-nil, overrides the default TLS dialer for https requests.
	DialTLS DialFunc

	pool     connPool
	poolInit bool // lazily initialized on first Do
}

func (c *Client) dialTLS(addr string) (net.Conn, error) {
	if c.DialTLS != nil {
		return c.DialTLS("tcp", addr)
	}
	if c.Dial != nil {
		rawConn, err := c.Dial("tcp", addr)
		if err != nil {
			return nil, err
		}
		cfg := c.TLSConfig
		if cfg == nil {
			cfg = &tls.Config{ServerName: stripPort(addr)}
		} else if cfg.ServerName == "" {
			cfg = cfg.Clone()
			cfg.ServerName = stripPort(addr)
		}
		tc := tls.Client(rawConn, cfg)
		if err := tc.Handshake(); err != nil {
			_ = tc.Close()
			return nil, err
		}
		return tc, nil
	}
	return tls.Dial("tcp", addr, c.TLSConfig)
}

func stripPort(addr string) string {
	for i := len(addr) - 1; i >= 0; i-- {
		if addr[i] == ':' {
			return addr[:i]
		}
	}
	return addr
}
