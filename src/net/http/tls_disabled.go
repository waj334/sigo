//go:build !enable_tls

package http

import (
	"errors"
	"net"
	"time"
)

// Client is the HTTP client. A zero Client is usable and uses the default
// dialer and connection pool settings.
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
	// retained in the connection pool. Zero uses defaultMaxIdleTLSConns (1);
	// negative disables TLS pooling.
	MaxIdleTLSConns int

	pool     connPool
	poolInit bool // lazily initialized on first Do
}

func (c *Client) dialTLS(addr string) (net.Conn, error) {
	return nil, errors.New("http: https requires -tags=enable_tls")
}
