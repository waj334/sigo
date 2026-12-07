package tls

import (
	"crypto/x509"
	"errors"
	"sync"
	"unsafe"
)

// TLS protocol version constants.
const (
	VersionTLS12 uint16 = 0x0303
	VersionTLS13 uint16 = 0x0304
)

// Sentinel errors returned by crypto/tls operations.
var (
	// ErrTLSNotEnabled is returned when TLS is invoked in a binary built
	// without -tags=enable_tls and no offload backend is linked.
	ErrTLSNotEnabled = errors.New("tls: support not enabled (rebuild with -tags=enable_tls)")

	// ErrTLSDisabled is an alias for ErrTLSNotEnabled.
	ErrTLSDisabled = ErrTLSNotEnabled

	// ErrNoEntropySource is returned when a handshake or key operation is
	// attempted before SetEntropySource has been configured, or when the
	// registered entropy source fails.
	ErrNoEntropySource = errors.New("tls: no entropy source configured (call tls.SetEntropySource)")

	// ErrHandshakeFailed is wrapped by errors returned when a TLS handshake fails.
	ErrHandshakeFailed = errors.New("tls: handshake failed")

	// ErrCertVerifyFailed is wrapped by errors returned when server certificate
	// verification fails.
	ErrCertVerifyFailed = errors.New("tls: certificate verification failed")

	// ErrClosed is returned on operations against a closed TLS connection.
	ErrClosed = errors.New("tls: use of closed connection")

	// ErrUnsupported is returned by CryptoProvider or Signer hooks to request
	// transparent fallback to Mbed TLS software crypto, or when an unsupported
	// TLS option is requested.
	ErrUnsupported = errors.New("tls: operation not supported")
)

// Certificate is a chain of one or more certificates, leaf first, paired with
// either a software private key or a hardware-backed opaque Signer.
type Certificate struct {
	// Certificate holds one or more PEM- or DER-encoded X.509 certificates,
	// leaf certificate first followed by any intermediate CA certificates.
	Certificate [][]byte

	// PrivateKey holds a PEM- or DER-encoded private key used for software
	// signing. Ignored when Signer is non-nil.
	PrivateKey []byte

	// Signer is an optional hardware-backed opaque private key (for example,
	// a locked ATECC608A slot) that never exports private key material.
	Signer Signer
}

// CertificateRequestInfo contains context passed to Config.GetClientCertificate.
type CertificateRequestInfo struct {
	// ServerName is the SNI hostname associated with the connection, if any.
	ServerName string
}

// ClientSessionState contains the serialized state needed to resume a TLS session.
type ClientSessionState struct {
	ticket []byte
}

// ClientSessionCache is a cache of ClientSessionState objects that can be used
// by a client to resume a TLS session with a given server.
type ClientSessionCache interface {
	// Get searches for a ClientSessionState associated with the given key.
	Get(sessionKey string) (session *ClientSessionState, ok bool)

	// Put adds the ClientSessionState to the cache with the given key.
	// Passing a nil session deletes any cached entry for sessionKey.
	Put(sessionKey string, cs *ClientSessionState)
}

type lruEntry struct {
	key   string
	state *ClientSessionState
}

type lruSessionCache struct {
	mu       sync.Mutex
	capacity int
	entries  []lruEntry // most recently used at index 0
}

// NewLRUClientSessionCache returns a ClientSessionCache with the given
// capacity that uses an LRU strategy. If capacity is <= 0, a default capacity
// of 8 entries is used.
func NewLRUClientSessionCache(capacity int) ClientSessionCache {
	if capacity <= 0 {
		capacity = 8
	}
	return &lruSessionCache{
		capacity: capacity,
	}
}

func (c *lruSessionCache) Get(sessionKey string) (*ClientSessionState, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	for i := range c.entries {
		if c.entries[i].key == sessionKey {
			entry := c.entries[i]
			if i > 0 {
				copy(c.entries[1:i+1], c.entries[0:i])
				c.entries[0] = entry
			}
			return entry.state, true
		}
	}
	return nil, false
}

func (c *lruSessionCache) Put(sessionKey string, cs *ClientSessionState) {
	c.mu.Lock()
	defer c.mu.Unlock()

	for i := range c.entries {
		if c.entries[i].key == sessionKey {
			if cs == nil {
				c.entries = append(c.entries[:i], c.entries[i+1:]...)
				return
			}
			c.entries[i].state = cs
			if i > 0 {
				entry := c.entries[i]
				copy(c.entries[1:i+1], c.entries[0:i])
				c.entries[0] = entry
			}
			return
		}
	}

	if cs == nil {
		return
	}

	if len(c.entries) >= c.capacity {
		c.entries = c.entries[:c.capacity-1]
	}
	c.entries = append(c.entries, lruEntry{})
	copy(c.entries[1:], c.entries[:len(c.entries)-1])
	c.entries[0] = lruEntry{key: sessionKey, state: cs}
}

// Config configures a TLS client. Once passed to a TLS connection, its exported
// fields must not be modified. Call Close when the Config is no longer needed
// to release cached native Mbed TLS state.
type Config struct {
	// ServerName is used to verify the hostname on the returned certificates
	// unless InsecureSkipVerify is set. It is also sent as SNI.
	ServerName string

	// RootCAs defines the set of root certificate authorities that clients use
	// when verifying server certificates.
	RootCAs *x509.CertPool

	// Certificates contains client certificate chains to present to the server
	// for mutual TLS.
	Certificates []Certificate

	// CertStore is an optional external crypto element or non-volatile keystore
	// backing root CAs and/or a client identity. Loaded lazily and cached on
	// the Config until Close is called.
	CertStore CertStore

	// GetClientCertificate, if non-nil, is called to obtain a client certificate
	// when Certificates is empty.
	GetClientCertificate func(*CertificateRequestInfo) (*Certificate, error)

	// VerifyPeerCertificate, if non-nil, is called during certificate
	// verification with the raw DER-encoded server certificate chain (leaf first).
	// Returning a non-nil error aborts the handshake.
	VerifyPeerCertificate func(rawCerts [][]byte) error

	// NextProtos is a list of supported application-level protocols (ALPN).
	NextProtos []string

	// MinVersion contains the minimum TLS version that is acceptable.
	// If zero, VersionTLS12 is used.
	MinVersion uint16

	// MaxVersion contains the maximum TLS version that is acceptable.
	// If zero, VersionTLS13 is used.
	MaxVersion uint16

	// InsecureSkipVerify controls whether a client verifies the server's
	// certificate chain and host name. When true and VerifyPeerCertificate is
	// non-nil, VerifyPeerCertificate is still invoked and can reject the peer.
	InsecureSkipVerify bool

	// SkipTimeVerify disables NotBefore/NotAfter certificate validity checks
	// while still enforcing signature, chain, and hostname verification.
	SkipTimeVerify bool

	// Time returns the current Unix timestamp in seconds. If nil, the global
	// time source configured via SetTimeSource is used.
	Time func() int64

	// SessionCache is an optional cache of ClientSessionState values for
	// client-side TLS session resumption.
	SessionCache ClientSessionCache

	mu       sync.Mutex
	compiled *compiledConfig
}

// Clone returns a shallow clone of c without copying any cached native state.
// If c is nil, Clone returns nil.
func (c *Config) Clone() *Config {
	if c == nil {
		return nil
	}
	return &Config{
		ServerName:            c.ServerName,
		RootCAs:               c.RootCAs,
		Certificates:          c.Certificates,
		CertStore:             c.CertStore,
		GetClientCertificate:  c.GetClientCertificate,
		VerifyPeerCertificate: c.VerifyPeerCertificate,
		NextProtos:            c.NextProtos,
		MinVersion:            c.MinVersion,
		MaxVersion:            c.MaxVersion,
		InsecureSkipVerify:    c.InsecureSkipVerify,
		SkipTimeVerify:        c.SkipTimeVerify,
		Time:                  c.Time,
		SessionCache:          c.SessionCache,
	}
}

type compiledConfig struct {
	mu           sync.Mutex
	raw          unsafe.Pointer
	signerHandle uint32
	refCount     int
	freeFn       func(unsafe.Pointer)
}

func (cc *compiledConfig) retain() {
	cc.mu.Lock()
	cc.refCount++
	cc.mu.Unlock()
}

func (cc *compiledConfig) release() {
	if cc == nil {
		return
	}
	cc.mu.Lock()
	cc.refCount--
	if cc.refCount > 0 {
		cc.mu.Unlock()
		return
	}
	raw := cc.raw
	handle := cc.signerHandle
	freeFn := cc.freeFn
	cc.raw = nil
	cc.signerHandle = 0
	cc.freeFn = nil
	cc.mu.Unlock()

	if raw != nil && freeFn != nil {
		freeFn(raw)
	}
	if handle != 0 {
		unregisterSigner(handle)
	}
}

// Close releases cached native TLS configuration resources associated with c.
// Active connections already using c keep their own reference until closed.
func (c *Config) Close() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	cc := c.compiled
	c.compiled = nil
	c.mu.Unlock()

	if cc != nil {
		cc.release()
	}
	return nil
}

// ConnectionState records basic TLS details about a connection.
type ConnectionState struct {
	// Version is the TLS version negotiated by the connection
	// (VersionTLS12 or VersionTLS13).
	Version uint16

	// HandshakeComplete reports whether the handshake has completed.
	HandshakeComplete bool

	// CipherSuite is the IANA cipher suite ID negotiated for the connection.
	CipherSuite uint16

	// NegotiatedProtocol is the application protocol negotiated via ALPN.
	NegotiatedProtocol string

	// ServerName is the SNI hostname used for the connection.
	ServerName string
}
