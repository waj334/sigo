package tls

import (
	"sync"
	"time"
)

// KeyAlgorithm identifies the cryptographic algorithm of a hardware-backed Signer.
type KeyAlgorithm uint8

const (
	// KeyAlgorithmECDSAP256 identifies an ECDSA key on NIST P-256 (secp256r1).
	KeyAlgorithmECDSAP256 KeyAlgorithm = 1
)

// Signer abstracts a private key resident in hardware (for example, a locked
// ATECC608A slot) that never exports private key material. Attach to a client
// identity via Certificate.Signer.
//
// Multiple Signers (e.g., different hardware slots) can be active simultaneously
// across different Config instances via internal handle dispatch.
type Signer interface {
	// Algorithm returns the key algorithm (currently KeyAlgorithmECDSAP256).
	Algorithm() KeyAlgorithm

	// PublicKey returns the 65-byte uncompressed SEC1 public key (0x04 || X || Y).
	PublicKey() ([]byte, error)

	// SignHash signs a 32-byte SHA-256 digest and returns a 64-byte raw R || S signature.
	SignHash(digest []byte) ([]byte, error)
}

// CertStore abstracts certificates and trust anchors stored inside an external
// crypto element or non-volatile keystore (for example, ATECC608A EEPROM slots
// holding raw DER or compressed X.509 templates reconstructed on demand).
type CertStore interface {
	// RootCAs returns trusted CA certificates (DER or PEM) stored in the element.
	// Return nil, nil if the element does not hold root CAs.
	RootCAs() ([][]byte, error)

	// ClientCertificate returns a client certificate chain (leaf + intermediate
	// signer cert, DER or PEM) paired with its hardware-backed Signer.
	// Return nil, nil if the element does not hold a client identity.
	ClientCertificate() (*Certificate, error)
}

// CryptoProvider supplies optional hardware-accelerated cryptographic
// operations. Any nil field or callback returning ErrUnsupported transparently
// falls back to Mbed TLS software crypto.
type CryptoProvider struct {
	// VerifyECDSAP256 verifies an ECDSA P-256 signature (e.g. ATECC608A VERIFY).
	// pubKey is 65-byte uncompressed SEC1 (0x04 || X || Y), digest is 32 bytes,
	// and sig is 64-byte raw R || S.
	VerifyECDSAP256 func(pubKey, digest, sig []byte) (valid bool, err error)

	// ECDHKeyGenP256 generates an ephemeral P-256 ECDH keypair (e.g. ATECC608A
	// GENKEY into TempKey or a volatile slot). Returning ErrUnsupported falls
	// back cleanly to software ECDHE.
	ECDHKeyGenP256 func() (handle uint32, pubKey [65]byte, err error)

	// ECDHAgreeP256 computes the 32-byte shared secret X coordinate using the
	// handle returned by ECDHKeyGenP256 and a 65-byte uncompressed peer public key.
	ECDHAgreeP256 func(handle uint32, peerPubKey []byte) (shared [32]byte, err error)

	// ECDHRelease releases a hardware handle returned by ECDHKeyGenP256 when
	// Mbed TLS destroys the ephemeral PSA key (on completion or error).
	ECDHRelease func(handle uint32)

	// SHA256 computes an optional hardware-offloaded SHA-256 digest (suited for
	// on-chip peripherals like STM32H7 HASH; typically left nil for I2C elements).
	SHA256 func(data []byte) ([32]byte, error)
}

type timeOverrideEntry struct {
	id uint64
	fn func() int64
}

var (
	hooksMu        sync.Mutex
	entropySource  func(dst []byte) error
	timeSource     func() int64
	cryptoProvider *CryptoProvider
	timeOverrides  []timeOverrideEntry
	nextTimeID     uint64

	// cryptoOpMu serializes calls into external crypto element hooks so
	// concurrent TLS goroutines cannot interleave I2C/SPI wake/command/sleep
	// sequences or clobber volatile slots such as ATECC608A TempKey.
	cryptoOpMu sync.Mutex

	signerMu     sync.Mutex
	signerNextID uint32 = 1
	signerTable  map[uint32]Signer
)

// SetEntropySource configures the hardware entropy source used to seed Mbed TLS's
// CTR-DRBG and PSA Crypto RNG (for example, an STM32H7 TRNG or ATECC608A RANDOM).
//
// SetEntropySource must be called before any TLS handshake or key operation;
// otherwise handshakes fail closed with ErrNoEntropySource.
func SetEntropySource(fn func(dst []byte) error) {
	hooksMu.Lock()
	entropySource = fn
	hooksMu.Unlock()
}

// SetTimeSource configures the global Unix-epoch wall-clock source (in seconds)
// used for X.509 certificate validity checks when Config.Time is nil.
func SetTimeSource(fn func() int64) {
	hooksMu.Lock()
	timeSource = fn
	hooksMu.Unlock()
}

// SetCryptoProvider registers optional hardware offload hooks for P-256 ECDSA
// verification, ephemeral P-256 ECDH, and SHA-256. Pass nil to revert to
// Mbed TLS software crypto.
func SetCryptoProvider(p *CryptoProvider) {
	hooksMu.Lock()
	cryptoProvider = p
	hooksMu.Unlock()
}

func getEntropySource() func(dst []byte) error {
	hooksMu.Lock()
	fn := entropySource
	hooksMu.Unlock()
	return fn
}

func getCryptoProvider() *CryptoProvider {
	hooksMu.Lock()
	p := cryptoProvider
	hooksMu.Unlock()
	return p
}

func currentUnixTime() int64 {
	hooksMu.Lock()
	var fn func() int64
	if n := len(timeOverrides); n > 0 {
		fn = timeOverrides[n-1].fn
	} else {
		fn = timeSource
	}
	hooksMu.Unlock()
	if fn != nil {
		return fn()
	}
	if time.WallClockSynced() {
		return time.Now().Unix()
	}
	return 0
}

func pushTimeOverride(fn func() int64) uint64 {
	hooksMu.Lock()
	nextTimeID++
	id := nextTimeID
	timeOverrides = append(timeOverrides, timeOverrideEntry{id: id, fn: fn})
	hooksMu.Unlock()
	return id
}

func popTimeOverride(id uint64) {
	hooksMu.Lock()
	for i := len(timeOverrides) - 1; i >= 0; i-- {
		if timeOverrides[i].id == id {
			timeOverrides = append(timeOverrides[:i], timeOverrides[i+1:]...)
			break
		}
	}
	hooksMu.Unlock()
}

func registerSigner(s Signer) uint32 {
	signerMu.Lock()
	defer signerMu.Unlock()

	if signerTable == nil {
		signerTable = make(map[uint32]Signer)
	}
	for {
		id := signerNextID
		signerNextID++
		if id == 0 {
			continue
		}
		if _, exists := signerTable[id]; !exists {
			signerTable[id] = s
			return id
		}
	}
}

func unregisterSigner(handle uint32) {
	if handle == 0 {
		return
	}
	signerMu.Lock()
	delete(signerTable, handle)
	signerMu.Unlock()
}

func lookupSigner(handle uint32) Signer {
	if handle == 0 {
		return nil
	}
	signerMu.Lock()
	s := signerTable[handle]
	signerMu.Unlock()
	return s
}
