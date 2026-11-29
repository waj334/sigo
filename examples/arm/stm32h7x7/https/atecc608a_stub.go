//go:build baremetal && enable_tls

package main

import "crypto/tls"

// atecc608aElement illustrates how an external I2C crypto element (such as the
// Microchip ATECC608A on the Arduino GIGA R1) plugs into crypto/tls via:
//   - tls.Signer       (opaque mTLS private key signing in a locked slot)
//   - tls.CertStore    (Root CA and device/signer certificates stored in EEPROM)
//   - tls.CryptoProvider (optional P-256 ECDSA verify & ephemeral ECDH offload)
//
// Returning tls.ErrUnsupported from any CryptoProvider callback causes Mbed TLS
// to fall back transparently to software crypto.
type atecc608aElement struct {
	keySlot uint8
}

// Compile-time interface assertions.
var (
	_ tls.Signer    = (*atecc608aElement)(nil)
	_ tls.CertStore = (*atecc608aElement)(nil)
)

func (e *atecc608aElement) Algorithm() tls.KeyAlgorithm {
	return tls.KeyAlgorithmECDSAP256
}

func (e *atecc608aElement) PublicKey() ([]byte, error) {
	// Issue ATECC608A GENKEY(public-only, e.keySlot) over I2C and return
	// 0x04 || X(32) || Y(32) (65 bytes).
	return nil, tls.ErrUnsupported
}

func (e *atecc608aElement) SignHash(digest []byte) ([]byte, error) {
	// Load 32-byte digest into Message Digest Buffer / TempKey via NONCE
	// pass-through, then issue ATECC608A SIGN(external, e.keySlot) and return
	// the raw 64-byte R || S signature directly (no ASN.1 conversion needed).
	return nil, tls.ErrUnsupported
}

func (e *atecc608aElement) RootCAs() ([][]byte, error) {
	// Read any CA certificates stored in EEPROM data slots (DER or PEM),
	// or return nil, nil to use tls.Config.RootCAs from flash.
	return nil, nil
}

func (e *atecc608aElement) ClientCertificate() (*tls.Certificate, error) {
	// Reconstruct device + signer DER certificates from ATECC608A compressed
	// cert slots and pair them with this element as the opaque Signer.
	return nil, nil
}

func (e *atecc608aElement) CryptoProvider() *tls.CryptoProvider {
	return &tls.CryptoProvider{
		VerifyECDSAP256: func(pubKey, digest, sig []byte) (bool, error) {
			// Offload to ATECC608A VERIFY(external) over I2C, or return
			// tls.ErrUnsupported to use Mbed TLS software verification.
			return false, tls.ErrUnsupported
		},
		ECDHKeyGenP256: func() (uint32, [65]byte, error) {
			// Offload ephemeral P-256 key generation to ATECC608A GENKEY(TempKey).
			var pub [65]byte
			return 0, pub, tls.ErrUnsupported
		},
		ECDHAgreeP256: func(handle uint32, peerPubKey []byte) ([32]byte, error) {
			// Compute shared secret via ATECC608A ECDH(TempKey, peerPubKey[1:65]).
			var shared [32]byte
			return shared, tls.ErrUnsupported
		},
		ECDHRelease: func(handle uint32) {
			// Mark TempKey / volatile slot free for subsequent handshakes.
		},
		// Bulk SHA-256 stays nil so the 480 MHz Cortex-M7 handles it in software
		// without I2C round-trip overhead.
		SHA256: nil,
	}
}
