//go:build enable_tls

package tls

/*
#cgo LDFLAGS: -lsigo_tls -lmbedtls -lmbedx509 -lmbedcrypto
#include <sigo_tls.h>
*/
import "C"

import (
	"errors"
	"io"
	"net"
	"nonstandard"
	"os"
	"sync"
	"unsafe"
)

// Normalized status codes mirrored from sigo_tls.h / sigo_psa_driver.h.
const (
	sigoTLSOK             int32 = 0
	sigoTLSEOF            int32 = 1
	sigoTLSErrWantRead    int32 = -1
	sigoTLSErrWantWrite   int32 = -2
	sigoTLSErrTimeout     int32 = -3
	sigoTLSErrVerify      int32 = -4
	sigoTLSErrIO          int32 = -5
	sigoTLSErrAlloc       int32 = -6
	sigoTLSErrUnsupported int32 = -7
	sigoTLSErrInvalid     int32 = -8
	sigoTLSErrInternal    int32 = -9
	sigoTLSErrBufTooSmall int32 = -10
	sigoTLSErrEntropy     int32 = -11

	sigoTLSVerifyNone     int32 = 0
	sigoTLSVerifyOptional int32 = 1
	sigoTLSVerifyRequired int32 = 2
)

//sigo:extern runtimeCalloc runtime.cCalloc
func runtimeCalloc(nmemb, size uintptr) unsafe.Pointer

//sigo:extern runtimeFree runtime.cFree
func runtimeFree(ptr unsafe.Pointer)

var rngMu sync.Mutex

func init() {
	C.sigo_tls_init(
		nonstandard.PointerOf(tlsCalloc),
		nonstandard.PointerOf(tlsFree),
		nonstandard.PointerOf(tlsEntropyPoll),
		nonstandard.PointerOf(tlsCurrentTime),
		nonstandard.PointerOf(tlsMonotonicMs),
	)
	C.sigo_tls_set_rng_lock(
		nonstandard.PointerOf(tlsRNGLock),
		nonstandard.PointerOf(tlsRNGUnlock),
	)
	C.sigo_tls_set_crypto_hooks(
		nonstandard.PointerOf(tlsOpaqueSign),
		nonstandard.PointerOf(tlsOpaquePubkey),
		nonstandard.PointerOf(tlsVerifyP256),
		nonstandard.PointerOf(tlsECDHGen),
		nonstandard.PointerOf(tlsECDHAgree),
		nonstandard.PointerOf(tlsECDHFree),
		nonstandard.PointerOf(tlsSHA256),
	)
}

// ---------------------------------------------------------------------------
// Exported C-ABI trampolines
// ---------------------------------------------------------------------------

//go:export tlsCalloc sigo_tls_go_calloc
func tlsCalloc(nmemb, size uintptr) unsafe.Pointer {
	return runtimeCalloc(nmemb, size)
}

//go:export tlsFree sigo_tls_go_free
func tlsFree(ptr unsafe.Pointer) {
	runtimeFree(ptr)
}

//go:export tlsRNGLock sigo_tls_go_rng_lock
func tlsRNGLock() {
	rngMu.Lock()
}

//go:export tlsRNGUnlock sigo_tls_go_rng_unlock
func tlsRNGUnlock() {
	rngMu.Unlock()
}

//go:export tlsEntropyPoll sigo_tls_go_entropy_poll
func tlsEntropyPoll(out *byte, length uint32, olen *uint32) int32 {
	if olen != nil {
		*olen = 0
	}
	fn := getEntropySource()
	if fn == nil {
		return sigoTLSErrEntropy
	}
	if length == 0 {
		return sigoTLSOK
	}
	if out == nil {
		return sigoTLSErrInvalid
	}

	dst := unsafe.Slice(out, int(length))
	cryptoOpMu.Lock()
	err := fn(dst)
	cryptoOpMu.Unlock()
	if err != nil {
		return sigoTLSErrEntropy
	}
	if olen != nil {
		*olen = length
	}
	return sigoTLSOK
}

//go:export tlsCurrentTime sigo_tls_go_time
func tlsCurrentTime() int64 {
	return currentUnixTime()
}

//sigo:extern tlsNanotime runtime.nanotime
func tlsNanotime() uint64

//go:export tlsMonotonicMs sigo_tls_go_ms_time
func tlsMonotonicMs() int64 {
	return int64(tlsNanotime() / 1_000_000)
}

//go:export tlsOpaqueSign sigo_tls_go_opaque_sign
func tlsOpaqueSign(handle uint32, hash *byte, hashLen uint32, sig *byte, sigSize uint32, sigLen *uint32) int32 {
	if sigLen != nil {
		*sigLen = 0
	}
	signer := lookupSigner(handle)
	if signer == nil {
		return sigoTLSErrUnsupported
	}
	if hash == nil || hashLen != 32 || sig == nil || sigSize < 64 || sigLen == nil {
		return sigoTLSErrInvalid
	}

	digest := unsafe.Slice(hash, int(hashLen))
	cryptoOpMu.Lock()
	outSig, err := signer.SignHash(digest)
	cryptoOpMu.Unlock()
	if err != nil {
		if errors.Is(err, ErrUnsupported) {
			return sigoTLSErrUnsupported
		}
		return sigoTLSErrInternal
	}
	if len(outSig) != 64 {
		return sigoTLSErrInternal
	}

	dst := unsafe.Slice(sig, int(sigSize))
	copy(dst, outSig)
	*sigLen = 64
	return sigoTLSOK
}

//go:export tlsOpaquePubkey sigo_tls_go_opaque_pubkey
func tlsOpaquePubkey(handle uint32, pub *byte, pubSize uint32, pubLen *uint32) int32 {
	if pubLen != nil {
		*pubLen = 0
	}
	signer := lookupSigner(handle)
	if signer == nil {
		return sigoTLSErrUnsupported
	}
	if pub == nil || pubSize < 65 || pubLen == nil {
		return sigoTLSErrInvalid
	}

	cryptoOpMu.Lock()
	outPub, err := signer.PublicKey()
	cryptoOpMu.Unlock()
	if err != nil {
		if errors.Is(err, ErrUnsupported) {
			return sigoTLSErrUnsupported
		}
		return sigoTLSErrInternal
	}
	if len(outPub) != 65 || outPub[0] != 0x04 {
		return sigoTLSErrInternal
	}

	dst := unsafe.Slice(pub, int(pubSize))
	copy(dst, outPub)
	*pubLen = 65
	return sigoTLSOK
}

//go:export tlsVerifyP256 sigo_tls_go_verify_p256
func tlsVerifyP256(pub *byte, pubLen uint32, hash *byte, hashLen uint32, sig *byte, sigLen uint32) int32 {
	p := getCryptoProvider()
	if p == nil || p.VerifyECDSAP256 == nil {
		return sigoTLSErrUnsupported
	}
	if pub == nil || pubLen != 65 || hash == nil || hashLen != 32 || sig == nil || sigLen != 64 {
		return sigoTLSErrUnsupported
	}

	pubSlice := unsafe.Slice(pub, int(pubLen))
	hashSlice := unsafe.Slice(hash, int(hashLen))
	sigSlice := unsafe.Slice(sig, int(sigLen))

	cryptoOpMu.Lock()
	valid, err := p.VerifyECDSAP256(pubSlice, hashSlice, sigSlice)
	cryptoOpMu.Unlock()
	if err != nil {
		if errors.Is(err, ErrUnsupported) {
			return sigoTLSErrUnsupported
		}
		return sigoTLSErrInternal
	}
	if !valid {
		return sigoTLSErrVerify
	}
	return sigoTLSOK
}

//go:export tlsECDHGen sigo_tls_go_ecdh_gen
func tlsECDHGen(handleOut *uint32, pubOut *byte, pubSize uint32, pubLen *uint32) int32 {
	if pubLen != nil {
		*pubLen = 0
	}
	p := getCryptoProvider()
	if p == nil || p.ECDHKeyGenP256 == nil || p.ECDHAgreeP256 == nil {
		return sigoTLSErrUnsupported
	}
	if handleOut == nil || pubOut == nil || pubSize < 65 || pubLen == nil {
		return sigoTLSErrInvalid
	}

	cryptoOpMu.Lock()
	handle, pub, err := p.ECDHKeyGenP256()
	cryptoOpMu.Unlock()
	if err != nil {
		return sigoTLSErrUnsupported
	}
	if pub[0] != 0x04 {
		if p.ECDHRelease != nil {
			cryptoOpMu.Lock()
			p.ECDHRelease(handle)
			cryptoOpMu.Unlock()
		}
		return sigoTLSErrUnsupported
	}

	*handleOut = handle
	dst := unsafe.Slice(pubOut, int(pubSize))
	copy(dst, pub[:])
	*pubLen = 65
	return sigoTLSOK
}

//go:export tlsECDHAgree sigo_tls_go_ecdh_agree
func tlsECDHAgree(handle uint32, peerPub *byte, peerPubLen uint32, sharedOut *byte, sharedSize uint32, sharedLen *uint32) int32 {
	if sharedLen != nil {
		*sharedLen = 0
	}
	p := getCryptoProvider()
	if p == nil || p.ECDHAgreeP256 == nil {
		return sigoTLSErrUnsupported
	}
	if peerPub == nil || peerPubLen != 65 || sharedOut == nil || sharedSize < 32 || sharedLen == nil {
		return sigoTLSErrInvalid
	}

	peerSlice := unsafe.Slice(peerPub, int(peerPubLen))
	cryptoOpMu.Lock()
	shared, err := p.ECDHAgreeP256(handle, peerSlice)
	cryptoOpMu.Unlock()
	if err != nil {
		if errors.Is(err, ErrUnsupported) {
			return sigoTLSErrUnsupported
		}
		return sigoTLSErrInternal
	}

	dst := unsafe.Slice(sharedOut, int(sharedSize))
	copy(dst, shared[:])
	*sharedLen = 32
	return sigoTLSOK
}

//go:export tlsECDHFree sigo_tls_go_ecdh_free
func tlsECDHFree(handle uint32) {
	p := getCryptoProvider()
	if p == nil || p.ECDHRelease == nil {
		return
	}
	cryptoOpMu.Lock()
	p.ECDHRelease(handle)
	cryptoOpMu.Unlock()
}

//go:export tlsSHA256 sigo_tls_go_sha256
func tlsSHA256(input *byte, inputLen uint32, hashOut *byte, hashSize uint32, hashLen *uint32) int32 {
	if hashLen != nil {
		*hashLen = 0
	}
	p := getCryptoProvider()
	if p == nil || p.SHA256 == nil {
		return sigoTLSErrUnsupported
	}
	if hashOut == nil || hashSize < 32 || hashLen == nil {
		return sigoTLSErrInvalid
	}

	var inSlice []byte
	if input != nil && inputLen > 0 {
		inSlice = unsafe.Slice(input, int(inputLen))
	}

	cryptoOpMu.Lock()
	sum, err := p.SHA256(inSlice)
	cryptoOpMu.Unlock()
	if err != nil {
		return sigoTLSErrUnsupported
	}

	dst := unsafe.Slice(hashOut, int(hashSize))
	copy(dst, sum[:])
	*hashLen = 32
	return sigoTLSOK
}

//go:export tlsBioSend sigo_tls_go_bio_send
func tlsBioSend(bioCtx unsafe.Pointer, buf *byte, length uint32) int32 {
	c := (*Conn)(bioCtx)
	if c == nil || c.conn == nil || buf == nil {
		return sigoTLSErrIO
	}
	if length == 0 {
		return 0
	}

	src := unsafe.Slice(buf, int(length))
	n, err := c.conn.Write(src)
	if n > 0 {
		return int32(n)
	}
	if isTimeoutError(err) {
		c.bioErr = err
		return sigoTLSErrTimeout
	}
	if err != nil {
		c.bioErr = err
		return sigoTLSErrIO
	}
	return sigoTLSErrIO
}

//go:export tlsBioRecv sigo_tls_go_bio_recv
func tlsBioRecv(bioCtx unsafe.Pointer, buf *byte, length uint32) int32 {
	c := (*Conn)(bioCtx)
	if c == nil || c.conn == nil || buf == nil {
		return sigoTLSErrIO
	}
	if length == 0 {
		return 0
	}

	dst := unsafe.Slice(buf, int(length))
	n, err := c.conn.Read(dst)
	if n > 0 {
		return int32(n)
	}
	if err == io.EOF {
		return 0
	}
	if isTimeoutError(err) {
		c.bioErr = err
		return sigoTLSErrTimeout
	}
	if err != nil {
		c.bioErr = err
		return sigoTLSErrIO
	}
	return 0
}

//go:export tlsPeerVerify sigo_tls_go_peer_verify
func tlsPeerVerify(bioCtx unsafe.Pointer, der *byte, derLen uint32, depth int32, flags *uint32) int32 {
	c := (*Conn)(bioCtx)
	if c == nil || c.config == nil || depth < 0 {
		return sigoTLSErrVerify
	}

	if der != nil && derLen > 0 {
		src := unsafe.Slice(der, int(derLen))
		copied := make([]byte, int(derLen))
		copy(copied, src)
		idx := int(depth)
		if idx >= len(c.peerCerts) {
			grown := make([][]byte, idx+1)
			copy(grown, c.peerCerts)
			c.peerCerts = grown
		}
		c.peerCerts[idx] = copied
	}

	if c.config.InsecureSkipVerify && flags != nil {
		*flags = 0
	}

	if depth == 0 && c.config.VerifyPeerCertificate != nil {
		if err := c.config.VerifyPeerCertificate(c.peerCerts); err != nil {
			c.verifyErr = err
			return sigoTLSErrVerify
		}
	}

	return sigoTLSOK
}

// ---------------------------------------------------------------------------
// Compiled native Config lifecycle
// ---------------------------------------------------------------------------

type compiledConfig struct {
	mu           sync.Mutex
	raw          unsafe.Pointer
	signerHandle uint32
	refCount     int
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
	cc.raw = nil
	cc.signerHandle = 0
	cc.mu.Unlock()

	if raw != nil {
		C.sigo_tls_config_free(raw)
	}
	if handle != 0 {
		unregisterSigner(handle)
	}
}

// Close releases cached native Mbed TLS configuration resources associated with c.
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

func (c *Config) acquireCompiled(serverName string) (*compiledConfig, error) {
	// If GetClientCertificate is dynamically supplying client identities per
	// connection, build an uncached compiledConfig owned solely by the Conn.
	if len(c.Certificates) == 0 && c.GetClientCertificate != nil {
		return c.buildCompiled(serverName, 1)
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if c.compiled != nil {
		c.compiled.retain()
		return c.compiled, nil
	}

	// Refcount 2: one held by Config until Config.Close(), one by the caller Conn.
	cc, err := c.buildCompiled(serverName, 2)
	if err != nil {
		return nil, err
	}
	c.compiled = cc
	return cc, nil
}

func (c *Config) buildCompiled(serverName string, initialRefs int) (*compiledConfig, error) {
	raw := C.sigo_tls_config_new()
	if raw == nil {
		return nil, errors.New("tls: failed to allocate native config")
	}

	var signerHandle uint32
	cleanup := func() {
		C.sigo_tls_config_free(raw)
		if signerHandle != 0 {
			unregisterSigner(signerHandle)
		}
	}

	if rc := C.sigo_tls_config_set_versions(raw, C.uint16_t(c.MinVersion), C.uint16_t(c.MaxVersion)); rc != sigoTLSOK {
		cleanup()
		return nil, mapTLSError(rc, 0, 0, false)
	}

	// Mbed TLS skips the verify callback completely under VERIFY_NONE, so
	// promote to VERIFY_OPTIONAL when VerifyPeerCertificate is set alongside
	// InsecureSkipVerify (matching Go stdlib custom-verification semantics).
	authmode := sigoTLSVerifyRequired
	if c.InsecureSkipVerify {
		if c.VerifyPeerCertificate != nil {
			authmode = sigoTLSVerifyOptional
		} else {
			authmode = sigoTLSVerifyNone
		}
	}
	if rc := C.sigo_tls_config_set_authmode(raw, C.int32_t(authmode)); rc != sigoTLSOK {
		cleanup()
		return nil, mapTLSError(rc, 0, 0, false)
	}

	if c.SkipTimeVerify {
		C.sigo_tls_config_set_skip_time_verify(raw, C.int32_t(1))
	}
	if c.VerifyPeerCertificate != nil {
		C.sigo_tls_config_set_peer_verify_cb(raw, nonstandard.PointerOf(tlsPeerVerify))
	}

	// Load Root CAs from x509.CertPool.
	if c.RootCAs != nil {
		for _, blob := range c.RootCAs.RawCerts() {
			if len(blob) == 0 {
				continue
			}
			rc := C.sigo_tls_config_add_ca(raw, (*C.uint8_t)(unsafe.Pointer(&blob[0])), uint32(len(blob)))
			if rc != sigoTLSOK {
				cleanup()
				return nil, mapTLSError(rc, 0, 0, false)
			}
		}
	}

	// Load Root CAs from optional external CertStore.
	if c.CertStore != nil {
		storeCAs, err := c.CertStore.RootCAs()
		if err != nil {
			cleanup()
			return nil, err
		}
		for _, blob := range storeCAs {
			if len(blob) == 0 {
				continue
			}
			rc := C.sigo_tls_config_add_ca(raw, (*C.uint8_t)(unsafe.Pointer(&blob[0])), uint32(len(blob)))
			if rc != sigoTLSOK {
				cleanup()
				return nil, mapTLSError(rc, 0, 0, false)
			}
		}
	}

	// Configure ALPN protocols using RFC 7301 length-prefixed wire format.
	if len(c.NextProtos) > 0 {
		wire, err := encodeALPNWire(c.NextProtos)
		if err != nil {
			cleanup()
			return nil, err
		}
		rc := C.sigo_tls_config_set_alpn(raw, (*C.uint8_t)(unsafe.Pointer(&wire[0])), uint32(len(wire)))
		if rc != sigoTLSOK {
			cleanup()
			return nil, mapTLSError(rc, 0, 0, false)
		}
	}

	// Resolve optional client certificate (mTLS).
	var clientCert *Certificate
	if len(c.Certificates) > 0 {
		clientCert = &c.Certificates[0]
	} else if c.GetClientCertificate != nil {
		var err error
		clientCert, err = c.GetClientCertificate(&CertificateRequestInfo{ServerName: serverName})
		if err != nil {
			cleanup()
			return nil, err
		}
	} else if c.CertStore != nil {
		var err error
		clientCert, err = c.CertStore.ClientCertificate()
		if err != nil {
			cleanup()
			return nil, err
		}
	}

	if clientCert != nil && len(clientCert.Certificate) > 0 {
		for _, blob := range clientCert.Certificate {
			if len(blob) == 0 {
				continue
			}
			rc := C.sigo_tls_config_add_client_cert(raw, (*C.uint8_t)(unsafe.Pointer(&blob[0])), uint32(len(blob)))
			if rc != sigoTLSOK {
				cleanup()
				return nil, mapTLSError(rc, 0, 0, false)
			}
		}

		if clientCert.Signer != nil {
			if clientCert.Signer.Algorithm() != KeyAlgorithmECDSAP256 {
				cleanup()
				return nil, ErrUnsupported
			}
			signerHandle = registerSigner(clientCert.Signer)
			rc := C.sigo_tls_config_set_client_opaque_key(raw, C.uint32_t(signerHandle))
			if rc != sigoTLSOK {
				cleanup()
				return nil, mapTLSError(rc, 0, 0, false)
			}
		} else if len(clientCert.PrivateKey) > 0 {
			rc := C.sigo_tls_config_set_client_key(
				raw,
				(*C.uint8_t)(unsafe.Pointer(&clientCert.PrivateKey[0])),
				uint32(len(clientCert.PrivateKey)),
			)
			if rc != sigoTLSOK {
				cleanup()
				return nil, mapTLSError(rc, 0, 0, false)
			}
		} else {
			cleanup()
			return nil, errors.New("tls: client certificate missing PrivateKey and Signer")
		}
	}

	return &compiledConfig{
		raw:          raw,
		signerHandle: signerHandle,
		refCount:     initialRefs,
	}, nil
}

func encodeALPNWire(protos []string) ([]byte, error) {
	total := 0
	for _, p := range protos {
		if len(p) == 0 || len(p) > 255 {
			return nil, errors.New("tls: invalid ALPN protocol length")
		}
		total += 1 + len(p)
	}
	wire := make([]byte, 0, total)
	for _, p := range protos {
		wire = append(wire, byte(len(p)))
		wire = append(wire, p...)
	}
	return wire, nil
}

// ---------------------------------------------------------------------------
// Thin Go wrappers around sigo_tls.h connection calls
// ---------------------------------------------------------------------------

func sigoEnsureSeeded() int32 {
	return int32(C.sigo_tls_ensure_seeded())
}

func sigoConnNew(cfg unsafe.Pointer, serverName string, bioCtx unsafe.Pointer) unsafe.Pointer {
	var sniPtr unsafe.Pointer
	var sniBuf []byte
	if serverName != "" {
		sniBuf = make([]byte, len(serverName)+1)
		copy(sniBuf, serverName)
		sniPtr = unsafe.Pointer(&sniBuf[0])
	}
	return C.sigo_tls_conn_new(
		cfg,
		sniPtr,
		bioCtx,
		nonstandard.PointerOf(tlsBioSend),
		nonstandard.PointerOf(tlsBioRecv),
	)
}

func sigoConnFree(raw unsafe.Pointer) {
	C.sigo_tls_conn_free(raw)
}

func sigoHandshake(raw unsafe.Pointer) int32 {
	return int32(C.sigo_tls_handshake(raw))
}

func sigoRead(raw unsafe.Pointer, dst []byte) (int, int32) {
	var nread uint32
	rc := int32(C.sigo_tls_read(raw, (*C.uint8_t)(unsafe.Pointer(&dst[0])), uint32(len(dst)), &nread))
	return int(nread), rc
}

func sigoWrite(raw unsafe.Pointer, src []byte) (int, int32) {
	var nwritten uint32
	rc := int32(C.sigo_tls_write(raw, (*C.uint8_t)(unsafe.Pointer(&src[0])), uint32(len(src)), &nwritten))
	return int(nwritten), rc
}

func sigoCloseNotify(raw unsafe.Pointer) int32 {
	return int32(C.sigo_tls_close_notify(raw))
}

func sigoLastError(raw unsafe.Pointer) int32 {
	return int32(C.sigo_tls_last_error(raw))
}

func sigoVerifyResult(raw unsafe.Pointer) uint32 {
	return uint32(C.sigo_tls_verify_result(raw))
}

func sigoVersion(raw unsafe.Pointer) uint16 {
	return uint16(C.sigo_tls_version(raw))
}

func sigoCipherSuite(raw unsafe.Pointer) uint16 {
	return uint16(C.sigo_tls_ciphersuite_id(raw))
}

func sigoALPN(raw unsafe.Pointer) string {
	var buf [64]byte
	var outLen uint32
	rc := int32(C.sigo_tls_alpn(raw, (*C.uint8_t)(unsafe.Pointer(&buf[0])), uint32(len(buf)), &outLen))
	if rc == sigoTLSOK {
		if outLen == 0 {
			return ""
		}
		return string(buf[:outLen])
	}
	if rc == sigoTLSErrBufTooSmall && outLen > 0 {
		dyn := make([]byte, int(outLen))
		rc = int32(C.sigo_tls_alpn(raw, (*C.uint8_t)(unsafe.Pointer(&dyn[0])), outLen, &outLen))
		if rc == sigoTLSOK {
			return string(dyn[:outLen])
		}
	}
	return ""
}

func sigoTakeNewSessionTicket(raw unsafe.Pointer) bool {
	return int32(C.sigo_tls_take_new_session_ticket(raw)) != 0
}

func sigoSessionSave(raw unsafe.Pointer) ([]byte, bool) {
	var need uint32
	rc := int32(C.sigo_tls_session_save(raw, nil, 0, &need))
	if rc != sigoTLSErrBufTooSmall && rc != sigoTLSOK {
		return nil, false
	}
	if need == 0 {
		return nil, false
	}
	buf := make([]byte, int(need))
	var written uint32
	rc = int32(C.sigo_tls_session_save(raw, (*C.uint8_t)(unsafe.Pointer(&buf[0])), need, &written))
	if rc != sigoTLSOK || written == 0 {
		return nil, false
	}
	return buf[:written], true
}

func sigoSessionLoad(raw unsafe.Pointer, data []byte) int32 {
	if len(data) == 0 {
		return sigoTLSErrInvalid
	}
	return int32(C.sigo_tls_session_load(raw, (*C.uint8_t)(unsafe.Pointer(&data[0])), uint32(len(data))))
}

// ---------------------------------------------------------------------------
// Error mapping helpers
// ---------------------------------------------------------------------------

type tlsError struct {
	sentinel error
	msg      string
}

func (e *tlsError) Error() string { return e.msg }
func (e *tlsError) Unwrap() error { return e.sentinel }

func isTimeoutError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, os.ErrDeadlineExceeded) {
		return true
	}
	var ne net.Error
	if errors.As(err, &ne) && ne.Timeout() {
		return true
	}
	return false
}

func mapTLSError(rc int32, mbedErr int32, verifyFlags uint32, duringHandshake bool) error {
	switch rc {
	case sigoTLSErrEntropy:
		return ErrNoEntropySource
	case sigoTLSErrTimeout:
		return os.ErrDeadlineExceeded
	case sigoTLSErrUnsupported:
		return ErrUnsupported
	case sigoTLSErrAlloc:
		return errors.New("tls: out of memory")
	case sigoTLSErrVerify:
		msg := "tls: certificate verification failed"
		if verifyFlags != 0 {
			msg += " (flags=0x" + formatHex32(verifyFlags) + ")"
		} else if mbedErr != 0 {
			msg += " (code=-0x" + formatHex32(uint32(-mbedErr)) + ")"
		}
		return &tlsError{sentinel: ErrCertVerifyFailed, msg: msg}
	case sigoTLSErrInvalid:
		if duringHandshake {
			return &tlsError{sentinel: ErrHandshakeFailed, msg: "tls: invalid handshake input"}
		}
		return errors.New("tls: invalid argument")
	default:
		sentinel := error(nil)
		prefix := "tls: error"
		if duringHandshake {
			sentinel = ErrHandshakeFailed
			prefix = "tls: handshake failed"
		}
		if mbedErr < 0 {
			prefix += " (mbedtls=-0x" + formatHex32(uint32(-mbedErr)) + ")"
		} else if mbedErr > 0 {
			prefix += " (mbedtls=0x" + formatHex32(uint32(mbedErr)) + ")"
		}
		if sentinel != nil {
			return &tlsError{sentinel: sentinel, msg: prefix}
		}
		return errors.New(prefix)
	}
}

func formatHex32(v uint32) string {
	const digits = "0123456789abcdef"
	if v == 0 {
		return "0"
	}
	var buf [8]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = digits[v&0xF]
		v >>= 4
	}
	return string(buf[i:])
}
