package x509

const (
	pemCertBegin = "-----BEGIN CERTIFICATE-----"
	pemCertEnd   = "-----END CERTIFICATE-----"
)

// CertPool is a set of certificates used as trust anchors by crypto/tls.
//
// Certificates are stored in raw PEM (NUL-terminated) or DER form and parsed
// on demand by the TLS backend, keeping flash and RAM overhead minimal.
type CertPool struct {
	certs [][]byte
}

// NewCertPool returns a new, empty CertPool.
func NewCertPool() *CertPool {
	return &CertPool{}
}

// AppendCertsFromPEM attempts to locate and append a series of PEM-encoded
// certificates (delimited by "-----BEGIN CERTIFICATE-----" and
// "-----END CERTIFICATE-----").
//
// It reports whether at least one certificate block was found and appended.
// Each block is copied and NUL-terminated for direct consumption by Mbed TLS.
func (s *CertPool) AppendCertsFromPEM(pemCerts []byte) (ok bool) {
	if s == nil {
		return false
	}

	rest := pemCerts
	for len(rest) > 0 {
		start := indexBytesString(rest, pemCertBegin)
		if start < 0 {
			break
		}
		rest = rest[start:]

		end := indexBytesString(rest, pemCertEnd)
		if end < 0 {
			break
		}
		blockEnd := end + len(pemCertEnd)

		// Include trailing CR/LF if present so the PEM block is well-formed.
		for blockEnd < len(rest) && (rest[blockEnd] == '\r' || rest[blockEnd] == '\n') {
			blockEnd++
		}

		buf := make([]byte, blockEnd+1)
		copy(buf, rest[:blockEnd])
		buf[blockEnd] = 0
		s.certs = append(s.certs, buf)
		ok = true

		rest = rest[blockEnd:]
	}

	return ok
}

// AppendCertsFromDER appends a single raw DER-encoded X.509 certificate.
func (s *CertPool) AppendCertsFromDER(derCert []byte) {
	if s == nil || len(derCert) == 0 {
		return
	}
	buf := make([]byte, len(derCert))
	copy(buf, derCert)
	s.certs = append(s.certs, buf)
}

// RawCerts returns the stored PEM/DER certificate blobs.
// Callers must treat the returned slices as read-only.
func (s *CertPool) RawCerts() [][]byte {
	if s == nil {
		return nil
	}
	return s.certs
}

// Clone returns a copy of s. If s is nil, Clone returns nil.
func (s *CertPool) Clone() *CertPool {
	if s == nil {
		return nil
	}
	cp := &CertPool{
		certs: make([][]byte, len(s.certs)),
	}
	for i, c := range s.certs {
		buf := make([]byte, len(c))
		copy(buf, c)
		cp.certs[i] = buf
	}
	return cp
}

func indexBytesString(b []byte, needle string) int {
	n := len(needle)
	if n == 0 {
		return 0
	}
	if n > len(b) {
		return -1
	}
	first := needle[0]
	limit := len(b) - n
	for i := 0; i <= limit; i++ {
		if b[i] != first {
			continue
		}
		match := true
		for j := 1; j < n; j++ {
			if b[i+j] != needle[j] {
				match = false
				break
			}
		}
		if match {
			return i
		}
	}
	return -1
}
