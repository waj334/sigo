// Package sntp implements a lightweight Simple Network Time Protocol (SNTPv4,
// RFC 4330) client over UDP for wall-clock synchronization.
//
// Because bare-metal runtimes only provide a monotonic uptime clock via
// time.Now, sntp anchors a synchronized Unix wall-clock timestamp to a local
// monotonic instant and extrapolates current wall-clock time between polls.
//
// Clock.NowUnix and the package-level NowUnix function match
// crypto/tls.SetTimeSource directly:
//
//	clock := sntp.NewClock(sntp.Config{})
//	clock.Start()
//	tls.SetTimeSource(clock.NowUnix)
package sntp

import (
	"errors"
	"sync"
	"time"
)

const (
	// DefaultPort is the standard IANA UDP port for NTP/SNTP.
	DefaultPort = "123"

	packetLen = 48

	// Seconds between NTP epoch (1900-01-01 00:00:00 UTC) and
	// Unix epoch (1970-01-01 00:00:00 UTC).
	ntpEpochOffset int64 = 2208988800

	// Unix timestamp of NTP Era 1 rollover (2036-02-07 06:28:16 UTC):
	// 2^32 - ntpEpochOffset. Per RFC 4330 section 3, timestamps with
	// MSB=1 are interpreted in Era 0 (1968..2036) and MSB=0 in Era 1
	// (2036..2104).
	ntpEra1Offset int64 = (int64(1) << 32) - ntpEpochOffset

	ntpVersion = 4
	modeClient = 3
	modeServer = 4
	leapUnsync = 3

	nanosPerSecond = int64(time.Second)
)

var (
	// ErrInvalidResponse is returned when a server reply is malformed or
	// fails basic SNTPv4 header validation.
	ErrInvalidResponse = errors.New("sntp: invalid response packet")

	// ErrServerUnsynchronized is returned when the server reports Leap
	// Indicator 3 (alarm condition / clock unsynchronized).
	ErrServerUnsynchronized = errors.New("sntp: server clock unsynchronized")

	// ErrKissOfDeath is returned (wrapped by *KissOfDeathError) when the
	// server sends a stratum-0 Kiss-o'-Death packet. Callers must not
	// immediately retry a server that returned a KoD packet.
	ErrKissOfDeath = errors.New("sntp: kiss-of-death")

	// ErrOriginateMismatch is returned when the response Originate
	// Timestamp does not match the request's Transmit Timestamp nonce.
	ErrOriginateMismatch = errors.New("sntp: originate timestamp mismatch")

	// ErrNoServers is returned when no SNTP servers are configured.
	ErrNoServers = errors.New("sntp: no servers configured")

	// ErrNotSynced is returned when wall-clock time is requested before
	// any successful synchronization.
	ErrNotSynced = errors.New("sntp: clock not synchronized")
)

// KissOfDeathError reports an RFC 4330 section 8 Kiss-o'-Death response
// (stratum 0) with its 4-character ASCII kiss code (e.g. "DENY", "RSTR",
// "RATE"). It matches ErrKissOfDeath via errors.Is.
type KissOfDeathError struct {
	Code string
}

func (e *KissOfDeathError) Error() string {
	if e.Code == "" {
		return ErrKissOfDeath.Error()
	}
	return "sntp: kiss-of-death: " + e.Code
}

func (e *KissOfDeathError) Unwrap() error {
	return ErrKissOfDeath
}

// Response holds the decoded result of a single SNTP exchange.
type Response struct {
	// UnixSec is the estimated Unix wall-clock time in whole seconds at
	// the local monotonic instant Monotonic.
	UnixSec int64

	// UnixNano is the estimated Unix wall-clock time in nanoseconds at
	// the local monotonic instant Monotonic.
	UnixNano int64

	// Monotonic is the local monotonic time.Now() instant recorded when
	// the reply arrived (T4).
	Monotonic time.Time

	// RTT is the estimated network round-trip delay.
	RTT time.Duration

	// Stratum is the server's stratum level (1..15).
	Stratum uint8

	// Leap is the 2-bit leap-second indicator (0..2).
	Leap uint8

	// Precision is the server's clock precision as a signed power of two
	// seconds (e.g. -20 ≈ 1 microsecond).
	Precision int8

	// Server is the normalized host:port address of the responding server.
	Server string
}

// NowUnixNano returns the extrapolated current Unix wall-clock time in
// nanoseconds based on this response and elapsed monotonic time.
func (r Response) NowUnixNano() int64 {
	elapsed := time.Since(r.Monotonic)
	if elapsed < 0 {
		elapsed = 0
	}
	return r.UnixNano + int64(elapsed)
}

// NowUnix returns the extrapolated current Unix wall-clock time in whole
// seconds based on this response and elapsed monotonic time.
func (r Response) NowUnix() int64 {
	return unixSecFloor(r.NowUnixNano())
}

// encodeRequest constructs a 48-byte SNTPv4 client request packet (LI=0,
// VN=4, Mode=3) with nonce placed in the Transmit Timestamp field [40:48].
func encodeRequest(nonce [8]byte) [packetLen]byte {
	var pkt [packetLen]byte
	pkt[0] = (ntpVersion << 3) | modeClient
	copy(pkt[40:48], nonce[:])
	return pkt
}

// parseResponse validates an SNTPv4 server reply and computes the wall-clock
// time anchored at t4Mono using the RFC 4330 round-trip midpoint calculation.
func parseResponse(pkt []byte, expectedNonce [8]byte, t1Mono, t4Mono time.Time) (Response, error) {
	if len(pkt) < packetLen {
		return Response{}, ErrInvalidResponse
	}

	leap := pkt[0] >> 6
	version := (pkt[0] >> 3) & 0x07
	mode := pkt[0] & 0x07
	stratum := pkt[1]

	if version != 3 && version != 4 {
		return Response{}, ErrInvalidResponse
	}
	if mode != modeServer {
		return Response{}, ErrInvalidResponse
	}

	// Verify Originate Timestamp [24:32] matches our request nonce before
	// acting on server status fields so stale/spoofed packets are ignored.
	for i := 0; i < 8; i++ {
		if pkt[24+i] != expectedNonce[i] {
			return Response{}, ErrOriginateMismatch
		}
	}

	if stratum == 0 {
		return Response{}, &KissOfDeathError{Code: parseKissCode(pkt[12:16])}
	}
	if leap == leapUnsync {
		return Response{}, ErrServerUnsynchronized
	}
	if stratum > 15 {
		return Response{}, ErrInvalidResponse
	}

	t2Sec := getUint32BE(pkt[32:36])
	t2Frac := getUint32BE(pkt[36:40])
	t3Sec := getUint32BE(pkt[40:44])
	t3Frac := getUint32BE(pkt[44:48])

	if t3Sec == 0 && t3Frac == 0 {
		return Response{}, ErrInvalidResponse
	}

	t3Nano := ntpToUnixNano(t3Sec, t3Frac)

	clientElapsed := t4Mono.Sub(t1Mono)
	if clientElapsed < 0 {
		clientElapsed = 0
	}

	rtt := clientElapsed
	if t2Sec != 0 || t2Frac != 0 {
		t2Nano := ntpToUnixNano(t2Sec, t2Frac)
		serverElapsed := time.Duration(t3Nano - t2Nano)
		if serverElapsed > 0 {
			if serverElapsed < clientElapsed {
				rtt = clientElapsed - serverElapsed
			} else {
				rtt = 0
			}
		}
	}

	// Assuming symmetric network delay, the server's transmit instant T3
	// occurred RTT/2 before the packet arrived locally at T4.
	wallAtT4 := t3Nano + int64(rtt/2)

	return Response{
		UnixSec:   unixSecFloor(wallAtT4),
		UnixNano:  wallAtT4,
		Monotonic: t4Mono,
		RTT:       rtt,
		Stratum:   stratum,
		Leap:      leap,
		Precision: int8(pkt[3]),
	}, nil
}

// ntpToUnixNano converts a 64-bit NTP timestamp (32-bit seconds, 32-bit
// fractional seconds) to Unix nanoseconds, handling the 2036 Era 1 rollover.
func ntpToUnixNano(sec, frac uint32) int64 {
	var unixSec int64
	if (sec & 0x80000000) != 0 {
		unixSec = int64(sec) - ntpEpochOffset
	} else {
		unixSec = int64(sec) + ntpEra1Offset
	}
	fracNano := int64((uint64(frac) * uint64(nanosPerSecond)) >> 32)
	return unixSec*nanosPerSecond + fracNano
}

func unixSecFloor(unixNano int64) int64 {
	sec := unixNano / nanosPerSecond
	if unixNano < 0 && unixNano%nanosPerSecond != 0 {
		sec--
	}
	return sec
}

func getUint32BE(b []byte) uint32 {
	return uint32(b[0])<<24 | uint32(b[1])<<16 | uint32(b[2])<<8 | uint32(b[3])
}

func putUint64BE(b []byte, v uint64) {
	b[0] = byte(v >> 56)
	b[1] = byte(v >> 48)
	b[2] = byte(v >> 40)
	b[3] = byte(v >> 32)
	b[4] = byte(v >> 24)
	b[5] = byte(v >> 16)
	b[6] = byte(v >> 8)
	b[7] = byte(v)
}

func parseKissCode(b []byte) string {
	end := len(b)
	for end > 0 && b[end-1] == 0 {
		end--
	}
	if end == 0 {
		return ""
	}
	var out [4]byte
	n := 0
	for i := 0; i < end && i < len(out); i++ {
		c := b[i]
		if c >= 0x20 && c <= 0x7e {
			out[n] = c
			n++
		}
	}
	return string(out[:n])
}

// normalizeServerAddr appends ":123" when addr omits an explicit port.
func normalizeServerAddr(addr string) string {
	if addr == "" {
		return ""
	}
	// Bracketed IPv6 literal, e.g. "[::1]" or "[::1]:123".
	if addr[0] == '[' {
		for i := 1; i < len(addr); i++ {
			if addr[i] == ']' {
				if i+1 < len(addr) && addr[i+1] == ':' {
					return addr
				}
				return addr + ":" + DefaultPort
			}
		}
		return addr
	}
	// Check for an existing ":port" suffix (single colon = host:port).
	colonIdx := -1
	colonCount := 0
	for i := 0; i < len(addr); i++ {
		if addr[i] == ':' {
			colonIdx = i
			colonCount++
		}
	}
	if colonCount == 1 && colonIdx < len(addr)-1 {
		return addr
	}
	if colonCount > 1 {
		// Bare IPv6 literal without brackets.
		return "[" + addr + "]:" + DefaultPort
	}
	return addr + ":" + DefaultPort
}

var (
	nonceMu    sync.Mutex
	nonceState uint64 = 0x9e3779b97f4a7c15
)

// nextNonce produces a unique non-zero 8-byte token for the SNTP Transmit
// Timestamp field using SplitMix64 mixed with monotonic time.
func nextNonce() [8]byte {
	nonceMu.Lock()
	nonceState += 0x9e3779b97f4a7c15
	z := nonceState ^ uint64(time.Now().UnixNano())
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	z = z ^ (z >> 31)
	if z == 0 {
		z = 1
	}
	nonceMu.Unlock()

	var out [8]byte
	putUint64BE(out[:], z)
	return out
}
