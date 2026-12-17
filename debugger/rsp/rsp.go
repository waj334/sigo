// Package rsp implements GDB Remote Serial Protocol (RSP) packet framing,
// checksums, binary escaping, run-length encoding expansion, QStartNoAckMode,
// and out-of-band Ctrl-C (0x03) interrupt handling.
package rsp

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
)

// Control bytes on the RSP wire.
const (
	ByteAck       byte = '+'
	ByteNack      byte = '-'
	ByteStart     byte = '$'
	ByteEnd       byte = '#'
	ByteEscape    byte = '}'
	ByteRLE       byte = '*'
	ByteInterrupt byte = 0x03 // Out-of-band Ctrl-C interrupt
)

// MaxPacketSize bounds incoming RSP packet payloads so malformed streams cannot
// exhaust host memory while still allowing large qXfer XML / vFlashWrite chunks.
const MaxPacketSize = 4 * 1024 * 1024

var (
	// ErrBadChecksum is returned in no-ack mode when a frame's 2-digit hex
	// checksum does not match its payload.
	ErrBadChecksum = errors.New("rsp: bad packet checksum")

	// ErrPacketTooLarge is returned when a packet exceeds MaxPacketSize.
	ErrPacketTooLarge = errors.New("rsp: packet exceeds maximum size")

	// ErrInvalidRLE is returned when expanding a malformed RLE sequence.
	ErrInvalidRLE = errors.New("rsp: invalid run-length encoding")
)

// EventKind identifies an incoming RSP wire event.
type EventKind uint8

const (
	// EventPacket represents a framed `$payload#xx` packet.
	EventPacket EventKind = iota + 1
	// EventInterrupt represents an out-of-band `0x03` (Ctrl-C) byte.
	EventInterrupt
)

// Event is a single RSP packet or out-of-band interrupt read from a Conn.
type Event struct {
	Kind    EventKind
	Payload []byte
}

// String returns Payload as a string.
func (e Event) String() string {
	return string(e.Payload)
}

// Checksum computes the 8-bit modulo-256 RSP checksum over data.
func Checksum(data []byte) uint8 {
	var sum uint8
	for _, b := range data {
		sum += b
	}
	return sum
}

// FormatPacket wraps payload into a framed `$payload#xx` RSP packet.
func FormatPacket(payload []byte) []byte {
	const hexDigits = "0123456789abcdef"
	sum := Checksum(payload)
	out := make([]byte, len(payload)+4)
	out[0] = ByteStart
	copy(out[1:], payload)
	out[len(payload)+1] = ByteEnd
	out[len(payload)+2] = hexDigits[sum>>4]
	out[len(payload)+3] = hexDigits[sum&0x0f]
	return out
}

// FormatPacketString wraps payload string s into a framed `$payload#xx` packet.
func FormatPacketString(s string) []byte {
	return FormatPacket([]byte(s))
}

// EscapeBinary escapes raw binary bytes for RSP binary packets (`X`,
// `vFlashWrite`, `qXfer` responses). Bytes `#` (0x23), `$` (0x24), `}` (0x7d),
// and `*` (0x2a) are prefixed with `}` (0x7d) and XORed with 0x20.
func EscapeBinary(raw []byte) []byte {
	extra := 0
	for _, b := range raw {
		if needsBinaryEscape(b) {
			extra++
		}
	}
	if extra == 0 {
		out := make([]byte, len(raw))
		copy(out, raw)
		return out
	}
	out := make([]byte, 0, len(raw)+extra)
	for _, b := range raw {
		if needsBinaryEscape(b) {
			out = append(out, ByteEscape, b^0x20)
		} else {
			out = append(out, b)
		}
	}
	return out
}

func needsBinaryEscape(b byte) bool {
	return b == ByteEnd || b == ByteStart || b == ByteEscape || b == ByteRLE
}

// UnescapeBinary reverses RSP `}` (0x7d) binary escaping in payload.
func UnescapeBinary(escaped []byte) []byte {
	if bytes.IndexByte(escaped, ByteEscape) < 0 {
		out := make([]byte, len(escaped))
		copy(out, escaped)
		return out
	}
	out := make([]byte, 0, len(escaped))
	for i := 0; i < len(escaped); i++ {
		if escaped[i] == ByteEscape && i+1 < len(escaped) {
			i++
			out = append(out, escaped[i]^0x20)
		} else {
			out = append(out, escaped[i])
		}
	}
	return out
}

// ExpandRLE expands GDB RSP run-length encoding (`<char>*<repeat>`), where
// `<repeat>` is an ASCII byte >= 32 (excluding `$` and `#`) indicating
// `repeat - 29` additional copies of `<char>` (i.e. `repeat - 28` total).
func ExpandRLE(payload []byte) ([]byte, error) {
	if bytes.IndexByte(payload, ByteRLE) < 0 {
		out := make([]byte, len(payload))
		copy(out, payload)
		return out, nil
	}
	out := make([]byte, 0, len(payload)*2)
	for i := 0; i < len(payload); i++ {
		b := payload[i]
		if b == ByteRLE {
			if len(out) == 0 || i+1 >= len(payload) {
				return nil, ErrInvalidRLE
			}
			rep := payload[i+1]
			if rep < 32 || rep > 126 || rep == ByteStart || rep == ByteEnd {
				return nil, ErrInvalidRLE
			}
			count := int(rep) - 29
			prev := out[len(out)-1]
			for range count {
				out = append(out, prev)
			}
			i++
			continue
		}
		out = append(out, b)
	}
	return out, nil
}

// EncodeHex encodes raw bytes as lowercase hexadecimal text.
func EncodeHex(b []byte) string {
	return hex.EncodeToString(b)
}

// DecodeHex decodes hexadecimal text (expanding any RSP RLE first) into bytes.
func DecodeHex(s string) ([]byte, error) {
	expanded, err := ExpandRLE([]byte(s))
	if err != nil {
		return nil, err
	}
	dst := make([]byte, hex.DecodedLen(len(expanded)))
	n, err := hex.Decode(dst, expanded)
	if err != nil {
		return nil, err
	}
	return dst[:n], nil
}

// EncodeULE32 formats v as an 8-character little-endian hex string (target byte order).
func EncodeULE32(v uint32) string {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	return hex.EncodeToString(b[:])
}

// DecodeULE32 parses an 8-character little-endian hex string into a uint32.
func DecodeULE32(hexStr string) (uint32, error) {
	b, err := DecodeHex(hexStr)
	if err != nil {
		return 0, err
	}
	if len(b) != 4 {
		return 0, fmt.Errorf("rsp: expected 4 bytes for uint32, got %d", len(b))
	}
	return binary.LittleEndian.Uint32(b), nil
}

// EncodeULE64 formats v as a 16-character little-endian hex string.
func EncodeULE64(v uint64) string {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], v)
	return hex.EncodeToString(b[:])
}

// DecodeULE64 parses a 16-character little-endian hex string into a uint64.
func DecodeULE64(hexStr string) (uint64, error) {
	b, err := DecodeHex(hexStr)
	if err != nil {
		return 0, err
	}
	if len(b) != 8 {
		return 0, fmt.Errorf("rsp: expected 8 bytes for uint64, got %d", len(b))
	}
	return binary.LittleEndian.Uint64(b), nil
}

// Conn wraps a bidirectional byte stream (such as a TCP socket or serial/USB
// pipe) with RSP packet framing, ack/no-ack handling, NACK retransmission, and
// Ctrl-C (0x03) interrupt support.
//
// ReadEvent is intended to be called by a single reader goroutine, while
// SendPacket / SendInterrupt are safe for concurrent callers.
type Conn struct {
	rw     io.ReadWriter
	closer io.Closer
	r      *bufio.Reader

	writeMu   sync.Mutex
	lastFrame []byte

	noAck atomic.Bool
}

// NewConn wraps rw as an RSP connection starting in standard ACK mode.
func NewConn(rw io.ReadWriter) *Conn {
	c := &Conn{
		rw: rw,
		r:  bufio.NewReaderSize(rw, 64*1024),
	}
	if cl, ok := rw.(io.Closer); ok {
		c.closer = cl
	}
	return c
}

// SetNoAck enables or disables QStartNoAckMode on this connection.
func (c *Conn) SetNoAck(enabled bool) {
	c.noAck.Store(enabled)
	if enabled {
		c.writeMu.Lock()
		c.lastFrame = nil
		c.writeMu.Unlock()
	}
}

// NoAck reports whether QStartNoAckMode is active on this connection.
func (c *Conn) NoAck() bool {
	return c.noAck.Load()
}

// Close closes the underlying stream if it implements io.Closer.
func (c *Conn) Close() error {
	if c.closer != nil {
		return c.closer.Close()
	}
	return nil
}

// ReadEvent reads the next framed packet (`$...#xx`) or out-of-band interrupt
// (`0x03`) from the stream. In ACK mode, ReadEvent automatically replies `+` on
// valid checksums, `-` (and waits for retransmission) on invalid checksums, and
// retransmits the last sent packet upon receiving `-`.
func (c *Conn) ReadEvent() (Event, error) {
	var buf []byte

	for {
		b, err := c.r.ReadByte()
		if err != nil {
			return Event{}, err
		}

		switch b {
		case ByteInterrupt:
			return Event{Kind: EventInterrupt}, nil

		case ByteAck:
			// Peer acknowledged our previous packet.
			continue

		case ByteNack:
			if !c.NoAck() {
				if err := c.retransmitLast(); err != nil {
					return Event{}, err
				}
			}
			continue

		case ByteStart:
			buf = buf[:0]
			var sum uint8
			for {
				pb, err := c.r.ReadByte()
				if err != nil {
					return Event{}, err
				}
				if pb == ByteStart {
					// Resynchronize if a previous packet was truncated before '#'.
					buf = buf[:0]
					sum = 0
					continue
				}
				if pb == ByteEnd {
					break
				}
				if len(buf) >= MaxPacketSize {
					return Event{}, ErrPacketTooLarge
				}
				buf = append(buf, pb)
				sum += pb
			}

			h1, err := c.r.ReadByte()
			if err != nil {
				return Event{}, err
			}
			h2, err := c.r.ReadByte()
			if err != nil {
				return Event{}, err
			}

			wantSum, ok := parseHexByte(h1, h2)
			if !ok || wantSum != sum {
				if c.NoAck() {
					return Event{}, ErrBadChecksum
				}
				if err := c.writeRaw([]byte{ByteNack}); err != nil {
					return Event{}, err
				}
				continue
			}

			if !c.NoAck() {
				if err := c.writeRaw([]byte{ByteAck}); err != nil {
					return Event{}, err
				}
			}

			payload := make([]byte, len(buf))
			copy(payload, buf)
			return Event{
				Kind:    EventPacket,
				Payload: payload,
			}, nil

		default:
			// Ignore stray inter-packet noise.
			continue
		}
	}
}

// SendPacket frames payload as `$payload#xx` and writes it to the stream.
func (c *Conn) SendPacket(payload []byte) error {
	frame := FormatPacket(payload)
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	if !c.NoAck() {
		c.lastFrame = frame
	}
	return writeAll(c.rw, frame)
}

// SendPacketString frames s as `$s#xx` and writes it to the stream.
func (c *Conn) SendPacketString(s string) error {
	return c.SendPacket([]byte(s))
}

// SendInterrupt writes an out-of-band `0x03` (Ctrl-C) byte to the stream.
func (c *Conn) SendInterrupt() error {
	return c.writeRaw([]byte{ByteInterrupt})
}

func (c *Conn) retransmitLast() error {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	if len(c.lastFrame) == 0 {
		return nil
	}
	return writeAll(c.rw, c.lastFrame)
}

func (c *Conn) writeRaw(p []byte) error {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	return writeAll(c.rw, p)
}

func writeAll(w io.Writer, p []byte) error {
	for len(p) > 0 {
		n, err := w.Write(p)
		if err != nil {
			return err
		}
		if n <= 0 {
			return io.ErrShortWrite
		}
		p = p[n:]
	}
	return nil
}

func parseHexByte(hi, lo byte) (uint8, bool) {
	vHi, ok1 := fromHexChar(hi)
	vLo, ok2 := fromHexChar(lo)
	if !ok1 || !ok2 {
		return 0, false
	}
	return (vHi << 4) | vLo, true
}

func fromHexChar(c byte) (uint8, bool) {
	switch {
	case c >= '0' && c <= '9':
		return c - '0', true
	case c >= 'a' && c <= 'f':
		return c - 'a' + 10, true
	case c >= 'A' && c <= 'F':
		return c - 'A' + 10, true
	default:
		return 0, false
	}
}
