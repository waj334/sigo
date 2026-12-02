// Package base64 implements RFC 4648 base64 encoding and decoding optimized
// for zero heap allocations on embedded targets.
package base64

import (
	"io"
	"strconv"
)

const (
	StdPadding rune = '='
	NoPadding  rune = -1

	invalidSextet uint8 = 0xFF
	skipByte      uint8 = 0xFE

	stdAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
	urlAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
)

// CorruptInputError reports the byte offset of an invalid base64 character.
type CorruptInputError int64

func (e CorruptInputError) Error() string {
	return "illegal base64 data at input byte " + strconv.FormatInt(int64(e), 10)
}

var errInvalidPadding = CorruptInputError(0)

// Encoding defines a 64-symbol radix-64 alphabet, padding character, and
// strictness mode.
type Encoding struct {
	alphabet [64]byte
	decMap   [256]uint8
	padChar  rune
	strict   bool
}

var (
	stdEncVal    = initEncoding(stdAlphabet, StdPadding, false)
	urlEncVal    = initEncoding(urlAlphabet, StdPadding, false)
	rawStdEncVal = initEncoding(stdAlphabet, NoPadding, false)
	rawURLEncVal = initEncoding(urlAlphabet, NoPadding, false)

	// Package-level pointers reference static globals to avoid init-time heap
	// allocations on embedded targets.
	StdEncoding    = &stdEncVal
	URLEncoding    = &urlEncVal
	RawStdEncoding = &rawStdEncVal
	RawURLEncoding = &rawURLEncVal
)

func initEncoding(encoder string, pad rune, strict bool) Encoding {
	if len(encoder) != 64 {
		panic("base64: alphabet must be 64 bytes")
	}
	var e Encoding
	e.padChar = pad
	e.strict = strict
	for i := 0; i < 256; i++ {
		e.decMap[i] = invalidSextet
	}
	e.decMap['\r'] = skipByte
	e.decMap['\n'] = skipByte
	for i := 0; i < 64; i++ {
		c := encoder[i]
		if c == '\r' || c == '\n' || rune(c) == pad {
			panic("base64: invalid character in alphabet")
		}
		if e.decMap[c] != invalidSextet {
			panic("base64: duplicate character in alphabet")
		}
		e.alphabet[i] = c
		e.decMap[c] = uint8(i)
	}
	return e
}

// NewEncoding constructs a custom 64-byte base64 Encoding padded with '='.
func NewEncoding(encoder string) *Encoding {
	e := initEncoding(encoder, StdPadding, false)
	return &e
}

// WithPadding returns a copy of enc configured to use padding (or NoPadding).
func (enc Encoding) WithPadding(padding rune) *Encoding {
	if padding == '\r' || padding == '\n' || padding > 0xFF {
		panic("base64: invalid padding rune")
	}
	if padding != NoPadding {
		for i := 0; i < 64; i++ {
			if rune(enc.alphabet[i]) == padding {
				panic("base64: padding collides with alphabet")
			}
		}
	}
	enc.padChar = padding
	return &enc
}

// Strict returns a copy of enc requiring zeroed trailing pad bits.
func (enc Encoding) Strict() *Encoding {
	enc.strict = true
	return &enc
}

// EncodedLen returns the byte length of n raw bytes encoded with enc.
func (enc *Encoding) EncodedLen(n int) int {
	if enc.padChar == NoPadding {
		return n/3*4 + (n%3*8+5)/6
	}
	return (n + 2) / 3 * 4
}

// DecodedLen returns the maximum decoded byte length for n encoded bytes.
func (enc *Encoding) DecodedLen(n int) int {
	if enc.padChar == NoPadding {
		return n/4*3 + n%4*6/8
	}
	return n / 4 * 3
}

// Encode writes the base64 encoding of src into dst (which must have length >=
// enc.EncodedLen(len(src))) with zero heap allocations.
func (enc *Encoding) Encode(dst, src []byte) {
	if len(src) == 0 {
		return
	}
	di, si := 0, 0
	limit := (len(src) / 3) * 3
	for si < limit {
		v := uint32(src[si])<<16 | uint32(src[si+1])<<8 | uint32(src[si+2])
		dst[di] = enc.alphabet[(v>>18)&0x3F]
		dst[di+1] = enc.alphabet[(v>>12)&0x3F]
		dst[di+2] = enc.alphabet[(v>>6)&0x3F]
		dst[di+3] = enc.alphabet[v&0x3F]
		si += 3
		di += 4
	}

	rem := len(src) - si
	if rem == 0 {
		return
	}

	v := uint32(src[si]) << 16
	if rem == 2 {
		v |= uint32(src[si+1]) << 8
	}
	dst[di] = enc.alphabet[(v>>18)&0x3F]
	dst[di+1] = enc.alphabet[(v>>12)&0x3F]
	if rem == 2 {
		dst[di+2] = enc.alphabet[(v>>6)&0x3F]
		if enc.padChar != NoPadding {
			dst[di+3] = byte(enc.padChar)
		}
	} else if enc.padChar != NoPadding {
		dst[di+2] = byte(enc.padChar)
		dst[di+3] = byte(enc.padChar)
	}
}

// AppendEncode appends the base64 encoding of src onto dst, growing dst only
// when cap(dst)-len(dst) < enc.EncodedLen(len(src)).
func (enc *Encoding) AppendEncode(dst, src []byte) []byte {
	need := enc.EncodedLen(len(src))
	start := len(dst)
	if cap(dst)-start >= need {
		dst = dst[:start+need]
	} else {
		grown := make([]byte, start+need)
		copy(grown, dst)
		dst = grown
	}
	enc.Encode(dst[start:], src)
	return dst
}

// EncodeToString returns the base64 encoding of src as a string.
func (enc *Encoding) EncodeToString(src []byte) string {
	buf := make([]byte, enc.EncodedLen(len(src)))
	enc.Encode(buf, src)
	return string(buf)
}

// Decode decodes base64-encoded src into dst, returning the number of bytes
// written and any syntax/padding error without allocating on valid inputs.
func (enc *Encoding) Decode(dst, src []byte) (int, error) {
	if len(src) == 0 {
		return 0, nil
	}

	var qVals [4]uint8
	var qPos [4]int
	qCount := 0
	di := 0
	hasPad := enc.padChar != NoPadding
	padByte := byte(enc.padChar)
	seenPad := false
	padCount := 0
	padOffset := 0

	for i := 0; i < len(src); i++ {
		c := src[i]
		m := enc.decMap[c]
		if m == skipByte {
			continue
		}
		if hasPad && c == padByte {
			if qCount < 2 && !seenPad {
				return di, CorruptInputError(i)
			}
			if !seenPad {
				seenPad = true
				padOffset = i
			}
			padCount++
			if qCount+padCount > 4 {
				return di, CorruptInputError(i)
			}
			if qCount+padCount == 4 {
				nOut, ok := flushQuantum(dst[di:], qVals, qCount, enc.strict)
				di += nOut
				if !ok {
					return di, CorruptInputError(qPos[qCount-1])
				}
				// After a padded quantum, only CR/LF whitespace may follow.
				for j := i + 1; j < len(src); j++ {
					if enc.decMap[src[j]] != skipByte {
						return di, CorruptInputError(j)
					}
				}
				return di, nil
			}
			continue
		}

		if seenPad || m == invalidSextet {
			return di, CorruptInputError(i)
		}

		qVals[qCount] = m
		qPos[qCount] = i
		qCount++
		if qCount == 4 {
			v := uint32(qVals[0])<<18 | uint32(qVals[1])<<12 | uint32(qVals[2])<<6 | uint32(qVals[3])
			dst[di] = byte(v >> 16)
			dst[di+1] = byte(v >> 8)
			dst[di+2] = byte(v)
			di += 3
			qCount = 0
		}
	}

	if seenPad {
		// Incomplete padding at end of input.
		return di, CorruptInputError(padOffset)
	}
	if qCount == 0 {
		return di, nil
	}
	if hasPad || qCount == 1 {
		if qCount == 1 {
			return di, CorruptInputError(qPos[0])
		}
		return di, CorruptInputError(len(src))
	}

	nOut, ok := flushQuantum(dst[di:], qVals, qCount, enc.strict)
	di += nOut
	if !ok {
		return di, CorruptInputError(qPos[qCount-1])
	}
	return di, nil
}

func flushQuantum(dst []byte, qVals [4]uint8, qCount int, strict bool) (int, bool) {
	switch qCount {
	case 2:
		v := uint32(qVals[0])<<18 | uint32(qVals[1])<<12
		dst[0] = byte(v >> 16)
		if strict && (v&0xF000) != 0 {
			return 1, false
		}
		return 1, true
	case 3:
		v := uint32(qVals[0])<<18 | uint32(qVals[1])<<12 | uint32(qVals[2])<<6
		dst[0] = byte(v >> 16)
		dst[1] = byte(v >> 8)
		if strict && (v&0x00C0) != 0 {
			return 2, false
		}
		return 2, true
	default:
		return 0, false
	}
}

// AppendDecode appends the base64-decoded bytes of src onto dst, reusing
// spare capacity in dst without heap allocation whenever sufficient.
func (enc *Encoding) AppendDecode(dst, src []byte) ([]byte, error) {
	maxNeed := enc.DecodedLen(len(src))
	start := len(dst)
	if cap(dst)-start >= maxNeed {
		dst = dst[:start+maxNeed]
	} else {
		grown := make([]byte, start+maxNeed)
		copy(grown, dst)
		dst = grown
	}
	n, err := enc.Decode(dst[start:], src)
	return dst[:start+n], err
}

// DecodeString decodes a base64 string into a newly allocated byte slice.
func (enc *Encoding) DecodeString(s string) ([]byte, error) {
	raw := make([]byte, len(s))
	copy(raw, s)
	out := make([]byte, enc.DecodedLen(len(raw)))
	n, err := enc.Decode(out, raw)
	return out[:n], err
}

// StreamEncoder encodes binary writes into base64 onto a concrete io.Writer W
// with zero interface dispatch and zero per-write heap allocations.
type StreamEncoder[W io.Writer] struct {
	enc  *Encoding
	w    W
	err  error
	tail [3]byte
	nBuf int
	out  [1024]byte
}

// Init initializes a StreamEncoder in place.
func (s *StreamEncoder[W]) Init(enc *Encoding, w W) {
	s.enc = enc
	s.w = w
	s.err = nil
	s.nBuf = 0
}

func (s *StreamEncoder[W]) Write(p []byte) (int, error) {
	if s.err != nil {
		return 0, s.err
	}
	if len(p) == 0 {
		return 0, nil
	}
	written := 0
	if s.nBuf > 0 {
		for len(p) > 0 && s.nBuf < 3 {
			s.tail[s.nBuf] = p[0]
			s.nBuf++
			p = p[1:]
			written++
		}
		if s.nBuf < 3 {
			return written, nil
		}
		s.enc.Encode(s.out[:4], s.tail[:3])
		if _, err := s.w.Write(s.out[:4]); err != nil {
			s.err = err
			return written, err
		}
		s.nBuf = 0
	}

	const maxChunkRaw = (len(s.out) / 4) * 3
	for len(p) >= 3 {
		chunk := len(p)
		if chunk > maxChunkRaw {
			chunk = maxChunkRaw
		}
		chunk = (chunk / 3) * 3
		outN := (chunk / 3) * 4
		s.enc.Encode(s.out[:outN], p[:chunk])
		if _, err := s.w.Write(s.out[:outN]); err != nil {
			s.err = err
			return written, err
		}
		p = p[chunk:]
		written += chunk
	}

	for len(p) > 0 {
		s.tail[s.nBuf] = p[0]
		s.nBuf++
		p = p[1:]
		written++
	}
	return written, nil
}

// Close flushes any buffered trailing 1- or 2-byte quantum.
func (s *StreamEncoder[W]) Close() error {
	if s.err == nil && s.nBuf > 0 {
		outN := s.enc.EncodedLen(s.nBuf)
		s.enc.Encode(s.out[:outN], s.tail[:s.nBuf])
		_, s.err = s.w.Write(s.out[:outN])
		s.nBuf = 0
	}
	return s.err
}

// NewEncoder returns a standard io.WriteCloser base64 stream encoder.
func NewEncoder(enc *Encoding, w io.Writer) io.WriteCloser {
	se := &StreamEncoder[io.Writer]{}
	se.Init(enc, w)
	return se
}

// StreamDecoder decodes base64 reads from a concrete io.Reader R without per-
// read heap allocations.
type StreamDecoder[R io.Reader] struct {
	enc     *Encoding
	r       R
	err     error
	readErr error
	inBuf   [1024]byte
	inLen   int
	outBuf  [768]byte
	outPos  int
	outLen  int
}

// Init initializes a StreamDecoder in place.
func (d *StreamDecoder[R]) Init(enc *Encoding, r R) {
	d.enc = enc
	d.r = r
	d.err = nil
	d.readErr = nil
	d.inLen = 0
	d.outPos = 0
	d.outLen = 0
}

func (d *StreamDecoder[R]) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	if d.outPos < d.outLen {
		n := copy(p, d.outBuf[d.outPos:d.outLen])
		d.outPos += n
		if d.outPos == d.outLen {
			d.outPos = 0
			d.outLen = 0
		}
		return n, nil
	}
	if d.err != nil {
		return 0, d.err
	}

	for {
		// Compact non-whitespace input bytes to the front of inBuf.
		cleanN := 0
		for i := 0; i < d.inLen; i++ {
			c := d.inBuf[i]
			if c != '\r' && c != '\n' {
				d.inBuf[cleanN] = c
				cleanN++
			}
		}
		d.inLen = cleanN

		if d.inLen < 4 && d.readErr == nil {
			rn, rerr := d.r.Read(d.inBuf[d.inLen:])
			d.inLen += rn
			if rerr != nil {
				d.readErr = rerr
			}
			continue
		}

		if d.inLen == 0 {
			if d.readErr != nil {
				d.err = d.readErr
				return 0, d.err
			}
			return 0, io.EOF
		}

		decodeInputLen := (d.inLen / 4) * 4
		if d.readErr != nil {
			decodeInputLen = d.inLen
		}
		if decodeInputLen == 0 {
			if d.readErr == io.EOF {
				d.err = io.ErrUnexpectedEOF
				return 0, d.err
			}
			d.err = d.readErr
			return 0, d.err
		}

		dn, derr := d.enc.Decode(d.outBuf[:], d.inBuf[:decodeInputLen])
		rem := d.inLen - decodeInputLen
		if rem > 0 {
			copy(d.inBuf[:rem], d.inBuf[decodeInputLen:d.inLen])
		}
		d.inLen = rem

		if derr != nil {
			d.err = derr
		} else if d.inLen == 0 && d.readErr != nil {
			d.err = d.readErr
		}

		if dn > 0 {
			copied := copy(p, d.outBuf[:dn])
			if copied < dn {
				d.outPos = copied
				d.outLen = dn
				return copied, nil
			}
			if derr != nil {
				return copied, derr
			}
			return copied, nil
		}
		if d.err != nil {
			return 0, d.err
		}
	}
}

// NewDecoder returns a standard io.Reader base64 stream decoder.
func NewDecoder(enc *Encoding, r io.Reader) io.Reader {
	sd := &StreamDecoder[io.Reader]{}
	sd.Init(enc, r)
	return sd
}
