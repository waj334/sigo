package mqtt

import (
	"encoding/binary"
	"unicode/utf8"
)

const (
	maxVarIntValue = 268_435_455 // 0x0FFFFFFF, [MQTT-1.5.5-1]
	maxUTF8Len     = 65_535
)

// MQTT 5.0 Property Identifiers (Section 2.2.2.2).
const (
	propPayloadFormatIndicator          byte = 0x01
	propMessageExpiryInterval           byte = 0x02
	propContentType                     byte = 0x03
	propResponseTopic                   byte = 0x08
	propCorrelationData                 byte = 0x09
	propSubscriptionIdentifier          byte = 0x0B
	propSessionExpiryInterval           byte = 0x11
	propAssignedClientIdentifier        byte = 0x12
	propServerKeepAlive                 byte = 0x13
	propAuthenticationMethod            byte = 0x15
	propAuthenticationData              byte = 0x16
	propRequestProblemInformation       byte = 0x17
	propWillDelayInterval               byte = 0x18
	propRequestResponseInformation      byte = 0x19
	propResponseInformation             byte = 0x1A
	propServerReference                 byte = 0x1C
	propReasonString                    byte = 0x1F
	propReceiveMaximum                  byte = 0x21
	propTopicAliasMaximum               byte = 0x22
	propTopicAlias                      byte = 0x23
	propMaximumQoS                      byte = 0x24
	propRetainAvailable                 byte = 0x25
	propUserProperty                    byte = 0x26
	propMaximumPacketSize               byte = 0x27
	propWildcardSubscriptionAvailable   byte = 0x28
	propSubscriptionIdentifierAvailable byte = 0x29
	propSharedSubscriptionAvailable     byte = 0x2A
)

// propSeenSet tracks single-occurrence MQTT 5.0 property IDs (0x00..0x3F) in a
// 64-bit bitmask to reject duplicate properties per [MQTT-2.2.2.2].
type propSeenSet uint64

func (s *propSeenSet) markOnce(id byte) bool {
	if id >= 64 {
		return false
	}
	mask := propSeenSet(1) << id
	if *s&mask != 0 {
		return false
	}
	*s |= mask
	return true
}

func varIntLen(v uint32) (int, error) {
	switch {
	case v < 128:
		return 1, nil
	case v < 16_384:
		return 2, nil
	case v < 2_097_152:
		return 3, nil
	case v <= maxVarIntValue:
		return 4, nil
	default:
		return 0, ErrMalformedPacket
	}
}

func putVarInt(dst []byte, v uint32) (int, error) {
	if v > maxVarIntValue {
		return 0, ErrMalformedPacket
	}
	n := 0
	for {
		if n >= len(dst) {
			return 0, ErrBufferTooSmall
		}
		b := byte(v & 0x7F)
		v >>= 7
		if v > 0 {
			b |= 0x80
		}
		dst[n] = b
		n++
		if v == 0 {
			return n, nil
		}
	}
}

func getVarInt(src []byte) (uint32, int, error) {
	var val uint32
	var shift uint32
	for i := 0; i < 4; i++ {
		if i >= len(src) {
			return 0, 0, ErrBufferTooSmall
		}
		b := src[i]
		val |= uint32(b&0x7F) << shift
		if b&0x80 == 0 {
			return val, i + 1, nil
		}
		shift += 7
	}
	// 4th byte still had continuation bit set -> > 4 bytes [MQTT-1.5.5-1].
	return 0, 0, ErrMalformedPacket
}

func putByte(dst []byte, v byte) (int, error) {
	if len(dst) < 1 {
		return 0, ErrBufferTooSmall
	}
	dst[0] = v
	return 1, nil
}

func getByte(src []byte) (byte, int, error) {
	if len(src) < 1 {
		return 0, 0, ErrMalformedPacket
	}
	return src[0], 1, nil
}

func putUint16(dst []byte, v uint16) (int, error) {
	if len(dst) < 2 {
		return 0, ErrBufferTooSmall
	}
	binary.BigEndian.PutUint16(dst, v)
	return 2, nil
}

func getUint16(src []byte) (uint16, int, error) {
	if len(src) < 2 {
		return 0, 0, ErrMalformedPacket
	}
	return binary.BigEndian.Uint16(src), 2, nil
}

func putUint32(dst []byte, v uint32) (int, error) {
	if len(dst) < 4 {
		return 0, ErrBufferTooSmall
	}
	binary.BigEndian.PutUint32(dst, v)
	return 4, nil
}

func getUint32(src []byte) (uint32, int, error) {
	if len(src) < 4 {
		return 0, 0, ErrMalformedPacket
	}
	return binary.BigEndian.Uint32(src), 4, nil
}

// validateMQTTUTF8 validates an MQTT UTF-8 string per Section 1.5.4:
// valid UTF-8, length <= 65535, no U+0000, and no UTF-16 surrogates
// (utf8.Valid already rejects surrogates and overlong encodings).
// MQTT 5.0 [MQTT-1.5.4-3] also forbids Unicode noncharacters, though only
// U+0000 and invalid UTF-8 are MUST-reject; we check noncharacters too!
func validateMQTTUTF8Bytes(b []byte) bool {
	if len(b) > maxUTF8Len {
		return false
	}
	// Fast ASCII scan first (common case for MQTT topics and keys).
	allASCII := true
	for i := 0; i < len(b); i++ {
		c := b[i]
		if c == 0 {
			return false
		}
		if c >= 0x80 {
			allASCII = false
			break
		}
	}
	if allASCII {
		return true
	}
	for i := 0; i < len(b); {
		if b[i] == 0 {
			return false
		}
		if b[i] < 0x80 {
			i++
			continue
		}
		r, size := utf8.DecodeRune(b[i:])
		if r == utf8.RuneError && size == 1 {
			return false
		}
		if isDisallowedMQTTRune(r) {
			return false
		}
		i += size
	}
	return true
}

func validateMQTTUTF8String(s string) bool {
	if len(s) > maxUTF8Len {
		return false
	}
	allASCII := true
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == 0 {
			return false
		}
		if c >= 0x80 {
			allASCII = false
			break
		}
	}
	if allASCII {
		return true
	}
	for i := 0; i < len(s); {
		if s[i] == 0 {
			return false
		}
		if s[i] < 0x80 {
			i++
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		if r == utf8.RuneError && size == 1 {
			return false
		}
		if isDisallowedMQTTRune(r) {
			return false
		}
		i += size
	}
	return true
}

// isDisallowedMQTTRune checks MQTT 5.0 Section 1.5.4 disallowed code points:
// C0/C1 control characters (U+0001..U+001F, U+007F..U+009F) are SHOULD NOT,
// while U+0000, surrogates, and Unicode noncharacters (U+FDD0..U+FDEF and
// U+xxFFFE/U+xxFFFF) are MUST NOT [MQTT-1.5.4-1..3].
func isDisallowedMQTTRune(r rune) bool {
	if r == 0 {
		return true
	}
	if r >= 0xFDD0 && r <= 0xFDEF {
		return true
	}
	if (r & 0xFFFE) == 0xFFFE {
		return true
	}
	return false
}

func encodedStringLen(s string) (int, error) {
	if !validateMQTTUTF8String(s) {
		return 0, ErrMalformedPacket
	}
	return 2 + len(s), nil
}

func encodedBytesLen(b []byte) (int, error) {
	if len(b) > maxUTF8Len {
		return 0, ErrMalformedPacket
	}
	return 2 + len(b), nil
}

func putString(dst []byte, s string) (int, error) {
	if !validateMQTTUTF8String(s) {
		return 0, ErrMalformedPacket
	}
	need := 2 + len(s)
	if len(dst) < need {
		return 0, ErrBufferTooSmall
	}
	binary.BigEndian.PutUint16(dst, uint16(len(s)))
	copy(dst[2:], s)
	return need, nil
}

func putBytes(dst []byte, b []byte) (int, error) {
	if len(b) > maxUTF8Len {
		return 0, ErrMalformedPacket
	}
	need := 2 + len(b)
	if len(dst) < need {
		return 0, ErrBufferTooSmall
	}
	binary.BigEndian.PutUint16(dst, uint16(len(b)))
	copy(dst[2:], b)
	return need, nil
}

func getStringBytes(src []byte) ([]byte, int, error) {
	if len(src) < 2 {
		return nil, 0, ErrMalformedPacket
	}
	l := int(binary.BigEndian.Uint16(src))
	if len(src) < 2+l {
		return nil, 0, ErrMalformedPacket
	}
	b := src[2 : 2+l]
	if !validateMQTTUTF8Bytes(b) {
		return nil, 0, ErrMalformedPacket
	}
	return b, 2 + l, nil
}

func getBinaryBytes(src []byte) ([]byte, int, error) {
	if len(src) < 2 {
		return nil, 0, ErrMalformedPacket
	}
	l := int(binary.BigEndian.Uint16(src))
	if len(src) < 2+l {
		return nil, 0, ErrMalformedPacket
	}
	return src[2 : 2+l], 2 + l, nil
}

func putPropByte(dst []byte, id byte, v byte) (int, error) {
	if len(dst) < 2 {
		return 0, ErrBufferTooSmall
	}
	dst[0] = id
	dst[1] = v
	return 2, nil
}

func putPropUint16(dst []byte, id byte, v uint16) (int, error) {
	if len(dst) < 3 {
		return 0, ErrBufferTooSmall
	}
	dst[0] = id
	binary.BigEndian.PutUint16(dst[1:], v)
	return 3, nil
}

func putPropUint32(dst []byte, id byte, v uint32) (int, error) {
	if len(dst) < 5 {
		return 0, ErrBufferTooSmall
	}
	dst[0] = id
	binary.BigEndian.PutUint32(dst[1:], v)
	return 5, nil
}

func putPropVarInt(dst []byte, id byte, v uint32) (int, error) {
	if len(dst) < 2 {
		return 0, ErrBufferTooSmall
	}
	dst[0] = id
	n, err := putVarInt(dst[1:], v)
	if err != nil {
		return 0, err
	}
	return 1 + n, nil
}

func putPropString(dst []byte, id byte, s string) (int, error) {
	if len(dst) < 3+len(s) {
		return 0, ErrBufferTooSmall
	}
	dst[0] = id
	n, err := putString(dst[1:], s)
	if err != nil {
		return 0, err
	}
	return 1 + n, nil
}

func putPropBytes(dst []byte, id byte, b []byte) (int, error) {
	if len(dst) < 3+len(b) {
		return 0, ErrBufferTooSmall
	}
	dst[0] = id
	n, err := putBytes(dst[1:], b)
	if err != nil {
		return 0, err
	}
	return 1 + n, nil
}

func putPropStringPair(dst []byte, id byte, k, v string) (int, error) {
	need := 1 + 2 + len(k) + 2 + len(v)
	if len(dst) < need {
		return 0, ErrBufferTooSmall
	}
	dst[0] = id
	nk, err := putString(dst[1:], k)
	if err != nil {
		return 0, err
	}
	nv, err := putString(dst[1+nk:], v)
	if err != nil {
		return 0, err
	}
	return 1 + nk + nv, nil
}

func userPropsEncodedLen(props []UserProperty) (int, error) {
	total := 0
	for i := range props {
		kl, err := encodedStringLen(props[i].Key)
		if err != nil {
			return 0, err
		}
		vl, err := encodedStringLen(props[i].Value)
		if err != nil {
			return 0, err
		}
		total += 1 + kl + vl
	}
	return total, nil
}

func putUserProps(dst []byte, props []UserProperty) (int, error) {
	off := 0
	for i := range props {
		n, err := putPropStringPair(dst[off:], propUserProperty, props[i].Key, props[i].Value)
		if err != nil {
			return 0, err
		}
		off += n
	}
	return off, nil
}
