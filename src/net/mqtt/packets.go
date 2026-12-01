package mqtt

// PacketType identifies an MQTT Control Packet type (bits 7..4 of byte 1).
type PacketType byte

const (
	PacketConnect     PacketType = 1
	PacketConnack     PacketType = 2
	PacketPublish     PacketType = 3
	PacketPuback      PacketType = 4
	PacketPubrec      PacketType = 5
	PacketPubrel      PacketType = 6
	PacketPubcomp     PacketType = 7
	PacketSubscribe   PacketType = 8
	PacketSuback      PacketType = 9
	PacketUnsubscribe PacketType = 10
	PacketUnsuback    PacketType = 11
	PacketPingreq     PacketType = 12
	PacketPingresp    PacketType = 13
	PacketDisconnect  PacketType = 14
	PacketAuth        PacketType = 15

	// Short aliases matching tinygo-mqtt packet constants.
	CONNECT     = PacketConnect
	CONNACK     = PacketConnack
	PUBLISH     = PacketPublish
	PUBACK      = PacketPuback
	PUBREC      = PacketPubrec
	PUBREL      = PacketPubrel
	PUBCOMP     = PacketPubcomp
	SUBSCRIBE   = PacketSubscribe
	SUBACK      = PacketSuback
	UNSUBSCRIBE = PacketUnsubscribe
	UNSUBACK    = PacketUnsuback
	PINGREQ     = PacketPingreq
	PINGRESP    = PacketPingresp
	DISCONNECT  = PacketDisconnect
	AUTH        = PacketAuth
)

// ProtocolVersion is the MQTT protocol level sent in CONNECT.
type ProtocolVersion byte

const (
	MQTT31  ProtocolVersion = 3
	MQTT311 ProtocolVersion = 4
	MQTT5   ProtocolVersion = 5
)

const defaultReceiveMaximum uint16 = 65535

// FixedHeader represents the 2..5 byte MQTT Fixed Header.
type FixedHeader struct {
	Type      PacketType
	Flags     byte
	Remaining uint32
}

func (h FixedHeader) validateFlags() error {
	switch h.Type {
	case PacketPublish:
		qos := QoS((h.Flags >> 1) & 0x03)
		if qos > QoS2 {
			return ErrMalformedPacket
		}
		if qos == QoS0 && (h.Flags&0x08) != 0 {
			// [MQTT-3.3.1-2]: DUP MUST be set to 0 for all QoS 0 messages.
			return ErrProtocolError
		}
		return nil
	case PacketPubrel, PacketSubscribe, PacketUnsubscribe:
		if (h.Flags & 0x0F) != 0x02 {
			return ErrMalformedPacket
		}
		return nil
	case PacketConnect, PacketConnack, PacketPuback, PacketPubrec, PacketPubcomp,
		PacketSuback, PacketUnsuback, PacketPingreq, PacketPingresp, PacketDisconnect, PacketAuth:
		if (h.Flags & 0x0F) != 0x00 {
			return ErrMalformedPacket
		}
		return nil
	default:
		return ErrMalformedPacket
	}
}

func encodeFixedHeader(dst []byte, pktType PacketType, flags byte, remaining uint32) (int, error) {
	if len(dst) < 2 {
		return 0, ErrBufferTooSmall
	}
	dst[0] = (byte(pktType) << 4) | (flags & 0x0F)
	n, err := putVarInt(dst[1:], remaining)
	if err != nil {
		return 0, err
	}
	return 1 + n, nil
}

func decodeFixedHeader(src []byte) (FixedHeader, int, error) {
	if len(src) < 2 {
		return FixedHeader{}, 0, ErrBufferTooSmall
	}
	h := FixedHeader{
		Type:  PacketType(src[0] >> 4),
		Flags: src[0] & 0x0F,
	}
	rem, n, err := getVarInt(src[1:])
	if err != nil {
		return FixedHeader{}, 0, err
	}
	h.Remaining = rem
	if err := h.validateFlags(); err != nil {
		return FixedHeader{}, 0, err
	}
	return h, 1 + n, nil
}

// UserProperty is an ordered UTF-8 key-value pair (MQTT 5.0 Section 3.1.2.11.8).
// Using a slice instead of a map preserves wire ordering and duplicate keys.
type UserProperty struct {
	Key   string
	Value string
}

// UserPropertyView is a zero-copy view of a decoded User Property whose slices
// reference the receive buffer.
type UserPropertyView struct {
	Key   []byte
	Value []byte
}

// Connect represents an MQTT CONNECT packet.
type Connect struct {
	Version      ProtocolVersion // Defaults to MQTT5 when zero.
	CleanStart   bool            // Clean Start (MQTT 5.0) / Clean Session (MQTT 3.1.1).
	CleanSession bool            // Alias OR-ed with CleanStart for compatibility.
	KeepAlive    uint16          // Seconds; 0 disables keep-alive.
	ClientID     string
	Username     string
	Password     []byte
	PasswordStr  string // Optional string form when Password is nil.

	// Will configuration: enabled when WillFlag is true or WillTopic is non-empty.
	WillFlag                  bool
	WillRetain                bool
	WillQoS                   QoS
	WillTopic                 string
	WillPayload               []byte
	WillDelayInterval         uint32
	WillPayloadFormatUTF8     bool
	HasWillPayloadFormat      bool
	WillMessageExpiryInterval uint32
	HasWillMessageExpiry      bool
	WillContentType           string
	WillResponseTopic         string
	WillCorrelationData       []byte
	WillUserProperties        []UserProperty

	// Variable header properties (MQTT 5.0).
	SessionExpiryInterval      uint32
	HasSessionExpiry           bool
	ReceiveMaximum             uint16 // 0 omits property (server defaults to 65535).
	MaximumPacketSize          uint32 // 0 omits property (no limit).
	TopicAliasMaximum          uint16
	RequestResponseInformation bool
	RequestProblemInformation  byte // 0 or 1 when HasRequestProblemInfo is true (default 1 when omitted).
	HasRequestProblemInfo      bool
	UserProperties             []UserProperty
	AuthenticationMethod       string
	AuthenticationData         []byte
}

func (c *Connect) effectiveVersion() ProtocolVersion {
	if c.Version == 0 {
		return MQTT5
	}
	return c.Version
}

func (c *Connect) passwordBytes() (b []byte, str string, has bool) {
	if c.Password != nil {
		return c.Password, "", true
	}
	if len(c.PasswordStr) > 0 {
		return nil, c.PasswordStr, true
	}
	return nil, "", false
}

func (c *Connect) hasWill() bool {
	return c.WillFlag || len(c.WillTopic) > 0
}

func (c *Connect) computeLengths() (vhLen, propsLen, willPropsLen, payloadLen uint32, flags byte, err error) {
	ver := c.effectiveVersion()
	if ver != MQTT5 && ver != MQTT311 && ver != MQTT31 {
		return 0, 0, 0, 0, 0, ErrProtocolError
	}

	// Protocol Name ("MQTT" = 6 bytes, or "MQIsdp" = 8 bytes for 3.1) + Level(1) + Flags(1) + KeepAlive(2).
	protoHeader := uint32(10)
	if ver == MQTT31 {
		protoHeader = 12
	}

	if c.CleanStart || c.CleanSession {
		flags |= 1 << 1
	}

	cidLen, err := encodedStringLen(c.ClientID)
	if err != nil {
		return 0, 0, 0, 0, 0, err
	}
	payloadLen += uint32(cidLen)

	if len(c.AuthenticationData) > 0 && len(c.AuthenticationMethod) == 0 {
		// [MQTT-3.1.2-25]: It is a Protocol Error to include Authentication Data without Authentication Method.
		return 0, 0, 0, 0, 0, ErrProtocolError
	}
	if c.HasRequestProblemInfo && c.RequestProblemInformation > 1 {
		return 0, 0, 0, 0, 0, ErrProtocolError
	}

	if ver == MQTT5 {
		if c.HasSessionExpiry || c.SessionExpiryInterval > 0 {
			propsLen += 5
		}
		if c.ReceiveMaximum > 0 {
			propsLen += 3
		}
		if c.MaximumPacketSize > 0 {
			propsLen += 5
		}
		if c.TopicAliasMaximum > 0 {
			propsLen += 3
		}
		if c.RequestResponseInformation {
			propsLen += 2
		}
		if c.HasRequestProblemInfo {
			propsLen += 2
		}
		upLen, err := userPropsEncodedLen(c.UserProperties)
		if err != nil {
			return 0, 0, 0, 0, 0, err
		}
		propsLen += uint32(upLen)
		if len(c.AuthenticationMethod) > 0 {
			ml, err := encodedStringLen(c.AuthenticationMethod)
			if err != nil {
				return 0, 0, 0, 0, 0, err
			}
			propsLen += 1 + uint32(ml)
			if len(c.AuthenticationData) > 0 {
				dl, err := encodedBytesLen(c.AuthenticationData)
				if err != nil {
					return 0, 0, 0, 0, 0, err
				}
				propsLen += 1 + uint32(dl)
			}
		}
		pVarLen, err := varIntLen(propsLen)
		if err != nil {
			return 0, 0, 0, 0, 0, err
		}
		vhLen = protoHeader + uint32(pVarLen) + propsLen
	} else {
		vhLen = protoHeader
	}

	if c.hasWill() {
		if len(c.WillTopic) == 0 || !ValidateTopicName(c.WillTopic) {
			return 0, 0, 0, 0, 0, ErrMalformedPacket
		}
		if c.WillQoS > QoS2 {
			return 0, 0, 0, 0, 0, ErrMalformedPacket
		}
		if c.WillPayloadFormatUTF8 && !validateMQTTUTF8Bytes(c.WillPayload) {
			return 0, 0, 0, 0, 0, ErrMalformedPacket
		}
		flags |= 1 << 2
		flags |= (byte(c.WillQoS) & 0x03) << 3
		if c.WillRetain {
			flags |= 1 << 5
		}

		if ver == MQTT5 {
			if c.WillDelayInterval > 0 {
				willPropsLen += 5
			}
			if c.HasWillPayloadFormat || c.WillPayloadFormatUTF8 {
				willPropsLen += 2
			}
			if c.HasWillMessageExpiry || c.WillMessageExpiryInterval > 0 {
				willPropsLen += 5
			}
			if len(c.WillContentType) > 0 {
				cl, err := encodedStringLen(c.WillContentType)
				if err != nil {
					return 0, 0, 0, 0, 0, err
				}
				willPropsLen += 1 + uint32(cl)
			}
			if len(c.WillResponseTopic) > 0 {
				if !ValidateTopicName(c.WillResponseTopic) {
					return 0, 0, 0, 0, 0, ErrProtocolError
				}
				rl, err := encodedStringLen(c.WillResponseTopic)
				if err != nil {
					return 0, 0, 0, 0, 0, err
				}
				willPropsLen += 1 + uint32(rl)
			}
			if len(c.WillCorrelationData) > 0 {
				cdl, err := encodedBytesLen(c.WillCorrelationData)
				if err != nil {
					return 0, 0, 0, 0, 0, err
				}
				willPropsLen += 1 + uint32(cdl)
			}
			wupLen, err := userPropsEncodedLen(c.WillUserProperties)
			if err != nil {
				return 0, 0, 0, 0, 0, err
			}
			willPropsLen += uint32(wupLen)

			wpVarLen, err := varIntLen(willPropsLen)
			if err != nil {
				return 0, 0, 0, 0, 0, err
			}
			payloadLen += uint32(wpVarLen) + willPropsLen
		}

		wtLen, err := encodedStringLen(c.WillTopic)
		if err != nil {
			return 0, 0, 0, 0, 0, err
		}
		wpLen, err := encodedBytesLen(c.WillPayload)
		if err != nil {
			return 0, 0, 0, 0, 0, err
		}
		payloadLen += uint32(wtLen + wpLen)
	}

	if len(c.Username) > 0 {
		flags |= 1 << 7
		ul, err := encodedStringLen(c.Username)
		if err != nil {
			return 0, 0, 0, 0, 0, err
		}
		payloadLen += uint32(ul)
	}

	pwBytes, pwStr, hasPw := c.passwordBytes()
	if hasPw {
		flags |= 1 << 6
		if pwBytes != nil {
			pl, err := encodedBytesLen(pwBytes)
			if err != nil {
				return 0, 0, 0, 0, 0, err
			}
			payloadLen += uint32(pl)
		} else {
			if len(pwStr) > maxUTF8Len {
				return 0, 0, 0, 0, 0, ErrMalformedPacket
			}
			payloadLen += uint32(2 + len(pwStr))
		}
	}

	return vhLen, propsLen, willPropsLen, payloadLen, flags, nil
}

// EncodedLen returns the total wire length of the CONNECT packet.
func (c *Connect) EncodedLen() (int, error) {
	vhLen, _, _, payloadLen, _, err := c.computeLengths()
	if err != nil {
		return 0, err
	}
	rem := vhLen + payloadLen
	rl, err := varIntLen(rem)
	if err != nil {
		return 0, err
	}
	return 1 + rl + int(rem), nil
}

// EncodeTo serializes the CONNECT packet into dst without heap allocations.
func (c *Connect) EncodeTo(dst []byte) (int, error) {
	vhLen, propsLen, willPropsLen, payloadLen, flags, err := c.computeLengths()
	if err != nil {
		return 0, err
	}
	rem := vhLen + payloadLen
	rl, err := varIntLen(rem)
	if err != nil {
		return 0, err
	}
	total := 1 + rl + int(rem)
	if len(dst) < total {
		return 0, ErrBufferTooSmall
	}

	ver := c.effectiveVersion()
	off, err := encodeFixedHeader(dst, PacketConnect, 0, rem)
	if err != nil {
		return 0, err
	}

	protoName := "MQTT"
	if ver == MQTT31 {
		protoName = "MQIsdp"
	}
	n, _ := putString(dst[off:], protoName)
	off += n
	n, _ = putByte(dst[off:], byte(ver))
	off += n
	n, _ = putByte(dst[off:], flags)
	off += n
	n, _ = putUint16(dst[off:], c.KeepAlive)
	off += n

	if ver == MQTT5 {
		n, _ = putVarInt(dst[off:], propsLen)
		off += n
		if c.HasSessionExpiry || c.SessionExpiryInterval > 0 {
			n, _ = putPropUint32(dst[off:], propSessionExpiryInterval, c.SessionExpiryInterval)
			off += n
		}
		if c.ReceiveMaximum > 0 {
			n, _ = putPropUint16(dst[off:], propReceiveMaximum, c.ReceiveMaximum)
			off += n
		}
		if c.MaximumPacketSize > 0 {
			n, _ = putPropUint32(dst[off:], propMaximumPacketSize, c.MaximumPacketSize)
			off += n
		}
		if c.TopicAliasMaximum > 0 {
			n, _ = putPropUint16(dst[off:], propTopicAliasMaximum, c.TopicAliasMaximum)
			off += n
		}
		if c.RequestResponseInformation {
			n, _ = putPropByte(dst[off:], propRequestResponseInformation, 1)
			off += n
		}
		if c.HasRequestProblemInfo {
			n, _ = putPropByte(dst[off:], propRequestProblemInformation, c.RequestProblemInformation)
			off += n
		}
		n, _ = putUserProps(dst[off:], c.UserProperties)
		off += n
		if len(c.AuthenticationMethod) > 0 {
			n, _ = putPropString(dst[off:], propAuthenticationMethod, c.AuthenticationMethod)
			off += n
			if len(c.AuthenticationData) > 0 {
				n, _ = putPropBytes(dst[off:], propAuthenticationData, c.AuthenticationData)
				off += n
			}
		}
	}

	n, _ = putString(dst[off:], c.ClientID)
	off += n

	if c.hasWill() {
		if ver == MQTT5 {
			n, _ = putVarInt(dst[off:], willPropsLen)
			off += n
			if c.WillDelayInterval > 0 {
				n, _ = putPropUint32(dst[off:], propWillDelayInterval, c.WillDelayInterval)
				off += n
			}
			if c.HasWillPayloadFormat || c.WillPayloadFormatUTF8 {
				pf := byte(0)
				if c.WillPayloadFormatUTF8 {
					pf = 1
				}
				n, _ = putPropByte(dst[off:], propPayloadFormatIndicator, pf)
				off += n
			}
			if c.HasWillMessageExpiry || c.WillMessageExpiryInterval > 0 {
				n, _ = putPropUint32(dst[off:], propMessageExpiryInterval, c.WillMessageExpiryInterval)
				off += n
			}
			if len(c.WillContentType) > 0 {
				n, _ = putPropString(dst[off:], propContentType, c.WillContentType)
				off += n
			}
			if len(c.WillResponseTopic) > 0 {
				n, _ = putPropString(dst[off:], propResponseTopic, c.WillResponseTopic)
				off += n
			}
			if len(c.WillCorrelationData) > 0 {
				n, _ = putPropBytes(dst[off:], propCorrelationData, c.WillCorrelationData)
				off += n
			}
			n, _ = putUserProps(dst[off:], c.WillUserProperties)
			off += n
		}
		n, _ = putString(dst[off:], c.WillTopic)
		off += n
		n, _ = putBytes(dst[off:], c.WillPayload)
		off += n
	}

	if len(c.Username) > 0 {
		n, _ = putString(dst[off:], c.Username)
		off += n
	}
	if pwBytes, pwStr, hasPw := c.passwordBytes(); hasPw {
		if pwBytes != nil {
			n, _ = putBytes(dst[off:], pwBytes)
			off += n
		} else {
			n, _ = putUint16(dst[off:], uint16(len(pwStr)))
			off += n
			off += copy(dst[off:], pwStr)
		}
	}

	return off, nil
}

// Connack represents a decoded MQTT CONNACK packet (Section 3.2).
// Slice fields in ConnackView / Connack: Connack is received only once per
// connection, and we provide both zero-alloc view fields and spec defaults.
type Connack struct {
	SessionPresent bool
	ReasonCode     ReasonCode

	// Properties with MQTT 5.0 spec defaults applied before decoding:
	SessionExpiryInterval            uint32
	HasSessionExpiry                 bool
	ReceiveMaximum                   uint16 // Default 65535 [MQTT-3.2.2.3.3]
	MaximumQoS                       QoS    // Default QoS2 [MQTT-3.2.2.3.4]
	RetainAvailable                  bool   // Default true [MQTT-3.2.2.3.5]
	MaximumPacketSize                uint32 // 0 = no limit [MQTT-3.2.2.3.6]
	AssignedClientID                 []byte
	TopicAliasMaximum                uint16
	ReasonString                     []byte
	WildcardSubscriptionsAvailable   bool // Default true [MQTT-3.2.2.3.11]
	SubscriptionIdentifiersAvailable bool // Default true [MQTT-3.2.2.3.12]
	SharedSubscriptionsAvailable     bool // Default true [MQTT-3.2.2.3.13]
	ServerKeepAlive                  uint16
	HasServerKeepAlive               bool
	ResponseInformation              []byte
	ServerReference                  []byte
	AuthenticationMethod             []byte
	AuthenticationData               []byte
	UserProperties                   []UserPropertyView
}

func (c *Connack) resetDefaults() {
	*c = Connack{
		ReceiveMaximum:                   defaultReceiveMaximum,
		MaximumQoS:                       QoS2,
		RetainAvailable:                  true,
		WildcardSubscriptionsAvailable:   true,
		SubscriptionIdentifiersAvailable: true,
		SharedSubscriptionsAvailable:     true,
	}
}

// decodeConnackBody decodes the variable header of a CONNACK packet (body has
// length == FixedHeader.Remaining). userPropsDst provides optional scratch
// backing for UserProperties to avoid heap allocation.
func decodeConnackBody(body []byte, dst *Connack, userPropsDst []UserPropertyView) error {
	dst.resetDefaults()
	if len(body) < 2 {
		return ErrMalformedPacket
	}
	flags := body[0]
	// [MQTT-3.2.2-1]: Bits 7..1 of Connect Acknowledge Flags are reserved and MUST be 0.
	if flags&0xFE != 0 {
		return ErrMalformedPacket
	}
	dst.SessionPresent = (flags & 0x01) != 0
	dst.ReasonCode = ReasonCode(body[1])
	// [MQTT-3.2.2-6]: If ReasonCode >= 0x80, Session Present MUST be 0.
	if dst.ReasonCode.IsError() && dst.SessionPresent {
		return ErrProtocolError
	}

	// MQTT 3.1.1 CONNACK is exactly 2 bytes; MQTT 5.0 may also omit properties if Remaining == 2.
	if len(body) == 2 {
		return nil
	}

	propsLen, n, err := getVarInt(body[2:])
	if err != nil {
		return err
	}
	off := 2 + n
	if off+int(propsLen) != len(body) {
		return ErrMalformedPacket
	}

	end := off + int(propsLen)
	var seen propSeenSet
	upCount := 0

	for off < end {
		id := body[off]
		off++
		if id != propUserProperty && !seen.markOnce(id) {
			return ErrProtocolError
		}

		switch id {
		case propSessionExpiryInterval:
			v, m, err := getUint32(body[off:end])
			if err != nil {
				return err
			}
			dst.SessionExpiryInterval = v
			dst.HasSessionExpiry = true
			off += m
		case propReceiveMaximum:
			v, m, err := getUint16(body[off:end])
			if err != nil {
				return err
			}
			if v == 0 {
				return ErrProtocolError
			}
			dst.ReceiveMaximum = v
			off += m
		case propMaximumQoS:
			v, m, err := getByte(body[off:end])
			if err != nil {
				return err
			}
			// [MQTT-3.2.2.3.4]: Value other than 0 or 1 is a Protocol Error.
			if v > 1 {
				return ErrProtocolError
			}
			dst.MaximumQoS = QoS(v)
			off += m
		case propRetainAvailable:
			v, m, err := getByte(body[off:end])
			if err != nil {
				return err
			}
			if v > 1 {
				return ErrProtocolError
			}
			dst.RetainAvailable = v == 1
			off += m
		case propMaximumPacketSize:
			v, m, err := getUint32(body[off:end])
			if err != nil {
				return err
			}
			if v == 0 {
				return ErrProtocolError
			}
			dst.MaximumPacketSize = v
			off += m
		case propAssignedClientIdentifier:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.AssignedClientID = b
			off += m
		case propTopicAliasMaximum:
			v, m, err := getUint16(body[off:end])
			if err != nil {
				return err
			}
			dst.TopicAliasMaximum = v
			off += m
		case propReasonString:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.ReasonString = b
			off += m
		case propUserProperty:
			k, mk, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			v, mv, err := getStringBytes(body[off+mk : end])
			if err != nil {
				return err
			}
			if upCount < len(userPropsDst) {
				userPropsDst[upCount] = UserPropertyView{Key: k, Value: v}
				upCount++
			}
			off += mk + mv
		case propWildcardSubscriptionAvailable:
			v, m, err := getByte(body[off:end])
			if err != nil {
				return err
			}
			if v > 1 {
				return ErrProtocolError
			}
			dst.WildcardSubscriptionsAvailable = v == 1
			off += m
		case propSubscriptionIdentifierAvailable:
			v, m, err := getByte(body[off:end])
			if err != nil {
				return err
			}
			if v > 1 {
				return ErrProtocolError
			}
			dst.SubscriptionIdentifiersAvailable = v == 1
			off += m
		case propSharedSubscriptionAvailable:
			v, m, err := getByte(body[off:end])
			if err != nil {
				return err
			}
			if v > 1 {
				return ErrProtocolError
			}
			dst.SharedSubscriptionsAvailable = v == 1
			off += m
		case propServerKeepAlive:
			v, m, err := getUint16(body[off:end])
			if err != nil {
				return err
			}
			dst.ServerKeepAlive = v
			dst.HasServerKeepAlive = true
			off += m
		case propResponseInformation:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.ResponseInformation = b
			off += m
		case propServerReference:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.ServerReference = b
			off += m
		case propAuthenticationMethod:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.AuthenticationMethod = b
			off += m
		case propAuthenticationData:
			b, m, err := getBinaryBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.AuthenticationData = b
			off += m
		default:
			return ErrMalformedPacket
		}
	}

	if len(dst.AuthenticationData) > 0 && len(dst.AuthenticationMethod) == 0 {
		return ErrProtocolError
	}
	if upCount > 0 {
		dst.UserProperties = userPropsDst[:upCount]
	}
	return nil
}

// Publish describes an outbound (or owned event) MQTT PUBLISH packet.
type Publish struct {
	Topic     string
	Payload   []byte
	QoS       QoS
	Retain    bool
	Duplicate bool
	PacketID  uint16

	// MQTT 5.0 properties:
	PayloadFormatUTF8      bool
	HasPayloadFormat       bool
	MessageExpiryInterval  uint32
	HasMessageExpiry       bool
	TopicAlias             uint16
	ResponseTopic          string
	CorrelationData        []byte
	UserProperties         []UserProperty
	SubscriptionIdentifier uint32
	ContentType            string
}

func (p *Publish) computeLengths() (vhLen, propsLen uint32, flags byte, err error) {
	if p.QoS > QoS2 {
		return 0, 0, 0, ErrMalformedPacket
	}
	if p.QoS == QoS0 && p.Duplicate {
		return 0, 0, 0, ErrProtocolError
	}
	// [MQTT-3.3.2-1] & [MQTT-3.3.2.3.4]: Topic Name may only be empty when TopicAlias > 0.
	if len(p.Topic) == 0 && p.TopicAlias == 0 {
		return 0, 0, 0, ErrMalformedPacket
	}
	if len(p.Topic) > 0 && !ValidateTopicName(p.Topic) {
		return 0, 0, 0, ErrMalformedPacket
	}
	if p.PayloadFormatUTF8 && !validateMQTTUTF8Bytes(p.Payload) {
		return 0, 0, 0, ErrMalformedPacket
	}
	if p.QoS > QoS0 && p.PacketID == 0 {
		return 0, 0, 0, ErrProtocolError
	}

	tLen, err := encodedStringLen(p.Topic)
	if err != nil {
		return 0, 0, 0, err
	}
	vhLen = uint32(tLen)
	if p.QoS > QoS0 {
		vhLen += 2
	}

	if p.HasPayloadFormat || p.PayloadFormatUTF8 {
		propsLen += 2
	}
	if p.HasMessageExpiry || p.MessageExpiryInterval > 0 {
		propsLen += 5
	}
	if p.TopicAlias > 0 {
		propsLen += 3
	}
	if len(p.ResponseTopic) > 0 {
		if !ValidateTopicName(p.ResponseTopic) {
			return 0, 0, 0, ErrProtocolError
		}
		rl, err := encodedStringLen(p.ResponseTopic)
		if err != nil {
			return 0, 0, 0, err
		}
		propsLen += 1 + uint32(rl)
	}
	if len(p.CorrelationData) > 0 {
		cl, err := encodedBytesLen(p.CorrelationData)
		if err != nil {
			return 0, 0, 0, err
		}
		propsLen += 1 + uint32(cl)
	}
	upLen, err := userPropsEncodedLen(p.UserProperties)
	if err != nil {
		return 0, 0, 0, err
	}
	propsLen += uint32(upLen)
	if p.SubscriptionIdentifier > 0 {
		sl, err := varIntLen(p.SubscriptionIdentifier)
		if err != nil {
			return 0, 0, 0, err
		}
		propsLen += 1 + uint32(sl)
	}
	if len(p.ContentType) > 0 {
		ctl, err := encodedStringLen(p.ContentType)
		if err != nil {
			return 0, 0, 0, err
		}
		propsLen += 1 + uint32(ctl)
	}

	pVarLen, err := varIntLen(propsLen)
	if err != nil {
		return 0, 0, 0, err
	}
	vhLen += uint32(pVarLen) + propsLen

	if p.Retain {
		flags |= 0x01
	}
	flags |= (byte(p.QoS) & 0x03) << 1
	if p.Duplicate {
		flags |= 0x08
	}
	return vhLen, propsLen, flags, nil
}

func (p *Publish) EncodedLen() (int, error) {
	vhLen, _, _, err := p.computeLengths()
	if err != nil {
		return 0, err
	}
	rem := vhLen + uint32(len(p.Payload))
	rl, err := varIntLen(rem)
	if err != nil {
		return 0, err
	}
	return 1 + rl + int(rem), nil
}

// EncodeHeaderTo encodes only the Fixed Header + Variable Header + Properties
// into dst, returning the header byte count and total packet wire length. Used
// when streaming a large payload directly to the connection without copying the
// payload into txBuf.
func (p *Publish) EncodeHeaderTo(dst []byte) (hdrBytes int, totalBytes int, err error) {
	vhLen, propsLen, flags, err := p.computeLengths()
	if err != nil {
		return 0, 0, err
	}
	rem := vhLen + uint32(len(p.Payload))
	rl, err := varIntLen(rem)
	if err != nil {
		return 0, 0, err
	}
	hdrNeed := 1 + rl + int(vhLen)
	if len(dst) < hdrNeed {
		return 0, 0, ErrBufferTooSmall
	}

	off, err := encodeFixedHeader(dst, PacketPublish, flags, rem)
	if err != nil {
		return 0, 0, err
	}
	n, _ := putString(dst[off:], p.Topic)
	off += n
	if p.QoS > QoS0 {
		n, _ = putUint16(dst[off:], p.PacketID)
		off += n
	}
	n, _ = putVarInt(dst[off:], propsLen)
	off += n

	if p.HasPayloadFormat || p.PayloadFormatUTF8 {
		pf := byte(0)
		if p.PayloadFormatUTF8 {
			pf = 1
		}
		n, _ = putPropByte(dst[off:], propPayloadFormatIndicator, pf)
		off += n
	}
	if p.HasMessageExpiry || p.MessageExpiryInterval > 0 {
		n, _ = putPropUint32(dst[off:], propMessageExpiryInterval, p.MessageExpiryInterval)
		off += n
	}
	if p.TopicAlias > 0 {
		n, _ = putPropUint16(dst[off:], propTopicAlias, p.TopicAlias)
		off += n
	}
	if len(p.ResponseTopic) > 0 {
		n, _ = putPropString(dst[off:], propResponseTopic, p.ResponseTopic)
		off += n
	}
	if len(p.CorrelationData) > 0 {
		n, _ = putPropBytes(dst[off:], propCorrelationData, p.CorrelationData)
		off += n
	}
	n, _ = putUserProps(dst[off:], p.UserProperties)
	off += n
	if p.SubscriptionIdentifier > 0 {
		n, _ = putPropVarInt(dst[off:], propSubscriptionIdentifier, p.SubscriptionIdentifier)
		off += n
	}
	if len(p.ContentType) > 0 {
		n, _ = putPropString(dst[off:], propContentType, p.ContentType)
		off += n
	}

	return off, hdrNeed + len(p.Payload), nil
}

// EncodeTo serializes the complete PUBLISH packet (including Payload) into dst.
func (p *Publish) EncodeTo(dst []byte) (int, error) {
	hdrN, totalN, err := p.EncodeHeaderTo(dst)
	if err != nil {
		return 0, err
	}
	if len(dst) < totalN {
		return 0, ErrBufferTooSmall
	}
	copy(dst[hdrN:], p.Payload)
	return totalN, nil
}

// Message is a zero-allocation view of a received PUBLISH packet. All byte
// slices borrow from the Client's receive buffer (or Topic Alias table) and
// remain valid until the callback returns.
type Message struct {
	TopicBytes            []byte
	Payload               []byte
	QoS                   QoS
	Retain                bool
	Duplicate             bool
	PacketID              uint16
	PayloadFormatUTF8     bool
	HasPayloadFormat      bool
	MessageExpiryInterval uint32
	HasMessageExpiry      bool
	TopicAlias            uint16
	ResponseTopic         []byte
	CorrelationData       []byte
	ContentType           []byte
	SubscriptionIDs       []uint32
	UserProperties        []UserPropertyView
}

// TopicString allocates and returns TopicBytes as a Go string. Prefer
// TopicBytes on zero-allocation hot paths.
func (m *Message) TopicString() string {
	return string(m.TopicBytes)
}

func decodePublishBody(flags byte, body []byte, dst *Message, subIDsDst []uint32, userPropsDst []UserPropertyView) error {
	*dst = Message{
		Retain:    (flags & 0x01) != 0,
		QoS:       QoS((flags >> 1) & 0x03),
		Duplicate: (flags & 0x08) != 0,
	}
	if dst.QoS > QoS2 {
		return ErrMalformedPacket
	}
	if dst.QoS == QoS0 && dst.Duplicate {
		return ErrProtocolError
	}

	topicBytes, n, err := getStringBytes(body)
	if err != nil {
		return err
	}
	if len(topicBytes) > 0 && !validateTopicNameBytes(topicBytes) {
		return ErrProtocolError
	}
	dst.TopicBytes = topicBytes
	off := n

	if dst.QoS > QoS0 {
		pid, m, err := getUint16(body[off:])
		if err != nil {
			return err
		}
		if pid == 0 {
			return ErrProtocolError
		}
		dst.PacketID = pid
		off += m
	}

	propsLen, m, err := getVarInt(body[off:])
	if err != nil {
		return err
	}
	off += m
	if off+int(propsLen) > len(body) {
		return ErrMalformedPacket
	}
	end := off + int(propsLen)

	var seen propSeenSet
	subIDCount := 0
	upCount := 0

	for off < end {
		id := body[off]
		off++
		if id != propUserProperty && id != propSubscriptionIdentifier && !seen.markOnce(id) {
			return ErrProtocolError
		}

		switch id {
		case propPayloadFormatIndicator:
			v, k, err := getByte(body[off:end])
			if err != nil {
				return err
			}
			if v > 1 {
				return ErrMalformedPacket
			}
			dst.PayloadFormatUTF8 = v == 1
			dst.HasPayloadFormat = true
			off += k
		case propMessageExpiryInterval:
			v, k, err := getUint32(body[off:end])
			if err != nil {
				return err
			}
			dst.MessageExpiryInterval = v
			dst.HasMessageExpiry = true
			off += k
		case propTopicAlias:
			v, k, err := getUint16(body[off:end])
			if err != nil {
				return err
			}
			if v == 0 {
				return ErrProtocolError
			}
			dst.TopicAlias = v
			off += k
		case propResponseTopic:
			b, k, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			if !validateTopicNameBytes(b) {
				return ErrProtocolError
			}
			dst.ResponseTopic = b
			off += k
		case propCorrelationData:
			b, k, err := getBinaryBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.CorrelationData = b
			off += k
		case propUserProperty:
			kb, mk, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			vb, mv, err := getStringBytes(body[off+mk : end])
			if err != nil {
				return err
			}
			if upCount < len(userPropsDst) {
				userPropsDst[upCount] = UserPropertyView{Key: kb, Value: vb}
				upCount++
			}
			off += mk + mv
		case propSubscriptionIdentifier:
			sid, k, err := getVarInt(body[off:end])
			if err != nil {
				return err
			}
			if sid == 0 {
				return ErrProtocolError
			}
			if subIDCount < len(subIDsDst) {
				subIDsDst[subIDCount] = sid
				subIDCount++
			}
			off += k
		case propContentType:
			b, k, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.ContentType = b
			off += k
		default:
			return ErrMalformedPacket
		}
	}

	if len(dst.TopicBytes) == 0 && dst.TopicAlias == 0 {
		// [MQTT-3.3.2-8]: Zero-length Topic Name without Topic Alias is a Protocol Error.
		return ErrProtocolError
	}
	dst.Payload = body[end:]
	if dst.PayloadFormatUTF8 && !validateMQTTUTF8Bytes(dst.Payload) {
		return ReasonPayloadFormatInvalid
	}
	if subIDCount > 0 {
		dst.SubscriptionIDs = subIDsDst[:subIDCount]
	}
	if upCount > 0 {
		dst.UserProperties = userPropsDst[:upCount]
	}
	return nil
}

// Ack represents PUBACK, PUBREC, PUBREL, or PUBCOMP (Sections 3.4..3.7).
type Ack struct {
	Type           PacketType // PacketPuback, PacketPubrec, PacketPubrel, or PacketPubcomp
	PacketID       uint16
	ReasonCode     ReasonCode
	ReasonString   []byte
	UserProperties []UserPropertyView
}

type (
	Puback  = Ack
	Pubrec  = Ack
	Pubrel  = Ack
	Pubcomp = Ack
)

// encodeAckCompact encodes PUBACK/PUBREC/PUBREL/PUBCOMP using the minimal 4- or
// 5-byte MQTT 5.0 representation when no properties are attached.
func encodeAckCompact(dst []byte, pktType PacketType, packetID uint16, reason ReasonCode) (int, error) {
	if packetID == 0 {
		return 0, ErrProtocolError
	}
	var flags byte
	if pktType == PacketPubrel {
		flags = 0x02
	}
	if reason == ReasonSuccess {
		// [MQTT-3.4.2.1]: Remaining Length = 2 when ReasonCode == 0x00 and no properties.
		if len(dst) < 4 {
			return 0, ErrBufferTooSmall
		}
		dst[0] = (byte(pktType) << 4) | flags
		dst[1] = 2
		dst[2] = byte(packetID >> 8)
		dst[3] = byte(packetID)
		return 4, nil
	}
	// Remaining Length = 3 when ReasonCode != 0x00 and no properties [MQTT-3.4.2.2.1].
	if len(dst) < 5 {
		return 0, ErrBufferTooSmall
	}
	dst[0] = (byte(pktType) << 4) | flags
	dst[1] = 3
	dst[2] = byte(packetID >> 8)
	dst[3] = byte(packetID)
	dst[4] = byte(reason)
	return 5, nil
}

func decodeAckBody(pktType PacketType, body []byte, dst *Ack, userPropsDst []UserPropertyView) error {
	if len(body) < 2 {
		return ErrMalformedPacket
	}
	pid, _, _ := getUint16(body)
	if pid == 0 {
		return ErrProtocolError
	}
	*dst = Ack{
		Type:       pktType,
		PacketID:   pid,
		ReasonCode: ReasonSuccess,
	}
	if len(body) == 2 {
		return nil
	}
	dst.ReasonCode = ReasonCode(body[2])
	if len(body) == 3 {
		return nil
	}

	propsLen, n, err := getVarInt(body[3:])
	if err != nil {
		return err
	}
	off := 3 + n
	if off+int(propsLen) != len(body) {
		return ErrMalformedPacket
	}
	end := off + int(propsLen)

	var seen propSeenSet
	upCount := 0
	for off < end {
		id := body[off]
		off++
		if id != propUserProperty && !seen.markOnce(id) {
			return ErrProtocolError
		}
		switch id {
		case propReasonString:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.ReasonString = b
			off += m
		case propUserProperty:
			kb, mk, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			vb, mv, err := getStringBytes(body[off+mk : end])
			if err != nil {
				return err
			}
			if upCount < len(userPropsDst) {
				userPropsDst[upCount] = UserPropertyView{Key: kb, Value: vb}
				upCount++
			}
			off += mk + mv
		default:
			return ErrMalformedPacket
		}
	}
	if upCount > 0 {
		dst.UserProperties = userPropsDst[:upCount]
	}
	return nil
}

// SubscribeOptions holds optional MQTT 5.0 SUBSCRIBE properties.
type SubscribeOptions struct {
	SubscriptionIdentifier uint32
	UserProperties         []UserProperty
}

// Subscribe represents an MQTT SUBSCRIBE packet (Section 3.8).
type Subscribe struct {
	PacketID               uint16
	SubscriptionIdentifier uint32
	UserProperties         []UserProperty
	Topics                 []Topic
}

func (s *Subscribe) EncodeTo(dst []byte) (int, error) {
	if s.PacketID == 0 || len(s.Topics) == 0 {
		return 0, ErrMalformedPacket
	}
	var propsLen uint32
	if s.SubscriptionIdentifier > 0 {
		sl, err := varIntLen(s.SubscriptionIdentifier)
		if err != nil {
			return 0, err
		}
		propsLen += 1 + uint32(sl)
	}
	upLen, err := userPropsEncodedLen(s.UserProperties)
	if err != nil {
		return 0, err
	}
	propsLen += uint32(upLen)

	var payloadLen uint32
	for i := range s.Topics {
		if _, _, ok := ValidateTopicFilter(s.Topics[i].FilterStr); !ok {
			return 0, ErrMalformedPacket
		}
		if _, err := s.Topics[i].optionsByte(); err != nil {
			return 0, err
		}
		fl, err := encodedStringLen(s.Topics[i].FilterStr)
		if err != nil {
			return 0, err
		}
		payloadLen += uint32(fl) + 1
	}

	pVarLen, err := varIntLen(propsLen)
	if err != nil {
		return 0, err
	}
	rem := 2 + uint32(pVarLen) + propsLen + payloadLen
	rl, err := varIntLen(rem)
	if err != nil {
		return 0, err
	}
	total := 1 + rl + int(rem)
	if len(dst) < total {
		return 0, ErrBufferTooSmall
	}

	off, err := encodeFixedHeader(dst, PacketSubscribe, 0x02, rem)
	if err != nil {
		return 0, err
	}
	n, _ := putUint16(dst[off:], s.PacketID)
	off += n
	n, _ = putVarInt(dst[off:], propsLen)
	off += n
	if s.SubscriptionIdentifier > 0 {
		n, _ = putPropVarInt(dst[off:], propSubscriptionIdentifier, s.SubscriptionIdentifier)
		off += n
	}
	n, _ = putUserProps(dst[off:], s.UserProperties)
	off += n

	for i := range s.Topics {
		n, _ = putString(dst[off:], s.Topics[i].FilterStr)
		off += n
		opt, _ := s.Topics[i].optionsByte()
		dst[off] = opt
		off++
	}
	return off, nil
}

// Suback represents a decoded SUBACK or UNSUBACK packet (Sections 3.9, 3.11).
type Suback struct {
	PacketID       uint16
	ReasonString   []byte
	UserProperties []UserPropertyView
	ReasonCodes    []ReasonCode
}

type Unsuback = Suback

func decodeSubackBody(isUnsuback bool, body []byte, dst *Suback, codesDst []ReasonCode, userPropsDst []UserPropertyView) error {
	if len(body) < 4 {
		// PacketID(2) + PropsLen(>=1) + >=1 ReasonCode [MQTT-3.9.3-1], [MQTT-3.11.3-2].
		return ErrMalformedPacket
	}
	pid, _, _ := getUint16(body)
	if pid == 0 {
		return ErrProtocolError
	}
	*dst = Suback{PacketID: pid}

	propsLen, n, err := getVarInt(body[2:])
	if err != nil {
		return err
	}
	off := 2 + n
	if off+int(propsLen) >= len(body) {
		// Payload MUST contain at least one Reason Code.
		return ErrMalformedPacket
	}
	end := off + int(propsLen)

	var seen propSeenSet
	upCount := 0
	for off < end {
		id := body[off]
		off++
		if id != propUserProperty && !seen.markOnce(id) {
			return ErrProtocolError
		}
		switch id {
		case propReasonString:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.ReasonString = b
			off += m
		case propUserProperty:
			kb, mk, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			vb, mv, err := getStringBytes(body[off+mk : end])
			if err != nil {
				return err
			}
			if upCount < len(userPropsDst) {
				userPropsDst[upCount] = UserPropertyView{Key: kb, Value: vb}
				upCount++
			}
			off += mk + mv
		default:
			return ErrMalformedPacket
		}
	}
	if upCount > 0 {
		dst.UserProperties = userPropsDst[:upCount]
	}

	payload := body[end:]
	if len(payload) > len(codesDst) {
		return ErrBufferTooSmall
	}
	for i, b := range payload {
		rc := ReasonCode(b)
		if isUnsuback {
			if !isValidUnsubackReason(rc) {
				return ErrProtocolError
			}
		} else {
			if !isValidSubackReason(rc) {
				return ErrProtocolError
			}
		}
		codesDst[i] = rc
	}
	dst.ReasonCodes = codesDst[:len(payload)]
	return nil
}

func isValidSubackReason(rc ReasonCode) bool {
	switch rc {
	case ReasonGrantedQoS0, ReasonGrantedQoS1, ReasonGrantedQoS2,
		ReasonUnspecifiedError, ReasonImplementationSpecificError,
		ReasonNotAuthorized, ReasonTopicFilterInvalid,
		ReasonPacketIdentifierInUse, ReasonQuotaExceeded,
		ReasonSharedSubscriptionsNotSupported,
		ReasonSubscriptionIdentifiersNotSupported,
		ReasonWildcardSubscriptionsNotSupported:
		return true
	default:
		return false
	}
}

func isValidUnsubackReason(rc ReasonCode) bool {
	switch rc {
	case ReasonSuccess, ReasonNoSubscriptionExisted,
		ReasonUnspecifiedError, ReasonImplementationSpecificError,
		ReasonNotAuthorized, ReasonTopicFilterInvalid,
		ReasonPacketIdentifierInUse:
		return true
	default:
		return false
	}
}

// Unsubscribe represents an MQTT UNSUBSCRIBE packet (Section 3.10).
type Unsubscribe struct {
	PacketID       uint16
	UserProperties []UserProperty
	Topics         []string
}

func (u *Unsubscribe) EncodeTo(dst []byte) (int, error) {
	if u.PacketID == 0 || len(u.Topics) == 0 {
		return 0, ErrMalformedPacket
	}
	upLen, err := userPropsEncodedLen(u.UserProperties)
	if err != nil {
		return 0, err
	}
	propsLen := uint32(upLen)

	var payloadLen uint32
	for _, f := range u.Topics {
		if _, _, ok := ValidateTopicFilter(f); !ok {
			return 0, ErrMalformedPacket
		}
		fl, err := encodedStringLen(f)
		if err != nil {
			return 0, err
		}
		payloadLen += uint32(fl)
	}

	pVarLen, err := varIntLen(propsLen)
	if err != nil {
		return 0, err
	}
	rem := 2 + uint32(pVarLen) + propsLen + payloadLen
	rl, err := varIntLen(rem)
	if err != nil {
		return 0, err
	}
	total := 1 + rl + int(rem)
	if len(dst) < total {
		return 0, ErrBufferTooSmall
	}

	off, err := encodeFixedHeader(dst, PacketUnsubscribe, 0x02, rem)
	if err != nil {
		return 0, err
	}
	n, _ := putUint16(dst[off:], u.PacketID)
	off += n
	n, _ = putVarInt(dst[off:], propsLen)
	off += n
	n, _ = putUserProps(dst[off:], u.UserProperties)
	off += n
	for _, f := range u.Topics {
		n, _ = putString(dst[off:], f)
		off += n
	}
	return off, nil
}

// Disconnect represents an MQTT DISCONNECT packet (Section 3.14).
type Disconnect struct {
	ReasonCode            ReasonCode
	SessionExpiryInterval uint32
	HasSessionExpiry      bool
	ReasonString          string
	UserProperties        []UserProperty

	// Decoded zero-copy fields when received from server:
	RxReasonString    []byte
	RxServerReference []byte
	RxUserProperties  []UserPropertyView
}

func (d *Disconnect) EncodeTo(dst []byte) (int, error) {
	var propsLen uint32
	if d.HasSessionExpiry {
		propsLen += 5
	}
	if len(d.ReasonString) > 0 {
		rl, err := encodedStringLen(d.ReasonString)
		if err != nil {
			return 0, err
		}
		propsLen += 1 + uint32(rl)
	}
	upLen, err := userPropsEncodedLen(d.UserProperties)
	if err != nil {
		return 0, err
	}
	propsLen += uint32(upLen)

	// [MQTT-3.14.2.1]: Reason Code and Property Length can be omitted if
	// ReasonCode == 0x00 and there are no Properties (Remaining Length = 0).
	if d.ReasonCode == ReasonNormalDisconnection && propsLen == 0 {
		if len(dst) < 2 {
			return 0, ErrBufferTooSmall
		}
		dst[0] = byte(PacketDisconnect) << 4
		dst[1] = 0
		return 2, nil
	}
	// If ReasonCode != 0 and no properties, Remaining Length = 1 (omit Property Length).
	if propsLen == 0 {
		if len(dst) < 3 {
			return 0, ErrBufferTooSmall
		}
		dst[0] = byte(PacketDisconnect) << 4
		dst[1] = 1
		dst[2] = byte(d.ReasonCode)
		return 3, nil
	}

	pVarLen, err := varIntLen(propsLen)
	if err != nil {
		return 0, err
	}
	rem := 1 + uint32(pVarLen) + propsLen
	rl, err := varIntLen(rem)
	if err != nil {
		return 0, err
	}
	total := 1 + rl + int(rem)
	if len(dst) < total {
		return 0, ErrBufferTooSmall
	}

	off, err := encodeFixedHeader(dst, PacketDisconnect, 0, rem)
	if err != nil {
		return 0, err
	}
	dst[off] = byte(d.ReasonCode)
	off++
	n, _ := putVarInt(dst[off:], propsLen)
	off += n
	if d.HasSessionExpiry {
		n, _ = putPropUint32(dst[off:], propSessionExpiryInterval, d.SessionExpiryInterval)
		off += n
	}
	if len(d.ReasonString) > 0 {
		n, _ = putPropString(dst[off:], propReasonString, d.ReasonString)
		off += n
	}
	n, _ = putUserProps(dst[off:], d.UserProperties)
	off += n
	return off, nil
}

func decodeDisconnectBody(body []byte, dst *Disconnect, userPropsDst []UserPropertyView) error {
	*dst = Disconnect{ReasonCode: ReasonNormalDisconnection}
	if len(body) == 0 {
		return nil
	}
	dst.ReasonCode = ReasonCode(body[0])
	if len(body) == 1 {
		return nil
	}

	propsLen, n, err := getVarInt(body[1:])
	if err != nil {
		return err
	}
	off := 1 + n
	if off+int(propsLen) != len(body) {
		return ErrMalformedPacket
	}
	end := off + int(propsLen)

	var seen propSeenSet
	upCount := 0
	for off < end {
		id := body[off]
		off++
		if id != propUserProperty && !seen.markOnce(id) {
			return ErrProtocolError
		}
		switch id {
		case propSessionExpiryInterval:
			// [MQTT-3.14.2-1]: The Session Expiry Interval MUST NOT be sent on a DISCONNECT by the Server.
			return ErrProtocolError
		case propReasonString:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.RxReasonString = b
			off += m
		case propServerReference:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.RxServerReference = b
			off += m
		case propUserProperty:
			kb, mk, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			vb, mv, err := getStringBytes(body[off+mk : end])
			if err != nil {
				return err
			}
			if upCount < len(userPropsDst) {
				userPropsDst[upCount] = UserPropertyView{Key: kb, Value: vb}
				upCount++
			}
			off += mk + mv
		default:
			return ErrMalformedPacket
		}
	}
	if upCount > 0 {
		dst.RxUserProperties = userPropsDst[:upCount]
	}
	return nil
}

// Auth represents an MQTT AUTH packet (Section 3.15).
type Auth struct {
	ReasonCode           ReasonCode
	AuthenticationMethod string
	AuthenticationData   []byte
	ReasonString         string
	UserProperties       []UserProperty

	// Decoded zero-copy fields when received from server:
	RxAuthMethod     []byte
	RxAuthData       []byte
	RxReasonString   []byte
	RxUserProperties []UserPropertyView
}

func (a *Auth) EncodeTo(dst []byte) (int, error) {
	if len(a.AuthenticationData) > 0 && len(a.AuthenticationMethod) == 0 {
		return 0, ErrProtocolError
	}
	var propsLen uint32
	if len(a.AuthenticationMethod) > 0 {
		ml, err := encodedStringLen(a.AuthenticationMethod)
		if err != nil {
			return 0, err
		}
		propsLen += 1 + uint32(ml)
	}
	if len(a.AuthenticationData) > 0 {
		dl, err := encodedBytesLen(a.AuthenticationData)
		if err != nil {
			return 0, err
		}
		propsLen += 1 + uint32(dl)
	}
	if len(a.ReasonString) > 0 {
		rl, err := encodedStringLen(a.ReasonString)
		if err != nil {
			return 0, err
		}
		propsLen += 1 + uint32(rl)
	}
	upLen, err := userPropsEncodedLen(a.UserProperties)
	if err != nil {
		return 0, err
	}
	propsLen += uint32(upLen)

	// [MQTT-3.15.2.1]: Reason Code and Property Length can be omitted if
	// ReasonCode == 0x00 (Success) and there are no Properties.
	if a.ReasonCode == ReasonSuccess && propsLen == 0 {
		if len(dst) < 2 {
			return 0, ErrBufferTooSmall
		}
		dst[0] = byte(PacketAuth) << 4
		dst[1] = 0
		return 2, nil
	}

	pVarLen, err := varIntLen(propsLen)
	if err != nil {
		return 0, err
	}
	rem := 1 + uint32(pVarLen) + propsLen
	rl, err := varIntLen(rem)
	if err != nil {
		return 0, err
	}
	total := 1 + rl + int(rem)
	if len(dst) < total {
		return 0, ErrBufferTooSmall
	}

	off, err := encodeFixedHeader(dst, PacketAuth, 0, rem)
	if err != nil {
		return 0, err
	}
	dst[off] = byte(a.ReasonCode)
	off++
	n, _ := putVarInt(dst[off:], propsLen)
	off += n
	if len(a.AuthenticationMethod) > 0 {
		n, _ = putPropString(dst[off:], propAuthenticationMethod, a.AuthenticationMethod)
		off += n
	}
	if len(a.AuthenticationData) > 0 {
		n, _ = putPropBytes(dst[off:], propAuthenticationData, a.AuthenticationData)
		off += n
	}
	if len(a.ReasonString) > 0 {
		n, _ = putPropString(dst[off:], propReasonString, a.ReasonString)
		off += n
	}
	n, _ = putUserProps(dst[off:], a.UserProperties)
	off += n
	return off, nil
}

func decodeAuthBody(body []byte, dst *Auth, userPropsDst []UserPropertyView) error {
	*dst = Auth{ReasonCode: ReasonSuccess}
	if len(body) == 0 {
		return nil
	}
	dst.ReasonCode = ReasonCode(body[0])
	switch dst.ReasonCode {
	case ReasonSuccess, ReasonContinueAuthentication, ReasonReAuthenticate:
	default:
		return ErrProtocolError
	}
	if len(body) == 1 {
		return nil
	}

	propsLen, n, err := getVarInt(body[1:])
	if err != nil {
		return err
	}
	off := 1 + n
	if off+int(propsLen) != len(body) {
		return ErrMalformedPacket
	}
	end := off + int(propsLen)

	var seen propSeenSet
	upCount := 0
	for off < end {
		id := body[off]
		off++
		if id != propUserProperty && !seen.markOnce(id) {
			return ErrProtocolError
		}
		switch id {
		case propAuthenticationMethod:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.RxAuthMethod = b
			off += m
		case propAuthenticationData:
			b, m, err := getBinaryBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.RxAuthData = b
			off += m
		case propReasonString:
			b, m, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			dst.RxReasonString = b
			off += m
		case propUserProperty:
			kb, mk, err := getStringBytes(body[off:end])
			if err != nil {
				return err
			}
			vb, mv, err := getStringBytes(body[off+mk : end])
			if err != nil {
				return err
			}
			if upCount < len(userPropsDst) {
				userPropsDst[upCount] = UserPropertyView{Key: kb, Value: vb}
				upCount++
			}
			off += mk + mv
		default:
			return ErrMalformedPacket
		}
	}
	if len(dst.RxAuthData) > 0 && len(dst.RxAuthMethod) == 0 {
		return ErrProtocolError
	}
	if upCount > 0 {
		dst.RxUserProperties = userPropsDst[:upCount]
	}
	return nil
}
