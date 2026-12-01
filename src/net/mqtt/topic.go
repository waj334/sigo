package mqtt

const sharedPrefix = "$share/"

// QoS is the MQTT Quality of Service level (0, 1, or 2).
type QoS byte

const (
	QoS0 QoS = 0
	QoS1 QoS = 1
	QoS2 QoS = 2
)

// RetainHandlingOption controls how retained messages are sent on SUBSCRIBE.
type RetainHandlingOption byte

const (
	SendAtTimeOfSubscribe       RetainHandlingOption = 0
	SendAtTimeOfUniqueSubscribe RetainHandlingOption = 1
	DoNotSendRetainedMessages   RetainHandlingOption = 2
)

// Topic describes one subscription filter and its MQTT 5.0 Subscription Options
// (Section 3.8.3.1).
type Topic struct {
	FilterStr         string
	QoSLevel          QoS
	NoLocal           bool
	RetainAsPublished bool
	RetainHandling    RetainHandlingOption
	Handler           MessageHandler
	Channel           EventChannel
}

func NewTopic(filter string, qos QoS) Topic {
	return Topic{
		FilterStr: filter,
		QoSLevel:  qos,
	}
}

func (t *Topic) Filter() string { return t.FilterStr }

func (t *Topic) SetFilter(filter string) *Topic {
	t.FilterStr = filter
	if IsSharedTopicFilter(filter) {
		// [MQTT-3.8.3-4]: It is a Protocol Error to set No Local on a Shared Subscription.
		t.NoLocal = false
	}
	return t
}

func (t *Topic) SetQoS(qos QoS) *Topic {
	t.QoSLevel = qos
	return t
}

func (t *Topic) SetNoLocal(on bool) *Topic {
	if on && IsSharedTopicFilter(t.FilterStr) {
		t.NoLocal = false
		return t
	}
	t.NoLocal = on
	return t
}

func (t *Topic) SetRetainAsPublished(on bool) *Topic {
	t.RetainAsPublished = on
	return t
}

func (t *Topic) SetRetainHandling(h RetainHandlingOption) *Topic {
	t.RetainHandling = h
	return t
}

func (t *Topic) SetEventChannel(ch EventChannel) *Topic {
	t.Channel = ch
	return t
}

func (t *Topic) SetHandler(fn MessageHandler) *Topic {
	t.Handler = fn
	return t
}

func (t Topic) optionsByte() (byte, error) {
	if t.QoSLevel > QoS2 || t.RetainHandling > DoNotSendRetainedMessages {
		return 0, ErrMalformedPacket
	}
	if t.NoLocal && IsSharedTopicFilter(t.FilterStr) {
		return 0, ErrProtocolError
	}
	b := byte(t.QoSLevel) & 0x03
	if t.NoLocal {
		b |= 1 << 2
	}
	if t.RetainAsPublished {
		b |= 1 << 3
	}
	b |= (byte(t.RetainHandling) & 0x03) << 4
	return b, nil
}

// IsSharedTopicFilter reports whether filter starts with "$share/".
func IsSharedTopicFilter(filter string) bool {
	return len(filter) >= len(sharedPrefix) && filter[:len(sharedPrefix)] == sharedPrefix
}

// ParseSharedTopicFilter splits "$share/{ShareName}/{filter}" per Section 4.8.2.
// ShareName must be at least 1 character and must not contain '/', '+', or '#';
// the underlying topic filter must be non-empty.
func ParseSharedTopicFilter(s string) (shareName, innerFilter string, ok bool) {
	if !IsSharedTopicFilter(s) {
		return "", "", false
	}
	rest := s[len(sharedPrefix):]
	slash := -1
	for i := 0; i < len(rest); i++ {
		c := rest[i]
		if c == '/' {
			slash = i
			break
		}
		if c == '+' || c == '#' {
			return "", "", false
		}
	}
	if slash <= 0 || slash+1 >= len(rest) {
		return "", "", false
	}
	return rest[:slash], rest[slash+1:], true
}

// ValidateTopicName checks that topic is a valid MQTT Topic Name for PUBLISH
// ([MQTT-4.7.1-1]: non-empty, valid UTF-8, no '+' or '#').
func ValidateTopicName(topic string) bool {
	if len(topic) == 0 || !validateMQTTUTF8String(topic) {
		return false
	}
	for i := 0; i < len(topic); i++ {
		if topic[i] == '+' || topic[i] == '#' {
			return false
		}
	}
	return true
}

func validateTopicNameBytes(topic []byte) bool {
	if len(topic) == 0 || !validateMQTTUTF8Bytes(topic) {
		return false
	}
	for i := 0; i < len(topic); i++ {
		if topic[i] == '+' || topic[i] == '#' {
			return false
		}
	}
	return true
}

// ValidateTopicFilter checks that filter is a syntactically valid MQTT 5.0
// Topic Filter (including "$share/{ShareName}/{filter}") per Section 4.7 & 4.8.2.
func ValidateTopicFilter(filter string) (hasWildcard, isShared bool, ok bool) {
	if len(filter) == 0 || !validateMQTTUTF8String(filter) {
		return false, false, false
	}
	if IsSharedTopicFilter(filter) {
		_, inner, valid := ParseSharedTopicFilter(filter)
		if !valid {
			return false, true, false
		}
		hw, _, validInner := validateRawFilter(inner)
		return hw, true, validInner
	}
	return validateRawFilter(filter)
}

func validateRawFilter(filter string) (hasWildcard, isShared, ok bool) {
	if len(filter) == 0 {
		return false, false, false
	}
	for i := 0; i < len(filter); i++ {
		switch filter[i] {
		case '#':
			hasWildcard = true
			// '#' must be the last character and preceded by '/' if not at index 0 [MQTT-4.7.1-2].
			if i != len(filter)-1 || (i > 0 && filter[i-1] != '/') {
				return true, false, false
			}
		case '+':
			hasWildcard = true
			// '+' must occupy an entire level [MQTT-4.7.1-3].
			if (i > 0 && filter[i-1] != '/') || (i+1 < len(filter) && filter[i+1] != '/') {
				return true, false, false
			}
		}
	}
	return hasWildcard, false, true
}

// MatchTopic reports whether an MQTT Topic Name matches a Topic Filter
// (including Shared Subscription filters "$share/{ShareName}/{filter}")
// according to MQTT 5.0 Section 4.7 without heap allocations.
func MatchTopic(topic, filter string) bool {
	if len(topic) == 0 || len(filter) == 0 {
		return false
	}
	if IsSharedTopicFilter(filter) {
		_, inner, ok := ParseSharedTopicFilter(filter)
		if !ok {
			return false
		}
		filter = inner
	}
	return matchRawTopicString(topic, filter)
}

// MatchTopicBytes is identical to MatchTopic but operates directly on a byte
// slice topic (avoiding string conversion on the RX hot path).
func MatchTopicBytes(topic []byte, filter string) bool {
	if len(topic) == 0 || len(filter) == 0 {
		return false
	}
	if IsSharedTopicFilter(filter) {
		_, inner, ok := ParseSharedTopicFilter(filter)
		if !ok {
			return false
		}
		filter = inner
	}
	return matchRawTopicBytes(topic, filter)
}

func matchRawTopicString(topic, filter string) bool {
	if _, _, ok := validateRawFilter(filter); !ok {
		return false
	}
	for i := 0; i < len(topic); i++ {
		if topic[i] == '+' || topic[i] == '#' {
			return false
		}
	}
	// [MQTT-4.7.2-1]: A filter starting with '#' or '+' MUST NOT match a topic
	// name beginning with '$'.
	if topic[0] == '$' && (filter[0] == '#' || filter[0] == '+') {
		return false
	}

	ti, fi := 0, 0
	for {
		// Extract next level from filter: filter[fi:fEnd]
		fEnd := fi
		for fEnd < len(filter) && filter[fEnd] != '/' {
			fEnd++
		}
		fSeg := filter[fi:fEnd]
		fHasMore := fEnd < len(filter)

		if fSeg == "#" {
			return true
		}

		// Extract next level from topic: topic[ti:tEnd]
		tEnd := ti
		for tEnd < len(topic) && topic[tEnd] != '/' {
			tEnd++
		}
		tSeg := topic[ti:tEnd]
		tHasMore := tEnd < len(topic)

		if fSeg != "+" && fSeg != tSeg {
			return false
		}

		if !fHasMore && !tHasMore {
			return true
		}
		if fHasMore && !tHasMore {
			// Parent topic matches trailing "/#" [MQTT-4.7.1-2], e.g.
			// topic "sport/tennis" matches filter "sport/tennis/#".
			return filter[fEnd:] == "/#"
		}
		if !fHasMore && tHasMore {
			return false
		}

		fi = fEnd + 1
		ti = tEnd + 1
	}
}

func matchRawTopicBytes(topic []byte, filter string) bool {
	if _, _, ok := validateRawFilter(filter); !ok {
		return false
	}
	for i := 0; i < len(topic); i++ {
		if topic[i] == '+' || topic[i] == '#' {
			return false
		}
	}
	if topic[0] == '$' && (filter[0] == '#' || filter[0] == '+') {
		return false
	}

	ti, fi := 0, 0
	for {
		fEnd := fi
		for fEnd < len(filter) && filter[fEnd] != '/' {
			fEnd++
		}
		fSeg := filter[fi:fEnd]
		fHasMore := fEnd < len(filter)

		if fSeg == "#" {
			return true
		}

		tEnd := ti
		for tEnd < len(topic) && topic[tEnd] != '/' {
			tEnd++
		}
		tSeg := topic[ti:tEnd]
		tHasMore := tEnd < len(topic)

		if fSeg != "+" && !bytesEqualString(tSeg, fSeg) {
			return false
		}

		if !fHasMore && !tHasMore {
			return true
		}
		if fHasMore && !tHasMore {
			return filter[fEnd:] == "/#"
		}
		if !fHasMore && tHasMore {
			return false
		}

		fi = fEnd + 1
		ti = tEnd + 1
	}
}

func bytesEqualString(b []byte, s string) bool {
	if len(b) != len(s) {
		return false
	}
	for i := 0; i < len(s); i++ {
		if b[i] != s[i] {
			return false
		}
	}
	return true
}
