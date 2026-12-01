package mqtt

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net"
	"os"
	"runtime"
	"sync"
	"testing"
	"time"
)

// mockConn is a concrete zero-allocation stream transport satisfying Conn.
// Using a concrete pointer (*mockConn) exercises generic monomorphization with
// zero net.Conn interface dispatch.
type mockConn struct {
	mu            sync.Mutex
	rxBuf         [16384]byte
	rxHead        int
	rxTail        int
	txBuf         [16384]byte
	txLen         int
	maxReadChunk  int
	closed        bool
	readDeadline  time.Time
	writeDeadline time.Time
	rxReady       chan struct{}
}

func newMockConn() *mockConn {
	m := &mockConn{
		rxReady: make(chan struct{}, 1),
	}
	return m
}

func (m *mockConn) reset() {
	m.mu.Lock()
	m.rxHead = 0
	m.rxTail = 0
	m.txLen = 0
	m.maxReadChunk = 0
	m.closed = false
	m.readDeadline = time.Time{}
	m.writeDeadline = time.Time{}
	if m.rxReady == nil {
		m.rxReady = make(chan struct{}, 1)
	}
	select {
	case <-m.rxReady:
	default:
	}
	m.mu.Unlock()
}

func (m *mockConn) feedRx(data []byte) {
	m.mu.Lock()
	if m.rxHead == m.rxTail {
		m.rxHead = 0
		m.rxTail = 0
	} else if m.rxHead > 0 && len(m.rxBuf)-m.rxTail < len(data) {
		n := copy(m.rxBuf[:], m.rxBuf[m.rxHead:m.rxTail])
		m.rxHead = 0
		m.rxTail = n
	}
	n := copy(m.rxBuf[m.rxTail:], data)
	m.rxTail += n
	ch := m.rxReady
	m.mu.Unlock()
	if ch != nil {
		select {
		case ch <- struct{}{}:
		default:
		}
	}
}

func (m *mockConn) drainTxTo(dst []byte) int {
	m.mu.Lock()
	n := copy(dst, m.txBuf[:m.txLen])
	if n < m.txLen {
		copy(m.txBuf[:], m.txBuf[n:m.txLen])
	}
	m.txLen -= n
	m.mu.Unlock()
	return n
}

func (m *mockConn) drainTxAlloc() []byte {
	m.mu.Lock()
	out := make([]byte, m.txLen)
	copy(out, m.txBuf[:m.txLen])
	m.txLen = 0
	m.mu.Unlock()
	return out
}

func (m *mockConn) isClosed() bool {
	m.mu.Lock()
	c := m.closed
	m.mu.Unlock()
	return c
}

func (m *mockConn) Read(b []byte) (int, error) {
	for {
		m.mu.Lock()
		if m.rxTail > m.rxHead {
			avail := m.rxTail - m.rxHead
			limit := len(b)
			if m.maxReadChunk > 0 && m.maxReadChunk < limit {
				limit = m.maxReadChunk
			}
			if avail < limit {
				limit = avail
			}
			copy(b[:limit], m.rxBuf[m.rxHead:m.rxHead+limit])
			m.rxHead += limit
			if m.rxHead == m.rxTail {
				m.rxHead = 0
				m.rxTail = 0
			}
			m.mu.Unlock()
			return limit, nil
		}
		if m.closed {
			m.mu.Unlock()
			return 0, io.EOF
		}
		dl := m.readDeadline
		ch := m.rxReady
		m.mu.Unlock()

		if !dl.IsZero() {
			rem := time.Until(dl)
			if rem <= 0 {
				return 0, os.ErrDeadlineExceeded
			}
			if rem > 2*time.Millisecond {
				rem = 2 * time.Millisecond
			}
			time.Sleep(rem)
			continue
		}

		if ch == nil {
			return 0, io.EOF
		}
		<-ch
	}
}

func (m *mockConn) Write(b []byte) (int, error) {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return 0, io.ErrClosedPipe
	}
	if !m.writeDeadline.IsZero() && time.Now().After(m.writeDeadline) {
		m.mu.Unlock()
		return 0, os.ErrDeadlineExceeded
	}
	if m.txLen+len(b) > len(m.txBuf) {
		// Wrap/discard oldest in zero-alloc benchmarks if not drained.
		m.txLen = 0
	}
	n := copy(m.txBuf[m.txLen:], b)
	m.txLen += n
	m.mu.Unlock()
	return n, nil
}

func (m *mockConn) Close() error {
	m.mu.Lock()
	m.closed = true
	ch := m.rxReady
	m.mu.Unlock()
	if ch != nil {
		select {
		case ch <- struct{}{}:
		default:
		}
	}
	return nil
}

func (m *mockConn) SetDeadline(t time.Time) error {
	m.mu.Lock()
	m.readDeadline = t
	m.writeDeadline = t
	m.mu.Unlock()
	return nil
}

func (m *mockConn) SetReadDeadline(t time.Time) error {
	m.mu.Lock()
	m.readDeadline = t
	m.mu.Unlock()
	return nil
}

func (m *mockConn) SetWriteDeadline(t time.Time) error {
	m.mu.Lock()
	m.writeDeadline = t
	m.mu.Unlock()
	return nil
}

// Helper to build raw server CONNACK bytes.
func buildServerConnack(sessionPresent bool, rc ReasonCode, props []byte) []byte {
	var flags byte
	if sessionPresent {
		flags = 0x01
	}
	var vh []byte
	vh = append(vh, flags, byte(rc))
	var pl [4]byte
	pln, _ := putVarInt(pl[:], uint32(len(props)))
	vh = append(vh, pl[:pln]...)
	vh = append(vh, props...)

	out := make([]byte, 5+len(vh))
	n, _ := encodeFixedHeader(out, PacketConnack, 0, uint32(len(vh)))
	copy(out[n:], vh)
	return out[:n+len(vh)]
}

func buildServerSuback(pktType PacketType, packetID uint16, codes ...ReasonCode) []byte {
	body := []byte{byte(packetID >> 8), byte(packetID), 0x00}
	body = append(body, make([]byte, len(codes))...)
	for i, c := range codes {
		body[3+i] = byte(c)
	}
	out := make([]byte, 5+len(body))
	n, _ := encodeFixedHeader(out, pktType, 0, uint32(len(body)))
	copy(out[n:], body)
	return out[:n+len(body)]
}

func TestTopicMatchingAndValidation(t *testing.T) {
	// Include all 19 original tinygo-mqtt test cases plus MQTT 5.0 edge cases.
	cases := []struct {
		topic  string
		filter string
		want   bool
	}{
		// Original tinygo-mqtt cases:
		{"foo/bar", "foo/bar", true},
		{"foo/bar", "foo/+", true},
		{"foo/bar/baz", "foo/+", false},
		{"foo/bar/baz", "foo/+/baz", true},
		{"foo/bar/baz", "foo/#", true},
		{"foo/bar/baz/qux", "foo/#", true},
		{"foo", "foo/#", true},
		{"foo/bar", "#", true},
		{"foo/bar", "+/+", true},
		{"/finance", "+/+", true},
		{"/finance", "/+", true},
		{"/finance", "+", false},
		{"$SYS/monitor/Clients", "#", false},
		{"$SYS/monitor/Clients", "+/monitor/Clients", false},
		{"$SYS/monitor/Clients", "$SYS/#", true},
		{"$SYS/monitor/Clients", "$SYS/monitor/+", true},
		{"foo/bar", "$share/consumer1/foo/+", true},
		{"foo/bar/baz", "$share/consumer1/foo/+", false},
		{"foo/bar/baz", "$share/consumer1/foo/#", true},

		// Additional MQTT 5.0 Section 4.7 / 4.8.2 edge cases:
		{"sport/tennis", "sport/tennis/#", true},
		{"sport/tennis/", "sport/tennis/#", true},
		{"sport/tennis/player1", "sport/tennis/#", true},
		{"sport/tennis", "sport/tennis/+", false},
		{"sport/tennis/", "sport/tennis/+", true},
		{"a//b", "a/+/b", true},
		{"//a", "+/+/a", true},
		{"a/b", "a/#/#", false},
		{"a/b", "a/b#", false},
		{"a/b", "a/+b", false},
		{"a/b", "a/b+", false},
		{"foo/+", "foo/+", false}, // Wildcards forbidden in Topic Name
		{"foo/#", "foo/#", false},
		{"foo/bar", "$share//foo/+", false},
		{"foo/bar", "$share/g+/foo/+", false},
		{"foo/bar", "$share/g#/foo/+", false},
		{"foo/bar", "$share/group/", false},
		{"foo/bar", "$share", false}, // Regression: len < 6 must not slice-panic
		{"$SYS/x", "$share/g1/+", false},
		{"$SYS/x", "$share/g1/$SYS/+", true},
	}

	for _, tc := range cases {
		if got := MatchTopic(tc.topic, tc.filter); got != tc.want {
			t.Errorf("MatchTopic(%q, %q) = %v, want %v", tc.topic, tc.filter, got, tc.want)
		}
		if got := MatchTopicBytes([]byte(tc.topic), tc.filter); got != tc.want {
			t.Errorf("MatchTopicBytes(%q, %q) = %v, want %v", tc.topic, tc.filter, got, tc.want)
		}
	}

	// [MQTT-3.8.3-4]: NoLocal on Shared Subscription must be rejected / cleared.
	tp := Topic{FilterStr: "$share/group1/sensors/#", QoSLevel: QoS1, NoLocal: true}
	if _, err := tp.optionsByte(); err != ErrProtocolError {
		t.Fatalf("expected ErrProtocolError for NoLocal on shared sub, got %v", err)
	}
	tp2 := NewTopic("sensors/#", QoS1)
	tp2.SetNoLocal(true).SetFilter("$share/group1/sensors/#")
	if tp2.NoLocal {
		t.Fatalf("SetFilter to shared topic should clear NoLocal")
	}

	// [MQTT-1.5.4]: Reject NUL and Unicode noncharacters in UTF-8 strings.
	if ValidateTopicName("bad\x00topic") {
		t.Fatalf("expected NUL byte in topic name to be rejected")
	}
	if ValidateTopicName("bad\uFDD0topic") {
		t.Fatalf("expected U+FDD0 noncharacter in topic name to be rejected")
	}
	if ValidateTopicName("bad\uFFFEtopic") {
		t.Fatalf("expected U+FFFE noncharacter in topic name to be rejected")
	}
}

func TestConnectWirePropertiesAndWillEncoding(t *testing.T) {
	// Include >128 bytes of UserProperties to verify variable-length Remaining/Property
	// lengths (fixes tinygo-mqtt's hardcoded variableHeaderLen = 11 bug) and verify
	// property IDs 0x22 (TopicAliasMaximum), 0x17 (RequestProblemInformation),
	// 0x18 (WillDelayInterval), 0x01 (WillPayloadFormat), and 0x02 (WillMessageExpiry).
	longVal := "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	pkt := Connect{
		Version:                    MQTT5,
		CleanStart:                 true,
		KeepAlive:                  60,
		ClientID:                   "sigo-node-01",
		Username:                   "device",
		Password:                   []byte("secret"),
		SessionExpiryInterval:      300,
		ReceiveMaximum:             12,
		MaximumPacketSize:          2048,
		TopicAliasMaximum:          4,
		RequestResponseInformation: true,
		RequestProblemInformation:  0,
		HasRequestProblemInfo:      true,
		UserProperties: []UserProperty{
			{Key: "k1", Value: longVal},
			{Key: "k1", Value: longVal}, // Duplicate keys preserved!
		},
		WillFlag:                  true,
		WillQoS:                   QoS1,
		WillRetain:                true,
		WillTopic:                 "status/sigo-node-01",
		WillPayload:               []byte{}, // Empty Will payload must still encode 2-byte length 0!
		WillDelayInterval:         15,
		WillPayloadFormatUTF8:     true,
		HasWillPayloadFormat:      true,
		WillMessageExpiryInterval: 120,
	}

	buf := make([]byte, 1024)
	n, err := pkt.EncodeTo(buf)
	if err != nil {
		t.Fatalf("Connect.EncodeTo failed: %v", err)
	}
	wantLen, err := pkt.EncodedLen()
	if err != nil || wantLen != n {
		t.Fatalf("Connect.EncodedLen() = (%d, %v), EncodeTo wrote %d", wantLen, err, n)
	}

	hdr, hdrN, err := decodeFixedHeader(buf[:n])
	if err != nil {
		t.Fatalf("decodeFixedHeader failed: %v", err)
	}
	if hdr.Type != PacketConnect || hdrN+int(hdr.Remaining) != n {
		t.Fatalf("header mismatch: type=%v hdrN=%d rem=%d total=%d", hdr.Type, hdrN, hdr.Remaining, n)
	}

	body := buf[hdrN:n]
	// "MQTT" (6) + version 5 (1) + flags (1) + keepAlive 60 (2) = 10 bytes before props varint
	if string(body[2:6]) != "MQTT" || body[6] != 5 {
		t.Fatalf("unexpected protocol header: %x", body[:10])
	}
	propsLen, plN, err := getVarInt(body[10:])
	if err != nil || propsLen < 128 || plN != 2 {
		t.Fatalf("expected 2-byte varint propsLen >= 128, got len=%d varBytes=%d err=%v", propsLen, plN, err)
	}

	propsSlice := body[10+plN : 10+plN+int(propsLen)]
	if !bytes.Contains(propsSlice, []byte{0x22, 0x00, 0x04}) {
		t.Fatalf("expected TopicAliasMaximum (0x22 = 4) in CONNECT properties: %x", propsSlice)
	}
	if !bytes.Contains(propsSlice, []byte{0x17, 0x00}) {
		t.Fatalf("expected RequestProblemInformation (0x17 = 0) in CONNECT properties: %x", propsSlice)
	}

	// Verify Will properties contain 0x18 (WillDelay=15), 0x01 (UTF8=1), 0x02 (Expiry=120).
	afterProps := body[10+plN+int(propsLen):]
	cid, cidN, err := getStringBytes(afterProps)
	if err != nil || string(cid) != "sigo-node-01" {
		t.Fatalf("clientID decode failed: %q err=%v", cid, err)
	}
	willPropsLen, wplN, err := getVarInt(afterProps[cidN:])
	if err != nil {
		t.Fatalf("willPropsLen failed: %v", err)
	}
	willProps := afterProps[cidN+wplN : cidN+wplN+int(willPropsLen)]
	if !bytes.Contains(willProps, []byte{0x18, 0, 0, 0, 15}) {
		t.Fatalf("missing WillDelayInterval (0x18): %x", willProps)
	}
	if !bytes.Contains(willProps, []byte{0x01, 1}) {
		t.Fatalf("missing Will PayloadFormatIndicator (0x01): %x", willProps)
	}
	if !bytes.Contains(willProps, []byte{0x02, 0, 0, 0, 120}) {
		t.Fatalf("missing Will MessageExpiryInterval (0x02): %x", willProps)
	}
}

func TestEnhancedAuthAndConnackDefaults(t *testing.T) {
	conn := newMockConn()
	authCalls := 0

	client := NewClientWithConfig(conn, Config{
		OnAuth: func(a *Auth) ([]byte, error) {
			authCalls++
			if string(a.RxAuthData) != "server-challenge" {
				t.Errorf("unexpected server challenge: %q", a.RxAuthData)
			}
			return []byte("client-proof"), nil
		},
	})

	// Feed AUTH(0x18 Continue) followed by CONNACK(0x00) with ServerKeepAlive=25
	// and AssignedClientIdentifier="assigned-42" (omitting ReceiveMaximum so it defaults to 65535).
	srvAuth := Auth{
		ReasonCode:           ReasonContinueAuthentication,
		AuthenticationMethod: "SCRAM-SHA-256",
		AuthenticationData:   []byte("server-challenge"),
	}
	authWire := make([]byte, 128)
	an, err := srvAuth.EncodeTo(authWire)
	if err != nil {
		t.Fatalf("Auth.EncodeTo: %v", err)
	}
	conn.feedRx(authWire[:an])

	var connackProps []byte
	// ServerKeepAlive (0x13) = 25
	connackProps = append(connackProps, 0x13, 0x00, 25)
	// AssignedClientIdentifier (0x12) = "assigned-42"
	connackProps = append(connackProps, 0x12, 0x00, 11)
	connackProps = append(connackProps, []byte("assigned-42")...)
	conn.feedRx(buildServerConnack(false, ReasonSuccess, connackProps))

	err = client.Connect(context.Background(), &Connect{
		CleanStart:           true,
		KeepAlive:            60,
		AuthenticationMethod: "SCRAM-SHA-256",
		AuthenticationData:   []byte("client-first"),
	})
	if err != nil {
		t.Fatalf("Connect with AUTH failed: %v", err)
	}
	if authCalls != 1 {
		t.Fatalf("expected 1 OnAuth call, got %d", authCalls)
	}
	if got := client.KeepAliveInterval(); got != 25*time.Second {
		t.Fatalf("KeepAliveInterval = %v, want 25s", got)
	}
	if got := string(client.AssignedClientIDBytes()); got != "assigned-42" {
		t.Fatalf("AssignedClientIDBytes = %q, want %q", got, "assigned-42")
	}
	if client.sendQuota != 65535 {
		t.Fatalf("expected default ReceiveMaximum sendQuota=65535, got %d", client.sendQuota)
	}

	// Test Reauthenticate while connected.
	_ = conn.drainTxAlloc()
	if err := client.Reauthenticate(context.Background(), []byte("reauth-start")); err != nil {
		t.Fatalf("Reauthenticate failed: %v", err)
	}
	conn.feedRx(authWire[:an])
	if err := client.PollTimeout(5 * time.Millisecond); err != nil {
		t.Fatalf("Poll AUTH challenge failed: %v", err)
	}
	if authCalls != 2 {
		t.Fatalf("expected 2 OnAuth calls after reauth, got %d", authCalls)
	}
}

func TestFragmentedStreamQoS2AndProtocolCompliance(t *testing.T) {
	conn := newMockConn()
	var receivedTopics []string
	var receivedPayloads []string

	client := NewClientWithConfig(conn, Config{
		OnMessage: func(msg *Message) {
			receivedTopics = append(receivedTopics, string(msg.TopicBytes))
			receivedPayloads = append(receivedPayloads, string(msg.Payload))
		},
	})

	// Connect with TopicAliasMaximum=4, ReceiveMaximum=2, KeepAlive=0 (disabled).
	var cProps []byte
	cProps = append(cProps, 0x22, 0x00, 0x02) // Server TopicAliasMaximum = 2
	conn.feedRx(buildServerConnack(false, ReasonSuccess, cProps))
	if err := client.Connect(context.Background(), &Connect{
		ClientID:          "frag-test",
		CleanStart:        true,
		KeepAlive:         0,
		ReceiveMaximum:    2,
		TopicAliasMaximum: 4,
	}); err != nil {
		t.Fatalf("Connect failed: %v", err)
	}
	_ = conn.drainTxAlloc()

	// Force 1-byte TCP reads to verify partial framing never corrupts packets!
	conn.mu.Lock()
	conn.maxReadChunk = 1
	conn.mu.Unlock()

	// 1. Server sends QoS 2 PUBLISH (PacketID=7) establishing RX TopicAlias=1 ("sensors/temp")
	//    with valid UTF-8 payload, followed by duplicate QoS 2 PUBLISH (PacketID=7, DUP=1)
	//    using empty topic + TopicAlias=1.
	pub1 := Publish{
		Topic:             "sensors/temp",
		Payload:           []byte("23.5C"),
		QoS:               QoS2,
		PacketID:          7,
		TopicAlias:        1,
		PayloadFormatUTF8: true,
		HasPayloadFormat:  true,
		UserProperties: []UserProperty{
			{Key: "unit", Value: "C"},
			{Key: "unit", Value: "celsius"},
		},
	}
	raw := make([]byte, 256)
	n1, err := pub1.EncodeTo(raw)
	if err != nil {
		t.Fatalf("pub1.EncodeTo: %v", err)
	}
	conn.feedRx(raw[:n1])

	// Retransmitted QoS 2 PUBLISH before PUBREL: must NOT be delivered a second time [MQTT-4.3.3-10]!
	pub1Dup := Publish{
		Topic:      "",
		Payload:    []byte("23.5C"),
		QoS:        QoS2,
		Duplicate:  true,
		PacketID:   7,
		TopicAlias: 1,
	}
	nDup, err := pub1Dup.EncodeTo(raw)
	if err != nil {
		t.Fatalf("pub1Dup.EncodeTo: %v", err)
	}
	conn.feedRx(raw[:nDup])

	if err := client.PollTimeout(20 * time.Millisecond); err != nil {
		t.Fatalf("Poll pub1 failed: %v", err)
	}
	if err := client.PollTimeout(20 * time.Millisecond); err != nil {
		t.Fatalf("Poll pub1Dup failed: %v", err)
	}
	if len(receivedPayloads) != 1 || receivedTopics[0] != "sensors/temp" || receivedPayloads[0] != "23.5C" {
		t.Fatalf("expected exactly 1 delivery of sensors/temp=23.5C, got topics=%v payloads=%v", receivedTopics, receivedPayloads)
	}

	// Both polls should have emitted PUBREC(PacketID=7, ReasonSuccess): 0x50 0x02 0x00 0x07.
	tx := conn.drainTxAlloc()
	wantTwoPubrec := []byte{0x50, 0x02, 0x00, 0x07, 0x50, 0x02, 0x00, 0x07}
	if !bytes.Equal(tx, wantTwoPubrec) {
		t.Fatalf("unexpected PUBREC bytes: %x, want %x", tx, wantTwoPubrec)
	}

	// 2. Server sends PUBREL for unknown PacketID=99 -> Client must send PUBCOMP(0x92)!
	var relBuf [5]byte
	rn, _ := encodeAckCompact(relBuf[:], PacketPubrel, 99, ReasonSuccess)
	conn.feedRx(relBuf[:rn])
	if err := client.PollTimeout(20 * time.Millisecond); err != nil {
		t.Fatalf("Poll unknown PUBREL failed: %v", err)
	}
	tx = conn.drainTxAlloc()
	if !bytes.Equal(tx, []byte{0x70, 0x03, 0x00, 99, byte(ReasonPacketIdentifierNotFound)}) {
		t.Fatalf("expected PUBCOMP(0x92) for unknown PUBREL, got %x", tx)
	}

	// 3. Server sends PUBREL for PacketID=7 -> Client sends compact PUBCOMP(0x00) and restores receiveQuota!
	rn, _ = encodeAckCompact(relBuf[:], PacketPubrel, 7, ReasonSuccess)
	conn.feedRx(relBuf[:rn])
	if err := client.PollTimeout(20 * time.Millisecond); err != nil {
		t.Fatalf("Poll valid PUBREL failed: %v", err)
	}
	tx = conn.drainTxAlloc()
	if !bytes.Equal(tx, []byte{0x70, 0x02, 0x00, 7}) {
		t.Fatalf("expected compact PUBCOMP for PacketID=7, got %x", tx)
	}
	if client.receiveQuota != 2 {
		t.Fatalf("expected receiveQuota restored to 2, got %d", client.receiveQuota)
	}

	// 4. Outbound PUBREC with 0x80 (ReasonUnspecifiedError, >= 0x80 boundary!) must abort
	//    outbound QoS 2 without sending PUBREL and restore sendQuota!
	pid, err := client.Publish(context.Background(), Publish{
		Topic:   "cmd/actuate",
		Payload: []byte("on"),
		QoS:     QoS2,
	})
	if err != nil {
		t.Fatalf("outbound QoS2 Publish failed: %v", err)
	}
	_ = conn.drainTxAlloc()
	rn, _ = encodeAckCompact(relBuf[:], PacketPubrec, pid, ReasonUnspecifiedError) // 0x80!
	conn.feedRx(relBuf[:rn])
	if err := client.PollTimeout(20 * time.Millisecond); err != nil {
		t.Fatalf("Poll PUBREC(0x80) failed: %v", err)
	}
	if tx = conn.drainTxAlloc(); len(tx) != 0 {
		t.Fatalf("client MUST NOT send PUBREL after PUBREC(0x80), sent: %x", tx)
	}
	if client.sendQuota != 65535 {
		t.Fatalf("expected sendQuota restored to 65535 after PUBREC(0x80), got %d", client.sendQuota)
	}

	// 5. Outbound TopicAlias validation: using unestablished alias with empty Topic -> ErrProtocolError;
	//    establishing alias 2 then reusing alias 2 with empty Topic succeeds; alias 3 (> max 2) -> ErrTopicAliasInvalid.
	if _, err := client.Publish(context.Background(), Publish{TopicAlias: 2, Payload: []byte("x")}); err != ErrProtocolError {
		t.Fatalf("expected ErrProtocolError for unestablished TopicAlias, got %v", err)
	}
	if _, err := client.Publish(context.Background(), Publish{Topic: "sensors/pressure", TopicAlias: 2, Payload: []byte("101.3")}); err != nil {
		t.Fatalf("establishing TopicAlias=2 failed: %v", err)
	}
	if _, err := client.Publish(context.Background(), Publish{TopicAlias: 2, Payload: []byte("101.4")}); err != nil {
		t.Fatalf("reusing established TopicAlias=2 failed: %v", err)
	}
	if _, err := client.Publish(context.Background(), Publish{Topic: "sensors/p", TopicAlias: 3, Payload: []byte("1")}); err != ErrTopicAliasInvalid {
		t.Fatalf("expected ErrTopicAliasInvalid for TopicAlias > ServerMax, got %v", err)
	}
	_ = conn.drainTxAlloc()

	// 6. Invalid UTF-8 payload when PayloadFormatIndicator == 1 must return ReasonPayloadFormatInvalid (0x99)
	//    and send DISCONNECT(0x99).
	// Build raw QoS 0 PUBLISH: Topic="t", Props=[0x01, 0x01], Payload=[0xFF, 0xFE].
	badUTF8Pub := []byte{
		0x30, 0x08, // PUBLISH QoS0, Remaining=8
		0x00, 0x01, 't', // Topic "t"
		0x02, 0x01, 0x01, // PropsLen=2, PayloadFormatIndicator=1
		0xFF, 0xFE, // Invalid UTF-8 bytes
	}
	conn.feedRx(badUTF8Pub)
	err = client.PollTimeout(20 * time.Millisecond)
	if err != ReasonPayloadFormatInvalid {
		t.Fatalf("expected ReasonPayloadFormatInvalid (0x99), got %v", err)
	}
	tx = conn.drainTxAlloc()
	if !bytes.Equal(tx, []byte{0xE0, 0x01, 0x99}) {
		t.Fatalf("expected DISCONNECT(0x99), got %x", tx)
	}
	if !conn.isClosed() || client.IsConnected() {
		t.Fatalf("expected connection closed and client disconnected")
	}
}

func TestSessionPersistenceAndReconnectReplay(t *testing.T) {
	store := NewMemoryStorage(16, 2048, 16)
	conn1 := newMockConn()
	client := NewClientWithStorage(conn1, store, Config{})

	conn1.feedRx(buildServerConnack(false, ReasonSuccess, nil))
	if err := client.Connect(context.Background(), &Connect{
		ClientID:              "persist-node",
		CleanStart:            false,
		SessionExpiryInterval: 3600,
	}); err != nil {
		t.Fatalf("initial Connect failed: %v", err)
	}
	_ = conn1.drainTxAlloc()

	// Send:
	// - msg1: QoS 1 (unacknowledged before disconnect)
	// - msg2: QoS 2 (receives PUBREC before disconnect -> transitions to RecordOutboundPubrel!)
	// - msg3: QoS 2 (unacknowledged before disconnect -> stays RecordOutboundPublish!)
	pid1, err := client.PublishBytes(context.Background(), "telemetry/1", []byte("one"), QoS1, false)
	if err != nil {
		t.Fatalf("Publish 1: %v", err)
	}
	pid2, err := client.PublishBytes(context.Background(), "telemetry/2", []byte("two"), QoS2, false)
	if err != nil {
		t.Fatalf("Publish 2: %v", err)
	}
	pid3, err := client.PublishBytes(context.Background(), "telemetry/3", []byte("three"), QoS2, false)
	if err != nil {
		t.Fatalf("Publish 3: %v", err)
	}
	_ = conn1.drainTxAlloc()

	// Broker sends PUBREC for pid2, then TCP drops!
	var ack [5]byte
	an, _ := encodeAckCompact(ack[:], PacketPubrec, pid2, ReasonSuccess)
	conn1.feedRx(ack[:an])
	if err := client.PollTimeout(10 * time.Millisecond); err != nil {
		t.Fatalf("Poll PUBREC pid2: %v", err)
	}
	_ = conn1.drainTxAlloc()

	// Simulate abrupt socket drop.
	_ = conn1.Close()
	if err := client.PollTimeout(10 * time.Millisecond); !errors.Is(err, io.EOF) {
		t.Fatalf("expected EOF on dropped socket, got %v", err)
	}
	if client.IsConnected() {
		t.Fatalf("expected client disconnected after EOF")
	}

	// Reconnect on conn2 with CleanStart=false and SessionPresent=true!
	conn2 := newMockConn()
	if err := client.SetConn(conn2); err != nil {
		t.Fatalf("SetConn failed: %v", err)
	}
	conn2.feedRx(buildServerConnack(true, ReasonSuccess, nil))
	if err := client.Connect(context.Background(), &Connect{
		ClientID:              "persist-node",
		CleanStart:            false,
		SessionExpiryInterval: 3600,
	}); err != nil {
		t.Fatalf("reconnect failed: %v", err)
	}
	if !client.SessionPresent() {
		t.Fatalf("expected SessionPresent == true")
	}

	// Inspect everything written to conn2: CONNECT + replayed (PUBLISH pid1 DUP=1) + (PUBREL pid2) + (PUBLISH pid3 DUP=1)!
	replayed := conn2.drainTxAlloc()
	off := 0
	// Skip initial CONNECT packet:
	cHdr, cHdrN, err := decodeFixedHeader(replayed)
	if err != nil || cHdr.Type != PacketConnect {
		t.Fatalf("expected CONNECT first, got %v err=%v", cHdr, err)
	}
	off += cHdrN + int(cHdr.Remaining)

	// Replay 1: PUBLISH pid1 with DUP=1
	h1, n1, err := decodeFixedHeader(replayed[off:])
	if err != nil || h1.Type != PacketPublish {
		t.Fatalf("expected replayed PUBLISH 1, got %v err=%v", h1, err)
	}
	var m Message
	if err := decodePublishBody(h1.Flags, replayed[off+n1:off+n1+int(h1.Remaining)], &m, nil, nil); err != nil {
		t.Fatalf("decode replay 1: %v", err)
	}
	if !m.Duplicate || m.PacketID != pid1 || m.QoS != QoS1 || string(m.Payload) != "one" {
		t.Fatalf("unexpected replay 1: %+v payload=%q", m, m.Payload)
	}
	off += n1 + int(h1.Remaining)

	// Replay 2: PUBREL pid2 (NOT PUBLISH!)
	h2, n2, err := decodeFixedHeader(replayed[off:])
	if err != nil || h2.Type != PacketPubrel {
		t.Fatalf("expected replayed PUBREL 2, got %v err=%v", h2, err)
	}
	var a2 Ack
	if err := decodeAckBody(PacketPubrel, replayed[off+n2:off+n2+int(h2.Remaining)], &a2, nil); err != nil {
		t.Fatalf("decode replay 2: %v", err)
	}
	if a2.PacketID != pid2 {
		t.Fatalf("expected PUBREL pid=%d, got %d", pid2, a2.PacketID)
	}
	off += n2 + int(h2.Remaining)

	// Replay 3: PUBLISH pid3 with DUP=1
	h3, n3, err := decodeFixedHeader(replayed[off:])
	if err != nil || h3.Type != PacketPublish {
		t.Fatalf("expected replayed PUBLISH 3, got %v err=%v", h3, err)
	}
	if err := decodePublishBody(h3.Flags, replayed[off+n3:off+n3+int(h3.Remaining)], &m, nil, nil); err != nil {
		t.Fatalf("decode replay 3: %v", err)
	}
	if !m.Duplicate || m.PacketID != pid3 || m.QoS != QoS2 || string(m.Payload) != "three" {
		t.Fatalf("unexpected replay 3: %+v payload=%q", m, m.Payload)
	}
	off += n3 + int(h3.Remaining)
	if off != len(replayed) {
		t.Fatalf("unexpected trailing bytes after replay: %d != %d", off, len(replayed))
	}

	// Acknowledge all 3 on conn2 and verify storage empties cleanly.
	an1, _ := encodeAckCompact(ack[:], PacketPuback, pid1, ReasonSuccess)
	conn2.feedRx(ack[:an1])
	an2, _ := encodeAckCompact(ack[:], PacketPubcomp, pid2, ReasonSuccess)
	conn2.feedRx(ack[:an2])
	an3, _ := encodeAckCompact(ack[:], PacketPubrec, pid3, ReasonSuccess)
	conn2.feedRx(ack[:an3])
	an4, _ := encodeAckCompact(ack[:], PacketPubcomp, pid3, ReasonSuccess)
	conn2.feedRx(ack[:an4])

	for i := 0; i < 4; i++ {
		if err := client.PollTimeout(10 * time.Millisecond); err != nil {
			t.Fatalf("Poll %d: %v", i, err)
		}
	}
	if store.OutboundCount() != 0 {
		t.Fatalf("expected storage OutboundCount() == 0, got %d", store.OutboundCount())
	}
}

func TestConcurrentSubscribePublishWaitAndDisconnect(t *testing.T) {
	conn := newMockConn()
	client := NewClient(conn)

	// Connect with ReceiveMaximum = 1 so a 2nd concurrent QoS 1 Publish blocks on sendQuota!
	connackProps := []byte{0x21, 0x00, 0x01} // ReceiveMaximum = 1
	conn.feedRx(buildServerConnack(false, ReasonSuccess, connackProps))
	if err := client.Connect(context.Background(), &Connect{
		ClientID:   "conc-test",
		CleanStart: true,
		KeepAlive:  0,
	}); err != nil {
		t.Fatalf("Connect failed: %v", err)
	}
	_ = conn.drainTxAlloc()

	subMsgCh := make(chan string, 1)
	stopPoll := make(chan struct{})
	pollDone := make(chan struct{})
	go func() {
		for {
			select {
			case <-stopPoll:
				close(pollDone)
				return
			default:
			}
			err := client.PollTimeout(2 * time.Millisecond)
			if err != nil {
				close(pollDone)
				return
			}
		}
	}()

	// Mock broker responder goroutine inspecting client TX packets and feeding ACKs.
	stopBroker := make(chan struct{})
	brokerDone := make(chan struct{})
	go func() {
		var txScratch [1024]byte
		var pending []byte
		for {
			select {
			case <-stopBroker:
				close(brokerDone)
				return
			default:
			}
			n := conn.drainTxTo(txScratch[:])
			if n > 0 {
				pending = append(pending, txScratch[:n]...)
			}
			for len(pending) >= 2 {
				hdr, hn, err := decodeFixedHeader(pending)
				if err != nil || len(pending) < hn+int(hdr.Remaining) {
					break
				}
				body := pending[hn : hn+int(hdr.Remaining)]
				pending = pending[hn+int(hdr.Remaining):]

				switch hdr.Type {
				case PacketSubscribe:
					pid := uint16(body[0])<<8 | uint16(body[1])
					conn.feedRx(buildServerSuback(PacketSuback, pid, ReasonGrantedQoS1))
				case PacketUnsubscribe:
					pid := uint16(body[0])<<8 | uint16(body[1])
					conn.feedRx(buildServerSuback(PacketUnsuback, pid, ReasonSuccess))
				case PacketPublish:
					var m Message
					_ = decodePublishBody(hdr.Flags, body, &m, nil, nil)
					if m.QoS == QoS1 {
						var ab [5]byte
						an, _ := encodeAckCompact(ab[:], PacketPuback, m.PacketID, ReasonSuccess)
						time.Sleep(3 * time.Millisecond)
						conn.feedRx(ab[:an])
					}
				}
			}
			time.Sleep(1 * time.Millisecond)
		}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	rc, err := client.SubscribeTopic(ctx, "alerts/+", QoS1, func(msg *Message) {
		select {
		case subMsgCh <- string(msg.Payload):
		default:
		}
	})
	if err != nil || rc != ReasonGrantedQoS1 {
		cancel()
		t.Fatalf("SubscribeTopic = (%v, %v), want GrantedQoS1", rc, err)
	}

	// Feed an inbound QoS 0 PUBLISH matching "alerts/+".
	inPub := Publish{Topic: "alerts/fire", Payload: []byte("active"), QoS: QoS0}
	var pbuf [128]byte
	pn, _ := inPub.EncodeTo(pbuf[:])
	conn.feedRx(pbuf[:pn])
	select {
	case gotSubMsg := <-subMsgCh:
		if gotSubMsg != "active" {
			cancel()
			t.Fatalf("expected subscription handler to receive 'active', got %q", gotSubMsg)
		}
	case <-ctx.Done():
		cancel()
		t.Fatalf("timed out waiting for subscription message")
	}

	// Launch two concurrent PublishWait QoS 1 calls when server ReceiveMaximum == 1!
	var wg sync.WaitGroup
	var pErr1, pErr2 error
	wg.Add(2)
	go func() {
		_, pErr1 = client.PublishWait(ctx, Publish{Topic: "out/1", Payload: []byte("a"), QoS: QoS1})
		wg.Done()
	}()
	go func() {
		_, pErr2 = client.PublishWait(ctx, Publish{Topic: "out/2", Payload: []byte("b"), QoS: QoS1})
		wg.Done()
	}()
	wg.Wait()
	if pErr1 != nil || pErr2 != nil {
		cancel()
		t.Fatalf("concurrent PublishWait errors: %v, %v", pErr1, pErr2)
	}

	if _, err := client.UnsubscribeTopic(ctx, "alerts/+"); err != nil {
		cancel()
		t.Fatalf("UnsubscribeTopic failed: %v", err)
	}

	// [MQTT-3.14.2-2]: SessionExpiry in CONNECT was 0, so non-zero SessionExpiry in DISCONNECT must fail!
	if err := client.DisconnectWithSessionExpiry(ctx, false, 60); err != ErrProtocolError {
		cancel()
		t.Fatalf("expected ErrProtocolError for non-zero DISCONNECT SessionExpiry, got %v", err)
	}

	close(stopBroker)
	<-brokerDone

	// Normal Disconnect when connected MUST succeed (fixes tinygo-mqtt's inverted if c.isConnected bug!)
	// and write compact 2-byte 0xE0 0x00!
	_ = conn.drainTxAlloc()
	if err := client.Disconnect(ctx, false); err != nil {
		cancel()
		t.Fatalf("Disconnect failed: %v", err)
	}
	cancel()
	close(stopPoll)
	<-pollDone

	discBytes := conn.drainTxAlloc()
	if !bytes.Equal(discBytes, []byte{0xE0, 0x00}) {
		t.Fatalf("expected compact 2-byte DISCONNECT 0xE0 0x00, got %x", discBytes)
	}
}

func TestKeepAliveTimeout(t *testing.T) {
	conn := newMockConn()
	client := NewClientWithConfig(conn, Config{
		PingTimeout:          15 * time.Millisecond,
		DisableAutoKeepAlive: true,
	})
	conn.feedRx(buildServerConnack(false, ReasonSuccess, nil))
	if err := client.Connect(context.Background(), &Connect{
		ClientID:   "ka-test",
		CleanStart: true,
		KeepAlive:  1,
	}); err != nil {
		t.Fatalf("Connect: %v", err)
	}

	if err := client.KeepAlive(); err != nil {
		t.Fatalf("KeepAlive: %v", err)
	}
	time.Sleep(25 * time.Millisecond)
	if err := client.PollTimeout(2 * time.Millisecond); err != ReasonKeepAliveTimeout {
		t.Fatalf("expected ReasonKeepAliveTimeout (0x8D), got %v", err)
	}
	if client.IsConnected() {
		t.Fatalf("expected client disconnected on keep-alive timeout")
	}
}

// Package-level globals for zero-allocation hot-path verification so test
// harness state itself does not escape to the heap.
var (
	allocMemBefore runtime.MemStats
	allocMemAfter  runtime.MemStats

	staticConn          mockConn
	staticStore         MemoryStorage
	staticStoreEntries  [16]StorageEntry
	staticStoreArena    [2048]byte
	staticStoreInbound  [16]uint16
	staticClient        Client[*mockConn, *MemoryStorage]
	staticPayload       = []byte("{\"temp\":24.75,\"ok\":true}")
	staticTopicBytes    = []byte("devices/node-07/telemetry/temp")
	staticRxPublishWire [128]byte
	staticRxPublishLen  int
	staticAckWire       [5]byte
	staticMsgCount      int
)

func staticOnMessage(msg *Message) {
	if len(msg.Payload) > 0 && len(msg.TopicBytes) > 0 {
		staticMsgCount++
	}
}

func TestZeroAllocHotPaths(t *testing.T) {
	staticConn.reset()
	staticStore.Init(staticStoreEntries[:], staticStoreArena[:], staticStoreInbound[:])
	staticClient.Init(&staticConn, &staticStore, Config{
		OnMessage:            staticOnMessage,
		DisableAutoKeepAlive: true,
	})

	var cProps []byte
	cProps = append(cProps, 0x22, 0x00, 0x04) // Server TopicAliasMaximum = 4
	staticConn.feedRx(buildServerConnack(false, ReasonSuccess, cProps))
	if err := staticClient.Connect(context.Background(), &Connect{
		ClientID:          "zero-alloc-node",
		CleanStart:        true,
		KeepAlive:         60,
		TopicAliasMaximum: 4,
	}); err != nil {
		t.Fatalf("Connect failed: %v", err)
	}

	// Register subscription (feed SUBACK once SUBSCRIBE is written so waiter is registered first).
	staticConn.mu.Lock()
	staticConn.txLen = 0
	staticConn.mu.Unlock()
	subPollDone := make(chan error, 1)
	go func() {
		for {
			staticConn.mu.Lock()
			hasTx := staticConn.txLen > 0
			staticConn.mu.Unlock()
			if hasTx {
				break
			}
			time.Sleep(time.Millisecond)
		}
		staticConn.feedRx(buildServerSuback(PacketSuback, 1, ReasonGrantedQoS2))
		subPollDone <- staticClient.PollTimeout(100 * time.Millisecond)
	}()
	if _, err := staticClient.SubscribeTopic(context.Background(), "devices/+/telemetry/#", QoS2, staticOnMessage); err != nil {
		t.Fatalf("SubscribeTopic failed: %v", err)
	}
	if err := <-subPollDone; err != nil {
		t.Fatalf("Poll SUBACK failed: %v", err)
	}
	staticConn.mu.Lock()
	staticConn.txLen = 0
	staticConn.mu.Unlock()

	// Pre-encode a QoS 0 PUBLISH with UserProperty for RX Poll benchmark.
	inPub := Publish{
		Topic:   "devices/node-07/telemetry/temp",
		Payload: staticPayload,
		QoS:     QoS0,
	}
	var err error
	staticRxPublishLen, err = inPub.EncodeTo(staticRxPublishWire[:])
	if err != nil {
		t.Fatalf("inPub.EncodeTo: %v", err)
	}

	ctx := context.Background()

	// Warm up once before measuring.
	if _, err := staticClient.PublishBytes(ctx, "devices/node-07/telemetry/temp", staticPayload, QoS0, false); err != nil {
		t.Fatalf("warmup PublishBytes: %v", err)
	}
	staticConn.feedRx(staticRxPublishWire[:staticRxPublishLen])
	if err := staticClient.PollTimeout(0); err != nil {
		t.Fatalf("warmup PollTimeout: %v", err)
	}

	// 1. Verify MatchTopic & MatchTopicBytes == 0 allocations.
	runtime.ReadMemStats(&allocMemBefore)
	matched := 0
	for i := 0; i < 200; i++ {
		if MatchTopic("devices/node-07/telemetry/temp", "$share/workers/devices/+/telemetry/#") {
			matched++
		}
		if MatchTopicBytes(staticTopicBytes, "devices/+/telemetry/#") {
			matched++
		}
	}
	runtime.ReadMemStats(&allocMemAfter)
	if matched != 400 {
		t.Fatalf("unexpected match count %d", matched)
	}
	if d := allocMemAfter.TotalAlloc - allocMemBefore.TotalAlloc; d != 0 {
		t.Fatalf("MatchTopic/MatchTopicBytes allocated %d bytes (%d allocs)", d, allocMemAfter.Mallocs-allocMemBefore.Mallocs)
	}

	// 2. Verify MemoryStorage full QoS 2 lifecycle == 0 allocations.
	runtime.ReadMemStats(&allocMemBefore)
	for i := uint16(1); i <= 100; i++ {
		if err := staticStore.PutPublish(i, QoS2, staticRxPublishWire[:staticRxPublishLen]); err != nil {
			t.Fatalf("PutPublish: %v", err)
		}
		if err := staticStore.MarkPubrel(i); err != nil {
			t.Fatalf("MarkPubrel: %v", err)
		}
		if err := staticStore.DeleteOutbound(i); err != nil {
			t.Fatalf("DeleteOutbound: %v", err)
		}
		if err := staticStore.PutInboundQoS2(i); err != nil {
			t.Fatalf("PutInboundQoS2: %v", err)
		}
		if !staticStore.HasInboundQoS2(i) || !staticStore.DeleteInboundQoS2(i) {
			t.Fatalf("InboundQoS2 tracking failed")
		}
	}
	runtime.ReadMemStats(&allocMemAfter)
	if d := allocMemAfter.TotalAlloc - allocMemBefore.TotalAlloc; d != 0 {
		t.Fatalf("MemoryStorage lifecycle allocated %d bytes (%d allocs)", d, allocMemAfter.Mallocs-allocMemBefore.Mallocs)
	}

	// 3. Verify QoS 0, QoS 1, QoS 2 TX + RX Poll + Ping == 0 allocations!
	staticMsgCount = 0
	runtime.ReadMemStats(&allocMemBefore)
	for i := 0; i < 50; i++ {
		// Outbound QoS 0
		if _, err := staticClient.PublishBytes(ctx, "devices/node-07/telemetry/temp", staticPayload, QoS0, false); err != nil {
			t.Fatalf("PublishBytes QoS0: %v", err)
		}

		// Outbound QoS 1 + inbound PUBACK
		pid1, err := staticClient.PublishBytes(ctx, "devices/node-07/telemetry/temp", staticPayload, QoS1, false)
		if err != nil {
			t.Fatalf("PublishBytes QoS1: %v", err)
		}
		an, _ := encodeAckCompact(staticAckWire[:], PacketPuback, pid1, ReasonSuccess)
		staticConn.feedRx(staticAckWire[:an])
		if err := staticClient.PollTimeout(0); err != nil {
			t.Fatalf("Poll PUBACK: %v", err)
		}

		// Outbound QoS 2 + inbound PUBREC + inbound PUBCOMP
		pid2, err := staticClient.PublishBytes(ctx, "devices/node-07/telemetry/temp", staticPayload, QoS2, false)
		if err != nil {
			t.Fatalf("PublishBytes QoS2: %v", err)
		}
		an, _ = encodeAckCompact(staticAckWire[:], PacketPubrec, pid2, ReasonSuccess)
		staticConn.feedRx(staticAckWire[:an])
		if err := staticClient.PollTimeout(0); err != nil {
			t.Fatalf("Poll PUBREC: %v", err)
		}
		an, _ = encodeAckCompact(staticAckWire[:], PacketPubcomp, pid2, ReasonSuccess)
		staticConn.feedRx(staticAckWire[:an])
		if err := staticClient.PollTimeout(0); err != nil {
			t.Fatalf("Poll PUBCOMP: %v", err)
		}

		// Inbound PUBLISH dispatched to both Topic.Handler and Config.OnMessage
		staticConn.feedRx(staticRxPublishWire[:staticRxPublishLen])
		if err := staticClient.PollTimeout(0); err != nil {
			t.Fatalf("Poll inbound PUBLISH: %v", err)
		}

		// Ping + PINGRESP
		if err := staticClient.Ping(ctx); err != nil {
			t.Fatalf("Ping: %v", err)
		}
		staticAckWire[0] = byte(PacketPingresp) << 4
		staticAckWire[1] = 0
		staticConn.feedRx(staticAckWire[:2])
		if err := staticClient.PollTimeout(0); err != nil {
			t.Fatalf("Poll PINGRESP: %v", err)
		}
	}
	runtime.ReadMemStats(&allocMemAfter)

	if staticMsgCount != 100 {
		t.Fatalf("expected 100 handler invocations (50 * 2 handlers), got %d", staticMsgCount)
	}
	if d := allocMemAfter.TotalAlloc - allocMemBefore.TotalAlloc; d != 0 {
		t.Fatalf("Hot-path Publish/Poll/Ping allocated %d bytes (%d allocs)", d, allocMemAfter.Mallocs-allocMemBefore.Mallocs)
	}
}

// Compile-time verification that concrete *net.TCPConn satisfies Conn with both
// NoopStorage and *MemoryStorage.
var (
	_ *Client[*net.TCPConn, NoopStorage]
	_ *Client[*net.TCPConn, *MemoryStorage]
)

func TestEventChannelsAndBackoff(t *testing.T) {
	conn := newMockConn()
	client := NewClient(conn)

	generalCh, err := client.CreateEventChannel(4)
	if err != nil {
		t.Fatalf("CreateEventChannel general: %v", err)
	}

	conn.feedRx(buildServerConnack(false, ReasonSuccess, nil))
	if err := client.Connect(context.Background(), &Connect{
		ClientID:   "ev-test",
		CleanStart: true,
	}); err != nil {
		t.Fatalf("Connect: %v", err)
	}
	ev := <-generalCh.C
	if ev.PacketType != PacketConnack {
		t.Fatalf("expected PacketConnack event, got %v", ev.PacketType)
	}

	topicCh, err := client.CreateEventChannel(4)
	if err != nil {
		t.Fatalf("CreateEventChannel topic: %v", err)
	}

	// Bind topicCh to "cmds/#" via Subscribe.
	conn.mu.Lock()
	conn.txLen = 0
	conn.mu.Unlock()
	subDone := make(chan error, 1)
	go func() {
		for {
			conn.mu.Lock()
			has := conn.txLen > 0
			conn.mu.Unlock()
			if has {
				break
			}
			time.Sleep(time.Millisecond)
		}
		conn.feedRx(buildServerSuback(PacketSuback, 1, ReasonGrantedQoS0))
		subDone <- client.PollTimeout(100 * time.Millisecond)
	}()

	tp := NewTopic("cmds/#", QoS0)
	tp.SetEventChannel(topicCh)
	if err := client.Subscribe(context.Background(), []Topic{tp}); err != nil {
		t.Fatalf("Subscribe: %v", err)
	}
	if err := <-subDone; err != nil {
		t.Fatalf("Poll SUBACK: %v", err)
	}

	var pbuf [128]byte
	pub := Publish{Topic: "cmds/reboot", Payload: []byte("now"), QoS: QoS0}
	pn, _ := pub.EncodeTo(pbuf[:])
	conn.feedRx(pbuf[:pn])
	if err := client.PollTimeout(20 * time.Millisecond); err != nil {
		t.Fatalf("Poll PUBLISH: %v", err)
	}
	tev := <-topicCh.C
	if tev.PacketType != PacketPublish || tev.Publish.Topic != "cmds/reboot" || string(tev.Publish.Payload) != "now" {
		t.Fatalf("unexpected topic event: %+v", tev)
	}
	client.CloseEventChannel(generalCh)
	client.CloseEventChannel(topicCh)

	// Verify Backoff retries io.EOF and succeeds on non-EOF nil.
	attempts := 0
	err = Backoff(context.Background(), func() error {
		attempts++
		if attempts == 1 {
			return io.EOF
		}
		return nil
	})
	if err != nil || attempts != 2 {
		t.Fatalf("Backoff = %v after %d attempts, want nil after 2", err, attempts)
	}
}
