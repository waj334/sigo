package mqtt

import (
	"context"
	"errors"
	"os"
	"sync"
	"time"
)

const (
	defaultBufferSize       = 1024
	defaultFrameReadTimeout = 10 * time.Second

	maxRxUserProperties   = 16
	maxRxSubscriptionIDs  = 8
	maxTopicsPerSubscribe = 16
	maxSubscriptions      = 16
	maxEventChannels      = 8
	maxPendingWaiters     = 4
	maxInlineInFlight     = 32
	maxRxTopicAliases     = 8
	maxRxTopicAliasLen    = 128
	maxAssignedClientID   = 64
)

// Conn is the generic constraint for concrete stream-oriented network
// connections (such as *net.TCPConn or *tls.Conn). Parameterizing Client on
// ConnT eliminates net.Conn interface dispatch and slice-escape boxing on I/O.
type Conn interface {
	Read(b []byte) (n int, err error)
	Write(b []byte) (n int, err error)
	Close() error
	SetDeadline(t time.Time) error
	SetReadDeadline(t time.Time) error
	SetWriteDeadline(t time.Time) error
}

// Config configures optional buffers, timeouts, and zero-allocation callbacks
// on a Client. Zero values select embedded-friendly defaults.
type Config struct {
	// RxBuffer and TxBuffer optionally supply caller-managed packet buffers
	// (e.g. static .bss slices for larger payloads). When nil, Client uses its
	// inline 1024-byte buffers with zero heap allocations.
	RxBuffer []byte
	TxBuffer []byte

	// ReadTimeout bounds how long reading the remainder of an already-started
	// packet may take (defaults to 10s when zero).
	ReadTimeout time.Duration

	// WriteTimeout bounds individual packet writes when a call's context has
	// no deadline. Zero leaves write deadlines unset unless ctx has one.
	WriteTimeout time.Duration

	// PollTimeout sets the default idle read wait used by Poll when ctx has no
	// deadline.
	PollTimeout time.Duration

	// PingTimeout bounds how long Client waits for PINGRESP after sending
	// PINGREQ before closing the connection with ReasonKeepAliveTimeout (0x8D).
	// Defaults to the negotiated KeepAlive interval when zero.
	PingTimeout time.Duration

	// DisableAutoKeepAlive disables automatic PINGREQ transmission inside Poll
	// when no packet has been sent for the KeepAlive interval.
	DisableAutoKeepAlive bool

	// OnMessage is invoked synchronously during Poll for every accepted
	// incoming PUBLISH with a zero-copy Message view into the receive buffer.
	OnMessage MessageHandler

	// OnDisconnect is invoked when a server-sent DISCONNECT packet is received.
	OnDisconnect func(pkt *Disconnect)

	// OnAuth handles enhanced authentication challenges (AUTH 0x18).
	OnAuth AuthHandler

	// RandFn optionally overrides Packet Identifier generation. When nil, a
	// fast collision-free sequential 1..65535 counter is used.
	RandFn func() uint32
}

type topicAliasSlot struct {
	valid  bool
	length uint16
	buf    [maxRxTopicAliasLen]byte
}

type subSlot struct {
	active     bool
	filter     string
	qos        QoS
	noLocal    bool
	handler    MessageHandler
	hasEventCh bool
	eventChID  uint16
	eventCh    chan Event
}

type inFlightSlot struct {
	packetID uint16
	qos      QoS
	pubrel   bool
}

type pendingWaiter struct {
	inUse      bool
	packetID   uint16
	expectType PacketType
	done       bool
	err        error
	reasonCode ReasonCode
	codesCount uint8
	codes      [maxTopicsPerSubscribe]ReasonCode
	ch         chan struct{}
}

// Client is an MQTT 5.0 (and 3.1.1 CONNECT-compatible) client parameterized
// over concrete connection and persistence types.
//
// Lock order (outer -> inner): readMu -> writeMu -> stateMu.
// stateMu is a leaf lock and is never held across I/O or user callbacks.
type Client[ConnT Conn, StoreT Storage] struct {
	conn    ConnT
	storage StoreT

	readMu  sync.Mutex
	writeMu sync.Mutex
	stateMu sync.Mutex

	initialized          bool
	connected            bool
	sessionPresent       bool
	disableAutoKeepAlive bool

	readTimeout  time.Duration
	writeTimeout time.Duration
	pollTimeout  time.Duration
	pingTimeout  time.Duration

	hasReadDeadline  bool
	hasWriteDeadline bool

	keepAliveInterval    time.Duration
	lastTxNano           int64
	lastRxNano           int64
	pingSentNano         int64
	pingPending          bool
	connectSessionExpiry uint32

	clientReceiveMaximum uint16
	serverReceiveMaximum uint16
	sendQuota            uint16
	receiveQuota         uint16

	clientMaxPacketSize  uint32
	serverMaxPacketSize  uint32
	clientTopicAliasMax  uint16
	serverTopicAliasMax  uint16
	serverMaxQoS         QoS
	retainAvailable      bool
	wildcardSubAvailable bool
	subIDAvailable       bool
	sharedSubAvailable   bool

	txAliasMask  uint64
	nextPacketID uint16
	rngFn        func() uint32
	authMethod   string

	onMessage    MessageHandler
	onDisconnect func(pkt *Disconnect)
	onAuth       AuthHandler

	assignedClientIDLen uint8
	assignedClientIDBuf [maxAssignedClientID]byte

	// Receive buffer and zero-allocation RX decode scratch (guarded by readMu).
	rxBuf            []byte
	rxReadPos        int
	rxDataLen        int
	defaultRx        [defaultBufferSize]byte
	rxMsg            Message
	rxConnack        Connack
	rxAck            Ack
	rxSuback         Suback
	rxDisconnect     Disconnect
	rxAuth           Auth
	rxUserProps      [maxRxUserProperties]UserPropertyView
	rxSubIDs         [maxRxSubscriptionIDs]uint32
	rxReasonCodes    [maxTopicsPerSubscribe]ReasonCode
	rxAliases        [maxRxTopicAliases]topicAliasSlot
	dispatchHandlers [maxSubscriptions]MessageHandler
	dispatchChans    [maxSubscriptions]chan Event

	// Transmit buffer and zero-allocation TX encode scratch (guarded by writeMu).
	txBuf         []byte
	defaultTx     [defaultBufferSize]byte
	ackBuf        [5]byte
	pingBuf       [2]byte
	discBuf       [4]byte
	txConnect     Connect
	txPub         Publish
	txSub         Subscribe
	txUnsub       Unsubscribe
	txDisc        Disconnect
	txAuth        Auth
	txSingleTopic [1]Topic
	txSingleUnsub [1]string

	// Session & synchronization tables (guarded by stateMu).
	inboundQoS2          [maxInlineInFlight]uint16
	inboundQoS2Count     int
	outboundInFlight     [maxInlineInFlight]inFlightSlot
	outboundCount        int
	subs                 [maxSubscriptions]subSlot
	eventChans           [maxEventChannels]EventChannel
	activeEventChanCount int
	evChanSeq            uint16
	waiters              [maxPendingWaiters]pendingWaiter
	quotaCh              chan struct{}
}

// NewClient constructs a Client using NoopStorage and default configuration.
func NewClient[ConnT Conn](conn ConnT) *Client[ConnT, NoopStorage] {
	c := &Client[ConnT, NoopStorage]{}
	c.Init(conn, NoopStorage{}, Config{})
	return c
}

// NewClientWithConfig constructs a Client using NoopStorage and cfg.
func NewClientWithConfig[ConnT Conn](conn ConnT, cfg Config) *Client[ConnT, NoopStorage] {
	c := &Client[ConnT, NoopStorage]{}
	c.Init(conn, NoopStorage{}, cfg)
	return c
}

// NewClientWithStorage constructs a Client with concrete connection and storage
// implementations.
func NewClientWithStorage[ConnT Conn, StoreT Storage](conn ConnT, store StoreT, cfg Config) *Client[ConnT, StoreT] {
	c := &Client[ConnT, StoreT]{}
	c.Init(conn, store, cfg)
	return c
}

// Init initializes c in place (allowing Client to reside in static .bss memory).
func (c *Client[ConnT, StoreT]) Init(conn ConnT, store StoreT, cfg Config) {
	c.conn = conn
	c.storage = store
	if len(cfg.RxBuffer) > 0 {
		c.rxBuf = cfg.RxBuffer
	} else {
		c.rxBuf = c.defaultRx[:]
	}
	if len(cfg.TxBuffer) > 0 {
		c.txBuf = cfg.TxBuffer
	} else {
		c.txBuf = c.defaultTx[:]
	}
	if cfg.ReadTimeout > 0 {
		c.readTimeout = cfg.ReadTimeout
	} else {
		c.readTimeout = defaultFrameReadTimeout
	}
	c.writeTimeout = cfg.WriteTimeout
	c.pollTimeout = cfg.PollTimeout
	c.pingTimeout = cfg.PingTimeout
	c.disableAutoKeepAlive = cfg.DisableAutoKeepAlive
	c.onMessage = cfg.OnMessage
	c.onDisconnect = cfg.OnDisconnect
	c.onAuth = cfg.OnAuth
	c.rngFn = cfg.RandFn
	c.pingBuf[0] = byte(PacketPingreq) << 4
	c.pingBuf[1] = 0
	if c.evChanSeq == 0 {
		c.evChanSeq = 1
	}
	if c.quotaCh == nil {
		c.quotaCh = make(chan struct{}, 1)
	}
	for i := 0; i < len(c.waiters); i++ {
		if c.waiters[i].ch == nil {
			c.waiters[i].ch = make(chan struct{}, 1)
		}
	}
	c.initialized = true
}

func (c *Client[ConnT, StoreT]) ensureInitLocked() {
	if c.initialized {
		return
	}
	if len(c.rxBuf) == 0 {
		c.rxBuf = c.defaultRx[:]
	}
	if len(c.txBuf) == 0 {
		c.txBuf = c.defaultTx[:]
	}
	if c.readTimeout <= 0 {
		c.readTimeout = defaultFrameReadTimeout
	}
	c.pingBuf[0] = byte(PacketPingreq) << 4
	c.pingBuf[1] = 0
	if c.evChanSeq == 0 {
		c.evChanSeq = 1
	}
	if c.quotaCh == nil {
		c.quotaCh = make(chan struct{}, 1)
	}
	for i := 0; i < len(c.waiters); i++ {
		if c.waiters[i].ch == nil {
			c.waiters[i].ch = make(chan struct{}, 1)
		}
	}
	c.initialized = true
}

// SetConn replaces the underlying concrete connection prior to reconnecting,
// reusing all buffers, channels, and session state with zero allocations.
func (c *Client[ConnT, StoreT]) SetConn(conn ConnT) error {
	c.readMu.Lock()
	c.writeMu.Lock()
	c.stateMu.Lock()
	if c.connected {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		c.readMu.Unlock()
		return ErrAlreadyConnected
	}
	c.conn = conn
	c.rxReadPos = 0
	c.rxDataLen = 0
	c.hasReadDeadline = false
	c.hasWriteDeadline = false
	c.stateMu.Unlock()
	c.writeMu.Unlock()
	c.readMu.Unlock()
	return nil
}

// Conn returns the underlying concrete connection.
func (c *Client[ConnT, StoreT]) Conn() ConnT {
	return c.conn
}

// Storage returns the underlying concrete storage implementation.
func (c *Client[ConnT, StoreT]) Storage() StoreT {
	return c.storage
}

// SetRngFn sets the optional Packet Identifier generator function.
func (c *Client[ConnT, StoreT]) SetRngFn(fn func() uint32) {
	c.stateMu.Lock()
	c.rngFn = fn
	c.stateMu.Unlock()
}

// SetOnMessage sets the zero-allocation callback invoked on incoming PUBLISH packets.
func (c *Client[ConnT, StoreT]) SetOnMessage(fn MessageHandler) {
	c.stateMu.Lock()
	c.onMessage = fn
	c.stateMu.Unlock()
}

// IsConnected reports whether the client currently has an active MQTT session.
func (c *Client[ConnT, StoreT]) IsConnected() bool {
	c.stateMu.Lock()
	ok := c.connected
	c.stateMu.Unlock()
	return ok
}

// SessionPresent reports the Session Present flag from the most recent CONNACK.
func (c *Client[ConnT, StoreT]) SessionPresent() bool {
	c.stateMu.Lock()
	sp := c.sessionPresent
	c.stateMu.Unlock()
	return sp
}

// KeepAliveInterval returns the effective Keep-Alive duration negotiated with
// the server (honoring Server Keep Alive per [MQTT-3.1.2-21]).
func (c *Client[ConnT, StoreT]) KeepAliveInterval() time.Duration {
	c.stateMu.Lock()
	d := c.keepAliveInterval
	c.stateMu.Unlock()
	return d
}

// AssignedClientIDBytes returns the Server-assigned Client Identifier from
// CONNACK without allocating.
func (c *Client[ConnT, StoreT]) AssignedClientIDBytes() []byte {
	c.stateMu.Lock()
	n := c.assignedClientIDLen
	c.stateMu.Unlock()
	return c.assignedClientIDBuf[:n]
}

// CreateEventChannel registers a buffered value-based EventChannel. Prefer
// Config.OnMessage or Topic.Handler on strict zero-allocation hot paths.
func (c *Client[ConnT, StoreT]) CreateEventChannel(bufSize int) (EventChannel, error) {
	if bufSize <= 0 {
		bufSize = 1
	}
	c.stateMu.Lock()
	c.ensureInitLocked()
	slot := -1
	for i := 0; i < len(c.eventChans); i++ {
		if c.eventChans[i].id == 0 {
			slot = i
			break
		}
	}
	if slot < 0 {
		c.stateMu.Unlock()
		return EventChannel{}, ErrEventChannelsFull
	}

	ch := make(chan Event, bufSize)
	done := make(chan struct{}, 1)
	id := c.evChanSeq
	c.evChanSeq++
	if c.evChanSeq == 0 {
		c.evChanSeq = 1
	}
	ev := EventChannel{
		C:       ch,
		Done:    done,
		id:      id,
		channel: ch,
		done:    done,
	}
	c.eventChans[slot] = ev
	c.activeEventChanCount++
	c.stateMu.Unlock()
	return ev, nil
}

// CloseEventChannel unregisters and closes an EventChannel.
func (c *Client[ConnT, StoreT]) CloseEventChannel(ch EventChannel) {
	if ch.id == 0 {
		return
	}
	c.stateMu.Lock()
	c.closeEventChannelByIDLocked(ch.id)
	c.stateMu.Unlock()
}

func (c *Client[ConnT, StoreT]) closeEventChannelByIDLocked(id uint16) {
	for i := 0; i < len(c.eventChans); i++ {
		if c.eventChans[i].id == id {
			ev := c.eventChans[i]
			c.eventChans[i] = EventChannel{}
			if c.activeEventChanCount > 0 {
				c.activeEventChanCount--
			}
			close(ev.channel)
			select {
			case ev.done <- struct{}{}:
			default:
			}
			close(ev.done)
			break
		}
	}
	for i := 0; i < len(c.subs); i++ {
		if c.subs[i].active && c.subs[i].hasEventCh && c.subs[i].eventChID == id {
			evCh := c.subs[i].eventCh
			c.subs[i].hasEventCh = false
			c.subs[i].eventChID = 0
			c.subs[i].eventCh = nil
			// Topic-bound channels were moved out of c.eventChans when subscribed.
			if evCh != nil {
				close(evCh)
			}
		}
	}
}

func (c *Client[ConnT, StoreT]) broadcastEvent(ev Event) {
	c.stateMu.Lock()
	if c.activeEventChanCount == 0 {
		c.stateMu.Unlock()
		return
	}
	for i := 0; i < len(c.eventChans); i++ {
		if c.eventChans[i].id != 0 {
			select {
			case c.eventChans[i].channel <- ev:
			default:
			}
		}
	}
	c.stateMu.Unlock()
}

// Connect performs the MQTT CONNECT / (AUTH*) / CONNACK handshake and replays
// any persisted QoS 1/2 outbound transactions when CleanStart is false and the
// server reports SessionPresent == true.
func (c *Client[ConnT, StoreT]) Connect(ctx context.Context, pkt *Connect) error {
	if pkt == nil {
		return ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	c.readMu.Lock()
	c.writeMu.Lock()
	c.stateMu.Lock()
	c.ensureInitLocked()
	if c.connected {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		c.readMu.Unlock()
		return ErrAlreadyConnected
	}
	onAuth := c.onAuth
	c.stateMu.Unlock()

	c.rxReadPos = 0
	c.rxDataLen = 0
	for i := 0; i < len(c.rxAliases); i++ {
		c.rxAliases[i].valid = false
		c.rxAliases[i].length = 0
	}

	c.txConnect = *pkt
	if c.txConnect.TopicAliasMaximum > maxRxTopicAliases {
		c.txConnect.TopicAliasMaximum = maxRxTopicAliases
	}

	dl := c.deadlineFromCtx(ctx, c.writeTimeout)
	if err := c.setWriteDeadlineLocked(dl); err != nil {
		c.writeMu.Unlock()
		c.readMu.Unlock()
		return err
	}

	n, err := c.txConnect.EncodeTo(c.txBuf)
	if err != nil {
		c.writeMu.Unlock()
		c.readMu.Unlock()
		return err
	}
	if err := c.writeAllLocked(c.txBuf[:n]); err != nil {
		c.writeMu.Unlock()
		c.readMu.Unlock()
		return err
	}

	readDL := c.deadlineFromCtx(ctx, c.readTimeout)
	for {
		hdr, body, _, err := c.readNextPacketLocked(readDL, false)
		if err != nil {
			_ = c.conn.Close()
			c.writeMu.Unlock()
			c.readMu.Unlock()
			return err
		}

		switch hdr.Type {
		case PacketAuth:
			if len(c.txConnect.AuthenticationMethod) == 0 {
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return ErrProtocolError
			}
			if err := decodeAuthBody(body, &c.rxAuth, c.rxUserProps[:]); err != nil {
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return err
			}
			if !bytesEqualString(c.rxAuth.RxAuthMethod, c.txConnect.AuthenticationMethod) {
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return ErrProtocolError
			}
			if c.rxAuth.ReasonCode != ReasonContinueAuthentication {
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return ErrProtocolError
			}
			if onAuth == nil {
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return ReasonBadAuthenticationMethod
			}
			respData, err := onAuth(&c.rxAuth)
			if err != nil {
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return err
			}
			c.txAuth = Auth{
				ReasonCode:           ReasonContinueAuthentication,
				AuthenticationMethod: c.txConnect.AuthenticationMethod,
				AuthenticationData:   respData,
			}
			an, err := c.txAuth.EncodeTo(c.txBuf)
			if err != nil {
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return err
			}
			if err := c.writeAllLocked(c.txBuf[:an]); err != nil {
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return err
			}
			continue

		case PacketConnack:
			if err := decodeConnackBody(body, &c.rxConnack, c.rxUserProps[:]); err != nil {
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return err
			}
			if c.rxConnack.ReasonCode.IsError() {
				// [MQTT-3.2.2-7]: Server closes connection after CONNACK >= 0x80.
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return c.rxConnack.ReasonCode.asError()
			}
			if len(c.txConnect.AuthenticationMethod) > 0 && len(c.rxConnack.AuthenticationMethod) > 0 &&
				!bytesEqualString(c.rxConnack.AuthenticationMethod, c.txConnect.AuthenticationMethod) {
				_ = c.conn.Close()
				c.writeMu.Unlock()
				c.readMu.Unlock()
				return ErrProtocolError
			}
		default:
			_ = c.conn.Close()
			c.writeMu.Unlock()
			c.readMu.Unlock()
			return ErrUnexpectedPacketTypeReceived
		}
		break
	}

	// Apply negotiated session parameters under stateMu.
	now := time.Now().UnixNano()
	clean := c.txConnect.CleanStart || c.txConnect.CleanSession
	sessionPresent := c.rxConnack.SessionPresent && !clean

	c.stateMu.Lock()
	c.serverReceiveMaximum = c.rxConnack.ReceiveMaximum
	if c.txConnect.ReceiveMaximum > 0 {
		c.clientReceiveMaximum = c.txConnect.ReceiveMaximum
	} else {
		c.clientReceiveMaximum = defaultReceiveMaximum
	}
	c.sendQuota = c.serverReceiveMaximum
	c.receiveQuota = c.clientReceiveMaximum
	c.clientMaxPacketSize = c.txConnect.MaximumPacketSize
	c.serverMaxPacketSize = c.rxConnack.MaximumPacketSize
	c.clientTopicAliasMax = c.txConnect.TopicAliasMaximum
	c.serverTopicAliasMax = c.rxConnack.TopicAliasMaximum
	c.serverMaxQoS = c.rxConnack.MaximumQoS
	c.retainAvailable = c.rxConnack.RetainAvailable
	c.wildcardSubAvailable = c.rxConnack.WildcardSubscriptionsAvailable
	c.subIDAvailable = c.rxConnack.SubscriptionIdentifiersAvailable
	c.sharedSubAvailable = c.rxConnack.SharedSubscriptionsAvailable
	c.sessionPresent = sessionPresent
	c.connectSessionExpiry = c.txConnect.SessionExpiryInterval
	c.authMethod = c.txConnect.AuthenticationMethod
	c.txAliasMask = 0

	if len(c.rxConnack.AssignedClientID) > 0 {
		nCopy := copy(c.assignedClientIDBuf[:], c.rxConnack.AssignedClientID)
		c.assignedClientIDLen = uint8(nCopy)
	} else {
		c.assignedClientIDLen = 0
	}

	if c.rxConnack.HasServerKeepAlive {
		c.keepAliveInterval = time.Duration(c.rxConnack.ServerKeepAlive) * time.Second
	} else {
		c.keepAliveInterval = time.Duration(c.txConnect.KeepAlive) * time.Second
	}

	c.lastTxNano = now
	c.lastRxNano = now
	c.pingPending = false
	c.pingSentNano = 0

	if !sessionPresent {
		c.clearInlineInFlightLocked()
		c.clearSubscriptionsLocked()
		if err := c.storage.Reset(); err != nil {
			c.stateMu.Unlock()
			_ = c.conn.Close()
			c.writeMu.Unlock()
			c.readMu.Unlock()
			return err
		}
	} else {
		// Rebuild inline outbound tracking table from persistent storage.
		c.outboundCount = 0
		outN := c.storage.OutboundCount()
		for i := 0; i < outN && c.outboundCount < len(c.outboundInFlight); i++ {
			pid, kind, qos, _, ok := c.storage.OutboundAt(i)
			if ok {
				c.outboundInFlight[c.outboundCount] = inFlightSlot{
					packetID: pid,
					qos:      qos,
					pubrel:   kind == RecordOutboundPubrel,
				}
				c.outboundCount++
			}
		}
	}
	c.connected = true
	c.stateMu.Unlock()

	// [MQTT-4.4.0-1]: When reconnecting with CleanStart == 0 and SessionPresent == 1,
	// re-send unacknowledged QoS 1/2 PUBLISH packets (with DUP=1) and PUBREL packets
	// in their original order.
	if sessionPresent {
		if err := c.replaySessionLocked(); err != nil {
			c.stateMu.Lock()
			c.markDisconnectedLocked(err)
			c.stateMu.Unlock()
			_ = c.conn.Close()
			c.writeMu.Unlock()
			c.readMu.Unlock()
			return err
		}
	}

	reason := c.rxConnack.ReasonCode
	c.writeMu.Unlock()
	c.readMu.Unlock()

	c.broadcastEvent(Event{
		PacketType:     PacketConnack,
		ReasonCode:     reason,
		SessionPresent: sessionPresent,
	})
	return nil
}

func (c *Client[ConnT, StoreT]) replaySessionLocked() error {
	count := c.storage.OutboundCount()
	for i := 0; i < count; i++ {
		pid, kind, _, wire, ok := c.storage.OutboundAt(i)
		if !ok {
			continue
		}
		switch kind {
		case RecordOutboundPublish:
			if len(wire) == 0 || len(wire) > len(c.txBuf) {
				return ErrBufferTooSmall
			}
			copy(c.txBuf[:len(wire)], wire)
			// [MQTT-3.3.1-1]: Set DUP flag on re-transmission.
			c.txBuf[0] |= 0x08
			if err := c.writeAllLocked(c.txBuf[:len(wire)]); err != nil {
				return err
			}
			c.stateMu.Lock()
			if c.sendQuota > 0 {
				c.sendQuota--
			}
			c.lastTxNano = time.Now().UnixNano()
			c.stateMu.Unlock()
		case RecordOutboundPubrel:
			an, err := encodeAckCompact(c.ackBuf[:], PacketPubrel, pid, ReasonSuccess)
			if err != nil {
				return err
			}
			if err := c.writeAllLocked(c.ackBuf[:an]); err != nil {
				return err
			}
			c.stateMu.Lock()
			c.lastTxNano = time.Now().UnixNano()
			c.stateMu.Unlock()
		}
	}
	return nil
}

// Disconnect sends a normal DISCONNECT packet (or ReasonDisconnectWithWillMessage
// when publishWill is true) and closes the underlying connection.
func (c *Client[ConnT, StoreT]) Disconnect(ctx context.Context, publishWill bool) error {
	rc := ReasonNormalDisconnection
	if publishWill {
		rc = ReasonDisconnectWithWillMessage
	}
	return c.DisconnectWith(ctx, Disconnect{ReasonCode: rc})
}

// DisconnectWithSessionExpiry sends DISCONNECT with an updated Session Expiry
// Interval and closes the connection.
func (c *Client[ConnT, StoreT]) DisconnectWithSessionExpiry(ctx context.Context, publishWill bool, sessionExpiry uint32) error {
	rc := ReasonNormalDisconnection
	if publishWill {
		rc = ReasonDisconnectWithWillMessage
	}
	return c.DisconnectWith(ctx, Disconnect{
		ReasonCode:            rc,
		SessionExpiryInterval: sessionExpiry,
		HasSessionExpiry:      sessionExpiry > 0,
	})
}

// DisconnectWith sends pkt and closes the connection per [MQTT-3.14.4-1..2].
func (c *Client[ConnT, StoreT]) DisconnectWith(ctx context.Context, pkt Disconnect) error {
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		return ErrNotConnected
	}
	// [MQTT-3.14.2-2]: Protocol Error to set non-zero Session Expiry Interval in
	// DISCONNECT when Session Expiry Interval in CONNECT was 0.
	if pkt.HasSessionExpiry && pkt.SessionExpiryInterval > 0 && c.connectSessionExpiry == 0 {
		c.stateMu.Unlock()
		return ErrProtocolError
	}
	c.stateMu.Unlock()

	c.writeMu.Lock()
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ErrNotConnected
	}
	c.markDisconnectedLocked(ErrNotConnected)
	c.stateMu.Unlock()

	c.txDisc = pkt
	n, encErr := c.txDisc.EncodeTo(c.txBuf)
	var writeErr error
	if encErr == nil {
		dl := c.deadlineFromCtx(ctx, c.writeTimeout)
		writeErr = c.setWriteDeadlineLocked(dl)
		if writeErr == nil {
			writeErr = c.writeAllLocked(c.txBuf[:n])
		}
	}
	closeErr := c.conn.Close()
	c.writeMu.Unlock()

	c.broadcastEvent(Event{
		PacketType: PacketDisconnect,
		ReasonCode: pkt.ReasonCode,
	})

	if encErr != nil {
		return encErr
	}
	if writeErr != nil {
		return writeErr
	}
	return closeErr
}

// PublishBytes sends a PUBLISH packet constructed from topic, payload, qos, and
// retain without heap allocations, returning the assigned PacketID (0 for QoS 0).
func (c *Client[ConnT, StoreT]) PublishBytes(ctx context.Context, topic string, payload []byte, qos QoS, retain bool) (uint16, error) {
	return c.Publish(ctx, Publish{
		Topic:   topic,
		Payload: payload,
		QoS:     qos,
		Retain:  retain,
	})
}

// Publish sends pub to the server (persisting QoS 1/2 packets in Storage and
// enforcing the server's Receive Maximum send quota). Poll completes any
// remaining QoS 1/2 acknowledgments asynchronously.
func (c *Client[ConnT, StoreT]) Publish(ctx context.Context, pub Publish) (uint16, error) {
	return c.publishInternal(ctx, pub, false)
}

// PublishWait sends pub and blocks until PUBACK (QoS 1) or PUBCOMP / error
// PUBREC (QoS 2) is processed by Poll on another goroutine.
func (c *Client[ConnT, StoreT]) PublishWait(ctx context.Context, pub Publish) (ReasonCode, error) {
	if pub.QoS == QoS0 {
		_, err := c.publishInternal(ctx, pub, false)
		return ReasonSuccess, err
	}
	pid, waiterIdx, err := c.publishWithWaiter(ctx, pub)
	if err != nil {
		return ReasonUnspecifiedError, err
	}
	_ = pid
	rc, _, _, err := c.waitPending(ctx, waiterIdx)
	if err != nil {
		return rc, err
	}
	if rc.IsError() {
		return rc, rc.asError()
	}
	return rc, nil
}

func (c *Client[ConnT, StoreT]) publishInternal(ctx context.Context, pub Publish, _ bool) (uint16, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	// [MQTT-3.3.4-6]: Client MUST NOT send Subscription Identifier in PUBLISH.
	if pub.SubscriptionIdentifier != 0 {
		return 0, ErrProtocolError
	}
	if pub.QoS > QoS2 {
		return 0, ErrMalformedPacket
	}

	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		return 0, ErrNotConnected
	}
	if pub.QoS > c.serverMaxQoS {
		c.stateMu.Unlock()
		return 0, ErrQoSNotSupported
	}
	if pub.Retain && !c.retainAvailable {
		c.stateMu.Unlock()
		return 0, ErrRetainNotSupported
	}
	if pub.TopicAlias > 0 {
		if pub.TopicAlias > c.serverTopicAliasMax {
			c.stateMu.Unlock()
			return 0, ErrTopicAliasInvalid
		}
		if len(pub.Topic) == 0 && !c.isTxAliasEstablishedLocked(pub.TopicAlias) {
			c.stateMu.Unlock()
			return 0, ErrProtocolError
		}
	}
	c.stateMu.Unlock()

	if pub.QoS > QoS0 {
		if err := c.acquireSendQuota(ctx); err != nil {
			return 0, err
		}
	}

	c.writeMu.Lock()
	c.stateMu.Lock()
	if !c.connected {
		if pub.QoS > QoS0 {
			c.releaseSendQuotaLocked()
		}
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return 0, ErrNotConnected
	}

	var pid uint16
	if pub.QoS > QoS0 {
		if pub.PacketID != 0 {
			if c.isPacketIDInUseLocked(pub.PacketID) {
				c.releaseSendQuotaLocked()
				c.stateMu.Unlock()
				c.writeMu.Unlock()
				return 0, ReasonPacketIdentifierInUse
			}
			pid = pub.PacketID
		} else {
			var err error
			pid, err = c.nextPacketIDLocked()
			if err != nil {
				c.releaseSendQuotaLocked()
				c.stateMu.Unlock()
				c.writeMu.Unlock()
				return 0, err
			}
		}
	}
	maxPkt := c.serverMaxPacketSize
	c.stateMu.Unlock()

	c.txPub = pub
	c.txPub.PacketID = pid

	hdrN, totalN, err := c.txPub.EncodeHeaderTo(c.txBuf)
	if err != nil {
		if pub.QoS > QoS0 {
			c.stateMu.Lock()
			c.releaseSendQuotaLocked()
			c.stateMu.Unlock()
		}
		c.writeMu.Unlock()
		return 0, err
	}
	if maxPkt > 0 && uint32(totalN) > maxPkt {
		if pub.QoS > QoS0 {
			c.stateMu.Lock()
			c.releaseSendQuotaLocked()
			c.stateMu.Unlock()
		}
		c.writeMu.Unlock()
		return 0, ErrPacketTooLarge
	}

	dl := c.deadlineFromCtx(ctx, c.writeTimeout)
	if err := c.setWriteDeadlineLocked(dl); err != nil {
		if pub.QoS > QoS0 {
			c.stateMu.Lock()
			c.releaseSendQuotaLocked()
			c.stateMu.Unlock()
		}
		c.writeMu.Unlock()
		return 0, err
	}

	if pub.QoS > QoS0 {
		if totalN > len(c.txBuf) {
			c.stateMu.Lock()
			c.releaseSendQuotaLocked()
			c.stateMu.Unlock()
			c.writeMu.Unlock()
			return 0, ErrBufferTooSmall
		}
		copy(c.txBuf[hdrN:totalN], c.txPub.Payload)

		c.stateMu.Lock()
		if err := c.storage.PutPublish(pid, pub.QoS, c.txBuf[:totalN]); err != nil {
			c.releaseSendQuotaLocked()
			c.stateMu.Unlock()
			c.writeMu.Unlock()
			return 0, err
		}
		c.addOutboundInFlightLocked(pid, pub.QoS)
		c.stateMu.Unlock()

		if err := c.writeAllLocked(c.txBuf[:totalN]); err != nil {
			c.writeMu.Unlock()
			return pid, err
		}
	} else {
		if totalN <= len(c.txBuf) {
			copy(c.txBuf[hdrN:totalN], c.txPub.Payload)
			if err := c.writeAllLocked(c.txBuf[:totalN]); err != nil {
				c.writeMu.Unlock()
				return 0, err
			}
		} else {
			// Stream header + large QoS 0 payload directly without copying payload.
			if err := c.writeAllLocked(c.txBuf[:hdrN]); err != nil {
				c.writeMu.Unlock()
				return 0, err
			}
			if err := c.writeAllLocked(c.txPub.Payload); err != nil {
				c.writeMu.Unlock()
				return 0, err
			}
		}
	}

	now := time.Now().UnixNano()
	c.stateMu.Lock()
	c.lastTxNano = now
	if pub.TopicAlias > 0 && len(pub.Topic) > 0 {
		c.markTxAliasEstablishedLocked(pub.TopicAlias)
	}
	c.stateMu.Unlock()

	c.writeMu.Unlock()
	return pid, nil
}

func (c *Client[ConnT, StoreT]) publishWithWaiter(ctx context.Context, pub Publish) (uint16, int, error) {
	if err := ctx.Err(); err != nil {
		return 0, -1, err
	}
	if pub.SubscriptionIdentifier != 0 {
		return 0, -1, ErrProtocolError
	}
	if pub.QoS == QoS0 || pub.QoS > QoS2 {
		return 0, -1, ErrInvalidArgument
	}

	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		return 0, -1, ErrNotConnected
	}
	if pub.QoS > c.serverMaxQoS {
		c.stateMu.Unlock()
		return 0, -1, ErrQoSNotSupported
	}
	if pub.Retain && !c.retainAvailable {
		c.stateMu.Unlock()
		return 0, -1, ErrRetainNotSupported
	}
	if pub.TopicAlias > 0 {
		if pub.TopicAlias > c.serverTopicAliasMax {
			c.stateMu.Unlock()
			return 0, -1, ErrTopicAliasInvalid
		}
		if len(pub.Topic) == 0 && !c.isTxAliasEstablishedLocked(pub.TopicAlias) {
			c.stateMu.Unlock()
			return 0, -1, ErrProtocolError
		}
	}
	c.stateMu.Unlock()

	if err := c.acquireSendQuota(ctx); err != nil {
		return 0, -1, err
	}

	c.writeMu.Lock()
	c.stateMu.Lock()
	if !c.connected {
		c.releaseSendQuotaLocked()
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return 0, -1, ErrNotConnected
	}

	var pid uint16
	if pub.PacketID != 0 {
		if c.isPacketIDInUseLocked(pub.PacketID) {
			c.releaseSendQuotaLocked()
			c.stateMu.Unlock()
			c.writeMu.Unlock()
			return 0, -1, ReasonPacketIdentifierInUse
		}
		pid = pub.PacketID
	} else {
		var err error
		pid, err = c.nextPacketIDLocked()
		if err != nil {
			c.releaseSendQuotaLocked()
			c.stateMu.Unlock()
			c.writeMu.Unlock()
			return 0, -1, err
		}
	}

	expect := PacketPuback
	if pub.QoS == QoS2 {
		expect = PacketPubcomp
	}
	waiterIdx, err := c.allocWaiterLocked(pid, expect)
	if err != nil {
		c.releaseSendQuotaLocked()
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return 0, -1, err
	}
	maxPkt := c.serverMaxPacketSize
	c.stateMu.Unlock()

	c.txPub = pub
	c.txPub.PacketID = pid
	hdrN, totalN, err := c.txPub.EncodeHeaderTo(c.txBuf)
	if err != nil || totalN > len(c.txBuf) || (maxPkt > 0 && uint32(totalN) > maxPkt) {
		if err == nil {
			if maxPkt > 0 && uint32(totalN) > maxPkt {
				err = ErrPacketTooLarge
			} else {
				err = ErrBufferTooSmall
			}
		}
		c.stateMu.Lock()
		c.freeWaiterLocked(waiterIdx)
		c.releaseSendQuotaLocked()
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return 0, -1, err
	}
	copy(c.txBuf[hdrN:totalN], c.txPub.Payload)

	dl := c.deadlineFromCtx(ctx, c.writeTimeout)
	if err := c.setWriteDeadlineLocked(dl); err != nil {
		c.stateMu.Lock()
		c.freeWaiterLocked(waiterIdx)
		c.releaseSendQuotaLocked()
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return 0, -1, err
	}

	c.stateMu.Lock()
	if err := c.storage.PutPublish(pid, pub.QoS, c.txBuf[:totalN]); err != nil {
		c.freeWaiterLocked(waiterIdx)
		c.releaseSendQuotaLocked()
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return 0, -1, err
	}
	c.addOutboundInFlightLocked(pid, pub.QoS)
	c.stateMu.Unlock()

	if err := c.writeAllLocked(c.txBuf[:totalN]); err != nil {
		c.stateMu.Lock()
		c.freeWaiterLocked(waiterIdx)
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return pid, -1, err
	}

	now := time.Now().UnixNano()
	c.stateMu.Lock()
	c.lastTxNano = now
	if pub.TopicAlias > 0 && len(pub.Topic) > 0 {
		c.markTxAliasEstablishedLocked(pub.TopicAlias)
	}
	c.stateMu.Unlock()
	c.writeMu.Unlock()
	return pid, waiterIdx, nil
}

// SubscribeTopic subscribes to a single topic filter with a zero-copy
// MessageHandler and zero slice allocations, returning the granted QoS / ReasonCode.
func (c *Client[ConnT, StoreT]) SubscribeTopic(ctx context.Context, filter string, qos QoS, handler MessageHandler) (ReasonCode, error) {
	if err := ctx.Err(); err != nil {
		return ReasonUnspecifiedError, err
	}
	t := Topic{
		FilterStr: filter,
		QoSLevel:  qos,
		Handler:   handler,
	}
	if err := c.validateSubscribeTopic(t); err != nil {
		return ReasonUnspecifiedError, err
	}

	c.writeMu.Lock()
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ReasonUnspecifiedError, ErrNotConnected
	}
	pid, err := c.nextPacketIDLocked()
	if err != nil {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ReasonUnspecifiedError, err
	}
	waiterIdx, err := c.allocWaiterLocked(pid, PacketSuback)
	if err != nil {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ReasonUnspecifiedError, err
	}
	maxPkt := c.serverMaxPacketSize
	c.stateMu.Unlock()

	c.txSingleTopic[0] = t
	c.txSub = Subscribe{
		PacketID: pid,
		Topics:   c.txSingleTopic[:],
	}
	n, err := c.txSub.EncodeTo(c.txBuf)
	if err == nil && maxPkt > 0 && uint32(n) > maxPkt {
		err = ErrPacketTooLarge
	}
	if err == nil {
		dl := c.deadlineFromCtx(ctx, c.writeTimeout)
		err = c.setWriteDeadlineLocked(dl)
	}
	if err == nil {
		err = c.writeAllLocked(c.txBuf[:n])
	}
	if err != nil {
		c.stateMu.Lock()
		c.freeWaiterLocked(waiterIdx)
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ReasonUnspecifiedError, err
	}
	c.stateMu.Lock()
	c.lastTxNano = time.Now().UnixNano()
	c.stateMu.Unlock()
	c.writeMu.Unlock()

	_, codes, cnt, err := c.waitPending(ctx, waiterIdx)
	if err != nil {
		return ReasonUnspecifiedError, err
	}
	if cnt != 1 {
		return ReasonProtocolError, ErrProtocolError
	}
	rc := codes[0]
	if rc.IsError() {
		return rc, rc.asError()
	}

	c.stateMu.Lock()
	err = c.upsertSubscriptionLocked(t, QoS(rc))
	c.stateMu.Unlock()
	if err != nil {
		return rc, err
	}
	return rc, nil
}

// Subscribe sends SUBSCRIBE for topics and waits for SUBACK (processed by Poll).
func (c *Client[ConnT, StoreT]) Subscribe(ctx context.Context, topics []Topic) error {
	_, err := c.SubscribeWithOptions(ctx, topics, SubscribeOptions{}, nil)
	return err
}

// SubscribeWithOptions sends SUBSCRIBE with optional MQTT 5.0 properties and
// writes the server's per-topic ReasonCodes into reasonCodesDst (when large enough).
func (c *Client[ConnT, StoreT]) SubscribeWithOptions(ctx context.Context, topics []Topic, opts SubscribeOptions, reasonCodesDst []ReasonCode) ([]ReasonCode, error) {
	if len(topics) == 0 || len(topics) > maxTopicsPerSubscribe {
		return nil, ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		return nil, ErrNotConnected
	}
	if opts.SubscriptionIdentifier > 0 && !c.subIDAvailable {
		c.stateMu.Unlock()
		return nil, ErrSubscriptionIDNotSupported
	}
	wildcardOK := c.wildcardSubAvailable
	sharedOK := c.sharedSubAvailable
	c.stateMu.Unlock()

	for i := 0; i < len(topics); i++ {
		hasWildcard, isShared, ok := ValidateTopicFilter(topics[i].FilterStr)
		if !ok {
			return nil, ErrMalformedPacket
		}
		if hasWildcard && !wildcardOK {
			return nil, ErrWildcardNotSupported
		}
		if isShared && !sharedOK {
			return nil, ErrSharedSubNotSupported
		}
		if _, err := topics[i].optionsByte(); err != nil {
			return nil, err
		}
	}

	c.writeMu.Lock()
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return nil, ErrNotConnected
	}
	pid, err := c.nextPacketIDLocked()
	if err != nil {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return nil, err
	}
	waiterIdx, err := c.allocWaiterLocked(pid, PacketSuback)
	if err != nil {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return nil, err
	}
	maxPkt := c.serverMaxPacketSize
	for i := 0; i < len(topics); i++ {
		if topics[i].Channel.id != 0 {
			c.detachGeneralEventChannelLocked(topics[i].Channel.id)
		}
	}
	c.stateMu.Unlock()

	c.txSub = Subscribe{
		PacketID:               pid,
		SubscriptionIdentifier: opts.SubscriptionIdentifier,
		UserProperties:         opts.UserProperties,
		Topics:                 topics,
	}
	n, err := c.txSub.EncodeTo(c.txBuf)
	if err == nil && maxPkt > 0 && uint32(n) > maxPkt {
		err = ErrPacketTooLarge
	}
	if err == nil {
		dl := c.deadlineFromCtx(ctx, c.writeTimeout)
		err = c.setWriteDeadlineLocked(dl)
	}
	if err == nil {
		err = c.writeAllLocked(c.txBuf[:n])
	}
	if err != nil {
		c.stateMu.Lock()
		c.freeWaiterLocked(waiterIdx)
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return nil, err
	}
	c.stateMu.Lock()
	c.lastTxNano = time.Now().UnixNano()
	c.stateMu.Unlock()
	c.writeMu.Unlock()

	_, codes, cnt, err := c.waitPending(ctx, waiterIdx)
	if err != nil {
		return nil, err
	}
	var outCodes []ReasonCode
	if len(reasonCodesDst) >= cnt {
		for i := 0; i < cnt; i++ {
			reasonCodesDst[i] = codes[i]
		}
		outCodes = reasonCodesDst[:cnt]
	}
	if cnt != len(topics) {
		return outCodes, ErrProtocolError
	}

	var firstErr error
	c.stateMu.Lock()
	for i := 0; i < len(topics); i++ {
		if codes[i].IsError() {
			if firstErr == nil {
				firstErr = codes[i].asError()
			}
			continue
		}
		if uerr := c.upsertSubscriptionLocked(topics[i], QoS(codes[i])); uerr != nil && firstErr == nil {
			firstErr = uerr
		}
	}
	c.stateMu.Unlock()
	return outCodes, firstErr
}

// UnsubscribeTopic unsubscribes a single topic filter with zero slice allocations.
func (c *Client[ConnT, StoreT]) UnsubscribeTopic(ctx context.Context, filter string) (ReasonCode, error) {
	if _, _, ok := ValidateTopicFilter(filter); !ok {
		return ReasonUnspecifiedError, ErrMalformedPacket
	}
	if err := ctx.Err(); err != nil {
		return ReasonUnspecifiedError, err
	}

	c.writeMu.Lock()
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ReasonUnspecifiedError, ErrNotConnected
	}
	pid, err := c.nextPacketIDLocked()
	if err != nil {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ReasonUnspecifiedError, err
	}
	waiterIdx, err := c.allocWaiterLocked(pid, PacketUnsuback)
	if err != nil {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ReasonUnspecifiedError, err
	}
	maxPkt := c.serverMaxPacketSize
	c.stateMu.Unlock()

	c.txSingleUnsub[0] = filter
	c.txUnsub = Unsubscribe{
		PacketID: pid,
		Topics:   c.txSingleUnsub[:],
	}
	n, err := c.txUnsub.EncodeTo(c.txBuf)
	if err == nil && maxPkt > 0 && uint32(n) > maxPkt {
		err = ErrPacketTooLarge
	}
	if err == nil {
		dl := c.deadlineFromCtx(ctx, c.writeTimeout)
		err = c.setWriteDeadlineLocked(dl)
	}
	if err == nil {
		err = c.writeAllLocked(c.txBuf[:n])
	}
	if err != nil {
		c.stateMu.Lock()
		c.freeWaiterLocked(waiterIdx)
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ReasonUnspecifiedError, err
	}
	c.stateMu.Lock()
	c.lastTxNano = time.Now().UnixNano()
	c.stateMu.Unlock()
	c.writeMu.Unlock()

	_, codes, cnt, err := c.waitPending(ctx, waiterIdx)
	if err != nil {
		return ReasonUnspecifiedError, err
	}
	if cnt != 1 {
		return ReasonProtocolError, ErrProtocolError
	}
	c.stateMu.Lock()
	c.removeSubscriptionLocked(filter)
	c.stateMu.Unlock()

	rc := codes[0]
	if rc.IsError() {
		return rc, rc.asError()
	}
	return rc, nil
}

// Unsubscribe sends UNSUBSCRIBE for topics and waits for UNSUBACK.
func (c *Client[ConnT, StoreT]) Unsubscribe(ctx context.Context, topics []string) error {
	if len(topics) == 0 || len(topics) > maxTopicsPerSubscribe {
		return ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	for i := 0; i < len(topics); i++ {
		if _, _, ok := ValidateTopicFilter(topics[i]); !ok {
			return ErrMalformedPacket
		}
	}

	c.writeMu.Lock()
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ErrNotConnected
	}
	pid, err := c.nextPacketIDLocked()
	if err != nil {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return err
	}
	waiterIdx, err := c.allocWaiterLocked(pid, PacketUnsuback)
	if err != nil {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return err
	}
	maxPkt := c.serverMaxPacketSize
	c.stateMu.Unlock()

	c.txUnsub = Unsubscribe{
		PacketID: pid,
		Topics:   topics,
	}
	n, err := c.txUnsub.EncodeTo(c.txBuf)
	if err == nil && maxPkt > 0 && uint32(n) > maxPkt {
		err = ErrPacketTooLarge
	}
	if err == nil {
		dl := c.deadlineFromCtx(ctx, c.writeTimeout)
		err = c.setWriteDeadlineLocked(dl)
	}
	if err == nil {
		err = c.writeAllLocked(c.txBuf[:n])
	}
	if err != nil {
		c.stateMu.Lock()
		c.freeWaiterLocked(waiterIdx)
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return err
	}
	c.stateMu.Lock()
	c.lastTxNano = time.Now().UnixNano()
	c.stateMu.Unlock()
	c.writeMu.Unlock()

	_, codes, cnt, err := c.waitPending(ctx, waiterIdx)
	if err != nil {
		return err
	}
	if cnt != len(topics) {
		return ErrProtocolError
	}

	var firstErr error
	c.stateMu.Lock()
	for i := 0; i < len(topics); i++ {
		c.removeSubscriptionLocked(topics[i])
		if codes[i].IsError() && firstErr == nil {
			firstErr = codes[i].asError()
		}
	}
	c.stateMu.Unlock()
	return firstErr
}

// Ping sends a PINGREQ packet with zero heap allocations. Poll processes the
// corresponding PINGRESP and enforces keep-alive timeouts.
func (c *Client[ConnT, StoreT]) Ping(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		return ErrNotConnected
	}
	ka := c.keepAliveInterval
	c.stateMu.Unlock()

	c.writeMu.Lock()
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ErrNotConnected
	}
	c.stateMu.Unlock()

	wto := c.writeTimeout
	if wto == 0 && ka > 0 {
		wto = ka + ka/2
	}
	dl := c.deadlineFromCtx(ctx, wto)
	if err := c.setWriteDeadlineLocked(dl); err != nil {
		c.writeMu.Unlock()
		return err
	}
	if err := c.writeAllLocked(c.pingBuf[:]); err != nil {
		c.writeMu.Unlock()
		return err
	}

	now := time.Now().UnixNano()
	c.stateMu.Lock()
	c.lastTxNano = now
	if !c.pingPending {
		c.pingPending = true
		c.pingSentNano = now
	}
	c.stateMu.Unlock()
	c.writeMu.Unlock()
	return nil
}

// KeepAlive sends PINGREQ using context.Background(), matching tinygo-mqtt's
// KeepAlive helper without allocating a timer context.
func (c *Client[ConnT, StoreT]) KeepAlive() error {
	return c.Ping(context.Background())
}

// Auth sends an MQTT 5.0 AUTH packet (for example to initiate re-authentication
// with ReasonReAuthenticate per [MQTT-4.12.1-1]).
func (c *Client[ConnT, StoreT]) Auth(ctx context.Context, pkt Auth) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	c.writeMu.Lock()
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ErrNotConnected
	}
	if len(c.authMethod) == 0 {
		c.stateMu.Unlock()
		c.writeMu.Unlock()
		return ErrProtocolError
	}
	method := c.authMethod
	maxPkt := c.serverMaxPacketSize
	c.stateMu.Unlock()

	c.txAuth = pkt
	if len(c.txAuth.AuthenticationMethod) == 0 {
		c.txAuth.AuthenticationMethod = method
	} else if c.txAuth.AuthenticationMethod != method {
		c.writeMu.Unlock()
		return ErrProtocolError
	}

	n, err := c.txAuth.EncodeTo(c.txBuf)
	if err == nil && maxPkt > 0 && uint32(n) > maxPkt {
		err = ErrPacketTooLarge
	}
	if err == nil {
		dl := c.deadlineFromCtx(ctx, c.writeTimeout)
		err = c.setWriteDeadlineLocked(dl)
	}
	if err == nil {
		err = c.writeAllLocked(c.txBuf[:n])
	}
	if err == nil {
		c.stateMu.Lock()
		c.lastTxNano = time.Now().UnixNano()
		c.stateMu.Unlock()
	}
	c.writeMu.Unlock()
	return err
}

// Reauthenticate initiates MQTT 5.0 re-authentication (AUTH 0x19).
func (c *Client[ConnT, StoreT]) Reauthenticate(ctx context.Context, authData []byte) error {
	return c.Auth(ctx, Auth{
		ReasonCode:         ReasonReAuthenticate,
		AuthenticationData: authData,
	})
}

// PollTimeout polls for and processes at most one incoming MQTT control packet,
// waiting up to timeout for data when none is buffered. Passing a positive
// timeout avoids allocating a context.WithTimeout on embedded hot loops.
func (c *Client[ConnT, StoreT]) PollTimeout(timeout time.Duration) error {
	var dl time.Time
	if timeout > 0 {
		dl = time.Now().Add(timeout)
	}
	return c.pollWithDeadline(dl)
}

// Poll polls for and processes at most one incoming MQTT control packet using
// ctx's deadline (or Config.PollTimeout when ctx has no deadline).
func (c *Client[ConnT, StoreT]) Poll(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	dl := c.deadlineFromCtx(ctx, c.pollTimeout)
	return c.pollWithDeadline(dl)
}

func (c *Client[ConnT, StoreT]) pollWithDeadline(deadline time.Time) error {
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		return ErrNotConnected
	}
	ka := c.keepAliveInterval
	pingPending := c.pingPending
	pingSent := c.pingSentNano
	lastTx := c.lastTxNano
	pingTO := c.pingTimeout
	autoKA := !c.disableAutoKeepAlive
	c.stateMu.Unlock()

	if ka > 0 {
		now := time.Now().UnixNano()
		if pingTO <= 0 {
			pingTO = ka
		}
		if pingPending && now-pingSent > int64(pingTO) {
			c.abortConnection(ReasonKeepAliveTimeout, false)
			return ReasonKeepAliveTimeout
		}
		if !pingPending && autoKA && now-lastTx >= int64(ka) {
			if err := c.Ping(context.Background()); err != nil {
				return err
			}
		}
	}

	c.readMu.Lock()
	c.stateMu.Lock()
	if !c.connected {
		c.stateMu.Unlock()
		c.readMu.Unlock()
		return ErrNotConnected
	}
	c.stateMu.Unlock()

	hdr, body, hasPacket, err := c.readNextPacketLocked(deadline, true)
	if err != nil {
		reason := protocolReasonFromError(err)
		if reason != ReasonSuccess {
			c.readMu.Unlock()
			c.abortConnection(reason, true)
			return reason.asError()
		}
		c.readMu.Unlock()
		c.abortConnection(ReasonUnspecifiedError, false)
		return err
	}
	if !hasPacket {
		c.readMu.Unlock()
		return nil
	}

	err = c.handlePacketLocked(hdr, body)
	c.readMu.Unlock()
	return err
}

func (c *Client[ConnT, StoreT]) handlePacketLocked(hdr FixedHeader, body []byte) error {
	switch hdr.Type {
	case PacketPublish:
		return c.handlePublishLocked(hdr.Flags, body)

	case PacketPuback:
		if err := decodeAckBody(PacketPuback, body, &c.rxAck, c.rxUserProps[:]); err != nil {
			return c.failProtocolFromReadLocked(err)
		}
		pid := c.rxAck.PacketID
		rc := c.rxAck.ReasonCode
		c.stateMu.Lock()
		existed := c.deleteOutboundInFlightLocked(pid)
		if sErr := c.storage.DeleteOutbound(pid); sErr == nil {
			existed = true
		}
		if existed {
			c.releaseSendQuotaLocked()
		}
		c.completeWaiterAckLocked(PacketPuback, pid, rc)
		c.stateMu.Unlock()

		c.broadcastEvent(Event{
			PacketType: PacketPuback,
			PacketID:   pid,
			ReasonCode: rc,
		})
		return nil

	case PacketPubrec:
		if err := decodeAckBody(PacketPubrec, body, &c.rxAck, c.rxUserProps[:]); err != nil {
			return c.failProtocolFromReadLocked(err)
		}
		pid := c.rxAck.PacketID
		rc := c.rxAck.ReasonCode

		if rc.IsError() {
			// [MQTT-4.3.3-4] & [MQTT-4.9.0-2]: PUBREC >= 0x80 terminates the QoS 2
			// flow without PUBREL and restores send quota.
			c.stateMu.Lock()
			existed := c.deleteOutboundInFlightLocked(pid)
			if sErr := c.storage.DeleteOutbound(pid); sErr == nil {
				existed = true
			}
			if existed {
				c.releaseSendQuotaLocked()
			}
			c.completeWaiterAckLocked(PacketPubcomp, pid, rc)
			c.stateMu.Unlock()
		} else {
			c.stateMu.Lock()
			known := c.markOutboundPubrelLocked(pid)
			sErr := c.storage.MarkPubrel(pid)
			if sErr == nil && known {
				// Valid in-flight QoS 2 transaction.
			} else if sErr == nil && !known {
				// Storage accepted it (e.g. NoopStorage returns nil; rely on inline table).
			} else if sErr == ErrNoEntry {
				known = false
			} else if sErr != nil {
				c.stateMu.Unlock()
				return sErr
			}
			c.stateMu.Unlock()

			pubrelReason := ReasonSuccess
			if !known {
				pubrelReason = ReasonPacketIdentifierNotFound
			}
			if err := c.sendAckPacket(PacketPubrel, pid, pubrelReason); err != nil {
				return err
			}
		}

		c.broadcastEvent(Event{
			PacketType: PacketPubrec,
			PacketID:   pid,
			ReasonCode: rc,
		})
		return nil

	case PacketPubrel:
		if err := decodeAckBody(PacketPubrel, body, &c.rxAck, c.rxUserProps[:]); err != nil {
			return c.failProtocolFromReadLocked(err)
		}
		pid := c.rxAck.PacketID
		rc := c.rxAck.ReasonCode

		c.stateMu.Lock()
		foundInline := c.deleteInboundQoS2Locked(pid)
		foundStore := c.storage.DeleteInboundQoS2(pid)
		compReason := ReasonSuccess
		if foundInline || foundStore {
			if c.receiveQuota < c.clientReceiveMaximum {
				c.receiveQuota++
			}
		} else {
			// [MQTT-4.3.3-13]: Respond with 0x92 when PacketID is unknown.
			compReason = ReasonPacketIdentifierNotFound
		}
		c.stateMu.Unlock()

		if err := c.sendAckPacket(PacketPubcomp, pid, compReason); err != nil {
			return err
		}
		c.broadcastEvent(Event{
			PacketType: PacketPubrel,
			PacketID:   pid,
			ReasonCode: rc,
		})
		return nil

	case PacketPubcomp:
		if err := decodeAckBody(PacketPubcomp, body, &c.rxAck, c.rxUserProps[:]); err != nil {
			return c.failProtocolFromReadLocked(err)
		}
		pid := c.rxAck.PacketID
		rc := c.rxAck.ReasonCode

		c.stateMu.Lock()
		existed := c.deleteOutboundInFlightLocked(pid)
		if sErr := c.storage.DeleteOutbound(pid); sErr == nil {
			existed = true
		}
		if existed {
			c.releaseSendQuotaLocked()
		}
		c.completeWaiterAckLocked(PacketPubcomp, pid, rc)
		c.stateMu.Unlock()

		c.broadcastEvent(Event{
			PacketType: PacketPubcomp,
			PacketID:   pid,
			ReasonCode: rc,
		})
		return nil

	case PacketSuback:
		if err := decodeSubackBody(false, body, &c.rxSuback, c.rxReasonCodes[:], c.rxUserProps[:]); err != nil {
			return c.failProtocolFromReadLocked(err)
		}
		c.stateMu.Lock()
		c.completeWaiterCodesLocked(PacketSuback, c.rxSuback.PacketID, c.rxSuback.ReasonCodes)
		c.stateMu.Unlock()

		c.broadcastEvent(Event{
			PacketType: PacketSuback,
			PacketID:   c.rxSuback.PacketID,
		})
		return nil

	case PacketUnsuback:
		if err := decodeSubackBody(true, body, &c.rxSuback, c.rxReasonCodes[:], c.rxUserProps[:]); err != nil {
			return c.failProtocolFromReadLocked(err)
		}
		c.stateMu.Lock()
		c.completeWaiterCodesLocked(PacketUnsuback, c.rxSuback.PacketID, c.rxSuback.ReasonCodes)
		c.stateMu.Unlock()

		c.broadcastEvent(Event{
			PacketType: PacketUnsuback,
			PacketID:   c.rxSuback.PacketID,
		})
		return nil

	case PacketPingresp:
		if len(body) != 0 {
			return c.failWithDisconnectFromReadLocked(ReasonMalformedPacket)
		}
		c.stateMu.Lock()
		c.pingPending = false
		c.lastRxNano = time.Now().UnixNano()
		c.stateMu.Unlock()

		c.broadcastEvent(Event{PacketType: PacketPingresp})
		return nil

	case PacketDisconnect:
		if err := decodeDisconnectBody(body, &c.rxDisconnect, c.rxUserProps[:]); err != nil {
			return c.failProtocolFromReadLocked(err)
		}
		rc := c.rxDisconnect.ReasonCode
		rcErr := rc.asError()
		c.stateMu.Lock()
		onDisc := c.onDisconnect
		c.markDisconnectedLocked(rcErr)
		c.stateMu.Unlock()
		_ = c.conn.Close()

		if onDisc != nil {
			onDisc(&c.rxDisconnect)
		}
		c.broadcastEvent(Event{
			PacketType: PacketDisconnect,
			ReasonCode: rc,
		})
		return rcErr

	case PacketAuth:
		if err := decodeAuthBody(body, &c.rxAuth, c.rxUserProps[:]); err != nil {
			return c.failProtocolFromReadLocked(err)
		}
		c.stateMu.Lock()
		method := c.authMethod
		onAuth := c.onAuth
		c.stateMu.Unlock()

		if len(method) == 0 || !bytesEqualString(c.rxAuth.RxAuthMethod, method) {
			return c.failWithDisconnectFromReadLocked(ReasonProtocolError)
		}
		if c.rxAuth.ReasonCode == ReasonContinueAuthentication {
			if onAuth == nil {
				return c.failWithDisconnectFromReadLocked(ReasonBadAuthenticationMethod)
			}
			respData, err := onAuth(&c.rxAuth)
			if err != nil {
				return c.failWithDisconnectFromReadLocked(ReasonNotAuthorized)
			}
			if err := c.Auth(context.Background(), Auth{
				ReasonCode:           ReasonContinueAuthentication,
				AuthenticationMethod: method,
				AuthenticationData:   respData,
			}); err != nil {
				return err
			}
		}
		c.broadcastEvent(Event{
			PacketType: PacketAuth,
			ReasonCode: c.rxAuth.ReasonCode,
		})
		return nil

	default:
		// CONNECT, second CONNACK, SUBSCRIBE, UNSUBSCRIBE, PINGREQ from Server -> Protocol Error.
		return c.failWithDisconnectFromReadLocked(ReasonProtocolError)
	}
}

func (c *Client[ConnT, StoreT]) handlePublishLocked(flags byte, body []byte) error {
	if err := decodePublishBody(flags, body, &c.rxMsg, c.rxSubIDs[:], c.rxUserProps[:]); err != nil {
		return c.failProtocolFromReadLocked(err)
	}

	// Resolve Server-to-Client Topic Alias [MQTT-3.3.2.3.4].
	if c.rxMsg.TopicAlias > 0 {
		c.stateMu.Lock()
		aliasMax := c.clientTopicAliasMax
		c.stateMu.Unlock()

		if c.rxMsg.TopicAlias > aliasMax {
			return c.failWithDisconnectFromReadLocked(ReasonTopicAliasInvalid)
		}
		slot := int(c.rxMsg.TopicAlias - 1)
		if len(c.rxMsg.TopicBytes) > 0 {
			if len(c.rxMsg.TopicBytes) > maxRxTopicAliasLen {
				return c.failWithDisconnectFromReadLocked(ReasonTopicAliasInvalid)
			}
			n := copy(c.rxAliases[slot].buf[:], c.rxMsg.TopicBytes)
			c.rxAliases[slot].length = uint16(n)
			c.rxAliases[slot].valid = true
		} else {
			if !c.rxAliases[slot].valid {
				return c.failWithDisconnectFromReadLocked(ReasonProtocolError)
			}
			c.rxMsg.TopicBytes = c.rxAliases[slot].buf[:c.rxAliases[slot].length]
		}
	}

	switch c.rxMsg.QoS {
	case QoS0:
		c.deliverMessageLocked(&c.rxMsg)
		return nil

	case QoS1:
		c.stateMu.Lock()
		if c.receiveQuota == 0 {
			c.stateMu.Unlock()
			return c.failWithDisconnectFromReadLocked(ReasonReceiveMaximumExceeded)
		}
		c.receiveQuota--
		c.stateMu.Unlock()

		c.deliverMessageLocked(&c.rxMsg)
		err := c.sendAckPacket(PacketPuback, c.rxMsg.PacketID, ReasonSuccess)

		c.stateMu.Lock()
		if c.receiveQuota < c.clientReceiveMaximum {
			c.receiveQuota++
		}
		c.stateMu.Unlock()
		return err

	case QoS2:
		pid := c.rxMsg.PacketID
		c.stateMu.Lock()
		alreadyTracked := c.hasInboundQoS2Locked(pid) || c.storage.HasInboundQoS2(pid)
		if !alreadyTracked {
			if c.receiveQuota == 0 {
				c.stateMu.Unlock()
				return c.failWithDisconnectFromReadLocked(ReasonReceiveMaximumExceeded)
			}
			if !c.addInboundQoS2Locked(pid) {
				c.stateMu.Unlock()
				// [MQTT-4.3.3-9]: Reject with PUBREC >= 0x80 when inbound table is full.
				return c.sendAckPacket(PacketPubrec, pid, ReasonQuotaExceeded)
			}
			if err := c.storage.PutInboundQoS2(pid); err != nil {
				c.deleteInboundQoS2Locked(pid)
				c.stateMu.Unlock()
				return c.sendAckPacket(PacketPubrec, pid, ReasonQuotaExceeded)
			}
			c.receiveQuota--
		}
		c.stateMu.Unlock()

		// [MQTT-4.3.3-10]: Deliver onward to application at most once.
		if !alreadyTracked {
			c.deliverMessageLocked(&c.rxMsg)
		}
		return c.sendAckPacket(PacketPubrec, pid, ReasonSuccess)

	default:
		return c.failWithDisconnectFromReadLocked(ReasonMalformedPacket)
	}
}

func (c *Client[ConnT, StoreT]) deliverMessageLocked(msg *Message) {
	c.stateMu.Lock()
	onMsg := c.onMessage
	hCount := 0
	chCount := 0
	evBroadcastCount := c.activeEventChanCount
	for i := 0; i < len(c.subs); i++ {
		if !c.subs[i].active {
			continue
		}
		if !MatchTopicBytes(msg.TopicBytes, c.subs[i].filter) {
			continue
		}
		if c.subs[i].handler != nil && hCount < len(c.dispatchHandlers) {
			c.dispatchHandlers[hCount] = c.subs[i].handler
			hCount++
		}
		if c.subs[i].hasEventCh && c.subs[i].eventCh != nil && chCount < len(c.dispatchChans) {
			c.dispatchChans[chCount] = c.subs[i].eventCh
			chCount++
		}
	}
	c.stateMu.Unlock()

	for i := 0; i < hCount; i++ {
		fn := c.dispatchHandlers[i]
		c.dispatchHandlers[i] = nil
		fn(msg)
	}
	if onMsg != nil {
		onMsg(msg)
	}

	if chCount == 0 && evBroadcastCount == 0 {
		return
	}

	// Compatibility path: copy into owned Event only when an EventChannel is active.
	payloadCopy := make([]byte, len(msg.Payload))
	copy(payloadCopy, msg.Payload)
	ev := Event{
		PacketType: PacketPublish,
		PacketID:   msg.PacketID,
		Publish: Publish{
			Topic:                 string(msg.TopicBytes),
			Payload:               payloadCopy,
			QoS:                   msg.QoS,
			Retain:                msg.Retain,
			Duplicate:             msg.Duplicate,
			PacketID:              msg.PacketID,
			PayloadFormatUTF8:     msg.PayloadFormatUTF8,
			HasPayloadFormat:      msg.HasPayloadFormat,
			MessageExpiryInterval: msg.MessageExpiryInterval,
			HasMessageExpiry:      msg.HasMessageExpiry,
			TopicAlias:            msg.TopicAlias,
		},
	}

	if chCount > 0 {
		for i := 0; i < chCount; i++ {
			ch := c.dispatchChans[i]
			c.dispatchChans[i] = nil
			select {
			case ch <- ev:
			default:
			}
		}
		return
	}
	c.broadcastEvent(ev)
}

func (c *Client[ConnT, StoreT]) sendAckPacket(pktType PacketType, packetID uint16, reason ReasonCode) error {
	c.writeMu.Lock()
	n, err := encodeAckCompact(c.ackBuf[:], pktType, packetID, reason)
	if err == nil {
		dl := c.deadlineFromCtx(context.Background(), c.writeTimeout)
		err = c.setWriteDeadlineLocked(dl)
	}
	if err == nil {
		err = c.writeAllLocked(c.ackBuf[:n])
	}
	if err == nil {
		c.stateMu.Lock()
		c.lastTxNano = time.Now().UnixNano()
		c.stateMu.Unlock()
	}
	c.writeMu.Unlock()
	return err
}

func (c *Client[ConnT, StoreT]) failProtocolFromReadLocked(err error) error {
	rc := protocolReasonFromError(err)
	if rc == ReasonSuccess {
		rc = ReasonMalformedPacket
	}
	return c.failWithDisconnectFromReadLocked(rc)
}

// failWithDisconnectFromReadLocked sends a compact DISCONNECT reason code and
// closes the connection. Caller holds readMu (and neither writeMu nor stateMu).
func (c *Client[ConnT, StoreT]) failWithDisconnectFromReadLocked(rc ReasonCode) error {
	rcErr := rc.asError()
	c.writeMu.Lock()
	c.stateMu.Lock()
	wasConnected := c.connected
	c.markDisconnectedLocked(rcErr)
	c.stateMu.Unlock()

	if wasConnected {
		c.discBuf[0] = byte(PacketDisconnect) << 4
		c.discBuf[1] = 1
		c.discBuf[2] = byte(rc)
		_ = c.setWriteDeadlineLocked(c.deadlineFromCtx(context.Background(), c.writeTimeout))
		_ = c.writeAllLocked(c.discBuf[:3])
	}
	_ = c.conn.Close()
	c.writeMu.Unlock()

	c.broadcastEvent(Event{
		PacketType: PacketDisconnect,
		ReasonCode: rc,
	})
	return rcErr
}

func (c *Client[ConnT, StoreT]) abortConnection(rc ReasonCode, sendDisc bool) {
	c.writeMu.Lock()
	c.stateMu.Lock()
	wasConnected := c.connected
	c.markDisconnectedLocked(rc.asError())
	c.stateMu.Unlock()

	if wasConnected && sendDisc {
		c.discBuf[0] = byte(PacketDisconnect) << 4
		c.discBuf[1] = 1
		c.discBuf[2] = byte(rc)
		_ = c.setWriteDeadlineLocked(c.deadlineFromCtx(context.Background(), c.writeTimeout))
		_ = c.writeAllLocked(c.discBuf[:3])
	}
	_ = c.conn.Close()
	c.writeMu.Unlock()

	if wasConnected {
		c.broadcastEvent(Event{
			PacketType: PacketDisconnect,
			ReasonCode: rc,
		})
	}
}

func protocolReasonFromError(err error) ReasonCode {
	if err == nil {
		return ReasonSuccess
	}
	if err == ErrMalformedPacket {
		return ReasonMalformedPacket
	}
	if err == ErrProtocolError {
		return ReasonProtocolError
	}
	if err == ReasonPayloadFormatInvalid {
		return ReasonPayloadFormatInvalid
	}
	if err == ReasonPacketTooLarge || err == ErrPacketTooLarge {
		return ReasonPacketTooLarge
	}
	if err == ReasonTopicAliasInvalid || err == ErrTopicAliasInvalid {
		return ReasonTopicAliasInvalid
	}
	return ReasonSuccess
}

// Buffered streaming reader (caller holds readMu).
func (c *Client[ConnT, StoreT]) tryParseBufferedPacketLocked() (FixedHeader, []byte, bool, error) {
	avail := c.rxDataLen - c.rxReadPos
	if avail < 2 {
		return FixedHeader{}, nil, false, nil
	}
	buf := c.rxBuf[c.rxReadPos:c.rxDataLen]

	// Parse variable-length Remaining Length without failing prematurely when <5
	// header bytes have arrived from TCP.
	var rem uint32
	var shift uint32
	varLen := 0
	for i := 0; i < 4; i++ {
		if 1+i >= len(buf) {
			return FixedHeader{}, nil, false, nil
		}
		b := buf[1+i]
		rem |= uint32(b&0x7F) << shift
		varLen++
		if (b & 0x80) == 0 {
			break
		}
		if i == 3 {
			return FixedHeader{}, nil, false, ErrMalformedPacket
		}
		shift += 7
	}

	hdr := FixedHeader{
		Type:      PacketType(buf[0] >> 4),
		Flags:     buf[0] & 0x0F,
		Remaining: rem,
	}
	if err := hdr.validateFlags(); err != nil {
		return FixedHeader{}, nil, false, err
	}

	hdrLen := 1 + varLen
	totalLen := uint64(hdrLen) + uint64(rem)

	c.stateMu.Lock()
	maxClientPkt := c.clientMaxPacketSize
	c.stateMu.Unlock()

	if maxClientPkt > 0 && totalLen > uint64(maxClientPkt) {
		return FixedHeader{}, nil, false, ReasonPacketTooLarge
	}
	if totalLen > uint64(len(c.rxBuf)) {
		return FixedHeader{}, nil, false, ReasonPacketTooLarge
	}

	if avail < int(totalLen) {
		if c.rxReadPos > 0 && len(c.rxBuf)-c.rxReadPos < int(totalLen) {
			n := copy(c.rxBuf, c.rxBuf[c.rxReadPos:c.rxDataLen])
			c.rxReadPos = 0
			c.rxDataLen = n
		}
		return FixedHeader{}, nil, false, nil
	}

	bodyStart := c.rxReadPos + hdrLen
	bodyEnd := bodyStart + int(rem)
	c.rxReadPos = bodyEnd
	if c.rxReadPos == c.rxDataLen {
		c.rxReadPos = 0
		c.rxDataLen = 0
	}
	return hdr, c.rxBuf[bodyStart:bodyEnd], true, nil
}

func (c *Client[ConnT, StoreT]) readNextPacketLocked(deadline time.Time, pollOnly bool) (FixedHeader, []byte, bool, error) {
	hdr, body, ok, err := c.tryParseBufferedPacketLocked()
	if err != nil || ok {
		return hdr, body, ok, err
	}

	for {
		if c.rxDataLen == len(c.rxBuf) && c.rxReadPos > 0 {
			n := copy(c.rxBuf, c.rxBuf[c.rxReadPos:c.rxDataLen])
			c.rxReadPos = 0
			c.rxDataLen = n
		}

		activeDL := deadline
		if c.rxDataLen > c.rxReadPos {
			// Mid-frame: ensure a short poll deadline does not abandon a
			// partially received packet and desynchronize the TCP stream.
			frameDL := time.Now().Add(c.readTimeout)
			if activeDL.IsZero() || activeDL.Before(frameDL) {
				activeDL = frameDL
			}
		}
		if err := c.setReadDeadlineLocked(activeDL); err != nil {
			return FixedHeader{}, nil, false, err
		}

		n, rerr := c.conn.Read(c.rxBuf[c.rxDataLen:])
		if n > 0 {
			c.rxDataLen += n
			now := time.Now().UnixNano()
			c.stateMu.Lock()
			c.lastRxNano = now
			c.pingPending = false
			c.stateMu.Unlock()

			hdr, body, ok, perr := c.tryParseBufferedPacketLocked()
			if perr != nil || ok {
				return hdr, body, ok, perr
			}
		}
		if rerr != nil {
			if pollOnly && c.rxDataLen == c.rxReadPos && isTimeoutError(rerr) {
				return FixedHeader{}, nil, false, nil
			}
			return FixedHeader{}, nil, false, rerr
		}
	}
}

func (c *Client[ConnT, StoreT]) writeAllLocked(b []byte) error {
	written := 0
	for written < len(b) {
		n, err := c.conn.Write(b[written:])
		if n > 0 {
			written += n
		}
		if err != nil {
			return err
		}
		if n == 0 {
			return ErrMalformedPacket
		}
	}
	return nil
}

func (c *Client[ConnT, StoreT]) setReadDeadlineLocked(dl time.Time) error {
	if dl.IsZero() {
		if !c.hasReadDeadline {
			return nil
		}
		c.hasReadDeadline = false
		return c.conn.SetReadDeadline(time.Time{})
	}
	c.hasReadDeadline = true
	return c.conn.SetReadDeadline(dl)
}

func (c *Client[ConnT, StoreT]) setWriteDeadlineLocked(dl time.Time) error {
	if dl.IsZero() {
		if !c.hasWriteDeadline {
			return nil
		}
		c.hasWriteDeadline = false
		return c.conn.SetWriteDeadline(time.Time{})
	}
	c.hasWriteDeadline = true
	return c.conn.SetWriteDeadline(dl)
}

func (c *Client[ConnT, StoreT]) deadlineFromCtx(ctx context.Context, fallback time.Duration) time.Time {
	if ctx != nil {
		if dl, ok := ctx.Deadline(); ok {
			return dl
		}
	}
	if fallback > 0 {
		return time.Now().Add(fallback)
	}
	return time.Time{}
}

type timeoutErr interface {
	Timeout() bool
}

func isTimeoutError(err error) bool {
	if err == nil {
		return false
	}
	if err == os.ErrDeadlineExceeded {
		return true
	}
	if te, ok := err.(timeoutErr); ok && te.Timeout() {
		return true
	}
	return errors.Is(err, os.ErrDeadlineExceeded)
}

// Quota, packet-ID, waiter, and subscription helpers (caller holds stateMu unless noted).

func (c *Client[ConnT, StoreT]) acquireSendQuota(ctx context.Context) error {
	for {
		c.stateMu.Lock()
		if !c.connected {
			qch := c.quotaCh
			c.stateMu.Unlock()
			if qch != nil {
				select {
				case qch <- struct{}{}:
				default:
				}
			}
			return ErrNotConnected
		}
		if c.sendQuota > 0 {
			c.sendQuota--
			c.stateMu.Unlock()
			return nil
		}
		qch := c.quotaCh
		c.stateMu.Unlock()

		done := ctx.Done()
		if done == nil {
			<-qch
		} else {
			select {
			case <-qch:
			case <-done:
				return ctx.Err()
			}
		}
	}
}

func (c *Client[ConnT, StoreT]) releaseSendQuotaLocked() {
	if c.sendQuota < c.serverReceiveMaximum {
		c.sendQuota++
	}
	if c.quotaCh != nil {
		select {
		case c.quotaCh <- struct{}{}:
		default:
		}
	}
}

func (c *Client[ConnT, StoreT]) markDisconnectedLocked(err error) {
	c.connected = false
	c.pingPending = false
	c.txAliasMask = 0
	if err == nil {
		err = ErrNotConnected
	}
	for i := 0; i < len(c.waiters); i++ {
		if c.waiters[i].inUse && !c.waiters[i].done {
			c.waiters[i].err = err
			c.waiters[i].done = true
			select {
			case c.waiters[i].ch <- struct{}{}:
			default:
			}
		}
	}
	if c.quotaCh != nil {
		select {
		case c.quotaCh <- struct{}{}:
		default:
		}
	}
}

func (c *Client[ConnT, StoreT]) isTxAliasEstablishedLocked(alias uint16) bool {
	if alias == 0 || alias > 64 {
		return false
	}
	return (c.txAliasMask & (uint64(1) << (alias - 1))) != 0
}

func (c *Client[ConnT, StoreT]) markTxAliasEstablishedLocked(alias uint16) {
	if alias >= 1 && alias <= 64 {
		c.txAliasMask |= uint64(1) << (alias - 1)
	}
}

func (c *Client[ConnT, StoreT]) clearInlineInFlightLocked() {
	for i := 0; i < c.inboundQoS2Count; i++ {
		c.inboundQoS2[i] = 0
	}
	c.inboundQoS2Count = 0
	for i := 0; i < c.outboundCount; i++ {
		c.outboundInFlight[i] = inFlightSlot{}
	}
	c.outboundCount = 0
}

func (c *Client[ConnT, StoreT]) hasInboundQoS2Locked(pid uint16) bool {
	for i := 0; i < c.inboundQoS2Count; i++ {
		if c.inboundQoS2[i] == pid {
			return true
		}
	}
	return false
}

func (c *Client[ConnT, StoreT]) addInboundQoS2Locked(pid uint16) bool {
	if c.hasInboundQoS2Locked(pid) {
		return true
	}
	if c.inboundQoS2Count >= len(c.inboundQoS2) {
		return false
	}
	c.inboundQoS2[c.inboundQoS2Count] = pid
	c.inboundQoS2Count++
	return true
}

func (c *Client[ConnT, StoreT]) deleteInboundQoS2Locked(pid uint16) bool {
	for i := 0; i < c.inboundQoS2Count; i++ {
		if c.inboundQoS2[i] == pid {
			last := c.inboundQoS2Count - 1
			c.inboundQoS2[i] = c.inboundQoS2[last]
			c.inboundQoS2[last] = 0
			c.inboundQoS2Count = last
			return true
		}
	}
	return false
}

func (c *Client[ConnT, StoreT]) addOutboundInFlightLocked(pid uint16, qos QoS) {
	for i := 0; i < c.outboundCount; i++ {
		if c.outboundInFlight[i].packetID == pid {
			c.outboundInFlight[i].qos = qos
			c.outboundInFlight[i].pubrel = false
			return
		}
	}
	if c.outboundCount < len(c.outboundInFlight) {
		c.outboundInFlight[c.outboundCount] = inFlightSlot{packetID: pid, qos: qos}
		c.outboundCount++
	}
}

func (c *Client[ConnT, StoreT]) markOutboundPubrelLocked(pid uint16) bool {
	for i := 0; i < c.outboundCount; i++ {
		if c.outboundInFlight[i].packetID == pid {
			c.outboundInFlight[i].pubrel = true
			return true
		}
	}
	return false
}

func (c *Client[ConnT, StoreT]) deleteOutboundInFlightLocked(pid uint16) bool {
	for i := 0; i < c.outboundCount; i++ {
		if c.outboundInFlight[i].packetID == pid {
			last := c.outboundCount - 1
			c.outboundInFlight[i] = c.outboundInFlight[last]
			c.outboundInFlight[last] = inFlightSlot{}
			c.outboundCount = last
			return true
		}
	}
	return false
}

func (c *Client[ConnT, StoreT]) isPacketIDInUseLocked(pid uint16) bool {
	if pid == 0 {
		return true
	}
	for i := 0; i < len(c.waiters); i++ {
		if c.waiters[i].inUse && c.waiters[i].packetID == pid {
			return true
		}
	}
	for i := 0; i < c.outboundCount; i++ {
		if c.outboundInFlight[i].packetID == pid {
			return true
		}
	}
	if c.storage.HasPacketID(pid) {
		return true
	}
	return false
}

func (c *Client[ConnT, StoreT]) nextPacketIDLocked() (uint16, error) {
	if c.rngFn != nil {
		for attempt := 0; attempt < 1024; attempt++ {
			cand := uint16(c.rngFn())
			if cand != 0 && !c.isPacketIDInUseLocked(cand) {
				return cand, nil
			}
		}
	}
	for i := 0; i < 65535; i++ {
		c.nextPacketID++
		if c.nextPacketID == 0 {
			c.nextPacketID = 1
		}
		if !c.isPacketIDInUseLocked(c.nextPacketID) {
			return c.nextPacketID, nil
		}
	}
	return 0, ErrNoPacketIDAvailable
}

func (c *Client[ConnT, StoreT]) allocWaiterLocked(pid uint16, expect PacketType) (int, error) {
	c.ensureInitLocked()
	for i := 0; i < len(c.waiters); i++ {
		if !c.waiters[i].inUse {
			select {
			case <-c.waiters[i].ch:
			default:
			}
			c.waiters[i].inUse = true
			c.waiters[i].packetID = pid
			c.waiters[i].expectType = expect
			c.waiters[i].done = false
			c.waiters[i].err = nil
			c.waiters[i].reasonCode = ReasonSuccess
			c.waiters[i].codesCount = 0
			return i, nil
		}
	}
	return -1, ErrNoWaiterSlot
}

func (c *Client[ConnT, StoreT]) freeWaiterLocked(idx int) {
	if idx >= 0 && idx < len(c.waiters) {
		c.waiters[idx].inUse = false
		c.waiters[idx].done = false
		c.waiters[idx].err = nil
	}
}

func (c *Client[ConnT, StoreT]) completeWaiterAckLocked(pktType PacketType, pid uint16, rc ReasonCode) {
	for i := 0; i < len(c.waiters); i++ {
		if c.waiters[i].inUse && !c.waiters[i].done && c.waiters[i].packetID == pid && c.waiters[i].expectType == pktType {
			c.waiters[i].reasonCode = rc
			c.waiters[i].done = true
			select {
			case c.waiters[i].ch <- struct{}{}:
			default:
			}
			return
		}
	}
}

func (c *Client[ConnT, StoreT]) completeWaiterCodesLocked(pktType PacketType, pid uint16, codes []ReasonCode) {
	for i := 0; i < len(c.waiters); i++ {
		if c.waiters[i].inUse && !c.waiters[i].done && c.waiters[i].packetID == pid && c.waiters[i].expectType == pktType {
			n := copy(c.waiters[i].codes[:], codes)
			c.waiters[i].codesCount = uint8(n)
			c.waiters[i].done = true
			select {
			case c.waiters[i].ch <- struct{}{}:
			default:
			}
			return
		}
	}
}

func (c *Client[ConnT, StoreT]) waitPending(ctx context.Context, idx int) (ReasonCode, [maxTopicsPerSubscribe]ReasonCode, int, error) {
	var zeroCodes [maxTopicsPerSubscribe]ReasonCode
	c.stateMu.Lock()
	ch := c.waiters[idx].ch
	alreadyDone := c.waiters[idx].done
	c.stateMu.Unlock()

	if !alreadyDone {
		done := ctx.Done()
		if done == nil {
			<-ch
		} else {
			select {
			case <-ch:
			case <-done:
				c.stateMu.Lock()
				c.freeWaiterLocked(idx)
				c.stateMu.Unlock()
				return ReasonUnspecifiedError, zeroCodes, 0, ctx.Err()
			}
		}
	}

	c.stateMu.Lock()
	err := c.waiters[idx].err
	rc := c.waiters[idx].reasonCode
	cnt := int(c.waiters[idx].codesCount)
	codes := c.waiters[idx].codes
	c.freeWaiterLocked(idx)
	c.stateMu.Unlock()
	if err != nil {
		return rc, zeroCodes, 0, err
	}
	return rc, codes, cnt, nil
}

func (c *Client[ConnT, StoreT]) validateSubscribeTopic(t Topic) error {
	hasWildcard, isShared, ok := ValidateTopicFilter(t.FilterStr)
	if !ok {
		return ErrMalformedPacket
	}
	if _, err := t.optionsByte(); err != nil {
		return err
	}
	c.stateMu.Lock()
	wOK := c.wildcardSubAvailable
	sOK := c.sharedSubAvailable
	c.stateMu.Unlock()
	if hasWildcard && !wOK {
		return ErrWildcardNotSupported
	}
	if isShared && !sOK {
		return ErrSharedSubNotSupported
	}
	return nil
}

func (c *Client[ConnT, StoreT]) clearSubscriptionsLocked() {
	for i := 0; i < len(c.subs); i++ {
		c.subs[i] = subSlot{}
	}
}

func (c *Client[ConnT, StoreT]) detachGeneralEventChannelLocked(evID uint16) {
	for i := 0; i < len(c.eventChans); i++ {
		if c.eventChans[i].id == evID {
			c.eventChans[i] = EventChannel{}
			if c.activeEventChanCount > 0 {
				c.activeEventChanCount--
			}
			return
		}
	}
}

func (c *Client[ConnT, StoreT]) upsertSubscriptionLocked(t Topic, grantedQoS QoS) error {
	var evCh chan Event
	var evID uint16
	hasEv := false
	if t.Channel.id != 0 {
		evID = t.Channel.id
		evCh = t.Channel.channel
		hasEv = true
		c.detachGeneralEventChannelLocked(evID)
	}

	freeIdx := -1
	for i := 0; i < len(c.subs); i++ {
		if c.subs[i].active && c.subs[i].filter == t.FilterStr {
			c.subs[i].qos = grantedQoS
			c.subs[i].noLocal = t.NoLocal
			c.subs[i].handler = t.Handler
			c.subs[i].hasEventCh = hasEv
			c.subs[i].eventChID = evID
			c.subs[i].eventCh = evCh
			return nil
		}
		if !c.subs[i].active && freeIdx < 0 {
			freeIdx = i
		}
	}
	if freeIdx < 0 {
		return ErrSubscriptionsFull
	}
	c.subs[freeIdx] = subSlot{
		active:     true,
		filter:     t.FilterStr,
		qos:        grantedQoS,
		noLocal:    t.NoLocal,
		handler:    t.Handler,
		hasEventCh: hasEv,
		eventChID:  evID,
		eventCh:    evCh,
	}
	return nil
}

func (c *Client[ConnT, StoreT]) removeSubscriptionLocked(filter string) {
	for i := 0; i < len(c.subs); i++ {
		if c.subs[i].active && c.subs[i].filter == filter {
			if c.subs[i].hasEventCh && c.subs[i].eventCh != nil {
				close(c.subs[i].eventCh)
			}
			c.subs[i] = subSlot{}
			return
		}
	}
}
