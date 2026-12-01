package mqtt

import "sync"

// RecordKind classifies an unacknowledged outbound QoS 1/2 session entry.
type RecordKind uint8

const (
	RecordNone RecordKind = iota
	RecordOutboundPublish
	RecordOutboundPubrel
)

// Storage is the generic constraint for MQTT 5.0 QoS 1 and QoS 2 session
// persistence (Section 4.4). Parameterizing Client on a concrete Storage type
// eliminates interface dispatch and interface-boxing heap allocations.
type Storage interface {
	PutPublish(packetID uint16, qos QoS, wirePacket []byte) error
	MarkPubrel(packetID uint16) error
	DeleteOutbound(packetID uint16) error
	PutInboundQoS2(packetID uint16) error
	HasInboundQoS2(packetID uint16) bool
	DeleteInboundQoS2(packetID uint16) bool
	HasPacketID(packetID uint16) bool
	OutboundCount() int
	OutboundAt(index int) (packetID uint16, kind RecordKind, qos QoS, wirePacket []byte, ok bool)
	Reset() error
}

// NoopStorage is a zero-sized Storage implementation that performs no cross-
// connection persistence. Within a single connection, Client still tracks in-
// flight inbound QoS 2 packet identifiers in its inline table for MQTT 5.0
// compliance.
type NoopStorage struct{}

func (NoopStorage) PutPublish(uint16, QoS, []byte) error { return nil }
func (NoopStorage) MarkPubrel(uint16) error              { return nil }
func (NoopStorage) DeleteOutbound(uint16) error          { return nil }
func (NoopStorage) PutInboundQoS2(uint16) error          { return nil }
func (NoopStorage) HasInboundQoS2(uint16) bool           { return false }
func (NoopStorage) DeleteInboundQoS2(uint16) bool        { return false }
func (NoopStorage) HasPacketID(uint16) bool              { return false }
func (NoopStorage) OutboundCount() int                   { return 0 }
func (NoopStorage) OutboundAt(int) (uint16, RecordKind, QoS, []byte, bool) {
	return 0, RecordNone, QoS0, nil, false
}
func (NoopStorage) Reset() error { return nil }

// StorageEntry is one metadata slot in a MemoryStorage instance.
type StorageEntry struct {
	packetID uint16
	kind     RecordKind
	qos      QoS
	offset   uint32
	length   uint32
}

// MemoryStorage persists in-flight QoS 1/2 outbound packets (preserving send
// order per [MQTT-4.4.0-1]) and inbound QoS 2 packet IDs inside fixed caller-
// provided slices with zero runtime heap allocations.
type MemoryStorage struct {
	mu          sync.Mutex
	entries     []StorageEntry
	count       int
	arena       []byte
	arenaUsed   int
	inboundIDs  []uint16
	inboundUsed int
}

// Init initializes s over caller-supplied backing slices (for example static
// .bss arrays) with zero heap allocations.
func (s *MemoryStorage) Init(entries []StorageEntry, arena []byte, inboundIDs []uint16) {
	s.entries = entries
	s.count = 0
	s.arena = arena
	s.arenaUsed = 0
	s.inboundIDs = inboundIDs
	s.inboundUsed = 0
}

// NewMemoryStorage allocates a MemoryStorage with capacity for maxOutbound
// in-flight outbound messages, arenaBytes of serialized packet bytes, and
// maxInbound concurrent inbound QoS 2 packet IDs.
func NewMemoryStorage(maxOutbound, arenaBytes, maxInbound int) *MemoryStorage {
	if maxOutbound < 1 {
		maxOutbound = 16
	}
	if arenaBytes < 256 {
		arenaBytes = 4096
	}
	if maxInbound < 1 {
		maxInbound = 16
	}
	s := &MemoryStorage{}
	s.Init(make([]StorageEntry, maxOutbound), make([]byte, arenaBytes), make([]uint16, maxInbound))
	return s
}

func (s *MemoryStorage) HasPacketID(packetID uint16) bool {
	s.mu.Lock()
	for i := 0; i < s.count; i++ {
		if s.entries[i].packetID == packetID {
			s.mu.Unlock()
			return true
		}
	}
	s.mu.Unlock()
	return false
}

func (s *MemoryStorage) PutPublish(packetID uint16, qos QoS, wirePacket []byte) error {
	s.mu.Lock()
	for i := 0; i < s.count; i++ {
		if s.entries[i].packetID == packetID {
			s.mu.Unlock()
			return ErrDuplicateEntry
		}
	}
	if s.count >= len(s.entries) || s.arenaUsed+len(wirePacket) > len(s.arena) {
		s.mu.Unlock()
		return ErrStorageFull
	}

	off := s.arenaUsed
	copy(s.arena[off:], wirePacket)
	s.arenaUsed += len(wirePacket)

	s.entries[s.count] = StorageEntry{
		packetID: packetID,
		kind:     RecordOutboundPublish,
		qos:      qos,
		offset:   uint32(off),
		length:   uint32(len(wirePacket)),
	}
	s.count++
	s.mu.Unlock()
	return nil
}

// MarkPubrel transitions an outbound QoS 2 PUBLISH entry to PUBREL in place
// (preserving original send order per [MQTT-4.4.0-1]) and reclaims its payload
// bytes from the arena.
func (s *MemoryStorage) MarkPubrel(packetID uint16) error {
	s.mu.Lock()
	idx := -1
	for i := 0; i < s.count; i++ {
		if s.entries[i].packetID == packetID {
			idx = i
			break
		}
	}
	if idx < 0 {
		s.mu.Unlock()
		return ErrNoEntry
	}

	s.reclaimArenaRangeLocked(idx)
	s.entries[idx].kind = RecordOutboundPubrel
	s.entries[idx].offset = 0
	s.entries[idx].length = 0
	s.mu.Unlock()
	return nil
}

func (s *MemoryStorage) DeleteOutbound(packetID uint16) error {
	s.mu.Lock()
	idx := -1
	for i := 0; i < s.count; i++ {
		if s.entries[i].packetID == packetID {
			idx = i
			break
		}
	}
	if idx < 0 {
		s.mu.Unlock()
		return ErrNoEntry
	}

	s.reclaimArenaRangeLocked(idx)
	for i := idx; i+1 < s.count; i++ {
		s.entries[i] = s.entries[i+1]
	}
	s.count--
	s.entries[s.count] = StorageEntry{}
	s.mu.Unlock()
	return nil
}

func (s *MemoryStorage) reclaimArenaRangeLocked(idx int) {
	ln := int(s.entries[idx].length)
	if ln == 0 {
		return
	}
	off := int(s.entries[idx].offset)
	copy(s.arena[off:s.arenaUsed-ln], s.arena[off+ln:s.arenaUsed])
	s.arenaUsed -= ln
	for i := 0; i < s.count; i++ {
		if i != idx && int(s.entries[i].offset) > off {
			s.entries[i].offset -= uint32(ln)
		}
	}
}

func (s *MemoryStorage) PutInboundQoS2(packetID uint16) error {
	s.mu.Lock()
	for i := 0; i < s.inboundUsed; i++ {
		if s.inboundIDs[i] == packetID {
			s.mu.Unlock()
			return nil
		}
	}
	if s.inboundUsed >= len(s.inboundIDs) {
		s.mu.Unlock()
		return ErrStorageFull
	}
	s.inboundIDs[s.inboundUsed] = packetID
	s.inboundUsed++
	s.mu.Unlock()
	return nil
}

func (s *MemoryStorage) HasInboundQoS2(packetID uint16) bool {
	s.mu.Lock()
	for i := 0; i < s.inboundUsed; i++ {
		if s.inboundIDs[i] == packetID {
			s.mu.Unlock()
			return true
		}
	}
	s.mu.Unlock()
	return false
}

func (s *MemoryStorage) DeleteInboundQoS2(packetID uint16) bool {
	s.mu.Lock()
	for i := 0; i < s.inboundUsed; i++ {
		if s.inboundIDs[i] == packetID {
			s.inboundIDs[i] = s.inboundIDs[s.inboundUsed-1]
			s.inboundIDs[s.inboundUsed-1] = 0
			s.inboundUsed--
			s.mu.Unlock()
			return true
		}
	}
	s.mu.Unlock()
	return false
}

func (s *MemoryStorage) OutboundCount() int {
	s.mu.Lock()
	n := s.count
	s.mu.Unlock()
	return n
}

func (s *MemoryStorage) OutboundAt(index int) (uint16, RecordKind, QoS, []byte, bool) {
	s.mu.Lock()
	if index < 0 || index >= s.count {
		s.mu.Unlock()
		return 0, RecordNone, QoS0, nil, false
	}
	e := s.entries[index]
	var wire []byte
	if e.length > 0 {
		wire = s.arena[e.offset : e.offset+e.length]
	}
	s.mu.Unlock()
	return e.packetID, e.kind, e.qos, wire, true
}

func (s *MemoryStorage) Reset() error {
	s.mu.Lock()
	for i := 0; i < s.count; i++ {
		s.entries[i] = StorageEntry{}
	}
	s.count = 0
	s.arenaUsed = 0
	for i := 0; i < s.inboundUsed; i++ {
		s.inboundIDs[i] = 0
	}
	s.inboundUsed = 0
	s.mu.Unlock()
	return nil
}
