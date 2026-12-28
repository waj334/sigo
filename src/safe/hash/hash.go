//sigo:safe
package hash

import "mem"

// --------------------------------------------------------------------------
// CRC32 (IEEE 802.3, reflected polynomial 0xEDB88320) — zero allocation
// --------------------------------------------------------------------------

const crc32IEEEPoly = uint32(0xEDB88320)

// CRC32 computes streaming IEEE 802.3 CRC-32 checksums with zero heap
// allocation and minimal Flash footprint (nibble-free bit-loop / 16-entry
// half-byte table).
type CRC32 struct {
	crc uint32
}

var crc32NibbleTable = [16]uint32{
	0x00000000, 0x1db71064, 0x3b6e20c8, 0x26d930ac,
	0x76dc4190, 0x6b6b51f4, 0x4db26158, 0x5005713c,
	0xedb88320, 0xf00f9344, 0xd6d6a3e8, 0xcb61b38c,
	0x9b64c2b0, 0x86d3d2d4, 0xa00ae278, 0xbdbdf21c,
}

// NewCRC32 returns a fresh IEEE CRC-32 hasher.
func NewCRC32() CRC32 {
	return CRC32{crc: 0xFFFFFFFF}
}

// Reset resets h to its initial state.
func (h *CRC32) Reset() {
	h.crc = 0xFFFFFFFF
}

// Update feeds all bytes of p into the running CRC-32 state.
func (h *CRC32) Update(p mem.RefSlice[byte]) {
	c := h.crc
	n := p.Len()
	for i := 0; i < n; i++ {
		c ^= uint32(p.At(i))
		c = (c >> 4) ^ crc32NibbleTable[c&0xF]
		c = (c >> 4) ^ crc32NibbleTable[c&0xF]
	}
	h.crc = c
}

// Sum returns the finalized CRC-32 checksum without resetting h.
//
//sigo:ro
func (h *CRC32) Sum() uint32 {
	return ^h.crc
}

// ChecksumIEEE computes the IEEE CRC-32 checksum of data in one call.
func ChecksumIEEE(data mem.RefSlice[byte]) uint32 {
	h := NewCRC32()
	h.Update(data)
	return h.Sum()
}

// --------------------------------------------------------------------------
// FNV-1a (32-bit and 64-bit) — zero allocation
// --------------------------------------------------------------------------

const (
	fnvOffset32 = uint32(2166136261)
	fnvPrime32  = uint32(16777619)
	fnvOffset64 = uint64(14695981039346656037)
	fnvPrime64  = uint64(1099511628211)
)

// FNV1a32 computes streaming 32-bit FNV-1a hashes.
type FNV1a32 struct {
	state uint32
}

func NewFNV1a32() FNV1a32 { return FNV1a32{state: fnvOffset32} }

func (h *FNV1a32) Reset() { h.state = fnvOffset32 }

func (h *FNV1a32) Update(p mem.RefSlice[byte]) {
	s := h.state
	n := p.Len()
	for i := 0; i < n; i++ {
		s ^= uint32(p.At(i))
		s *= fnvPrime32
	}
	h.state = s
}

//sigo:ro
func (h *FNV1a32) Sum() uint32 { return h.state }

// SumFNV1a32 computes the 32-bit FNV-1a hash of data.
func SumFNV1a32(data mem.RefSlice[byte]) uint32 {
	h := NewFNV1a32()
	h.Update(data)
	return h.Sum()
}

// FNV1a64 computes streaming 64-bit FNV-1a hashes.
type FNV1a64 struct {
	state uint64
}

func NewFNV1a64() FNV1a64 { return FNV1a64{state: fnvOffset64} }

func (h *FNV1a64) Reset() { h.state = fnvOffset64 }

func (h *FNV1a64) Update(p mem.RefSlice[byte]) {
	s := h.state
	n := p.Len()
	for i := 0; i < n; i++ {
		s ^= uint64(p.At(i))
		s *= fnvPrime64
	}
	h.state = s
}

//sigo:ro
func (h *FNV1a64) Sum() uint64 { return h.state }

// SumFNV1a64 computes the 64-bit FNV-1a hash of data.
func SumFNV1a64(data mem.RefSlice[byte]) uint64 {
	h := NewFNV1a64()
	h.Update(data)
	return h.Sum()
}
