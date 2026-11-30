package elfimg

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

const (
	uf2MagicStart0 uint32 = 0x0A324655 // "UF2\n"
	uf2MagicStart1 uint32 = 0x9E5D5157
	uf2MagicEnd    uint32 = 0x0AB16F30

	uf2FlagFamilyIDPresent uint32 = 0x00002000

	uf2BlockSize   = 512
	uf2PayloadSize = 256
)

// EncodeUF2 converts loadable segments into a Microsoft UF2 image (512-byte
// blocks, 256-byte payloads). When familyID is non-zero, the family ID flag
// (0x2000) is set on every block.
func EncodeUF2(segments []Segment, familyID uint32) ([]byte, error) {
	if len(segments) == 0 {
		return nil, errors.New("no loadable segments to encode as UF2")
	}

	totalBlocks := 0
	for _, seg := range segments {
		if seg.Addr > math.MaxUint32 || seg.Addr+uint64(len(seg.Data)) > math.MaxUint32+1 {
			return nil, fmt.Errorf("segment address 0x%x exceeds 32-bit UF2 address space", seg.Addr)
		}
		blocks := (len(seg.Data) + uf2PayloadSize - 1) / uf2PayloadSize
		totalBlocks += blocks
	}
	if totalBlocks == 0 {
		return nil, errors.New("all loadable segments are empty")
	}

	var flags uint32
	if familyID != 0 {
		flags |= uf2FlagFamilyIDPresent
	}

	out := make([]byte, totalBlocks*uf2BlockSize)
	blockIdx := 0
	for _, seg := range segments {
		for off := 0; off < len(seg.Data); off += uf2PayloadSize {
			chunk := seg.Data[off:]
			if len(chunk) > uf2PayloadSize {
				chunk = chunk[:uf2PayloadSize]
			}
			blk := out[blockIdx*uf2BlockSize : (blockIdx+1)*uf2BlockSize]
			binary.LittleEndian.PutUint32(blk[0:4], uf2MagicStart0)
			binary.LittleEndian.PutUint32(blk[4:8], uf2MagicStart1)
			binary.LittleEndian.PutUint32(blk[8:12], flags)
			binary.LittleEndian.PutUint32(blk[12:16], uint32(seg.Addr)+uint32(off))
			binary.LittleEndian.PutUint32(blk[16:20], uf2PayloadSize)
			binary.LittleEndian.PutUint32(blk[20:24], uint32(blockIdx))
			binary.LittleEndian.PutUint32(blk[24:28], uint32(totalBlocks))
			binary.LittleEndian.PutUint32(blk[28:32], familyID)

			// Pad remainder of 256-byte payload with 0xFF (erased flash state) if partial.
			for i := 0; i < uf2PayloadSize; i++ {
				blk[32+i] = 0xFF
			}
			copy(blk[32:32+len(chunk)], chunk)
			binary.LittleEndian.PutUint32(blk[508:512], uf2MagicEnd)
			blockIdx++
		}
	}
	return out, nil
}
