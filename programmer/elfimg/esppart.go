package elfimg

import (
	"bytes"
	"crypto/md5"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
)

// ESP-IDF partition table: 32-byte entries at flash offset 0x8000.
const (
	ESPPartitionTableOffset = 0x8000
	ESPPartitionTableSize   = 0xC00

	espPartMagic    = 0x50AA
	espPartMD5Magic = 0xEBEB

	ESPPartTypeApp  = 0x00
	ESPPartTypeData = 0x01

	ESPPartSubtypeFactory = 0x00
	ESPPartSubtypeOTA0    = 0x10
	ESPPartSubtypeOTAData = 0x00
	ESPPartSubtypePHY     = 0x01
	ESPPartSubtypeNVS     = 0x02
)

// ESPPartition is one partition table entry.
type ESPPartition struct {
	Type, Subtype byte
	Offset, Size  uint32
	Label         string
	Flags         uint32
}

// ParseESPPartitionTable decodes a partition table read from flash.
func ParseESPPartitionTable(b []byte) ([]ESPPartition, error) {
	var parts []ESPPartition
	for off := 0; off+32 <= len(b); off += 32 {
		e := b[off : off+32]
		magic := binary.LittleEndian.Uint16(e)
		if magic == espPartMD5Magic || magic == 0xFFFF {
			break
		}
		if magic != espPartMagic {
			return nil, fmt.Errorf("partition table: bad entry magic %#04x at %#x", magic, off)
		}
		label := e[12:28]
		if i := bytes.IndexByte(label, 0); i >= 0 {
			label = label[:i]
		}
		parts = append(parts, ESPPartition{
			Type:    e[2],
			Subtype: e[3],
			Offset:  binary.LittleEndian.Uint32(e[4:]),
			Size:    binary.LittleEndian.Uint32(e[8:]),
			Label:   string(label),
			Flags:   binary.LittleEndian.Uint32(e[28:]),
		})
	}
	if len(parts) == 0 {
		return nil, errors.New("partition table: no entries (is a bootloader installed?)")
	}
	return parts, nil
}

// ESPBootApp returns the partition the bootloader boots when otadata is
// blank: the factory app, else ota_0.
func ESPBootApp(parts []ESPPartition) (ESPPartition, bool) {
	for _, sub := range []byte{ESPPartSubtypeFactory, ESPPartSubtypeOTA0} {
		for _, p := range parts {
			if p.Type == ESPPartTypeApp && p.Subtype == sub {
				return p, true
			}
		}
	}
	return ESPPartition{}, false
}

// ESPAppTarget returns the partition an app-only flash writes in an
// existing partition table. With OTA slots and otadata it is ota_0, and
// the caller rewrites otadata with ESPOTADataSelectingOTA0 so the
// bootloader boots it: a factory app, which some boards (the Arduino Nano
// ESP32) keep as recovery firmware, stays intact. Otherwise it is
// ESPBootApp's choice, and the caller erases any otadata.
func ESPAppTarget(parts []ESPPartition) (app ESPPartition, selectOTA bool, ok bool) {
	if _, hasOTA := ESPOTAData(parts); hasOTA {
		for _, p := range parts {
			if p.Type == ESPPartTypeApp && p.Subtype == ESPPartSubtypeOTA0 {
				return p, true, true
			}
		}
	}
	app, ok = ESPBootApp(parts)
	return app, false, ok
}

// ESPOTADataSelectingOTA0 returns the contents of an otadata partition of
// size bytes that selects ota_0: sequence number 1 in the first sector,
// the second erased. The entry's CRC covers the sequence number only, as
// the bootloader computes it (esp_rom_crc32_le seeded with 0xFFFFFFFF).
func ESPOTADataSelectingOTA0(size uint32) []byte {
	img := bytes.Repeat([]byte{0xFF}, int(size))
	const seq = 1
	binary.LittleEndian.PutUint32(img[0:], seq)
	var seqBytes [4]byte
	binary.LittleEndian.PutUint32(seqBytes[:], seq)
	binary.LittleEndian.PutUint32(img[28:], crc32.Update(0xFFFFFFFF, crc32.IEEETable, seqBytes[:]))
	return img
}

// ESPOTAData returns the otadata partition, if any.
func ESPOTAData(parts []ESPPartition) (ESPPartition, bool) {
	for _, p := range parts {
		if p.Type == ESPPartTypeData && p.Subtype == ESPPartSubtypeOTAData {
			return p, true
		}
	}
	return ESPPartition{}, false
}

// DefaultESPPartitions returns a standard single-app partition table layout
// (nvs, phy_init, factory at 0x10000) sized for flashSize bytes.
func DefaultESPPartitions(flashSize uint32) []ESPPartition {
	if flashSize <= 0x20000 {
		flashSize = 4 << 20
	}
	appSize := flashSize - 0x10000
	if appSize > 0x300000 {
		appSize = 0x300000
	}
	appSize &^= 0xFFFF
	if appSize == 0 {
		appSize = 0xF0000
	}
	return []ESPPartition{
		{Type: ESPPartTypeData, Subtype: ESPPartSubtypeNVS, Offset: 0x9000, Size: 0x6000, Label: "nvs"},
		{Type: ESPPartTypeData, Subtype: ESPPartSubtypePHY, Offset: 0xF000, Size: 0x1000, Label: "phy_init"},
		{Type: ESPPartTypeApp, Subtype: ESPPartSubtypeFactory, Offset: 0x10000, Size: appSize, Label: "factory"},
	}
}

// EncodeESPPartitionTable encodes parts into a 0xC00-byte ESP-IDF binary
// partition table with a trailing MD5 checksum record and 0xFF padding.
func EncodeESPPartitionTable(parts []ESPPartition) ([]byte, error) {
	if len(parts) == 0 {
		return nil, errors.New("partition table: cannot encode empty partition list")
	}
	if (len(parts)+1)*32 > ESPPartitionTableSize {
		return nil, fmt.Errorf("partition table: %d entries exceed %#x bytes", len(parts), ESPPartitionTableSize)
	}

	buf := bytes.Repeat([]byte{0xFF}, ESPPartitionTableSize)
	for i, p := range parts {
		if len(p.Label) > 16 {
			return nil, fmt.Errorf("partition table: label %q exceeds 16 bytes", p.Label)
		}
		e := buf[i*32 : (i+1)*32]
		clear(e)
		binary.LittleEndian.PutUint16(e[0:], espPartMagic)
		e[2] = p.Type
		e[3] = p.Subtype
		binary.LittleEndian.PutUint32(e[4:], p.Offset)
		binary.LittleEndian.PutUint32(e[8:], p.Size)
		copy(e[12:28], p.Label)
		binary.LittleEndian.PutUint32(e[28:], p.Flags)
	}

	md5Off := len(parts) * 32
	binary.LittleEndian.PutUint16(buf[md5Off:], espPartMD5Magic)
	// Bytes [2:16] of the MD5 record remain 0xFF per ESP-IDF format.
	sum := md5.Sum(buf[:md5Off])
	copy(buf[md5Off+16:md5Off+32], sum[:])
	return buf, nil
}
