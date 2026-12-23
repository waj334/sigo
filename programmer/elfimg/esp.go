package elfimg

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
)

// ESPImageOptions describes the target of an ESP app image.
type ESPImageOptions struct {
	ChipID uint16 // esp_chip_id_t: 0 for the ESP32, 2 for the S2, 5 for the C3, 9 for the S3, 13 for the C6

	// FlashMode, FlashFreq and FlashSize are the header's SPI settings (see
	// esp_image_header_t); the bootloader reads them for its own image, and
	// esptool rewrites them on flashing.
	FlashMode byte // 0 QIO, 1 QOUT, 2 DIO, 3 DOUT
	FlashFreq byte // 0x0 40 MHz, 0xF 80 MHz (ESP32-C3)
	FlashSize byte // 0 1 MB, 1 2 MB, 2 4 MB, 3 8 MB, 4 16 MB

	// FlashWindows are the cache-mapped flash address ranges (instruction
	// and data buses); segments there are mapped in 64 KB pages rather
	// than copied.
	FlashWindows []ExternalRange
}

// ESP32ImageOptions are the image settings for the original ESP32 (Xtensa LX6).
// Its DROM0 window is 4 MB at 0x3F40_0000 and its IROM0 window is 0x0033_0000
// bytes starting at 0x400D_0000.
var ESP32ImageOptions = ESPImageOptions{
	ChipID:    0,
	FlashMode: 2,
	FlashFreq: 0x0,
	FlashSize: 2,
	FlashWindows: []ExternalRange{
		{Name: "DROM", Origin: 0x3F40_0000, Size: 4 << 20},
		{Name: "IROM", Origin: 0x400D_0000, Size: 0x0033_0000},
	},
}

// ESP32C3ImageOptions are the image settings for the ESP32-C3.
var ESP32C3ImageOptions = ESPImageOptions{
	ChipID:    5,
	FlashMode: 2,
	FlashFreq: 0x0,
	FlashSize: 2,
	FlashWindows: []ExternalRange{
		{Name: "DROM", Origin: 0x3C00_0000, Size: 8 << 20},
		{Name: "IROM", Origin: 0x4200_0000, Size: 8 << 20},
	},
}

// ESP32S2ImageOptions are the image settings for the ESP32-S2. Its code
// window is IRAM0's cache range, and rodata's DROM0 is 4 MB.
var ESP32S2ImageOptions = ESPImageOptions{
	ChipID:    2,
	FlashMode: 2,
	FlashFreq: 0x0,
	FlashSize: 2,
	FlashWindows: []ExternalRange{
		{Name: "DROM", Origin: 0x3F00_0000, Size: 4 << 20},
		{Name: "IROM", Origin: 0x4008_0000, Size: 0x0078_0000},
	},
}

// ESP32S3ImageOptions are the image settings for the ESP32-S3. Its flash
// windows are 32 MB each.
var ESP32S3ImageOptions = ESPImageOptions{
	ChipID:    9,
	FlashMode: 2,
	FlashFreq: 0x0,
	FlashSize: 2,
	FlashWindows: []ExternalRange{
		{Name: "DROM", Origin: 0x3C00_0000, Size: 32 << 20},
		{Name: "IROM", Origin: 0x4200_0000, Size: 32 << 20},
	},
}

const (
	espImageMagic     = 0xE9
	espHeaderLen      = 24
	espSegHeaderLen   = 8
	espChecksumSeed   = 0xEF
	espMMUPage        = 0x10000
	espMaxSegments    = 16
	espWPPinDisabled  = 0xEE
	espMaxChipRevFull = 0xFFFF
)

type espSegment struct {
	addr  uint32
	data  []byte
	flash bool
}

// EncodeESPImage converts an ELF executable into an ESP app image, as
// esptool elf2image does: header, RAM segments, flash segments placed so the
// MMU can map them, the XOR checksum and an appended SHA-256.
func EncodeESPImage(elfPath string, opts ESPImageOptions) ([]byte, error) {
	f, err := elf.Open(elfPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if f.Class != elf.ELFCLASS32 || f.Data != elf.ELFDATA2LSB {
		return nil, errors.New("esp image: need a 32-bit little-endian ELF")
	}

	var segs []espSegment
	for _, p := range f.Progs {
		if p.Type != elf.PT_LOAD || p.Filesz == 0 {
			continue
		}
		data := make([]byte, p.Filesz)
		if _, err := p.ReadAt(data, 0); err != nil {
			return nil, fmt.Errorf("esp image: reading segment at %#x: %w", p.Vaddr, err)
		}
		flash := false
		for _, w := range opts.FlashWindows {
			if w.Contains(p.Vaddr, p.Filesz) {
				flash = true
			}
		}
		segs = append(segs, espSegment{addr: uint32(p.Vaddr), data: data, flash: flash})
	}
	segs = coalesceESPSegments(segs)

	var ram, flash []espSegment
	for _, s := range segs {
		if s.flash {
			flash = append(flash, s)
		} else {
			ram = append(ram, s)
		}
	}

	var body bytes.Buffer
	checksum := byte(espChecksumSeed)
	count := 0
	write := func(s espSegment) {
		data := s.data
		if pad := len(data) % 4; pad != 0 {
			data = append(slices.Clip(data), make([]byte, 4-pad)...)
		}
		var hdr [espSegHeaderLen]byte
		binary.LittleEndian.PutUint32(hdr[0:], s.addr)
		binary.LittleEndian.PutUint32(hdr[4:], uint32(len(data)))
		body.Write(hdr[:])
		body.Write(data)
		for _, b := range data {
			checksum ^= b
		}
		count++
	}

	// A flash segment that starts at the image's first segment data offset
	// within its MMU page (0x20: header and one segment header) goes first,
	// unpadded. ESP-IDF places its rodata, led by the esp_app_desc_t that
	// newer bootloaders read from the first segment, at 0x3C00_0020 for this.
	if len(flash) > 0 && flash[0].addr%espMMUPage == espHeaderLen+espSegHeaderLen {
		write(flash[0])
		flash = flash[1:]
	}

	// RAM segments next: they are copied, so their position is free.
	for _, s := range ram {
		write(s)
	}
	// A flash segment's data must sit at an image offset congruent to its
	// address modulo the MMU page (the partition itself is page aligned);
	// a padding segment, with load address 0, fills the gap.
	for _, s := range flash {
		pos := uint32(espHeaderLen + body.Len())
		if (pos+espSegHeaderLen)%espMMUPage != s.addr%espMMUPage {
			n := (s.addr%espMMUPage + 2*espMMUPage - (pos + 2*espSegHeaderLen)) % espMMUPage
			write(espSegment{addr: 0, data: make([]byte, n)})
		}
		write(s)
	}
	if count > espMaxSegments {
		return nil, fmt.Errorf("esp image: %d segments, the bootloader loads at most %d", count, espMaxSegments)
	}

	var img bytes.Buffer
	hdr := make([]byte, espHeaderLen)
	hdr[0] = espImageMagic
	hdr[1] = byte(count)
	hdr[2] = opts.FlashMode
	hdr[3] = opts.FlashSize<<4 | opts.FlashFreq&0xF
	binary.LittleEndian.PutUint32(hdr[4:], uint32(f.Entry))
	hdr[8] = espWPPinDisabled
	// hdr[9:12]: SPI pin drive settings, default.
	binary.LittleEndian.PutUint16(hdr[12:], opts.ChipID)
	// hdr[14]: legacy min_chip_rev; hdr[15:17]: min_chip_rev_full.
	binary.LittleEndian.PutUint16(hdr[17:], espMaxChipRevFull)
	hdr[23] = 1 // hash_appended
	img.Write(hdr)
	img.Write(body.Bytes())

	// Pad so the checksum is the last byte of a 16-byte block.
	for (img.Len()+1)%16 != 0 {
		img.WriteByte(0)
	}
	img.WriteByte(checksum)
	sum := sha256.Sum256(img.Bytes())
	img.Write(sum[:])
	return img.Bytes(), nil
}

// coalesceESPSegments sorts segments and merges neighbors of the same kind
// separated by less than 16 bytes of padding.
func coalesceESPSegments(segs []espSegment) []espSegment {
	slices.SortFunc(segs, func(a, b espSegment) int { return cmp.Compare(a.addr, b.addr) })
	var out []espSegment
	for _, s := range segs {
		if n := len(out); n > 0 {
			last := &out[n-1]
			end := last.addr + uint32(len(last.data))
			if last.flash == s.flash && s.addr >= end && s.addr-end < 16 {
				last.data = append(slices.Clip(last.data), make([]byte, s.addr-end)...)
				last.data = append(last.data, s.data...)
				continue
			}
		}
		out = append(out, s)
	}
	return out
}
