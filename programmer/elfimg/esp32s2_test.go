package elfimg

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// writeESP32S2TestELF writes an Xtensa ELF laid out as esp32s2.ld links an
// app: rodata at DROM, IRAM code, DRAM data and code at IROM.
func writeESP32S2TestELF(t *testing.T) string {
	t.Helper()
	hdr := elfHeaderInfo{
		class:   elf.ELFCLASS32,
		data:    elf.ELFDATA2LSB,
		machine: elf.EM_XTENSA,
		entry:   0x4002_4010,
	}
	segs := []combineSegment{
		{vaddr: 0x4002_4000, paddr: 0x4002_4000, flags: elf.PF_R | elf.PF_X, align: 4, data: bytes.Repeat([]byte{0x11}, 64)},
		{vaddr: 0x3FFB_4680, paddr: 0x3FFB_4680, flags: elf.PF_R | elf.PF_W, align: 4, data: bytes.Repeat([]byte{0x22}, 16)},
		{vaddr: 0x3F00_0020, paddr: 0x3F00_0020, flags: elf.PF_R, align: 4, data: bytes.Repeat([]byte{0x33}, 300)},
		{vaddr: 0x4008_0020, paddr: 0x4008_0020, flags: elf.PF_R | elf.PF_X, align: 4, data: bytes.Repeat([]byte{0x44}, 100)},
	}
	data, err := encodeCombinedELF(hdr, segs, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "s2.elf")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

type espImageSegment struct {
	addr, fileOff uint32
	size          uint32
}

func parseESPImageSegments(t *testing.T, img []byte) []espImageSegment {
	t.Helper()
	var segs []espImageSegment
	off := uint32(espHeaderLen)
	for range img[1] {
		addr := binary.LittleEndian.Uint32(img[off:])
		size := binary.LittleEndian.Uint32(img[off+4:])
		segs = append(segs, espImageSegment{addr: addr, fileOff: off + espSegHeaderLen, size: size})
		off += espSegHeaderLen + size
	}
	return segs
}

func TestESP32S2Image(t *testing.T) {
	img, err := EncodeESPImage(writeESP32S2TestELF(t), ESP32S2ImageOptions)
	if err != nil {
		t.Fatal(err)
	}
	if img[0] != espImageMagic {
		t.Fatalf("magic = %#x", img[0])
	}
	if id := binary.LittleEndian.Uint16(img[12:]); id != 2 {
		t.Fatalf("chip ID = %d, want 2 (ESP32-S2)", id)
	}
	if entry := binary.LittleEndian.Uint32(img[4:]); entry != 0x4002_4010 {
		t.Fatalf("entry = %#x", entry)
	}

	segs := parseESPImageSegments(t, img)
	// The bootloader reads the app descriptor from the first segment,
	// which must be the DROM one at 0x20 into its page.
	if segs[0].addr != 0x3F00_0020 || segs[0].fileOff != 0x20 {
		t.Fatalf("first segment = %+v, want DROM at file offset 0x20", segs[0])
	}
	found := map[uint32]bool{}
	for _, s := range segs {
		found[s.addr] = true
		flash := s.addr >= 0x3F00_0000 && s.addr < 0x3F40_0000 || s.addr >= 0x4008_0000 && s.addr < 0x4080_0000
		if flash && s.addr%espMMUPage != s.fileOff%espMMUPage {
			t.Errorf("flash segment %#x at file offset %#x: not congruent modulo 64 KB", s.addr, s.fileOff)
		}
	}
	for _, addr := range []uint32{0x3F00_0020, 0x4002_4000, 0x3FFB_4680, 0x4008_0020} {
		if !found[addr] {
			t.Errorf("no segment at %#x", addr)
		}
	}
}

func TestESP32S2FlashImage(t *testing.T) {
	const flashSize = 4 << 20
	full, err := ESPFlashImage(writeESP32S2TestELF(t), "esp32s2", ESP32S2ImageOptions, flashSize)
	if err != nil {
		t.Fatal(err)
	}
	if len(full) != flashSize {
		t.Fatalf("image is %d bytes, want %d", len(full), flashSize)
	}
	// The S2's ROM loads the second-stage bootloader from 0x1000.
	if full[0] != 0xFF || full[0x1000] != espImageMagic {
		t.Fatalf("bootloader not at 0x1000: [0]=%#x [0x1000]=%#x", full[0], full[0x1000])
	}
	if id := binary.LittleEndian.Uint16(full[0x1000+12:]); id != 2 {
		t.Fatalf("bootloader chip ID = %d, want 2", id)
	}
	if full[ESPPartitionTableOffset] != 0xAA || full[ESPPartitionTableOffset+1] != 0x50 {
		t.Fatalf("no partition table at %#x", ESPPartitionTableOffset)
	}
	if full[0x10000] != espImageMagic {
		t.Fatal("no app image at 0x10000")
	}
}
