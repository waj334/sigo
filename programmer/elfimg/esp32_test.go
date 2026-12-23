package elfimg

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// writeESP32TestELF writes an Xtensa ELF laid out as esp32.ld links an app:
// IRAM code, DRAM data, rodata at DROM, and code at IROM.
func writeESP32TestELF(t *testing.T) string {
	t.Helper()
	hdr := elfHeaderInfo{
		class:   elf.ELFCLASS32,
		data:    elf.ELFDATA2LSB,
		machine: elf.EM_XTENSA,
		entry:   0x4008_0400,
	}
	segs := []combineSegment{
		{vaddr: 0x4008_0000, paddr: 0x4008_0000, flags: elf.PF_R | elf.PF_X, align: 4, data: bytes.Repeat([]byte{0x11}, 64)},
		{vaddr: 0x3FFB_DB60, paddr: 0x3FFB_DB60, flags: elf.PF_R | elf.PF_W, align: 4, data: bytes.Repeat([]byte{0x22}, 16)},
		{vaddr: 0x3F40_0020, paddr: 0x3F40_0020, flags: elf.PF_R, align: 4, data: bytes.Repeat([]byte{0x33}, 300)},
		{vaddr: 0x400D_0020, paddr: 0x400D_0020, flags: elf.PF_R | elf.PF_X, align: 4, data: bytes.Repeat([]byte{0x44}, 100)},
	}
	data, err := encodeCombinedELF(hdr, segs, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "esp32.elf")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestESP32Image(t *testing.T) {
	img, err := EncodeESPImage(writeESP32TestELF(t), ESP32ImageOptions)
	if err != nil {
		t.Fatal(err)
	}
	if img[0] != espImageMagic {
		t.Fatalf("magic = %#x", img[0])
	}
	if id := binary.LittleEndian.Uint16(img[12:]); id != 0 {
		t.Fatalf("chip ID = %d, want 0 (ESP32)", id)
	}
	if entry := binary.LittleEndian.Uint32(img[4:]); entry != 0x4008_0400 {
		t.Fatalf("entry = %#x", entry)
	}

	segs := parseESPImageSegments(t, img)
	if segs[0].addr != 0x3F40_0020 || segs[0].fileOff != 0x20 {
		t.Fatalf("first segment = %+v, want DROM at file offset 0x20", segs[0])
	}
	found := map[uint32]bool{}
	for _, s := range segs {
		found[s.addr] = true
		flash := (s.addr >= 0x3F40_0000 && s.addr < 0x3F80_0000) || (s.addr >= 0x400D_0000 && s.addr < 0x4040_0000)
		if flash && s.addr%espMMUPage != s.fileOff%espMMUPage {
			t.Errorf("flash segment %#x at file offset %#x: not congruent modulo 64 KB", s.addr, s.fileOff)
		}
	}
	for _, addr := range []uint32{0x3F40_0020, 0x4008_0000, 0x3FFB_DB60, 0x400D_0020} {
		if !found[addr] {
			t.Errorf("no segment at %#x", addr)
		}
	}
}

func TestESP32FlashImage(t *testing.T) {
	const flashSize = 4 << 20
	full, err := ESPFlashImage(writeESP32TestELF(t), "esp32", ESP32ImageOptions, flashSize)
	if err != nil {
		t.Fatal(err)
	}
	if len(full) != flashSize {
		t.Fatalf("image is %d bytes, want %d", len(full), flashSize)
	}
	// The ESP32 ROM loads the second-stage bootloader from 0x1000.
	if full[0] != 0xFF || full[0x1000] != espImageMagic {
		t.Fatalf("bootloader not at 0x1000: [0]=%#x [0x1000]=%#x", full[0], full[0x1000])
	}
	if id := binary.LittleEndian.Uint16(full[0x1000+12:]); id != 0 {
		t.Fatalf("bootloader chip ID = %d, want 0", id)
	}
	if full[ESPPartitionTableOffset] != 0xAA || full[ESPPartitionTableOffset+1] != 0x50 {
		t.Fatalf("no partition table at %#x", ESPPartitionTableOffset)
	}
	if full[0x10000] != espImageMagic {
		t.Fatal("no app image at 0x10000")
	}
}
