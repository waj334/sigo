package flm

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// writeLoaderELF writes a 32-bit ARM ELF with a PrgCode section of code, a
// DevDscr section holding a minimal descriptor, and a symbol for each entry
// in syms, defined in PrgCode at the given offset.
func writeLoaderELF(t *testing.T, path string, code []byte, syms map[string]uint32) {
	t.Helper()

	desc := make([]byte, flashDeviceHeaderSize+16)
	binary.LittleEndian.PutUint16(desc[0:2], 0x0101)
	copy(desc[2:130], "Test Loader")
	binary.LittleEndian.PutUint32(desc[132:136], 0x9000_0000)
	binary.LittleEndian.PutUint32(desc[136:140], 0x0080_0000)
	binary.LittleEndian.PutUint32(desc[140:144], 256)
	binary.LittleEndian.PutUint32(desc[flashDeviceHeaderSize:], 0x1000)
	binary.LittleEndian.PutUint32(desc[flashDeviceHeaderSize+8:], sectorSentinel)
	binary.LittleEndian.PutUint32(desc[flashDeviceHeaderSize+12:], sectorSentinel)

	// String tables.
	var shstr bytes.Buffer
	shstr.WriteByte(0)
	shName := func(s string) uint32 {
		off := uint32(shstr.Len())
		shstr.WriteString(s)
		shstr.WriteByte(0)
		return off
	}
	nameCode, nameDesc := shName("PrgCode"), shName("DevDscr")
	nameSym, nameStr, nameShstr := shName(".symtab"), shName(".strtab"), shName(".shstrtab")

	var strtab, symtab bytes.Buffer
	strtab.WriteByte(0)
	symtab.Write(make([]byte, 16)) // the null symbol
	for name, value := range syms {
		var sym [16]byte
		binary.LittleEndian.PutUint32(sym[0:], uint32(strtab.Len()))
		binary.LittleEndian.PutUint32(sym[4:], value)
		sym[12] = byte(elf.STB_GLOBAL)<<4 | byte(elf.STT_FUNC)
		binary.LittleEndian.PutUint16(sym[14:], 1) // PrgCode
		symtab.Write(sym[:])
		strtab.WriteString(name)
		strtab.WriteByte(0)
	}

	// Layout: header, then each section's bytes, then the section headers.
	const ehdrSize, shdrSize = 52, 40
	contents := [][]byte{code, desc, symtab.Bytes(), strtab.Bytes(), shstr.Bytes()}
	offsets := make([]uint32, len(contents))
	off := uint32(ehdrSize)
	for i, c := range contents {
		offsets[i] = off
		off += uint32(len(c))
	}
	shoff := (off + 3) &^ 3

	var out bytes.Buffer
	var ehdr [ehdrSize]byte
	copy(ehdr[:], elf.ELFMAG)
	ehdr[4], ehdr[5], ehdr[6] = byte(elf.ELFCLASS32), byte(elf.ELFDATA2LSB), byte(elf.EV_CURRENT)
	binary.LittleEndian.PutUint16(ehdr[16:], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(ehdr[18:], uint16(elf.EM_ARM))
	binary.LittleEndian.PutUint32(ehdr[20:], uint32(elf.EV_CURRENT))
	binary.LittleEndian.PutUint32(ehdr[32:], shoff)
	binary.LittleEndian.PutUint16(ehdr[40:], ehdrSize)
	binary.LittleEndian.PutUint16(ehdr[46:], shdrSize)
	binary.LittleEndian.PutUint16(ehdr[48:], 6)
	binary.LittleEndian.PutUint16(ehdr[50:], 5)
	out.Write(ehdr[:])
	for _, c := range contents {
		out.Write(c)
	}
	out.Write(make([]byte, shoff-off))

	type shdr struct {
		name, typ, flags, addr, link, info, align, entsize uint32
	}
	headers := []shdr{
		{},
		{nameCode, uint32(elf.SHT_PROGBITS), uint32(elf.SHF_ALLOC | elf.SHF_EXECINSTR), 0, 0, 0, 4, 0},
		{nameDesc, uint32(elf.SHT_PROGBITS), uint32(elf.SHF_ALLOC | elf.SHF_WRITE), 0x1000, 0, 0, 4, 0},
		{nameSym, uint32(elf.SHT_SYMTAB), 0, 0, 4, 1, 4, 16},
		{nameStr, uint32(elf.SHT_STRTAB), 0, 0, 0, 0, 1, 0},
		{nameShstr, uint32(elf.SHT_STRTAB), 0, 0, 0, 0, 1, 0},
	}
	for i, h := range headers {
		var b [shdrSize]byte
		binary.LittleEndian.PutUint32(b[0:], h.name)
		binary.LittleEndian.PutUint32(b[4:], h.typ)
		binary.LittleEndian.PutUint32(b[8:], h.flags)
		binary.LittleEndian.PutUint32(b[12:], h.addr)
		if i > 0 {
			binary.LittleEndian.PutUint32(b[16:], offsets[i-1])
			binary.LittleEndian.PutUint32(b[20:], uint32(len(contents[i-1])))
		}
		binary.LittleEndian.PutUint32(b[24:], h.link)
		binary.LittleEndian.PutUint32(b[28:], h.info)
		binary.LittleEndian.PutUint32(b[32:], h.align)
		binary.LittleEndian.PutUint32(b[36:], h.entsize)
		out.Write(b[:])
	}

	if err := os.WriteFile(path, out.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestParseFileEntryPoints(t *testing.T) {
	code := make([]byte, 64)
	all := map[string]uint32{
		"Init":        0x01,
		"UnInit":      0x11,
		"EraseSector": 0x21,
		"ProgramPage": 0x31,
	}

	t.Run("complete", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "ok.flm")
		writeLoaderELF(t, path, code, all)
		ldr, err := ParseFile(path)
		if err != nil {
			t.Fatalf("ParseFile: %v", err)
		}
		if ldr.PCInit != 0x01 || ldr.PCUnInit != 0x11 || ldr.PCEraseSector != 0x21 || ldr.PCProgramPage != 0x31 {
			t.Fatalf("unexpected entry points: %+v", ldr)
		}
		if ldr.BaseAddr != 0x9000_0000 || len(ldr.Sectors) != 1 {
			t.Fatalf("unexpected descriptor: %+v", ldr)
		}
	})

	t.Run("missing", func(t *testing.T) {
		partial := map[string]uint32{"Init": 0x01, "UnInit": 0x11}
		path := filepath.Join(t.TempDir(), "partial.flm")
		writeLoaderELF(t, path, code, partial)
		_, err := ParseFile(path)
		if err == nil {
			t.Fatal("ParseFile accepted a loader without EraseSector and ProgramPage")
		}
		if !strings.Contains(err.Error(), "EraseSector, ProgramPage") {
			t.Fatalf("error does not name the missing entry points: %v", err)
		}
	})
}
