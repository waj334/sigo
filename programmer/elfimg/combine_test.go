package elfimg

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var armHeader = elfHeaderInfo{
	class:   elf.ELFCLASS32,
	data:    elf.ELFDATA2LSB,
	machine: elf.EM_ARM,
	flags:   0x05000400, // EABI5, hard-float
}

// writeTestELF writes an ARM ELF with the given segments (and metadata) to dir.
func writeTestELF(t *testing.T, dir, name string, entry uint64, segs []combineSegment, metadata string, extras ...extraSection) string {
	t.Helper()
	hdr := armHeader
	hdr.entry = entry
	data, err := encodeCombinedELF(hdr, segs, []byte(metadata), extras)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestCombineELF(t *testing.T) {
	dir := t.TempDir()
	cm7 := writeTestELF(t, dir, "cm7.elf", 0x08000101, []combineSegment{
		{core: "cm7", vaddr: 0x08000000, paddr: 0x08000000, flags: elf.PF_R | elf.PF_X, align: 4, data: bytes.Repeat([]byte{0x7a}, 64)},
		// .data: runs from RAM, stored in flash after the code.
		{core: "cm7", vaddr: 0x24000000, paddr: 0x08000040, flags: elf.PF_R | elf.PF_W, align: 4, data: []byte{1, 2, 3, 4}},
		// External QSPI flash.
		{core: "cm7", vaddr: 0x90000000, paddr: 0x90000000, flags: elf.PF_R, align: 4, data: []byte("blob")},
	}, `{"cpu":"cm7"}`)
	cm4 := writeTestELF(t, dir, "cm4.elf", 0x08100101, []combineSegment{
		{core: "cm4", vaddr: 0x08100000, paddr: 0x08100000, flags: elf.PF_R | elf.PF_X, align: 4, data: bytes.Repeat([]byte{0x4c}, 32)},
	}, `{"cpu":"cm4"}`)

	out := filepath.Join(dir, "out", "firmware.elf")
	if err := CombineELF(out, []CombineInput{{"cm7", cm7}, {"cm4", cm4}}); err != nil {
		t.Fatalf("CombineELF: %v", err)
	}

	f, err := elf.Open(out)
	if err != nil {
		t.Fatalf("combined image does not parse: %v", err)
	}
	defer f.Close()

	if f.Entry != 0x08000101 {
		t.Errorf("entry = 0x%x, want the first image's 0x08000101", f.Entry)
	}
	if f.Machine != elf.EM_ARM || f.Class != elf.ELFCLASS32 {
		t.Errorf("machine/class = %v/%v", f.Machine, f.Class)
	}
	if got, _ := elfHeaderFlags(out, f.Class, f.Data); got != armHeader.flags {
		t.Errorf("e_flags = 0x%x, want 0x%x", got, armHeader.flags)
	}

	type load struct {
		vaddr, paddr uint64
		first        byte
		size         uint64
	}
	var loads []load
	for _, p := range f.Progs {
		if p.Type != elf.PT_LOAD {
			continue
		}
		b := make([]byte, p.Filesz)
		if _, err := p.ReadAt(b, 0); err != nil {
			t.Fatal(err)
		}
		if p.Off%4 != 0 {
			t.Errorf("segment at 0x%x has unaligned offset %d", p.Paddr, p.Off)
		}
		loads = append(loads, load{p.Vaddr, p.Paddr, b[0], p.Filesz})
	}
	want := []load{
		{0x08000000, 0x08000000, 0x7a, 64},
		{0x24000000, 0x08000040, 1, 4},
		{0x90000000, 0x90000000, 'b', 4},
		{0x08100000, 0x08100000, 0x4c, 32},
	}
	if len(loads) != len(want) {
		t.Fatalf("got %d PT_LOAD segments, want %d: %+v", len(loads), len(want), loads)
	}
	for i := range want {
		if loads[i] != want[i] {
			t.Errorf("segment %d = %+x, want %+x", i, loads[i], want[i])
		}
	}

	for _, name := range []string{".cm7.load0", ".cm7.load2", ".cm4.load0"} {
		if f.Section(name) == nil {
			t.Errorf("missing section %s", name)
		}
	}
	meta, err := ReadTargetMetadata(out)
	if err != nil || meta == nil || meta.CPU != "cm7" {
		t.Errorf("metadata = %+v, %v; want the first image's", meta, err)
	}

	// The flasher sees all four payloads.
	res, err := InspectELF(out, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	var total int
	for _, s := range res.Segments {
		total += len(s.Data)
	}
	if total != 64+4+4+32 {
		t.Errorf("InspectELF found %d bytes, want %d", total, 64+4+4+32)
	}
}

func TestCombineELFRejectsOverlap(t *testing.T) {
	dir := t.TempDir()
	cm7 := writeTestELF(t, dir, "cm7.elf", 0, []combineSegment{
		{core: "cm7", vaddr: 0x08000000, paddr: 0x08000000, flags: elf.PF_R, align: 4, data: make([]byte, 0x200)},
	}, "")
	cm4 := writeTestELF(t, dir, "cm4.elf", 0, []combineSegment{
		{core: "cm4", vaddr: 0x08000100, paddr: 0x08000100, flags: elf.PF_R, align: 4, data: make([]byte, 0x200)},
	}, "")
	out := filepath.Join(dir, "firmware.elf")
	err := CombineELF(out, []CombineInput{{"cm7", cm7}, {"cm4", cm4}})
	if err == nil || !strings.Contains(err.Error(), "overlap") || !strings.Contains(err.Error(), "256 bytes") {
		t.Fatalf("CombineELF error = %v, want an overlap of 256 bytes", err)
	}
	if _, statErr := os.Stat(out); statErr == nil {
		t.Error("CombineELF wrote an output despite the overlap")
	}
}

func TestCombineELFRejectsMismatchedMachines(t *testing.T) {
	dir := t.TempDir()
	a := writeTestELF(t, dir, "a.elf", 0, []combineSegment{
		{core: "a", vaddr: 0x1000, paddr: 0x1000, flags: elf.PF_R, align: 4, data: []byte{1}},
	}, "")
	hdr := armHeader
	hdr.machine = elf.EM_386
	data, err := encodeCombinedELF(hdr, []combineSegment{
		{core: "b", vaddr: 0x2000, paddr: 0x2000, flags: elf.PF_R, align: 4, data: []byte{1}},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	b := filepath.Join(dir, "b.elf")
	if err := os.WriteFile(b, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := CombineELF(filepath.Join(dir, "out.elf"), []CombineInput{{"a", a}, {"b", b}}); err == nil {
		t.Fatal("CombineELF accepted images for incompatible machines")
	}
}

func TestCombineELFAcceptsMixedARMRISCV(t *testing.T) {
	dir := t.TempDir()
	core0 := writeTestELF(t, dir, "core0.elf", 0x10000101, []combineSegment{
		{core: "core0", vaddr: 0x10000000, paddr: 0x10000000, flags: elf.PF_R | elf.PF_X, align: 4, data: bytes.Repeat([]byte{0xaa}, 32)},
	}, `{"cpu":"rp2350"}`)
	rvHdr := armHeader
	rvHdr.machine = elf.EM_RISCV
	rvHdr.flags = 0x0001 // RVC
	rvHdr.entry = 0x10080000
	rvData, err := encodeCombinedELF(rvHdr, []combineSegment{
		{core: "core1", vaddr: 0x10080000, paddr: 0x10080000, flags: elf.PF_R | elf.PF_X, align: 4, data: bytes.Repeat([]byte{0x55}, 32)},
	}, []byte(`{"cpu":"rp2350-riscv"}`), nil)
	if err != nil {
		t.Fatal(err)
	}
	core1 := filepath.Join(dir, "core1.elf")
	if err := os.WriteFile(core1, rvData, 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "combined.elf")
	if err := CombineELF(out, []CombineInput{{"core0", core0}, {"core1", core1}}); err != nil {
		t.Fatalf("CombineELF(EM_ARM + EM_RISCV): %v", err)
	}
	f, err := elf.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if f.Machine != elf.EM_ARM || f.Entry != 0x10000101 {
		t.Errorf("combined header = (%v, 0x%x), want (EM_ARM, 0x10000101)", f.Machine, f.Entry)
	}
	if len(f.Progs) != 2 {
		t.Fatalf("got %d PT_LOAD segments, want 2", len(f.Progs))
	}
}

func TestCombineELFKeepsPrimaryDebugInfo(t *testing.T) {
	dir := t.TempDir()

	// Primary image: two load segments (sections 1, 2), metadata (3), then
	// .bss (4), .debug_info (5), .strtab (6) and .symtab (7).
	strtab := []byte("\x00main\x00counter\x00")
	sym := func(name, value uint32, shndx uint16, info byte) []byte {
		b := make([]byte, elf.Sym32Size)
		binary.LittleEndian.PutUint32(b[0:], name)
		binary.LittleEndian.PutUint32(b[4:], value)
		b[12] = info
		binary.LittleEndian.PutUint16(b[14:], shndx)
		return b
	}
	global := byte(elf.STB_GLOBAL)<<4 | byte(elf.STT_FUNC)
	symtab := slices.Concat(
		make([]byte, elf.Sym32Size),
		sym(1, 0x08000011, 1, global),                                       // main, in .text
		sym(6, 0x24000104, 4, byte(elf.STB_GLOBAL)<<4|byte(elf.STT_OBJECT)), // counter, in .bss
	)
	debugInfo := []byte("not really DWARF")
	cm7 := writeTestELF(t, dir, "cm7.elf", 0x08000011, []combineSegment{
		{core: "cm7", vaddr: 0x08000000, paddr: 0x08000000, flags: elf.PF_R | elf.PF_X, align: 4, data: bytes.Repeat([]byte{0x7a}, 64)},
		{core: "cm7", vaddr: 0x24000000, paddr: 0x08000040, flags: elf.PF_R | elf.PF_W, align: 4, data: []byte{1, 2, 3, 4}},
	}, `{"cpu":"cm7"}`,
		extraSection{name: ".bss", typ: elf.SHT_NOBITS, flags: elf.SHF_ALLOC | elf.SHF_WRITE, addr: 0x24000100, size: 0x100, align: 4, link: -1},
		extraSection{name: ".debug_info", typ: elf.SHT_PROGBITS, data: debugInfo, align: 1, link: -1},
		extraSection{name: ".strtab", typ: elf.SHT_STRTAB, data: strtab, align: 1, link: -1},
		extraSection{name: ".symtab", typ: elf.SHT_SYMTAB, data: symtab, align: 4, link: 2, info: 1, entsize: elf.Sym32Size},
	)
	cm4 := writeTestELF(t, dir, "cm4.elf", 0x08100101, []combineSegment{
		{core: "cm4", vaddr: 0x08100000, paddr: 0x08100000, flags: elf.PF_R | elf.PF_X, align: 4, data: bytes.Repeat([]byte{0x4c}, 32)},
	}, `{"cpu":"cm4"}`)

	out := filepath.Join(dir, "firmware.elf")
	if err := CombineELF(out, []CombineInput{{"cm7", cm7}, {"cm4", cm4}}); err != nil {
		t.Fatalf("CombineELF: %v", err)
	}
	f, err := elf.Open(out)
	if err != nil {
		t.Fatalf("combined image does not parse: %v", err)
	}
	defer f.Close()

	if sec := f.Section(".debug_info"); sec == nil {
		t.Error("missing .debug_info")
	} else if got, _ := sec.Data(); !bytes.Equal(got, debugInfo) {
		t.Errorf(".debug_info = %q, want %q", got, debugInfo)
	}
	if bss := f.Section(".bss"); bss == nil || bss.Type != elf.SHT_NOBITS || bss.Addr != 0x24000100 || bss.Size != 0x100 {
		t.Errorf(".bss = %+v, want NOBITS 0x100 bytes at 0x24000100", bss)
	}

	syms, err := f.Symbols()
	if err != nil {
		t.Fatalf("Symbols: %v", err)
	}
	want := map[string]struct {
		value   uint64
		section string
	}{
		"main":    {0x08000011, ".cm7.load0"},
		"counter": {0x24000104, ".bss"},
	}
	if len(syms) != len(want) {
		t.Fatalf("got %d symbols, want %d: %+v", len(syms), len(want), syms)
	}
	for _, s := range syms {
		w, ok := want[s.Name]
		if !ok {
			t.Errorf("unexpected symbol %q", s.Name)
			continue
		}
		if s.Value != w.value || int(s.Section) >= len(f.Sections) || f.Sections[s.Section].Name != w.section {
			t.Errorf("symbol %s = 0x%x in section %d, want 0x%x in %s", s.Name, s.Value, s.Section, w.value, w.section)
		}
	}

	// Zero-fill and debug sections add nothing for the programmer.
	res, err := InspectELF(out, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	var total int
	for _, sg := range res.Segments {
		total += len(sg.Data)
	}
	if total != 64+4+32 {
		t.Errorf("InspectELF found %d bytes, want %d", total, 64+4+32)
	}
}
