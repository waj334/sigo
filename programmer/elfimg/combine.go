package elfimg

import (
	"bytes"
	"cmp"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"slices"
)

// CombineInput is one image to merge into a combined ELF.
type CombineInput struct {
	Name string // core name, used in section names and diagnostics
	Path string
}

type combineSegment struct {
	core         string
	vaddr, paddr uint64
	flags        elf.ProgFlag
	align        uint64
	data         []byte
}

// CombineELF writes a single ELF to outPath holding the loadable contents of
// every input, so a multi-core target can be programmed from one file.
//
// The result keeps each input's PT_LOAD segments that have file contents
// (code, read-only data and .data initial values) at their original virtual
// and load addresses, with one section per segment named
// .<core>.load<n>. Zero-fill (.bss) is dropped: it occupies no storage and
// each core's startup code clears it. The entry point, ELF flags and the
// .sigo.target metadata come from the first input, which should be the
// primary core. So do the symbols, DWARF debug information and zero-fill
// section headers: the primary image's addresses are unchanged, so a debugger
// given the combined image debugs the primary core as if it had its own ELF.
// The other inputs' symbols are not merged; debug those cores with their own
// ELF.
//
// It fails if two inputs load data into overlapping addresses, which would
// otherwise let programming one core's image overwrite another's.
func CombineELF(outPath string, inputs []CombineInput) error {
	if len(inputs) == 0 {
		return fmt.Errorf("combine: no input images")
	}

	var (
		segs     []combineSegment
		first    *elf.File
		metadata []byte
	)
	for i, in := range inputs {
		f, err := elf.Open(in.Path)
		if err != nil {
			return fmt.Errorf("combine: %s: %w", in.Path, err)
		}
		defer f.Close()
		if i == 0 {
			first = f
			if sec := f.Section(TargetMetadataSection); sec != nil {
				if metadata, err = sec.Data(); err != nil {
					return fmt.Errorf("combine: %s: reading %s: %w", in.Path, TargetMetadataSection, err)
				}
			}
		} else {
			if f.Class != first.Class || f.Data != first.Data || !compatibleCombineMachines(first.Machine, f.Machine) {
				return fmt.Errorf("combine: %s (%v %v %v) does not match %s (%v %v %v)",
					in.Path, f.Class, f.Data, f.Machine, inputs[0].Path, first.Class, first.Data, first.Machine)
			}
		}
		for _, p := range f.Progs {
			if p.Type != elf.PT_LOAD || p.Filesz == 0 {
				continue
			}
			data := make([]byte, p.Filesz)
			if _, err := p.ReadAt(data, 0); err != nil {
				return fmt.Errorf("combine: %s: reading segment at 0x%x: %w", in.Path, p.Paddr, err)
			}
			segs = append(segs, combineSegment{
				core:  in.Name,
				vaddr: p.Vaddr,
				paddr: p.Paddr,
				flags: p.Flags,
				align: p.Align,
				data:  data,
			})
		}
	}

	if err := checkCombineOverlap(segs); err != nil {
		return err
	}

	// The primary image keeps its addresses, so its symbols and debug
	// information stay valid and are carried over.
	primarySegs := 0
	for _, sg := range segs {
		if sg.core == inputs[0].Name {
			primarySegs++
		}
	}
	// Copied sections follow the null section, one per segment and the
	// metadata (see encodeCombinedELF).
	extraBase := 1 + len(segs)
	if len(metadata) > 0 {
		extraBase++
	}
	extras, err := primaryDebugSections(inputs[0].Path, first, segs[:primarySegs], extraBase)
	if err != nil {
		return fmt.Errorf("combine: %s: %w", inputs[0].Path, err)
	}

	flags, err := elfHeaderFlags(inputs[0].Path, first.Class, first.Data)
	if err != nil {
		return fmt.Errorf("combine: %w", err)
	}
	out, err := encodeCombinedELF(elfHeaderInfo{
		class:      first.Class,
		data:       first.Data,
		osabi:      first.OSABI,
		abiVersion: first.ABIVersion,
		machine:    first.Machine,
		entry:      first.Entry,
		flags:      flags,
	}, segs, metadata, extras)
	if err != nil {
		return err
	}
	if dir := filepath.Dir(outPath); dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return os.WriteFile(outPath, out, 0o644)
}

// compatibleCombineMachines reports whether two ELF e_machine values may be
// merged into a single flashable image. In addition to identical machines,
// mixed ARM + RISC-V images are permitted for heterogeneous SoCs such as the
// Raspberry Pi RP2350 (Cortex-M33 + Hazard3 RISC-V).
func compatibleCombineMachines(a, b elf.Machine) bool {
	if a == b {
		return true
	}
	return (a == elf.EM_ARM && b == elf.EM_RISCV) || (a == elf.EM_RISCV && b == elf.EM_ARM)
}

// checkCombineOverlap reports load-address overlaps between different inputs.
func checkCombineOverlap(segs []combineSegment) error {
	sorted := slices.Clone(segs)
	slices.SortFunc(sorted, func(a, b combineSegment) int { return cmp.Compare(a.paddr, b.paddr) })
	for i := 1; i < len(sorted); i++ {
		// Compare with every earlier segment still extending past this start.
		for j := i - 1; j >= 0; j-- {
			a, b := sorted[j], sorted[i]
			aEnd := a.paddr + uint64(len(a.data))
			if aEnd <= b.paddr {
				continue
			}
			if a.core == b.core {
				continue
			}
			end := min(aEnd, b.paddr+uint64(len(b.data)))
			return fmt.Errorf("combine: images overlap: %s loads 0x%08x-0x%08x and %s loads 0x%08x-0x%08x (%d bytes in common)",
				a.core, a.paddr, aEnd, b.core, b.paddr, b.paddr+uint64(len(b.data)), end-b.paddr)
		}
	}
	return nil
}

// elfHeaderInfo is the ELF header data carried over to the combined image.
type elfHeaderInfo struct {
	class      elf.Class
	data       elf.Data
	osabi      elf.OSABI
	abiVersion uint8
	machine    elf.Machine
	entry      uint64
	flags      uint32
}

func encodeCombinedELF(first elfHeaderInfo, segs []combineSegment, metadata []byte, extras []extraSection) ([]byte, error) {
	is64 := first.class == elf.ELFCLASS64
	var order binary.ByteOrder = binary.LittleEndian
	if first.data == elf.ELFDATA2MSB {
		order = binary.BigEndian
	}

	ehsize, phentsize, shentsize := 52, 32, 40
	if is64 {
		ehsize, phentsize, shentsize = 64, 56, 64
	}

	// Section names: null, one per segment, optional metadata, .shstrtab.
	shstrtab := []byte{0}
	addName := func(name string) uint32 {
		off := uint32(len(shstrtab))
		shstrtab = append(append(shstrtab, name...), 0)
		return off
	}
	perCore := map[string]int{}
	segNames := make([]uint32, len(segs))
	for i, s := range segs {
		segNames[i] = addName(fmt.Sprintf(".%s.load%d", s.core, perCore[s.core]))
		perCore[s.core]++
	}
	var metaName uint32
	if len(metadata) > 0 {
		metaName = addName(TargetMetadataSection)
	}
	extraNames := make([]uint32, len(extras))
	for i, x := range extras {
		extraNames[i] = addName(x.name)
	}
	shstrName := addName(".shstrtab")

	// File layout: header, program headers, segment data, metadata,
	// .shstrtab, section headers.
	alignUp := func(v, a uint64) uint64 {
		if a <= 1 {
			return v
		}
		return (v + a - 1) / a * a
	}
	off := uint64(ehsize + phentsize*len(segs))
	segOff := make([]uint64, len(segs))
	for i, s := range segs {
		// Keep p_offset congruent to p_vaddr modulo the alignment, as the
		// ELF specification requires for PT_LOAD.
		a := max(s.align, 4)
		off = alignUp(off, 4)
		if a > 4 && s.vaddr%a != off%a {
			off += (s.vaddr%a + a - off%a) % a
		}
		segOff[i] = off
		off += uint64(len(s.data))
	}
	metaOff := off
	off += uint64(len(metadata))
	extraOff := make([]uint64, len(extras))
	for i, x := range extras {
		if x.typ == elf.SHT_NOBITS {
			extraOff[i] = off
			continue
		}
		off = alignUp(off, max(x.align, 1))
		extraOff[i] = off
		off += uint64(len(x.data))
	}
	shstrOff := off
	off += uint64(len(shstrtab))
	shOff := alignUp(off, 8)

	// Section indexes: null, one per segment, metadata, extras, .shstrtab.
	extraBase := 1 + len(segs)
	if len(metadata) > 0 {
		extraBase++
	}
	numSections := extraBase + len(extras) + 1
	shstrndx := numSections - 1

	var buf bytes.Buffer
	w := func(v any) { _ = binary.Write(&buf, order, v) }

	var ident [elf.EI_NIDENT]byte
	copy(ident[:], elf.ELFMAG)
	ident[elf.EI_CLASS] = byte(first.class)
	ident[elf.EI_DATA] = byte(first.data)
	ident[elf.EI_VERSION] = byte(elf.EV_CURRENT)
	ident[elf.EI_OSABI] = byte(first.osabi)
	ident[elf.EI_ABIVERSION] = first.abiVersion

	if is64 {
		w(elf.Header64{
			Ident: ident, Type: uint16(elf.ET_EXEC), Machine: uint16(first.machine),
			Version: uint32(elf.EV_CURRENT), Entry: first.entry,
			Phoff: uint64(ehsize), Shoff: shOff, Flags: first.flags,
			Ehsize: uint16(ehsize), Phentsize: uint16(phentsize), Phnum: uint16(len(segs)),
			Shentsize: uint16(shentsize), Shnum: uint16(numSections), Shstrndx: uint16(shstrndx),
		})
		for i, s := range segs {
			w(elf.Prog64{
				Type: uint32(elf.PT_LOAD), Flags: uint32(s.flags), Off: segOff[i],
				Vaddr: s.vaddr, Paddr: s.paddr,
				Filesz: uint64(len(s.data)), Memsz: uint64(len(s.data)), Align: s.align,
			})
		}
	} else {
		w(elf.Header32{
			Ident: ident, Type: uint16(elf.ET_EXEC), Machine: uint16(first.machine),
			Version: uint32(elf.EV_CURRENT), Entry: uint32(first.entry),
			Phoff: uint32(ehsize), Shoff: uint32(shOff), Flags: first.flags,
			Ehsize: uint16(ehsize), Phentsize: uint16(phentsize), Phnum: uint16(len(segs)),
			Shentsize: uint16(shentsize), Shnum: uint16(numSections), Shstrndx: uint16(shstrndx),
		})
		for i, s := range segs {
			w(elf.Prog32{
				Type: uint32(elf.PT_LOAD), Flags: uint32(s.flags), Off: uint32(segOff[i]),
				Vaddr: uint32(s.vaddr), Paddr: uint32(s.paddr),
				Filesz: uint32(len(s.data)), Memsz: uint32(len(s.data)), Align: uint32(s.align),
			})
		}
	}

	pad := func(to uint64) {
		for uint64(buf.Len()) < to {
			buf.WriteByte(0)
		}
	}
	for i, s := range segs {
		pad(segOff[i])
		buf.Write(s.data)
	}
	pad(metaOff)
	buf.Write(metadata)
	for i, x := range extras {
		if x.typ != elf.SHT_NOBITS {
			pad(extraOff[i])
			buf.Write(x.data)
		}
	}
	pad(shstrOff)
	buf.Write(shstrtab)
	pad(shOff)

	type section struct {
		name            uint32
		typ             elf.SectionType
		flags           elf.SectionFlag
		addr, off, size uint64
		align           uint64
		link, info      uint32
		entsize         uint64
	}
	sections := []section{{}}
	for i, s := range segs {
		f := elf.SHF_ALLOC
		if s.flags&elf.PF_X != 0 {
			f |= elf.SHF_EXECINSTR
		}
		if s.flags&elf.PF_W != 0 {
			f |= elf.SHF_WRITE
		}
		sections = append(sections, section{
			name: segNames[i], typ: elf.SHT_PROGBITS, flags: f,
			addr: s.vaddr, off: segOff[i], size: uint64(len(s.data)), align: max(s.align, 1),
		})
	}
	if len(metadata) > 0 {
		sections = append(sections, section{
			name: metaName, typ: elf.SHT_PROGBITS, off: metaOff, size: uint64(len(metadata)), align: 1,
		})
	}
	for i, x := range extras {
		sec := section{
			name: extraNames[i], typ: x.typ, flags: x.flags, addr: x.addr, off: extraOff[i],
			size: uint64(len(x.data)), align: max(x.align, 1), info: x.info, entsize: x.entsize,
		}
		if x.typ == elf.SHT_NOBITS {
			sec.size = x.size
		}
		if x.link >= 0 {
			sec.link = uint32(extraBase + x.link)
		}
		sections = append(sections, sec)
	}
	sections = append(sections, section{
		name: shstrName, typ: elf.SHT_STRTAB, off: shstrOff, size: uint64(len(shstrtab)), align: 1,
	})

	for _, s := range sections {
		if is64 {
			w(elf.Section64{
				Name: s.name, Type: uint32(s.typ), Flags: uint64(s.flags),
				Addr: s.addr, Off: s.off, Size: s.size, Link: s.link, Info: s.info,
				Addralign: s.align, Entsize: s.entsize,
			})
		} else {
			w(elf.Section32{
				Name: s.name, Type: uint32(s.typ), Flags: uint32(s.flags),
				Addr: uint32(s.addr), Off: uint32(s.off), Size: uint32(s.size), Link: s.link, Info: s.info,
				Addralign: uint32(s.align), Entsize: uint32(s.entsize),
			})
		}
	}
	return buf.Bytes(), nil
}

// elfHeaderFlags returns e_flags of the ELF at path, which debug/elf does not
// expose.
func elfHeaderFlags(path string, class elf.Class, data elf.Data) (uint32, error) {
	fh, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer fh.Close()
	var order binary.ByteOrder = binary.LittleEndian
	if data == elf.ELFDATA2MSB {
		order = binary.BigEndian
	}
	// e_flags follows e_entry, e_phoff and e_shoff.
	at, size := int64(36), 4
	if class == elf.ELFCLASS64 {
		at = 48
	}
	b := make([]byte, size)
	if _, err := fh.ReadAt(b, at); err != nil {
		return 0, fmt.Errorf("reading ELF header of %s: %w", path, err)
	}
	return order.Uint32(b), nil
}

// extraSection is a section of the primary image copied into the combined
// image: zero-fill, symbols or debug information.
type extraSection struct {
	name    string
	typ     elf.SectionType
	flags   elf.SectionFlag
	addr    uint64
	size    uint64 // SHT_NOBITS only; otherwise len(data)
	data    []byte
	align   uint64
	link    int // index into the extras of the linked section, or -1
	info    uint32
	entsize uint64
}

// primaryDebugSections returns the sections of the primary image (at path,
// opened as f) to carry into the combined image: its non-empty zero-fill
// sections, its symbol and string tables, and every other section that is
// not loaded (DWARF, attributes, comments). segs are the primary image's
// segments, at combined section indexes 1..len(segs), and the returned
// sections will be numbered from extraBase; each symbol is moved to the
// combined section holding its address.
func primaryDebugSections(path string, f *elf.File, segs []combineSegment, extraBase int) ([]extraSection, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	raw := func(sec *elf.Section) ([]byte, error) {
		b := make([]byte, sec.FileSize)
		if _, err := fh.ReadAt(b, int64(sec.Offset)); err != nil {
			return nil, fmt.Errorf("reading %s: %w", sec.Name, err)
		}
		return b, nil
	}

	var (
		extras   []extraSection
		extraIdx = map[int]int{} // primary section index -> extras index
		symtab   = -1
	)
	for i, sec := range f.Sections {
		switch {
		case sec.Type == elf.SHT_NULL, sec.Name == ".shstrtab", sec.Name == TargetMetadataSection:
			continue
		case sec.Type == elf.SHT_REL, sec.Type == elf.SHT_RELA, sec.Type == elf.SHT_GROUP:
			continue
		case sec.Flags&elf.SHF_ALLOC != 0:
			// Loaded contents are already in the segments; keep only
			// zero-fill headers, so symbols in .bss have a section.
			if sec.Type != elf.SHT_NOBITS || sec.Size == 0 {
				continue
			}
			extraIdx[i] = len(extras)
			extras = append(extras, extraSection{
				name: sec.Name, typ: elf.SHT_NOBITS, flags: sec.Flags, addr: sec.Addr,
				size: sec.Size, align: sec.Addralign, link: -1,
			})
			continue
		}
		data, err := raw(sec)
		if err != nil {
			return nil, err
		}
		if sec.Type == elf.SHT_SYMTAB {
			symtab = len(extras)
		}
		extraIdx[i] = len(extras)
		extras = append(extras, extraSection{
			name: sec.Name, typ: sec.Type, flags: sec.Flags, addr: sec.Addr, data: data,
			align: sec.Addralign, link: -1, info: sec.Info, entsize: sec.Entsize,
		})
	}
	if symtab < 0 {
		return extras, nil
	}

	// Link the symbol table to its string table and move each symbol's
	// section index to the combined layout.
	for _, sec := range f.Sections {
		if sec.Type == elf.SHT_SYMTAB {
			if j, ok := extraIdx[int(sec.Link)]; ok {
				extras[symtab].link = j
			}
			break
		}
	}
	remap := func(shndx uint16) uint16 {
		if shndx == uint16(elf.SHN_UNDEF) || shndx >= uint16(elf.SHN_LORESERVE) || int(shndx) >= len(f.Sections) {
			return shndx
		}
		sec := f.Sections[shndx]
		if j, ok := extraIdx[int(shndx)]; ok && sec.Type == elf.SHT_NOBITS {
			return uint16(extraBase + j)
		}
		if sec.Flags&elf.SHF_ALLOC != 0 {
			for k, sg := range segs {
				if sec.Addr >= sg.vaddr && sec.Addr < sg.vaddr+uint64(len(sg.data)) {
					return uint16(1 + k)
				}
			}
		}
		return uint16(elf.SHN_ABS)
	}
	extras[symtab].data = remapSymbols(extras[symtab].data, f.Class, f.ByteOrder, remap)
	return extras, nil
}

// remapSymbols returns a copy of the symbol table data with each entry's
// section index passed through remap.
func remapSymbols(data []byte, class elf.Class, order binary.ByteOrder, remap func(uint16) uint16) []byte {
	out := slices.Clone(data)
	// st_shndx is at offset 14 of a 16-byte Elf32_Sym and offset 6 of a
	// 24-byte Elf64_Sym.
	size, at := elf.Sym32Size, 14
	if class == elf.ELFCLASS64 {
		size, at = elf.Sym64Size, 6
	}
	for off := 0; off+size <= len(out); off += size {
		b := out[off+at : off+at+2]
		order.PutUint16(b, remap(order.Uint16(b)))
	}
	return out
}
