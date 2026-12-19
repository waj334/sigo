package dap

import (
	"cmp"
	"debug/dwarf"
	"debug/elf"
	"encoding/binary"
	"errors"
	"slices"
	"strings"
	"sync"
)

// sigo/sizes: what the firmware's images take, for an IDE's size view:
//
//	{combined: {text, data, bss, total, regions: [{name, origin, used, size,
//	  percent, nonVolatile, images: [{name, used}]}], sections: [...]},
//	 images: [{name, path, cpu, primary, built, error,
//	  report: {text, data, bss, total, regions, sections: [{name, vma, lma,
//	   size, noBits, write, exec}]},
//	  symbols: [{name, address, size, kind, section, path, line}]}]}
//
// images are the debugged image (primary) and, for a multi-core target,
// the other cores': built by this session, or (built false) their outputs
// from an earlier build. A report is what 'sigoc size --json' gives for the
// image; combined is every image's use of each memory region together.
// symbols are an image's functions and data objects with a size, by size,
// each with its section and where it is declared: from DWARF, or for a
// function without its declaration there, the line of its first
// instruction, or for data without one (a string's bytes) where it is
// used: see references.

// Sizes is what Backend.Sizes reports.
type Sizes struct {
	Combined any         `json:"combined,omitempty"`
	Images   []SizeImage `json:"images"`
}

// SizeImage is one image of the firmware.
type SizeImage struct {
	// Name is the core's, for a multi-core target.
	Name    string `json:"name,omitempty"`
	Path    string `json:"path"`
	CPU     string `json:"cpu,omitempty"`
	Primary bool   `json:"primary,omitempty"`
	Built   bool   `json:"built,omitempty"`
	Report  any    `json:"report,omitempty"`
	Error   string `json:"error,omitempty"`
}

type sizedSymbol struct {
	Name    string `json:"name"`
	Address uint64 `json:"address"`
	Size    uint64 `json:"size"`
	Kind    string `json:"kind"`
	Section string `json:"section,omitempty"`
	Path    string `json:"path,omitempty"`
	Line    int    `json:"line,omitempty"`
	// Note says what data with no source is, such as "type information".
	Note string `json:"note,omitempty"`
}

type sizesImage struct {
	SizeImage
	Symbols []sizedSymbol `json:"symbols,omitempty"`
}

var sizedSymbolsCache = struct {
	sync.Mutex
	m map[string][]sizedSymbol
}{m: map[string][]sizedSymbol{}}

func (p *Proxy) handleSizesRequest(m *Message) bool {
	if m.Command != "sigo/sizes" {
		return false
	}
	go func() {
		if p.backend == nil || p.backend.ELF == "" {
			p.respond(m, false, "no program", nil)
			return
		}
		sizes := Sizes{Images: []SizeImage{{Path: p.backend.ELF, Primary: true, Built: true}}}
		if p.backend.Sizes != nil {
			sizes = p.backend.Sizes()
		}
		body := struct {
			Combined any          `json:"combined,omitempty"`
			Images   []sizesImage `json:"images"`
		}{Combined: sizes.Combined}
		for _, img := range sizes.Images {
			si := sizesImage{SizeImage: img}
			if info, err := elfInfoFor(img.Path); err != nil {
				if si.Error == "" {
					si.Error = err.Error()
				}
			} else if symbols, err := sizedSymbols(img.Path, info); err == nil {
				si.Symbols = symbols
			}
			body.Images = append(body.Images, si)
		}
		p.respond(m, true, "", body)
	}()
	return true
}

func sizedSymbols(path string, info *elfInfo) ([]sizedSymbol, error) {
	sizedSymbolsCache.Lock()
	defer sizedSymbolsCache.Unlock()
	if s, ok := sizedSymbolsCache.m[path]; ok {
		return s, nil
	}
	s, err := loadSizedSymbols(path, info)
	if err != nil {
		return nil, err
	}
	sizedSymbolsCache.m[path] = s
	return s, nil
}

func loadSizedSymbols(path string, info *elfInfo) ([]sizedSymbol, error) {
	f, err := elf.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var sections []*elf.Section
	for _, s := range f.Sections {
		if s.Flags&elf.SHF_ALLOC != 0 && s.Size > 0 {
			sections = append(sections, s)
		}
	}
	sectionOf := func(addr uint64) string {
		for _, s := range sections {
			if addr >= s.Addr && addr < s.Addr+s.Size {
				return s.Name
			}
		}
		return ""
	}

	var decls map[string]declaration
	if d, err := f.DWARF(); err == nil {
		decls = readDeclarations(d)
	}

	var out []sizedSymbol
	var unplaced []int
	for _, s := range info.symbols {
		if s.Size == 0 {
			continue
		}
		sym := sizedSymbol{Name: s.Name, Address: s.Address, Size: s.Size, Kind: s.Kind, Section: sectionOf(s.Address)}
		if d, ok := declarationOf(decls, s.Name); ok {
			sym.Path, sym.Line = d.path, d.line
		} else if s.Kind == "func" {
			sym.Path, sym.Line = info.lineFor(s.Address)
		} else {
			unplaced = append(unplaced, len(out))
		}
		out = append(out, sym)
	}
	if len(unplaced) > 0 {
		targets := make(map[uint64]int, len(unplaced))
		for _, i := range unplaced {
			if _, dup := targets[out[i].Address]; !dup {
				targets[out[i].Address] = i
			}
		}
		for addr, d := range references(f, info, decls, targets) {
			i := targets[addr]
			out[i].Path, out[i].Line, out[i].Note = d.path, d.line, d.note
		}
	}
	slices.SortStableFunc(out, func(a, b sizedSymbol) int {
		return cmp.Or(cmp.Compare(b.Size, a.Size), cmp.Compare(a.Name, b.Name))
	})
	if out == nil {
		return nil, errors.New("the image has no sized symbols")
	}
	return out, nil
}

// declarationOf finds a symbol's declaration, or for a piece of a global
// the compiler split (name.0, name.1, ...), the global's.
func declarationOf(decls map[string]declaration, name string) (declaration, bool) {
	if d, ok := decls[name]; ok {
		return d, true
	}
	if i := strings.LastIndexByte(name, '.'); i > 0 && i+1 < len(name) && strings.Trim(name[i+1:], "0123456789") == "" {
		d, ok := decls[name[:i]]
		return d, ok
	}
	return declaration{}, false
}

type declaration struct {
	// note, with no path: what the data is, having no source.
	note string
	path string
	line int
}

// readDeclarations maps each function's and global variable's symbol name
// to where DWARF says it is declared. The name is its linkage name, or its
// name for one declared at the compile unit's top level (C's): a function's
// locals have names too.
func readDeclarations(d *dwarf.Data) map[string]declaration {
	decls := map[string]declaration{}
	r := d.Reader()
	var files []*dwarf.LineFile
	depth := 0
	for {
		e, err := r.Next()
		if err != nil || e == nil {
			break
		}
		if e.Tag == 0 {
			depth--
			continue
		}
		level := depth
		if e.Children {
			depth++
		}
		switch e.Tag {
		case dwarf.TagCompileUnit:
			files = nil
			if lr, err := d.LineReader(e); err == nil && lr != nil {
				files = lr.Files()
			}
		case dwarf.TagSubprogram, dwarf.TagVariable:
			name, _ := e.Val(dwarf.AttrLinkageName).(string)
			if name == "" && level == 1 {
				name, _ = e.Val(dwarf.AttrName).(string)
			}
			fileIndex, ok1 := e.Val(dwarf.AttrDeclFile).(int64)
			line, ok2 := e.Val(dwarf.AttrDeclLine).(int64)
			if name == "" || !ok1 || !ok2 || fileIndex < 0 || int(fileIndex) >= len(files) || files[fileIndex] == nil {
				break
			}
			if _, seen := decls[name]; !seen {
				decls[name] = declaration{path: files[fileIndex].Name, line: int(line)}
			}
		}
	}
	return decls
}

// references finds where the data at each of targets' addresses (data
// with no declaration, such as a string's bytes) is used: the line of the
// instruction that loads its address (ARM: a PC-relative load of a literal
// pool word, or a MOVW/MOVT pair), else the declaration of the data or
// function that holds a word with its address.
func references(f *elf.File, info *elfInfo, decls map[string]declaration, targets map[uint64]int) map[uint64]declaration {
	found := map[uint64]declaration{}
	if f.Class != elf.ELFCLASS32 || f.ByteOrder != binary.LittleEndian {
		return found
	}
	use := func(target uint64, path string, line int) {
		if prev, done := found[target]; (!done || prev.path == "") && path != "" && line > 0 {
			found[target] = declaration{path: path, line: line}
		}
	}
	useAt := func(target, pc uint64) {
		path, line := info.lineFor(pc)
		use(target, path, line)
	}
	type span struct {
		addr uint64
		data []byte
	}
	var code, data []span
	for _, s := range f.Sections {
		if s.Flags&elf.SHF_ALLOC == 0 || s.Type != elf.SHT_PROGBITS || s.Size == 0 {
			continue
		}
		b, err := s.Data()
		if err != nil {
			continue
		}
		if s.Flags&elf.SHF_EXECINSTR != 0 {
			code = append(code, span{s.Addr, b})
		}
		// Read-only data can sit in an executable section (.text here).
		data = append(data, span{s.Addr, b})
	}
	word := func(b []byte, i int) uint64 { return uint64(binary.LittleEndian.Uint32(b[i:])) }

	// Literal pool words holding a target's address.
	slots := map[uint64]uint64{}
	for _, c := range code {
		for i := (4 - int(c.addr%4)) % 4; i+4 <= len(c.data); i += 4 {
			a := c.addr + uint64(i)
			if v := word(c.data, i); info.isData(a) {
				if _, ok := targets[v]; ok {
					slots[a] = v
				}
			}
		}
	}
	if f.Machine == elf.EM_ARM {
		for _, c := range code {
			// MOVW's value by register, and where it was.
			var movw [16]struct {
				at  uint64
				low uint64
			}
			for i := 0; i+2 <= len(c.data); i += 2 {
				pc := c.addr + uint64(i)
				if info.isData(pc) {
					continue
				}
				hw := uint64(binary.LittleEndian.Uint16(c.data[i:]))
				switch {
				case hw&0xF800 == 0x4800: // LDR Rt, [PC, #imm8*4]
					slot := (pc+4)&^3 + (hw&0xFF)*4
					if t, ok := slots[slot]; ok {
						useAt(t, pc)
					}
				case i+4 <= len(c.data) && (hw == 0xF8DF || hw == 0xF85F): // LDR.W Rt, [PC, #±imm12]
					imm := uint64(binary.LittleEndian.Uint16(c.data[i+2:])) & 0xFFF
					slot := (pc + 4) &^ 3
					if hw == 0xF8DF {
						slot += imm
					} else {
						slot -= imm
					}
					if t, ok := slots[slot]; ok {
						useAt(t, pc)
					}
				case i+4 <= len(c.data) && (hw&0xFBF0 == 0xF240 || hw&0xFBF0 == 0xF2C0): // MOVW, MOVT
					hw2 := uint64(binary.LittleEndian.Uint16(c.data[i+2:]))
					imm := (hw&0xF)<<12 | (hw>>10&1)<<11 | (hw2>>12&7)<<8 | hw2&0xFF
					rd := hw2 >> 8 & 0xF
					if hw&0xFBF0 == 0xF240 {
						movw[rd].at, movw[rd].low = pc, imm
					} else if m := movw[rd]; m.at != 0 && pc-m.at <= 16 {
						if _, ok := targets[imm<<16|m.low]; ok {
							useAt(imm<<16|m.low, m.at)
						}
					}
				}
			}
		}
	}
	// A pool word whose load wasn't found: the function holding it.
	for slot, t := range slots {
		if fn, ok := info.function(slot); ok {
			if d, ok := declarationOf(decls, fn.Name); ok {
				use(t, d.path, d.line)
			} else {
				useAt(t, fn.Address)
			}
		}
	}
	// Words of data holding the address: the declaration of the data (a
	// string header, a table, a global's initializer), or where that data
	// was found to be used; repeated while that places more.
	objects := slices.DeleteFunc(slices.Clone(info.symbols), func(s elfSymbol) bool { return s.Kind == "func" || s.Size == 0 })
	placeOf := func(o elfSymbol) (declaration, bool) {
		if d, ok := declarationOf(decls, o.Name); ok {
			return d, true
		}
		if d, ok := declarationOf(decls, strings.TrimPrefix(o.Name, ".L")); ok {
			return d, true
		}
		d, ok := found[o.Address]
		return d, ok && d.path != ""
	}
	for pass := 0; pass < 4 && len(found) < len(targets); pass++ {
		before := len(found)
		for _, d := range data {
			for i := (4 - int(d.addr%4)) % 4; i+4 <= len(d.data); i += 4 {
				v := word(d.data, i)
				if _, ok := targets[v]; !ok {
					continue
				}
				if prev, done := found[v]; done && prev.path != "" {
					continue
				}
				a := d.addr + uint64(i)
				j, _ := slices.BinarySearchFunc(objects, a+1, func(s elfSymbol, a uint64) int { return cmp.Compare(s.Address, a) })
				for j--; j >= 0 && objects[j].Address+objects[j].Size > a; j-- {
					if decl, ok := placeOf(objects[j]); ok {
						use(v, decl.path, decl.line)
						break
					}
					if isTypeInfo(objects[j].Name) {
						if _, done := found[v]; !done {
							found[v] = declaration{note: "type information"}
						}
						break
					}
				}
			}
		}
		if len(found) == before {
			break
		}
	}
	return found
}

// isTypeInfo reports whether a symbol is runtime type information: a type
// descriptor or its field, method or element tables.
func isTypeInfo(name string) bool {
	return strings.HasPrefix(name, "type_") || strings.HasPrefix(name, "slice_arr_type_") ||
		strings.HasPrefix(name, "arr_type_") || strings.HasPrefix(name, "typename_")
}
