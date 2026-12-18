package dap

import (
	"cmp"
	"debug/dwarf"
	"debug/elf"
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
// instruction.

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
	for _, s := range info.symbols {
		if s.Size == 0 {
			continue
		}
		sym := sizedSymbol{Name: s.Name, Address: s.Address, Size: s.Size, Kind: s.Kind, Section: sectionOf(s.Address)}
		if d, ok := declarationOf(decls, s.Name); ok {
			sym.Path, sym.Line = d.path, d.line
		} else if s.Kind == "func" {
			sym.Path, sym.Line = info.lineFor(s.Address)
		}
		out = append(out, sym)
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
