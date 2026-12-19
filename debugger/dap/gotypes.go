package dap

import (
	"debug/dwarf"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"sync"
)

// goTypes indexes an image's DWARF types by name, for rendering Go values:
// what a named type is underneath, and the layout of the runtime structs
// behind maps, channels and interfaces.
type goTypes struct {
	data    *dwarf.Data
	ptrSize int
	order   binary.ByteOrder
	// byName is the first typedef, struct or base type of each name.
	byName map[string]dwarf.Offset

	// image holds the address ranges of the image's loaded sections, where
	// type descriptors are.
	image [][2]uint64

	mu      sync.Mutex
	under   map[string]string
	layouts map[string]*structLayout
}

// structLayout is a struct's size and its members' offsets.
type structLayout struct {
	size    int64
	offsets map[string]int64
}

// offset is a member's offset, or -1 if the struct has no such member.
func (l *structLayout) offset(name string) int64 {
	if off, ok := l.offsets[name]; ok {
		return off
	}
	return -1
}

func loadGoTypes(path string) (*goTypes, error) {
	f, err := elf.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	data, err := f.DWARF()
	if err != nil {
		return nil, fmt.Errorf("%s has no debug info: %w", path, err)
	}
	g := &goTypes{
		data:    data,
		ptrSize: 4,
		order:   f.ByteOrder,
		byName:  map[string]dwarf.Offset{},
		under:   map[string]string{},
		layouts: map[string]*structLayout{},
	}
	if f.Class == elf.ELFCLASS64 {
		g.ptrSize = 8
	}
	for _, sec := range f.Sections {
		if sec.Flags&elf.SHF_ALLOC != 0 && sec.Type != elf.SHT_NOBITS && sec.Size > 0 {
			g.image = append(g.image, [2]uint64{sec.Addr, sec.Addr + sec.Size})
		}
	}
	r := data.Reader()
	for {
		e, err := r.Next()
		if err != nil || e == nil {
			break
		}
		switch e.Tag {
		case dwarf.TagTypedef, dwarf.TagStructType, dwarf.TagBaseType:
			if name, _ := e.Val(dwarf.AttrName).(string); name != "" {
				if _, seen := g.byName[name]; !seen {
					g.byName[name] = e.Offset
				}
			}
		}
		if e.Tag == dwarf.TagStructType && e.Children {
			// Members declare no types.
			r.SkipChildren()
		}
	}
	return g, nil
}

// underlying is what the type named name is: the Go spelling of the type
// behind its typedefs ("[]uint8" for a named byte slice). Names it doesn't
// know are their own.
func (g *goTypes) underlying(name string) string {
	g.mu.Lock()
	defer g.mu.Unlock()
	if u, ok := g.under[name]; ok {
		return u
	}
	u := name
	if off, ok := g.byName[name]; ok {
		if t, err := g.data.Type(off); err == nil {
			for depth := 0; depth < 16; depth++ {
				td, ok := t.(*dwarf.TypedefType)
				if !ok {
					break
				}
				t = td.Type
			}
			if n := goNameOf(t); n != "" {
				u = n
			}
		}
	}
	g.under[name] = u
	return u
}

// goNameOf spells a DWARF type in Go.
func goNameOf(t dwarf.Type) string {
	switch t := t.(type) {
	case nil:
		return ""
	case *dwarf.TypedefType:
		return t.Name
	case *dwarf.StructType:
		return t.StructName
	case *dwarf.PtrType:
		if _, void := t.Type.(*dwarf.VoidType); void || t.Type == nil {
			return "unsafe.Pointer"
		}
		return "*" + goNameOf(t.Type)
	case *dwarf.ArrayType:
		return fmt.Sprintf("[%d]%s", t.Count, goNameOf(t.Type))
	}
	return t.Common().Name
}

// layout is the layout of the struct named name.
func (g *goTypes) layout(name string) (*structLayout, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if l, ok := g.layouts[name]; ok {
		return l, l != nil
	}
	var l *structLayout
	if off, ok := g.byName[name]; ok {
		t, err := g.data.Type(off)
		for err == nil {
			td, ok := t.(*dwarf.TypedefType)
			if !ok {
				break
			}
			t = td.Type
		}
		if st, ok := t.(*dwarf.StructType); ok && err == nil {
			l = &structLayout{size: st.Size(), offsets: map[string]int64{}}
			for _, f := range st.Field {
				l.offsets[f.Name] = f.ByteOffset
			}
		}
	}
	g.layouts[name] = l
	return l, l != nil
}

// uint reads an n-byte unsigned integer at off in b, or 0 past its end.
func (g *goTypes) uint(b []byte, off int64, n int) uint64 {
	if off < 0 || off+int64(n) > int64(len(b)) {
		return 0
	}
	switch n {
	case 8:
		return g.order.Uint64(b[off:])
	case 4:
		return uint64(g.order.Uint32(b[off:]))
	case 2:
		return uint64(g.order.Uint16(b[off:]))
	case 1:
		return uint64(b[off])
	}
	return 0
}

// int reads an n-byte signed integer at off in b.
func (g *goTypes) int(b []byte, off int64, n int) int64 {
	x := g.uint(b, off, n)
	shift := 64 - 8*uint(n)
	return int64(x<<shift) >> shift
}

// inImage reports whether n bytes at addr are all in one of the image's
// loaded sections. Without section headers, anything is.
func (g *goTypes) inImage(addr, n uint64) bool {
	if len(g.image) == 0 {
		return true
	}
	for _, r := range g.image {
		if addr >= r[0] && addr+n <= r[1] {
			return true
		}
	}
	return false
}
