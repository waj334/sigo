// Package middleware implements host-side GDB RSP middleware for SiGo firmware,
// providing goroutine thread synthesis, PendSvHandler/trapFrame saved context
// decoding, target memory-map synthesis, and `monitor sigo` commands.
package middleware

import (
	"debug/dwarf"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"sort"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// FuncSym maps a code address interval [Addr, Addr+Size) to a symbol name.
type FuncSym struct {
	Addr uint64
	Size uint64
	Name string
}

// GoroutineLayout holds byte offsets of fields within `runtime.goroutine`.
type GoroutineLayout struct {
	StackTop   int
	FuncPtr    int
	FuncArgs   int
	StackSize  int
	Stack      int
	Next       int
	Prev       int
	State      int
	Goexiting  int
	ActiveCore int
	PinnedCore int
	HeaderSize int
}

// CPUSlotLayout holds byte offsets and stride for `runtime.cpus` (`[]runtime.cpuSlot`).
type CPUSlotLayout struct {
	CurrentGoroutine int
	IdleGoroutine    int
	SlotSize         int
}

// MallocChunkLayout describes free-list node offsets for `__malloc_free_list`.
type MallocChunkLayout struct {
	// SizeOffset is relative to the chunk pointer stored in __malloc_free_list.
	// In picolibc 1.8+, head_t { size_t size } immediately precedes chunk_t
	// (SizeOffset = -ptrSize, NextOffset = 0). In legacy newlib-nano,
	// malloc_chunk is { size_t size; malloc_chunk *next } (SizeOffset = 0,
	// NextOffset = ptrSize).
	SizeOffset int
	NextOffset int
}

// Symbols holds resolved runtime & heap addresses, DWARF-refined struct
// layouts, target metadata, and the sorted function symbol table from a SiGo
// firmware ELF.
type Symbols struct {
	Machine    elf.Machine
	PtrSize    int
	ByteOrder  binary.ByteOrder
	TargetMeta *elfimg.TargetMetadata

	// Runtime scheduler symbols (0 if absent from ELF).
	HeadGoroutine      uint64
	CPUs               uint64
	CPUsByteSize       uint64
	CurrentGoroutine   uint64
	NumCores           uint64
	GoroutineStackSize uint64

	// Heap symbols (0 if absent from ELF).
	MallocSbrkTop   uint64
	MallocSbrkStart uint64
	HeapStart       uint64
	HeapEnd         uint64
	MallocFreeList  uint64
	HasHeapStart    bool
	HasHeapEnd      bool

	Goroutine   GoroutineLayout
	CPUSlot     CPUSlotLayout
	MallocChunk MallocChunkLayout

	Funcs []FuncSym
}

// DefaultGoroutineLayout returns SiGo's ABI offsets for `runtime.goroutine`
// given ptrSize (4 or 8).
func DefaultGoroutineLayout(ptrSize int) GoroutineLayout {
	if ptrSize == 8 {
		return GoroutineLayout{
			StackTop:   0,
			FuncPtr:    8,
			FuncArgs:   16,
			StackSize:  24,
			Stack:      32,
			Next:       40,
			Prev:       48,
			State:      56,
			Goexiting:  57,
			ActiveCore: 58,
			PinnedCore: 59,
			HeaderSize: 64,
		}
	}
	return GoroutineLayout{
		StackTop:   0,
		FuncPtr:    4,
		FuncArgs:   8,
		StackSize:  12,
		Stack:      16,
		Next:       20,
		Prev:       24,
		State:      28,
		Goexiting:  29,
		ActiveCore: 30,
		PinnedCore: 31,
		HeaderSize: 32,
	}
}

// DefaultCPUSlotLayout returns SiGo's ABI offsets for `runtime.cpuSlot`.
func DefaultCPUSlotLayout(ptrSize int) CPUSlotLayout {
	if ptrSize == 8 {
		return CPUSlotLayout{
			CurrentGoroutine: 0,
			IdleGoroutine:    32,
			SlotSize:         112,
		}
	}
	return CPUSlotLayout{
		CurrentGoroutine: 0,
		IdleGoroutine:    16,
		SlotSize:         64,
	}
}

// DefaultMallocChunkLayout returns picolibc's default free-list chunk layout.
func DefaultMallocChunkLayout(ptrSize int) MallocChunkLayout {
	return MallocChunkLayout{
		SizeOffset: -ptrSize,
		NextOffset: 0,
	}
}

// LoadSymbols parses runtime symbols, function table, optional DWARF struct
// offsets, and `.sigo.target` metadata from elfPath.
func LoadSymbols(elfPath string) (*Symbols, error) {
	f, err := elf.Open(elfPath)
	if err != nil {
		return nil, fmt.Errorf("opening ELF %s: %w", elfPath, err)
	}
	defer f.Close()

	ptrSize := 4
	if f.Class == elf.ELFCLASS64 {
		ptrSize = 8
	}
	bo := f.ByteOrder
	if bo == nil {
		bo = binary.LittleEndian
	}

	out := &Symbols{
		Machine:     f.Machine,
		PtrSize:     ptrSize,
		ByteOrder:   bo,
		Goroutine:   DefaultGoroutineLayout(ptrSize),
		CPUSlot:     DefaultCPUSlotLayout(ptrSize),
		MallocChunk: DefaultMallocChunkLayout(ptrSize),
	}

	if meta, mErr := elfimg.ReadTargetMetadata(elfPath); mErr == nil {
		out.TargetMeta = withLinkedSegments(meta, f.Progs)
	}

	elfSyms, err := f.Symbols()
	if err == nil {
		out.populateELFSymbols(elfSyms)
	}

	if dw, dErr := f.DWARF(); dErr == nil && dw != nil {
		out.refineLayoutsFromDWARF(dw)
	}

	return out, nil
}

// HasGoroutineSymbols reports whether the ELF contains SiGo scheduler symbols.
func (s *Symbols) HasGoroutineSymbols() bool {
	return s != nil && s.HeadGoroutine != 0 && (s.CPUs != 0 || s.CurrentGoroutine != 0)
}

// HasHeapSymbols reports whether the ELF contains picolibc heap symbols.
func (s *Symbols) HasHeapSymbols() bool {
	return s != nil && s.MallocSbrkStart != 0 && s.MallocSbrkTop != 0
}

// NormalizeCodeAddr strips the ARM Thumb ISA bit 0 from code addresses.
func (s *Symbols) NormalizeCodeAddr(pc uint64) uint64 {
	if s != nil && s.Machine == elf.EM_ARM {
		return pc &^ 1
	}
	return pc
}

// LookupFunc resolves pc to the containing or nearest preceding function symbol
// name and byte offset within that function. Returns ("", 0) if unknown.
func (s *Symbols) LookupFunc(pc uint64) (string, uint64) {
	if s == nil || len(s.Funcs) == 0 || pc == 0 {
		return "", 0
	}
	addr := s.NormalizeCodeAddr(pc)
	idx := sort.Search(len(s.Funcs), func(i int) bool {
		return s.Funcs[i].Addr > addr
	}) - 1
	if idx < 0 {
		return "", 0
	}
	fn := s.Funcs[idx]
	off := addr - fn.Addr
	if fn.Size > 0 && off >= fn.Size {
		return "", 0
	}
	// If ELF symbol size was 0 (e.g. hand-written assembly without .size), bound
	// heuristic attribution to 64 KB.
	if fn.Size == 0 && off > 64*1024 {
		return "", 0
	}
	return fn.Name, off
}

// withLinkedSegments returns a copy of meta whose memory map also covers each
// loadable segment that lies wholly outside the chip's memory regions. A board
// linker script can add external memory, such as the GIGA R1's SDRAM (heap,
// goroutine stacks, framebuffer) or a QSPI flash window, that the chip's
// `.sigo.target` map doesn't list. Without it the debugger rejects goroutines
// on that heap and GDB refuses to read there. Writable segments become RAM,
// read-only ones non-volatile. Only the debugger's view changes: the embedded
// metadata that flashing reads stays as built.
func withLinkedSegments(meta *elfimg.TargetMetadata, progs []*elf.Prog) *elfimg.TargetMetadata {
	if meta == nil || len(meta.Memories) == 0 {
		return meta
	}
	out := *meta
	out.Memories = append([]elfimg.MemoryRegion(nil), meta.Memories...)
	for _, p := range progs {
		if p.Type != elf.PT_LOAD || p.Memsz == 0 || p.Vaddr+p.Memsz < p.Vaddr {
			continue
		}
		start, end := p.Vaddr, p.Vaddr+p.Memsz
		overlaps := false
		for _, m := range out.Memories {
			if m.Size != 0 && start < m.Origin+m.Size && m.Origin < end {
				overlaps = true
				break
			}
		}
		if overlaps {
			continue
		}
		out.Memories = append(out.Memories, elfimg.MemoryRegion{
			Name:        fmt.Sprintf("LINKED_%08X", start),
			Origin:      start,
			Size:        p.Memsz,
			Executable:  p.Flags&elf.PF_X != 0,
			NonVolatile: p.Flags&elf.PF_W == 0,
		})
	}
	return &out
}

// ValidRAMAddr reports whether addr lies inside a known RAM region when
// `.sigo.target` memory metadata is available (always true when metadata has no
// memory map).
func (s *Symbols) ValidRAMAddr(addr, size uint64) bool {
	if addr == 0 {
		return false
	}
	if s == nil || s.TargetMeta == nil || len(s.TargetMeta.Memories) == 0 {
		return true
	}
	hasRAM := false
	for _, m := range s.TargetMeta.Memories {
		if m.NonVolatile {
			continue
		}
		hasRAM = true
		if m.Contains(addr, size) {
			return true
		}
	}
	return !hasRAM
}

func (s *Symbols) populateELFSymbols(syms []elf.Symbol) {
	byName := make(map[string]elf.Symbol, len(syms))
	funcs := make([]FuncSym, 0, len(syms)/2)

	for _, sym := range syms {
		if sym.Name == "" || sym.Section == elf.SHN_UNDEF {
			continue
		}
		// Prefer GLOBAL symbols over LOCAL duplicates if names collide.
		if prev, exists := byName[sym.Name]; !exists || elf.ST_BIND(prev.Info) == elf.STB_LOCAL {
			byName[sym.Name] = sym
		}

		stType := elf.ST_TYPE(sym.Info)
		if stType == elf.STT_FUNC && sym.Value != 0 {
			// Skip ARM mapping symbols ($a, $t, $d) and RISC-V ($x).
			if strings.HasPrefix(sym.Name, "$") {
				continue
			}
			cleanName := strings.TrimPrefix(sym.Name, ".L")
			funcs = append(funcs, FuncSym{
				Addr: s.NormalizeCodeAddr(sym.Value),
				Size: sym.Size,
				Name: cleanName,
			})
		}
	}

	sort.Slice(funcs, func(i, j int) bool {
		if funcs[i].Addr != funcs[j].Addr {
			return funcs[i].Addr < funcs[j].Addr
		}
		return funcs[i].Size > funcs[j].Size
	})
	// Deduplicate identical start addresses (keeping the entry with the largest size).
	dedup := funcs[:0]
	for _, fn := range funcs {
		if len(dedup) > 0 && dedup[len(dedup)-1].Addr == fn.Addr {
			continue
		}
		dedup = append(dedup, fn)
	}
	s.Funcs = dedup

	lookup := func(names ...string) (uint64, uint64, bool) {
		for _, n := range names {
			if sym, ok := byName[n]; ok {
				return sym.Value, sym.Size, true
			}
			if sym, ok := byName[".L"+n]; ok {
				return sym.Value, sym.Size, true
			}
		}
		return 0, 0, false
	}

	s.HeadGoroutine, _, _ = lookup("runtime.headGoroutine", "sigo_headGoroutine", "headGoroutine")
	s.CPUs, s.CPUsByteSize, _ = lookup("runtime.cpus", "sigo_cpus")
	s.CurrentGoroutine, _, _ = lookup("sigo_currentGoroutine", "currentGoroutine", "runtime.currentGoroutine")
	if s.CurrentGoroutine == 0 && s.CPUs != 0 {
		s.CurrentGoroutine = s.CPUs + uint64(s.CPUSlot.CurrentGoroutine)
	}
	s.NumCores, _, _ = lookup("runtime._numCores", "_numCores")
	s.GoroutineStackSize, _, _ = lookup("runtime._goroutineStackSize", "sigo_goroutineStackSize", "_goroutineStackSize")

	s.MallocSbrkTop, _, _ = lookup("__malloc_sbrk_top")
	s.MallocSbrkStart, _, _ = lookup("__malloc_sbrk_start")
	s.HeapStart, _, s.HasHeapStart = lookup("__heap_start")
	s.HeapEnd, _, s.HasHeapEnd = lookup("__heap_end")
	s.MallocFreeList, _, _ = lookup("__malloc_free_list")
}

func (s *Symbols) refineLayoutsFromDWARF(dw *dwarf.Data) {
	r := dw.Reader()
	for {
		entry, err := r.Next()
		if err != nil || entry == nil {
			break
		}
		if entry.Tag != dwarf.TagStructType {
			continue
		}
		name, _ := entry.Val(dwarf.AttrName).(string)
		if name == "" {
			if entry.Children {
				r.SkipChildren()
			}
			continue
		}

		switch name {
		case "runtime.goroutine", "runtime_goroutine", "goroutine":
			byteSize, _ := entry.Val(dwarf.AttrByteSize).(int64)
			members := readDWARFStructMembers(r, entry.Children)
			applyGoroutineMembers(&s.Goroutine, members, s.PtrSize, int(byteSize))

		case "runtime.cpuSlot", "runtime_cpuSlot", "cpuSlot":
			byteSize, _ := entry.Val(dwarf.AttrByteSize).(int64)
			members := readDWARFStructMembers(r, entry.Children)
			if off, ok := members["currentGoroutine"]; ok {
				s.CPUSlot.CurrentGoroutine = off
			}
			if off, ok := members["idleGoroutine"]; ok {
				s.CPUSlot.IdleGoroutine = off
			}
			if byteSize > 0 {
				s.CPUSlot.SlotSize = int(byteSize)
			}

		case "malloc_chunk":
			members := readDWARFStructMembers(r, entry.Children)
			if nextOff, hasNext := members["next"]; hasNext {
				if sizeOff, hasSize := members["size"]; hasSize {
					s.MallocChunk.SizeOffset = sizeOff
					s.MallocChunk.NextOffset = nextOff
				} else {
					s.MallocChunk.SizeOffset = -s.PtrSize
					s.MallocChunk.NextOffset = nextOff
				}
			}

		default:
			if entry.Children {
				r.SkipChildren()
			}
		}
	}
}

func readDWARFStructMembers(r *dwarf.Reader, hasChildren bool) map[string]int {
	out := map[string]int{}
	if !hasChildren {
		return out
	}
	for {
		child, err := r.Next()
		if err != nil || child == nil || child.Tag == 0 {
			break
		}
		if child.Tag == dwarf.TagMember {
			mName, _ := child.Val(dwarf.AttrName).(string)
			if off, ok := dwarfMemberOffset(child); ok && mName != "" {
				out[mName] = off
			}
		}
		if child.Children {
			r.SkipChildren()
		}
	}
	return out
}

func dwarfMemberOffset(e *dwarf.Entry) (int, bool) {
	v := e.Val(dwarf.AttrDataMemberLoc)
	switch loc := v.(type) {
	case int64:
		return int(loc), true
	case uint64:
		return int(loc), true
	case []byte:
		// DWARF2/3 DW_OP_plus_uconst (0x23) followed by ULEB128 offset.
		if len(loc) >= 2 && loc[0] == 0x23 {
			var val uint64
			var shift uint
			for _, b := range loc[1:] {
				val |= uint64(b&0x7f) << shift
				if b&0x80 == 0 {
					return int(val), true
				}
				shift += 7
			}
		} else if len(loc) == 0 {
			return 0, true
		}
	}
	return 0, false
}

func applyGoroutineMembers(dst *GoroutineLayout, m map[string]int, ptrSize int, structSize int) {
	// Guard against unrelated user types named `goroutine` by requiring core fields.
	stackTop, ok1 := m["stackTop"]
	stack, ok2 := m["stack"]
	next, ok3 := m["next"]
	state, ok4 := m["state"]
	if !ok1 || !ok2 || !ok3 || !ok4 {
		return
	}
	dst.StackTop = stackTop
	dst.Stack = stack
	dst.Next = next
	dst.State = state
	if fnOff, ok := m["__func"]; ok {
		dst.FuncPtr = fnOff
		dst.FuncArgs = fnOff + ptrSize
		dst.StackSize = fnOff + 2*ptrSize
	}
	if prev, ok := m["prev"]; ok {
		dst.Prev = prev
	}
	if ge, ok := m["goexiting"]; ok {
		dst.Goexiting = ge
	}
	if ac, ok := m["activeCore"]; ok {
		dst.ActiveCore = ac
	}
	if pc, ok := m["pinnedCore"]; ok {
		dst.PinnedCore = pc
	}
	maxOff := max(dst.PinnedCore+1, dst.Next+ptrSize)
	maxOff = max(maxOff, dst.StackSize+ptrSize)
	if structSize > 0 && maxOff > structSize {
		maxOff = structSize
	}
	if maxOff > dst.HeaderSize {
		dst.HeaderSize = maxOff
	}
}
