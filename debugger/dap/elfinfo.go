package dap

import (
	"cmp"
	"debug/dwarf"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// The proxy's requests for an IDE's memory and disassembly views, answered
// from the debugged ELF:
//
//   - sigo/symbols: the image's functions and data objects,
//     {symbols: [{name, address, size, kind}]} by address, kind "func" or
//     "object". Thumb functions are at their even address.
//   - sigo/disassemble {address, before}: the function containing address
//     (or 64 instructions from it, outside any function), or with before
//     the code that ends at address (the function that ends there, or what
//     follows the previous function, at most 256 bytes), as
//     {name, start, end, instructions: [{address, instruction, bytes,
//     path, line}]}, with each instruction's source file and line from the
//     image's line table. GDB's own disassemble can't start before an
//     address and names files without their directory.

// elfInfo is what the proxy reads from the ELF, once.
type elfInfo struct {
	symbols []elfSymbol
	lines   []lineRow
	// mapping are the mapping symbols ($a, $t, $x code; $d data) by
	// address: where literal pools sit between functions' code.
	mapping []mappingSymbol
}

type mappingSymbol struct {
	address uint64
	data    bool
}

type elfSymbol struct {
	Name    string `json:"name"`
	Address uint64 `json:"address"`
	Size    uint64 `json:"size"`
	Kind    string `json:"kind"`
}

type lineRow struct {
	address uint64
	path    string
	line    int
	end     bool // the end of a sequence: no source from here
}

func loadELFInfo(path string) (*elfInfo, error) {
	f, err := elf.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info := &elfInfo{}
	syms, err := f.Symbols()
	if err != nil && !errors.Is(err, elf.ErrNoSymbols) {
		return nil, err
	}
	thumb := f.Machine == elf.EM_ARM
	seen := map[[2]uint64]bool{}
	for _, s := range syms {
		if strings.HasPrefix(s.Name, "$") && elf.ST_TYPE(s.Info) == elf.STT_NOTYPE && s.Section != elf.SHN_UNDEF {
			switch s.Name[:min(len(s.Name), 2)] {
			case "$d":
				info.mapping = append(info.mapping, mappingSymbol{address: s.Value, data: true})
			case "$a", "$t", "$x":
				info.mapping = append(info.mapping, mappingSymbol{address: s.Value})
			}
			continue
		}
		kind := ""
		switch elf.ST_TYPE(s.Info) {
		case elf.STT_FUNC:
			kind = "func"
		case elf.STT_OBJECT:
			kind = "object"
		default:
			continue
		}
		if s.Name == "" || s.Section == elf.SHN_UNDEF {
			continue
		}
		addr := s.Value
		if kind == "func" && thumb {
			addr &^= 1
		}
		key := [2]uint64{addr, uint64(len(s.Name))}
		if seen[key] {
			continue
		}
		seen[key] = true
		info.symbols = append(info.symbols, elfSymbol{Name: s.Name, Address: addr, Size: s.Size, Kind: kind})
	}
	slices.SortStableFunc(info.symbols, func(a, b elfSymbol) int {
		return cmp.Or(cmp.Compare(a.Address, b.Address), cmp.Compare(b.Size, a.Size))
	})

	slices.SortStableFunc(info.mapping, func(a, b mappingSymbol) int { return cmp.Compare(a.address, b.address) })

	if d, err := f.DWARF(); err == nil {
		info.lines = readLineTable(d)
	}
	return info, nil
}

func readLineTable(d *dwarf.Data) []lineRow {
	var rows []lineRow
	r := d.Reader()
	for {
		cu, err := r.Next()
		if err != nil || cu == nil {
			break
		}
		if cu.Tag != dwarf.TagCompileUnit {
			r.SkipChildren()
			continue
		}
		lr, err := d.LineReader(cu)
		if err == nil && lr != nil {
			var e dwarf.LineEntry
			for {
				if lr.Next(&e) != nil {
					break
				}
				row := lineRow{address: e.Address, line: e.Line, end: e.EndSequence}
				if e.File != nil {
					row.path = e.File.Name
				}
				rows = append(rows, row)
			}
		}
		r.SkipChildren()
	}
	// By address; at one address, an end of sequence before what starts there.
	slices.SortStableFunc(rows, func(a, b lineRow) int {
		if c := cmp.Compare(a.address, b.address); c != 0 {
			return c
		}
		if a.end != b.end {
			if a.end {
				return -1
			}
			return 1
		}
		return 0
	})
	return rows
}

// lineFor returns the source file and line of the instruction at addr.
func (info *elfInfo) lineFor(addr uint64) (string, int) {
	i, found := slices.BinarySearchFunc(info.lines, addr, func(r lineRow, a uint64) int { return cmp.Compare(r.address, a) })
	if found {
		// The last row at this address wins.
		for i+1 < len(info.lines) && info.lines[i+1].address == addr {
			i++
		}
	} else {
		i--
	}
	if i < 0 || info.lines[i].end || info.lines[i].line == 0 {
		return "", 0
	}
	return info.lines[i].path, info.lines[i].line
}

// isData reports whether addr is in data among code, such as a literal pool.
func (info *elfInfo) isData(addr uint64) bool {
	i, found := slices.BinarySearchFunc(info.mapping, addr, func(m mappingSymbol, a uint64) int { return cmp.Compare(m.address, a) })
	if !found {
		i--
	}
	return i >= 0 && info.mapping[i].data
}

// dataDirective shows bytes (hex, in memory order) of data among code as
// the value a .word, .short or .byte would hold.
func dataDirective(hexBytes string) string {
	b, err := hex.DecodeString(hexBytes)
	if err != nil || len(b) == 0 {
		return ".data"
	}
	var parts []string
	for len(b) > 0 {
		switch {
		case len(b) >= 4:
			parts = append(parts, fmt.Sprintf(".word\t0x%08x", binary.LittleEndian.Uint32(b)))
			b = b[4:]
		case len(b) >= 2:
			parts = append(parts, fmt.Sprintf(".short\t0x%04x", binary.LittleEndian.Uint16(b)))
			b = b[2:]
		default:
			parts = append(parts, fmt.Sprintf(".byte\t0x%02x", b[0]))
			b = b[1:]
		}
	}
	return strings.Join(parts, "; ")
}

// function returns the function containing addr.
func (info *elfInfo) function(addr uint64) (elfSymbol, bool) {
	var best elfSymbol
	found := false
	for _, s := range info.symbols {
		if s.Address > addr {
			break
		}
		if s.Kind == "func" && addr < s.Address+max(s.Size, 1) && (!found || s.Size < best.Size) {
			best, found = s, true
		}
	}
	return best, found
}

// previousEnd is where the last function that ends at or before addr ends,
// or 0.
func (info *elfInfo) previousEnd(addr uint64) uint64 {
	var end uint64
	for _, s := range info.symbols {
		if s.Address >= addr {
			break
		}
		if s.Kind == "func" && s.Size > 0 && s.Address+s.Size <= addr {
			end = max(end, s.Address+s.Size)
		}
	}
	return end
}

// beforeWindow is the most code sigo/disassemble with before returns
// outside any function.
const beforeWindow = 256

var elfInfoCache = struct {
	sync.Mutex
	m map[string]*elfInfo
}{m: map[string]*elfInfo{}}

func (p *Proxy) elfInfo() (*elfInfo, error) {
	if p.backend == nil || p.backend.ELF == "" {
		return nil, errors.New("no program")
	}
	return elfInfoFor(p.backend.ELF)
}

// elfInfoFor reads an ELF's symbols and line table, once.
func elfInfoFor(path string) (*elfInfo, error) {
	elfInfoCache.Lock()
	defer elfInfoCache.Unlock()
	if info, ok := elfInfoCache.m[path]; ok {
		return info, nil
	}
	info, err := loadELFInfo(path)
	if err != nil {
		return nil, err
	}
	elfInfoCache.m[path] = info
	return info, nil
}

// maxFunctionInstructions bounds one disassembly: a 16 KB function.
const maxFunctionInstructions = 8192

type disassembledInstruction struct {
	Address     string `json:"address"`
	Instruction string `json:"instruction"`
	Bytes       string `json:"bytes,omitempty"`
	Path        string `json:"path,omitempty"`
	Line        int    `json:"line,omitempty"`
}

// handleELFRequest serves sigo/symbols and sigo/disassemble; it reports
// whether m was one.
func (p *Proxy) handleELFRequest(m *Message) bool {
	switch m.Command {
	case "sigo/symbols":
		go func() {
			info, err := p.elfInfo()
			if err != nil {
				p.respond(m, false, err.Error(), nil)
				return
			}
			p.respond(m, true, "", map[string]any{"symbols": info.symbols})
		}()
		return true
	case "sigo/disassemble":
		var args struct {
			Address json.RawMessage `json:"address"`
			Before  bool            `json:"before"`
		}
		_ = json.Unmarshal(m.Arguments, &args)
		addr, err := parseAddress(args.Address)
		if err != nil {
			p.respond(m, false, "bad sigo/disassemble address: "+err.Error(), nil)
			return true
		}
		go p.disassemble(m, addr, args.Before)
		return true
	}
	return false
}

func (p *Proxy) disassemble(m *Message, addr uint64, before bool) {
	info, err := p.elfInfo()
	if err != nil {
		p.respond(m, false, err.Error(), nil)
		return
	}
	name, start, end, count := "", addr, uint64(0), 64
	switch fn, ok := info.function(addr - 1); {
	case before && addr == 0:
		p.respond(m, true, "", map[string]any{"name": "", "start": 0, "end": 0, "instructions": []disassembledInstruction{}})
		return
	case before && ok && fn.Size > 0:
		// The function that ends at addr (or holds it: up to addr).
		name, start, end = fn.Name, fn.Address, min(fn.Address+fn.Size, addr)
	case before:
		// What follows the previous function, aligned so an instruction
		// starts there.
		start = max(info.previousEnd(addr), addr-min(addr, beforeWindow)) &^ 3
		end = addr
	default:
		if fn, ok := info.function(addr); ok && fn.Size > 0 {
			name, start, end = fn.Name, fn.Address, fn.Address+fn.Size
		}
	}
	if end != 0 {
		// At least 2 bytes an instruction.
		count = min(int((end-start)/2)+1, maxFunctionInstructions)
	}
	if end != 0 && start >= end {
		p.respond(m, true, "", map[string]any{"name": name, "start": start, "end": start, "instructions": []disassembledInstruction{}})
		return
	}
	args, _ := json.Marshal(map[string]any{
		"memoryReference": fmt.Sprintf("%#x", start), "instructionCount": count, "resolveSymbols": false,
	})
	r := p.call("disassemble", args, 30*time.Second)
	if r == nil || r.Success == nil || !*r.Success {
		p.respond(m, false, "disassembling: "+messageOf(r), nil)
		return
	}
	var body struct {
		Instructions []struct {
			Address          string `json:"address"`
			Instruction      string `json:"instruction"`
			InstructionBytes string `json:"instructionBytes"`
		} `json:"instructions"`
	}
	_ = json.Unmarshal(r.Body, &body)
	out := make([]disassembledInstruction, 0, len(body.Instructions))
	for _, in := range body.Instructions {
		a, err := strconv.ParseUint(strings.TrimPrefix(in.Address, "0x"), 16, 64)
		if err != nil {
			continue
		}
		if end != 0 && a >= end {
			break
		}
		d := disassembledInstruction{Address: in.Address, Instruction: in.Instruction, Bytes: in.InstructionBytes}
		if info.isData(a) {
			d.Instruction = dataDirective(in.InstructionBytes)
		} else {
			d.Path, d.Line = info.lineFor(a)
		}
		out = append(out, d)
	}
	if end == 0 && len(out) > 0 {
		last, _ := strconv.ParseUint(strings.TrimPrefix(out[len(out)-1].Address, "0x"), 16, 64)
		end = last + uint64(max(len(out[len(out)-1].Bytes)/2, 1))
	}
	p.respond(m, true, "", map[string]any{"name": name, "start": start, "end": end, "instructions": out})
}

// parseAddress reads an address given as a number or a string (hex with
// 0x, or decimal).
func parseAddress(raw json.RawMessage) (uint64, error) {
	var n uint64
	if json.Unmarshal(raw, &n) == nil {
		return n, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return 0, errors.New("missing")
	}
	return strconv.ParseUint(strings.TrimSpace(s), 0, 64)
}
