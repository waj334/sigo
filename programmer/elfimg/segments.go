package elfimg

import (
	"bytes"
	"cmp"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

type ImageFormat string

const (
	FormatELF ImageFormat = "elf"
	FormatBin ImageFormat = "bin"
	FormatHex ImageFormat = "hex"
	FormatUF2 ImageFormat = "uf2"
)

// Segment is a contiguous loadable non-volatile memory payload.
type Segment struct {
	Addr     uint64
	Data     []byte
	Region   string
	Sections []string
	External bool
}

// ExternalRange describes an external flash bank (e.g. QSPI via CMSIS .FLM or DFU).
type ExternalRange struct {
	Name   string
	Origin uint64
	Size   uint64
}

func (e ExternalRange) Contains(addr, size uint64) bool {
	if e.Size == 0 {
		return false
	}
	end := e.Origin + e.Size
	segEnd := addr + size
	return addr >= e.Origin && segEnd >= addr && segEnd <= end
}

// DetectFormat inspects file magic bytes first and falls back to file extension.
func DetectFormat(path string) (ImageFormat, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()

	var header [8]byte
	n, _ := io.ReadFull(f, header[:])
	if n >= 4 && bytes.Equal(header[:4], []byte{0x7f, 'E', 'L', 'F'}) {
		return FormatELF, nil
	}
	if n >= 8 &&
		binary.LittleEndian.Uint32(header[0:4]) == uf2MagicStart0 &&
		binary.LittleEndian.Uint32(header[4:8]) == uf2MagicStart1 {
		return FormatUF2, nil
	}

	switch strings.ToLower(filepath.Ext(path)) {
	case ".elf", ".axf", ".out":
		return FormatELF, nil
	case ".uf2":
		return FormatUF2, nil
	case ".hex", ".ihex":
		return FormatHex, nil
	case ".bin":
		return FormatBin, nil
	}

	if n >= 1 && header[0] == ':' {
		return FormatHex, nil
	}
	return FormatBin, nil
}

// InspectResult holds the parsed loadable segments of an ELF image.
type InspectResult struct {
	Entry    uint64
	Segments []Segment
	Unmapped []Segment
}

// InspectELF extracts loadable NVM PT_LOAD segments from elfPath, classifying
// each against internal Memories and External flash banks and coalescing
// contiguous/same-bank segments with 0xFF padding so sector erases never
// clobber adjacent sections (such as .text + .data LMA).
func InspectELF(elfPath string, memories []MemoryRegion, external []ExternalRange, skipSpecs []string) (*InspectResult, error) {
	f, err := elf.Open(elfPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	res := &InspectResult{Entry: f.Entry}

	// Collect allocatable section file/VMA ranges for naming diagnostics and skip matching.
	type secSpan struct {
		name   string
		offset uint64
		size   uint64
		vaddr  uint64
	}
	var secs []secSpan
	for _, s := range f.Sections {
		if s.Flags&elf.SHF_ALLOC == 0 || s.Type == elf.SHT_NOBITS || s.Size == 0 {
			continue
		}
		secs = append(secs, secSpan{
			name:   s.Name,
			offset: s.Offset,
			size:   s.Size,
			vaddr:  s.Addr,
		})
	}

	hasNVMDefs := false
	for _, m := range memories {
		if m.NonVolatile {
			hasNVMDefs = true
			break
		}
	}

	var rawNVM []Segment
	var rawRAM []Segment

	for _, p := range f.Progs {
		if p.Type != elf.PT_LOAD || p.Filesz == 0 {
			continue
		}
		data := make([]byte, p.Filesz)
		if _, err := p.ReadAt(data, 0); err != nil {
			return nil, fmt.Errorf("reading PT_LOAD segment at 0x%x: %w", p.Paddr, err)
		}

		var secNames []string
		for _, s := range secs {
			if s.offset >= p.Off && s.offset+s.size <= p.Off+p.Filesz {
				secNames = append(secNames, s.name)
			}
		}

		seg := Segment{
			Addr:     p.Paddr,
			Data:     data,
			Sections: secNames,
		}

		// Classify against external banks first.
		matchedExternal := false
		for _, ext := range external {
			if ext.Contains(seg.Addr, uint64(len(seg.Data))) {
				seg.Region = ext.Name
				seg.External = true
				matchedExternal = true
				break
			}
		}
		if matchedExternal {
			if !matchesSkipSpec(seg, skipSpecs) {
				rawNVM = append(rawNVM, seg)
			}
			continue
		}

		if len(memories) == 0 || !hasNVMDefs {
			// Target memory map unknown; treat loadable segment as flashable.
			if !matchesSkipSpec(seg, skipSpecs) {
				rawNVM = append(rawNVM, seg)
			}
			continue
		}

		// Match against known internal NonVolatile or RAM regions.
		// Pick the smallest containing region (e.g. FLASH1 vs combined FLASH)
		// or prefer the combined region for coalescing by using the largest
		// containing NonVolatile region.
		var matchedNVM *MemoryRegion
		matchedVolatile := false
		for i := range memories {
			m := &memories[i]
			if !m.Contains(seg.Addr, uint64(len(seg.Data))) {
				continue
			}
			if m.NonVolatile {
				if matchedNVM == nil || m.Size > matchedNVM.Size {
					matchedNVM = m
				}
			} else {
				matchedVolatile = true
			}
		}

		if matchedNVM != nil {
			seg.Region = matchedNVM.Name
			if !matchesSkipSpec(seg, skipSpecs) {
				rawNVM = append(rawNVM, seg)
			}
		} else if matchedVolatile {
			rawRAM = append(rawRAM, seg)
		} else {
			if !matchesSkipSpec(seg, skipSpecs) {
				res.Unmapped = append(res.Unmapped, seg)
			}
		}
	}

	if len(rawNVM) == 0 && len(res.Unmapped) == 0 && len(rawRAM) > 0 {
		// Pure RAM image (e.g. SRAM-linked test or bootloader applet).
		for _, seg := range rawRAM {
			if !matchesSkipSpec(seg, skipSpecs) {
				rawNVM = append(rawNVM, seg)
			}
		}
	}

	res.Segments = coalesceSegments(rawNVM)
	return res, nil
}

func matchesSkipSpec(seg Segment, skipSpecs []string) bool {
	if len(skipSpecs) == 0 {
		return false
	}
	for _, raw := range skipSpecs {
		spec := strings.TrimSpace(raw)
		if spec == "" {
			continue
		}
		if seg.Region != "" && strings.EqualFold(seg.Region, spec) {
			return true
		}
		for _, sec := range seg.Sections {
			if strings.EqualFold(sec, spec) || strings.EqualFold(strings.TrimPrefix(sec, "."), strings.TrimPrefix(spec, ".")) {
				return true
			}
		}
		if addr, err := strconv.ParseUint(spec, 0, 64); err == nil {
			if seg.Addr == addr || (addr >= seg.Addr && addr < seg.Addr+uint64(len(seg.Data))) {
				return true
			}
		}
	}
	return false
}

// coalesceSegments sorts segments by address and merges segments belonging to
// the same region (or within 64 KiB when region names are empty) using 0xFF
// erased-byte padding for small alignment gaps.
func coalesceSegments(segs []Segment) []Segment {
	if len(segs) <= 1 {
		return segs
	}
	sorted := slices.Clone(segs)
	slices.SortFunc(sorted, func(a, b Segment) int {
		return cmp.Compare(a.Addr, b.Addr)
	})

	const maxUnregionedGap = 64 * 1024
	const maxRegionedGap = 256 * 1024

	out := make([]Segment, 0, len(sorted))
	cur := sorted[0]
	for _, next := range sorted[1:] {
		curEnd := cur.Addr + uint64(len(cur.Data))
		sameBank := cur.External == next.External &&
			((cur.Region != "" && cur.Region == next.Region) || (cur.Region == "" && next.Region == ""))
		maxGap := uint64(maxUnregionedGap)
		if cur.Region != "" && cur.Region == next.Region {
			maxGap = maxRegionedGap
		}

		if sameBank && next.Addr >= curEnd && next.Addr-curEnd <= maxGap {
			gap := int(next.Addr - curEnd)
			merged := make([]byte, len(cur.Data)+gap+len(next.Data))
			copy(merged, cur.Data)
			for i := len(cur.Data); i < len(cur.Data)+gap; i++ {
				merged[i] = 0xFF
			}
			copy(merged[len(cur.Data)+gap:], next.Data)
			cur.Data = merged
			for _, sec := range next.Sections {
				if !slices.Contains(cur.Sections, sec) {
					cur.Sections = append(cur.Sections, sec)
				}
			}
			continue
		}

		out = append(out, cur)
		cur = next
	}
	out = append(out, cur)
	return out
}

// MatchingSectionsForSkip returns the exact ELF section names in elfPath that
// match skipSpecs (by section name, region, or address) so ELF-based programmers
// can stage a copy with llvm-objcopy --remove-section.
func MatchingSectionsForSkip(elfPath string, external []ExternalRange, skipSpecs []string) ([]string, error) {
	if len(skipSpecs) == 0 {
		return nil, nil
	}
	f, err := elf.Open(elfPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var remove []string
	for _, s := range f.Sections {
		if s.Flags&elf.SHF_ALLOC == 0 || s.Name == "" {
			continue
		}
		seg := Segment{
			Addr:     s.Addr,
			Data:     make([]byte, 0),
			Sections: []string{s.Name},
		}
		for _, ext := range external {
			if ext.Contains(s.Addr, s.Size) {
				seg.Region = ext.Name
				seg.External = true
				break
			}
		}
		for _, raw := range skipSpecs {
			spec := strings.TrimSpace(raw)
			if spec == "" {
				continue
			}
			if strings.EqualFold(s.Name, spec) ||
				strings.EqualFold(strings.TrimPrefix(s.Name, "."), strings.TrimPrefix(spec, ".")) ||
				(seg.Region != "" && strings.EqualFold(seg.Region, spec)) {
				remove = append(remove, s.Name)
				break
			}
			if addr, parseErr := strconv.ParseUint(spec, 0, 64); parseErr == nil {
				if s.Addr >= addr && (s.Addr == addr || (seg.Region != "" && addr == s.Addr)) {
					remove = append(remove, s.Name)
					break
				}
				for _, ext := range external {
					if ext.Origin == addr && ext.Contains(s.Addr, s.Size) {
						remove = append(remove, s.Name)
						break
					}
				}
			}
		}
	}
	return remove, nil
}

// StageFilteredELF runs objcopy --remove-section for each section in removeSecs
// and writes the resulting ELF to dstPath.
func StageFilteredELF(objcopy, srcPath, dstPath string, removeSecs []string) error {
	args := make([]string, 0, len(removeSecs)*2+2)
	for _, sec := range removeSecs {
		args = append(args, "--remove-section="+sec)
	}
	args = append(args, srcPath, dstPath)
	cmd := exec.Command(objcopy, args...)
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("%s failed: %w\n%s", cmd.String(), err, strings.TrimSpace(string(out)))
	}
	return nil
}
