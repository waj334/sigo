package elfimg

import (
	"debug/elf"
	"fmt"
	"io"
	"sort"
	"strings"
)

// SectionUsage describes a single allocatable ELF section's footprint.
type SectionUsage struct {
	Name   string `json:"name"`
	Image  string `json:"image,omitempty"`
	VMA    uint64 `json:"vma"`
	LMA    uint64 `json:"lma"`
	Size   uint64 `json:"size"`
	NoBits bool   `json:"noBits,omitempty"`
	Write  bool   `json:"write,omitempty"`
	Exec   bool   `json:"exec,omitempty"`
}

// RegionUsage summarizes how many bytes of a target memory region are occupied.
type RegionUsage struct {
	Name        string             `json:"name"`
	Origin      uint64             `json:"origin"`
	Used        uint64             `json:"used"`
	Size        uint64             `json:"size,omitempty"`
	Percent     float64            `json:"percent,omitempty"`
	NonVolatile bool               `json:"nonVolatile,omitempty"`
	Images      []ImageRegionUsage `json:"images,omitempty"`
}

// ImageRegionUsage records one firmware image's contribution to a memory region.
type ImageRegionUsage struct {
	Name  string `json:"name"`
	CPU   string `json:"cpu,omitempty"`
	Used  uint64 `json:"used"`
	Index int    `json:"index"`
}

// SizeReport contains both classic Berkeley size totals and per-region usage.
type SizeReport struct {
	Path            string         `json:"path"`
	CPU             string         `json:"cpu,omitempty"`
	CompilerVersion string         `json:"compilerVersion,omitempty"`
	Optimization    string         `json:"optimization,omitempty"`
	Text            uint64         `json:"text"`
	Data            uint64         `json:"data"`
	BSS             uint64         `json:"bss"`
	Total           uint64         `json:"total"`
	Regions         []RegionUsage  `json:"regions,omitempty"`
	Sections        []SectionUsage `json:"sections,omitempty"`
}

type addrSpan struct {
	start uint64
	end   uint64
}

func mergeSpans(spans []addrSpan) []addrSpan {
	if len(spans) == 0 {
		return nil
	}
	sort.Slice(spans, func(i, j int) bool {
		if spans[i].start != spans[j].start {
			return spans[i].start < spans[j].start
		}
		return spans[i].end < spans[j].end
	})
	merged := []addrSpan{spans[0]}
	for _, s := range spans[1:] {
		last := &merged[len(merged)-1]
		if s.start <= last.end {
			if s.end > last.end {
				last.end = s.end
			}
		} else {
			merged = append(merged, s)
		}
	}
	return merged
}

func overlapBytes(spans []addrSpan, origin, size uint64) uint64 {
	if size == 0 {
		return 0
	}
	rStart := origin
	rEnd := origin + size
	var total uint64
	for _, s := range spans {
		lo := s.start
		if rStart > lo {
			lo = rStart
		}
		hi := s.end
		if rEnd < hi {
			hi = rEnd
		}
		if hi > lo {
			total += hi - lo
		}
	}
	return total
}

func filterSubRegions(memories []MemoryRegion) []MemoryRegion {
	if len(memories) <= 1 {
		return memories
	}
	out := make([]MemoryRegion, 0, len(memories))
	for i, m := range memories {
		if m.Size == 0 {
			continue
		}
		isSubRegion := false
		for j, other := range memories {
			if i == j || other.Size <= m.Size || other.NonVolatile != m.NonVolatile {
				continue
			}
			if m.Origin >= other.Origin && (m.Origin+m.Size) <= (other.Origin+other.Size) {
				isSubRegion = true
				break
			}
		}
		if !isSubRegion {
			out = append(out, m)
		}
	}
	return out
}

// AnalyzeSize computes Flash/RAM/external memory consumption for an ELF file.
// extraRegions allows callers to supply external flash regions (e.g. from .FLM loaders).
func AnalyzeSize(elfPath string, meta *TargetMetadata, extraRegions []MemoryRegion) (*SizeReport, error) {
	f, err := elf.Open(elfPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	if meta == nil {
		meta, _ = ReadTargetMetadata(elfPath)
	}

	report := &SizeReport{Path: elfPath}
	if meta != nil {
		report.CPU = meta.CPU
		report.CompilerVersion = meta.CompilerVersion
		report.Optimization = meta.Optimization
	}

	// Collect PT_LOAD headers to map section file offsets to LMA (physical load address).
	var loadProgs []*elf.Prog
	for _, p := range f.Progs {
		if p.Type == elf.PT_LOAD {
			loadProgs = append(loadProgs, p)
		}
	}

	resolveLMA := func(sec *elf.Section) uint64 {
		if sec.Type == elf.SHT_NOBITS {
			return sec.Addr
		}
		for _, p := range loadProgs {
			if p.Filesz > 0 && sec.Offset >= p.Off && (sec.Offset+sec.Size) <= (p.Off+p.Filesz) {
				return p.Paddr + (sec.Offset - p.Off)
			}
			if sec.Addr >= p.Vaddr && (sec.Addr+sec.Size) <= (p.Vaddr+p.Memsz) {
				return p.Paddr + (sec.Addr - p.Vaddr)
			}
		}
		return sec.Addr
	}

	var occupied []addrSpan
	for _, sec := range f.Sections {
		if sec.Flags&elf.SHF_ALLOC == 0 || sec.Size == 0 {
			continue
		}
		noBits := sec.Type == elf.SHT_NOBITS
		writable := sec.Flags&elf.SHF_WRITE != 0
		exec := sec.Flags&elf.SHF_EXECINSTR != 0
		lma := resolveLMA(sec)

		switch {
		case noBits:
			report.BSS += sec.Size
		case exec:
			report.Text += sec.Size
		case writable:
			report.Data += sec.Size
		default:
			report.Text += sec.Size
		}

		report.Sections = append(report.Sections, SectionUsage{
			Name:   sec.Name,
			VMA:    sec.Addr,
			LMA:    lma,
			Size:   sec.Size,
			NoBits: noBits,
			Write:  writable,
			Exec:   exec,
		})

		occupied = append(occupied, addrSpan{start: sec.Addr, end: sec.Addr + sec.Size})
		if !noBits && lma != sec.Addr {
			occupied = append(occupied, addrSpan{start: lma, end: lma + sec.Size})
		}
	}
	// Fallback for section-stripped ELFs: derive usage directly from PT_LOAD program headers.
	if len(report.Sections) == 0 {
		for _, p := range loadProgs {
			if p.Memsz == 0 {
				continue
			}
			if p.Flags&elf.PF_W != 0 {
				report.Data += p.Filesz
				if p.Memsz > p.Filesz {
					report.BSS += p.Memsz - p.Filesz
				}
			} else {
				report.Text += p.Filesz
			}
			occupied = append(occupied, addrSpan{start: p.Vaddr, end: p.Vaddr + p.Memsz})
			if p.Filesz > 0 && p.Paddr != p.Vaddr {
				occupied = append(occupied, addrSpan{start: p.Paddr, end: p.Paddr + p.Filesz})
			}
		}
	}
	report.Total = report.Text + report.Data + report.BSS
	occupied = mergeSpans(occupied)

	var regions []MemoryRegion
	if meta != nil {
		regions = append(regions, filterSubRegions(meta.Memories)...)
	}
	for _, ext := range extraRegions {
		duplicate := false
		for _, existing := range regions {
			if existing.Origin == ext.Origin && existing.Size == ext.Size {
				duplicate = true
				break
			}
		}
		if !duplicate {
			regions = append(regions, ext)
		}
	}

	for _, r := range regions {
		used := overlapBytes(occupied, r.Origin, r.Size)
		// Always show primary Flash/RAM regions and any region with non-zero usage.
		isPrimary := meta != nil && (strings.EqualFold(r.Name, meta.DefaultTextRegion) || strings.EqualFold(r.Name, meta.DefaultRAMRegion))
		if used == 0 && !isPrimary && !r.NonVolatile {
			continue
		}
		var pct float64
		if r.Size > 0 {
			pct = (float64(used) / float64(r.Size)) * 100.0
		}
		report.Regions = append(report.Regions, RegionUsage{
			Name:        r.Name,
			Origin:      r.Origin,
			Used:        used,
			Size:        r.Size,
			Percent:     pct,
			NonVolatile: r.NonVolatile,
		})
	}

	// Surface any allocatable sections outside known regions (e.g. external QSPI when no .FLM was supplied).
	for _, sec := range report.Sections {
		checkAddr := func(addr uint64, label string) {
			for _, r := range regions {
				if r.Contains(addr, sec.Size) {
					return
				}
			}
			for i := range report.Regions {
				if report.Regions[i].Size == 0 && report.Regions[i].Name == label {
					report.Regions[i].Used += sec.Size
					return
				}
			}
			name := sec.Name
			if name == "" {
				name = fmt.Sprintf("0x%08x", addr)
			}
			report.Regions = append(report.Regions, RegionUsage{
				Name:   name,
				Origin: addr,
				Used:   sec.Size,
			})
		}
		checkAddr(sec.VMA, sec.Name)
	}

	return report, nil
}

// FormatBytes renders byte counts in human-friendly B / KB / MB alongside exact bytes when needed.
func FormatBytes(b uint64) string {
	switch {
	case b >= 1024*1024 && b%(1024*1024) == 0:
		return fmt.Sprintf("%d MB", b/(1024*1024))
	case b >= 1024*1024:
		return fmt.Sprintf("%.2f MB", float64(b)/(1024.0*1024.0))
	case b >= 1024:
		return fmt.Sprintf("%.1f KB", float64(b)/1024.0)
	default:
		return fmt.Sprintf("%d B", b)
	}
}

// PrintTable writes a formatted human-readable memory report to w.
func (r *SizeReport) PrintTable(w io.Writer, includeSections bool) {
	if r.CPU != "" {
		header := fmt.Sprintf("Memory usage for %s (target: %s", r.Path, r.CPU)
		if r.Optimization != "" {
			header += fmt.Sprintf(", -O%s", r.Optimization)
		}
		header += "):"
		fmt.Fprintln(w, header)
	} else {
		fmt.Fprintf(w, "Memory usage for %s:\n", r.Path)
	}

	if len(r.Regions) > 0 {
		regionWidth := 16
		for _, reg := range r.Regions {
			if len(reg.Name) > regionWidth {
				regionWidth = len(reg.Name)
			}
		}
		fmt.Fprintf(w, "  %-*s %-12s %12s %12s %9s\n", regionWidth, "REGION", "ORIGIN", "USED", "SIZE", "USAGE")
		for _, reg := range r.Regions {
			if reg.Size > 0 {
				fmt.Fprintf(w, "  %-*s 0x%08X   %12s %12s %8.1f%%\n",
					regionWidth, reg.Name, reg.Origin, FormatBytes(reg.Used), FormatBytes(reg.Size), reg.Percent)
			} else {
				fmt.Fprintf(w, "  %-*s 0x%08X   %12s %12s %9s\n",
					regionWidth, reg.Name, reg.Origin, FormatBytes(reg.Used), "-", "-")
			}
		}
	}

	fmt.Fprintf(w, "  Sections: text=%d B (%s)  data=%d B (%s)  bss=%d B (%s)\n",
		r.Text, FormatBytes(r.Text),
		r.Data, FormatBytes(r.Data),
		r.BSS, FormatBytes(r.BSS))

	if includeSections && len(r.Sections) > 0 {
		fmt.Fprintln(w)
		fmt.Fprintf(w, "  %-24s %-12s %-12s %12s  %s\n", "SECTION", "VMA", "LMA", "SIZE", "TYPE")
		for _, s := range r.Sections {
			kind := "rodata"
			switch {
			case s.NoBits:
				kind = "bss (nobits)"
			case s.Exec:
				kind = "code"
			case s.Write:
				kind = "data"
			}
			fmt.Fprintf(w, "  %-24s 0x%08X   0x%08X   %10d B  %s\n", s.Name, s.VMA, s.LMA, s.Size, kind)
		}
	}
}

// MergeSizeReports combines several images' reports (a multi-core target's,
// each Path naming its image) into one: totals summed, sections tagged with
// their image, and one region row per physical memory range holding each
// image's contribution. One report is returned as is.
func MergeSizeReports(reports []*SizeReport) *SizeReport {
	if len(reports) == 0 {
		return nil
	}
	if len(reports) == 1 {
		return reports[0]
	}
	out := &SizeReport{Path: "all firmware images"}
	regions := make(map[string]int)
	for imageIndex, rep := range reports {
		if rep == nil {
			continue
		}
		out.Text += rep.Text
		out.Data += rep.Data
		out.BSS += rep.BSS
		out.Total += rep.Total
		for _, sec := range rep.Sections {
			sec.Image = rep.Path
			out.Sections = append(out.Sections, sec)
		}
		for _, reg := range rep.Regions {
			key := fmt.Sprintf("%s:%x:%x:%t", reg.Name, reg.Origin, reg.Size, reg.NonVolatile)
			i, ok := regions[key]
			if !ok {
				i = len(out.Regions)
				regions[key] = i
				out.Regions = append(out.Regions, RegionUsage{Name: reg.Name, Origin: reg.Origin, Size: reg.Size, NonVolatile: reg.NonVolatile})
			}
			out.Regions[i].Used += reg.Used
			out.Regions[i].Images = append(out.Regions[i].Images, ImageRegionUsage{Name: rep.Path, CPU: rep.CPU, Used: reg.Used, Index: imageIndex})
		}
	}
	for i := range out.Regions {
		reg := &out.Regions[i]
		if reg.Size > 0 {
			reg.Percent = float64(reg.Used) * 100 / float64(reg.Size)
		}
	}
	return out
}
