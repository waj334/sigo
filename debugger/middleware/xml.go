package middleware

import (
	"context"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

type memInterval struct {
	start       uint64
	end         uint64
	nonVolatile bool
}

// SynthesizeMemoryMapXML generates a GDB `qXfer:memory-map:read` XML document
// from `.sigo.target` memory regions, coalescing overlapping/alias regions
// (such as STM32H7 `FLASH` overlapping `FLASH1` + `FLASH2`) so GDB accepts the
// memory map without overlap warnings. Returns "" if meta has no memories.
func SynthesizeMemoryMapXML(meta *elfimg.TargetMetadata) string {
	if meta == nil || len(meta.Memories) == 0 {
		return ""
	}

	raw := make([]memInterval, 0, len(meta.Memories))
	for _, m := range meta.Memories {
		if m.Size == 0 || m.Origin+m.Size < m.Origin {
			continue
		}
		raw = append(raw, memInterval{
			start:       m.Origin,
			end:         m.Origin + m.Size,
			nonVolatile: m.NonVolatile,
		})
	}
	if len(raw) == 0 {
		return ""
	}

	sort.Slice(raw, func(i, j int) bool {
		if raw[i].start != raw[j].start {
			return raw[i].start < raw[j].start
		}
		if raw[i].end != raw[j].end {
			return raw[i].end > raw[j].end
		}
		return raw[i].nonVolatile && !raw[j].nonVolatile
	})

	// Coalesce overlapping intervals (preferring nonVolatile=true if a flash
	// region overlaps an alias).
	merged := make([]memInterval, 0, len(raw))
	for _, cur := range raw {
		if len(merged) == 0 {
			merged = append(merged, cur)
			continue
		}
		last := &merged[len(merged)-1]
		if cur.start < last.end || (cur.start == last.end && cur.nonVolatile == last.nonVolatile) {
			if cur.nonVolatile != last.nonVolatile && cur.start < last.end {
				// Overlapping regions of different types: merge or trim cur.start to last.end.
				if cur.end <= last.end {
					continue
				}
				cur.start = last.end
				merged = append(merged, cur)
				continue
			}
			if cur.end > last.end {
				last.end = cur.end
			}
			continue
		}
		merged = append(merged, cur)
	}

	var b strings.Builder
	b.WriteString(`<?xml version="1.0"?>` + "\n")
	b.WriteString(`<!DOCTYPE memory-map PUBLIC "+//IDN gnu.org//DTD GDB Memory Map V1.0//EN" "http://sourceware.org/gdb/gdb-memory-map.dtd">` + "\n")
	b.WriteString("<memory-map>\n")
	for _, iv := range merged {
		size := iv.end - iv.start
		if size == 0 {
			continue
		}
		if iv.nonVolatile {
			// Default 4 KB erase block size when only region bounds are present;
			// tells GDB to use hardware breakpoints in XIP Flash ranges.
			blockSize := uint64(0x1000)
			if size < blockSize {
				blockSize = size
			}
			fmt.Fprintf(&b, "  <memory type=\"flash\" start=\"0x%x\" length=\"0x%x\">\n", iv.start, size)
			fmt.Fprintf(&b, "    <property name=\"blocksize\">0x%x</property>\n", blockSize)
			b.WriteString("  </memory>\n")
		} else {
			fmt.Fprintf(&b, "  <memory type=\"ram\" start=\"0x%x\" length=\"0x%x\"/>\n", iv.start, size)
		}
	}
	b.WriteString("</memory-map>\n")
	return b.String()
}

// SynthesizeTargetXML generates a minimal GDB `target.xml` description from
// `.sigo.target` metadata for backends that do not provide their own XML.
func SynthesizeTargetXML(meta *elfimg.TargetMetadata) string {
	if meta == nil {
		return ""
	}
	arch := strings.ToLower(meta.Arch)
	if strings.HasPrefix(arch, "riscv") {
		var b strings.Builder
		b.WriteString(`<?xml version="1.0"?>` + "\n")
		b.WriteString(`<!DOCTYPE target SYSTEM "gdb-target.dtd">` + "\n")
		b.WriteString("<target version=\"1.0\">\n")
		b.WriteString("  <architecture>riscv:rv32</architecture>\n")
		b.WriteString("  <feature name=\"org.gnu.gdb.riscv.cpu\">\n")
		abiNames := []string{
			"zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
			"fp", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
			"a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
			"s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
		}
		for i, n := range abiNames {
			fmt.Fprintf(&b, "    <reg name=\"%s\" bitsize=\"32\" regnum=\"%d\"/>\n", n, i)
		}
		b.WriteString("    <reg name=\"pc\" bitsize=\"32\" regnum=\"32\" type=\"code_ptr\"/>\n")
		b.WriteString("  </feature>\n")
		b.WriteString("</target>\n")
		return b.String()
	}

	// Default ARM Cortex-M profile
	hasFPU := strings.EqualFold(meta.Float, "hardfp")
	var b strings.Builder
	b.WriteString(`<?xml version="1.0"?>` + "\n")
	b.WriteString(`<!DOCTYPE target SYSTEM "gdb-target.dtd">` + "\n")
	b.WriteString("<target version=\"1.0\">\n")
	b.WriteString("  <architecture>arm</architecture>\n")
	b.WriteString("  <feature name=\"org.gnu.gdb.arm.m-profile\">\n")
	for i := 0; i <= 12; i++ {
		fmt.Fprintf(&b, "    <reg name=\"r%d\" bitsize=\"32\" regnum=\"%d\"/>\n", i, i)
	}
	b.WriteString("    <reg name=\"sp\" bitsize=\"32\" regnum=\"13\" type=\"data_ptr\"/>\n")
	b.WriteString("    <reg name=\"lr\" bitsize=\"32\" regnum=\"14\"/>\n")
	b.WriteString("    <reg name=\"pc\" bitsize=\"32\" regnum=\"15\" type=\"code_ptr\"/>\n")
	b.WriteString("    <reg name=\"xpsr\" bitsize=\"32\" regnum=\"16\"/>\n")
	b.WriteString("  </feature>\n")
	if hasFPU {
		b.WriteString("  <feature name=\"org.gnu.gdb.arm.m-profile-vfp\">\n")
		for i := 0; i < 32; i++ {
			fmt.Fprintf(&b, "    <reg name=\"s%d\" bitsize=\"32\" type=\"ieee_single\" regnum=\"%d\"/>\n", i, 17+i)
		}
		b.WriteString("    <reg name=\"fpscr\" bitsize=\"32\" type=\"int\" regnum=\"49\"/>\n")
		b.WriteString("  </feature>\n")
	}
	b.WriteString("</target>\n")
	return b.String()
}

// SynthesizeStubTargetXML is SynthesizeTargetXML for SiGo's GDB stub, which
// also reports msp and psp after the core and FPU registers: on a core
// stopped in an interrupt handler, psp is the running goroutine's stack.
func SynthesizeStubTargetXML(meta *elfimg.TargetMetadata) string {
	x := SynthesizeTargetXML(meta)
	if !strings.Contains(x, "org.gnu.gdb.arm.m-profile\"") {
		return x
	}
	next := 17
	if strings.Contains(x, "org.gnu.gdb.arm.m-profile-vfp") {
		next = 50
	}
	sys := fmt.Sprintf("  <feature name=\"org.gnu.gdb.arm.m-system\">\n"+
		"    <reg name=\"msp\" bitsize=\"32\" regnum=\"%d\" type=\"data_ptr\"/>\n"+
		"    <reg name=\"psp\" bitsize=\"32\" regnum=\"%d\" type=\"data_ptr\"/>\n"+
		"  </feature>\n", next, next+1)
	return strings.Replace(x, "</target>\n", sys+"</target>\n", 1)
}

// mergedUpstreamMemoryMap reads the upstream's whole memory map and adds the
// regions of this session's own view (the chip's memories and the image's
// linked segments, such as a heap in external SDRAM) that no upstream region
// overlaps. A server that builds its map from the chip and its flash loaders
// leaves those out, and GDB refuses to read outside the map. The upstream's
// own entries, with their flash block sizes, are kept as they are.
func (h *Handler) mergedUpstreamMemoryMap(ctx context.Context) (string, error) {
	if h.memMapXML != "" {
		return h.memMapXML, nil
	}
	var doc strings.Builder
	for {
		rep, err := h.callUpstreamString(ctx, fmt.Sprintf("qXfer:memory-map:read::%x,%x", doc.Len(), 0x400))
		if err != nil {
			return "", err
		}
		if rep == "" || (rep[0] != 'm' && rep[0] != 'l') {
			return "", nil
		}
		doc.WriteString(rep[1:])
		if rep[0] == 'l' {
			break
		}
	}
	var meta *elfimg.TargetMetadata
	if h.syms != nil {
		meta = h.syms.TargetMeta
	}
	h.memMapXML = mergeMemoryMapXML(doc.String(), meta)
	return h.memMapXML, nil
}

var memoryEntryRE = regexp.MustCompile(`<memory\s[^>]*?start="(0x[0-9a-fA-F]+|\d+)"[^>]*?length="(0x[0-9a-fA-F]+|\d+)"`)

// mergeMemoryMapXML adds meta's memories that overlap no region of the
// memory-map document upstream to it, before its closing tag.
func mergeMemoryMapXML(upstream string, meta *elfimg.TargetMetadata) string {
	end := strings.LastIndex(upstream, "</memory-map>")
	if meta == nil || end < 0 {
		return upstream
	}
	var have []memInterval
	for _, m := range memoryEntryRE.FindAllStringSubmatch(upstream, -1) {
		start, err1 := strconv.ParseUint(m[1], 0, 64)
		length, err2 := strconv.ParseUint(m[2], 0, 64)
		if err1 == nil && err2 == nil && length > 0 {
			have = append(have, memInterval{start: start, end: start + length})
		}
	}
	var extra strings.Builder
	for _, r := range meta.Memories {
		start, stop := r.Origin, r.Origin+r.Size
		if r.Size == 0 || stop < start {
			continue
		}
		overlaps := false
		for _, iv := range have {
			if start < iv.end && iv.start < stop {
				overlaps = true
				break
			}
		}
		if overlaps {
			continue
		}
		kind := "ram"
		if r.NonVolatile {
			kind = "rom"
		}
		fmt.Fprintf(&extra, "<memory type=\"%s\" start=\"0x%x\" length=\"0x%x\"/>\n", kind, start, r.Size)
		have = append(have, memInterval{start: start, end: stop})
	}
	if extra.Len() == 0 {
		return upstream
	}
	return upstream[:end] + extra.String() + upstream[end:]
}
