package middleware

import (
	"fmt"
	"sort"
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
