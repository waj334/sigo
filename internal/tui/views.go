package tui

import (
	"fmt"
	"sort"
	"strings"

	"github.com/charmbracelet/lipgloss"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// TargetItem is a decoupled view model for an MCU or emulator target.
type TargetItem struct {
	CPU        string
	Series     string
	Arch       string
	Core       string
	NumCores   int
	FPU        string
	FlashBytes uint64
	RAMBytes   uint64
	Package    string
	Programmer string
}

// DoctorItem represents a single diagnostic check row.
type DoctorItem struct {
	Name     string
	Status   string
	Required bool
	Detail   string
}

// EnvItem represents a resolved environment variable key/value pair.
type EnvItem struct {
	Key   string
	Value string
}

// cardInnerWidth computes the Lip Gloss .Width(...) value so a bordered card
// (2 border columns) spans the full terminal width without overflowing.
func cardInnerWidth(termWidth int) int {
	if termWidth <= 0 {
		termWidth = TerminalWidth()
	}
	return max(54, termWidth-2)
}

// RenderSizeReport renders a bordered Flash/RAM gauge card and optional ELF
// section breakdown table spanning the terminal width.
func RenderSizeReport(r *elfimg.SizeReport, includeSections bool, termWidth int) string {
	if r == nil {
		return ""
	}
	cardWidth := cardInnerWidth(termWidth)
	innerContentW := max(48, cardWidth-2) // account for horizontal Padding(0, 1)

	var b strings.Builder

	// Header line
	title := StyleTitle.Render("Memory Footprint")
	metaParts := []string{}
	if r.Path != "" {
		metaParts = append(metaParts, StyleAccent.Render(r.Path))
	}
	if r.CPU != "" {
		metaParts = append(metaParts, StyleSubtitle.Render("cpu:"+r.CPU))
	}
	if r.Optimization != "" {
		metaParts = append(metaParts, StyleSubtitle.Render("-O"+r.Optimization))
	}
	b.WriteString(title)
	if len(metaParts) > 0 {
		b.WriteString("  " + strings.Join(metaParts, StyleMuted.Render(" • ")))
	}
	b.WriteByte('\n')

	// Region gauges
	if len(r.Regions) > 0 {
		b.WriteByte('\n')
		nameW := 10
		for _, reg := range r.Regions {
			if len(reg.Name) > nameW {
				nameW = len(reg.Name)
			}
		}
		if nameW > 28 {
			nameW = 28
		}
		// Layout: "  FLASH " (8) + nameW + "  " (2) + barW + "  " (2) + "100.0%" (6) + "  " (2) + "999.9 KB / 999.9 KB" (21)
		barW := innerContentW - nameW - 43
		if barW < 12 {
			barW = 12
		}

		for _, reg := range r.Regions {
			kindTag := StyleSubtitle.Render("RAM  ")
			if reg.NonVolatile {
				kindTag = lipgloss.NewStyle().Foreground(ColorPurple).Bold(true).Render("FLASH")
			}
			name := fmt.Sprintf("%-*s", nameW, truncateStr(reg.Name, nameW))
			if reg.Size > 0 {
				bar := RenderGaugeBar(reg.Percent, barW)
				pctStyle := StyleSuccess
				switch {
				case reg.Percent >= 90:
					pctStyle = StyleDanger
				case reg.Percent >= 70:
					pctStyle = StyleWarn
				}
				pctStr := pctStyle.Render(fmt.Sprintf("%5.1f%%", reg.Percent))
				usageStr := fmt.Sprintf("%9s / %-9s", elfimg.FormatBytes(reg.Used), elfimg.FormatBytes(reg.Size))
				b.WriteString(fmt.Sprintf("  %s %s  %s  %s  %s\n",
					kindTag,
					StyleTitle.Render(name),
					bar,
					pctStr,
					StyleSubtitle.Render(usageStr),
				))
			} else {
				b.WriteString(fmt.Sprintf("  %s %s  %s  %s\n",
					StyleMuted.Render("EXT  "),
					StyleTitle.Render(name),
					StyleMuted.Render(fmt.Sprintf("0x%08X", reg.Origin)),
					StyleSubtitle.Render(elfimg.FormatBytes(reg.Used)),
				))
			}
		}
	}

	// Berkeley section totals
	b.WriteByte('\n')
	codeBadge := lipgloss.NewStyle().Foreground(ColorAccent).Bold(true).Render("text")
	dataBadge := lipgloss.NewStyle().Foreground(ColorWarn).Bold(true).Render("data")
	bssBadge := lipgloss.NewStyle().Foreground(ColorPurple).Bold(true).Render("bss")
	totBadge := StyleTitle.Render("total")
	b.WriteString(fmt.Sprintf("  %s %s (%d B)   %s %s (%d B)   %s %s (%d B)   %s %s",
		codeBadge, elfimg.FormatBytes(r.Text), r.Text,
		dataBadge, elfimg.FormatBytes(r.Data), r.Data,
		bssBadge, elfimg.FormatBytes(r.BSS), r.BSS,
		totBadge, elfimg.FormatBytes(r.Total),
	))

	if includeSections && len(r.Sections) > 0 {
		b.WriteString("\n\n")
		secNameW := max(24, innerContentW-46)
		hdr := fmt.Sprintf("  %-*s %-10s %-10s %11s  %-10s", secNameW, "SECTION", "VMA", "LMA", "SIZE", "TYPE")
		b.WriteString(StyleTableHeader.Width(innerContentW).Render(hdr) + "\n")

		sections := make([]elfimg.SectionUsage, len(r.Sections))
		copy(sections, r.Sections)
		sort.SliceStable(sections, func(i, j int) bool {
			return sections[i].Size > sections[j].Size
		})

		for _, s := range sections {
			var kindStyled string
			switch {
			case s.NoBits:
				kindStyled = lipgloss.NewStyle().Foreground(ColorPurple).Render("bss")
			case s.Exec:
				kindStyled = lipgloss.NewStyle().Foreground(ColorAccent).Render("code")
			case s.Write:
				kindStyled = lipgloss.NewStyle().Foreground(ColorWarn).Render("data")
			default:
				kindStyled = StyleSubtitle.Render("rodata")
			}
			b.WriteString(fmt.Sprintf("  %-*s 0x%08X 0x%08X %9s  %s\n",
				secNameW,
				truncateStr(s.Name, secNameW),
				s.VMA,
				s.LMA,
				elfimg.FormatBytes(s.Size),
				kindStyled,
			))
		}
	}

	return StyleCard.Width(cardWidth).Render(strings.TrimRight(b.String(), "\n"))
}

// RenderTargetsTable renders a styled list of supported target CPUs.
func RenderTargetsTable(targets []TargetItem, filter string, termWidth int) string {
	if len(targets) == 0 {
		if filter != "" {
			return StyleWarn.Render(fmt.Sprintf("No targets matched filter %q.", filter))
		}
		return StyleWarn.Render("No target definitions found (import pkg.si-go.dev/chip or set SIGO_CHIP_DIR).")
	}

	var b strings.Builder
	header := fmt.Sprintf("%s  %s",
		StyleBrand.Render("SiGo"),
		StyleTitle.Render(fmt.Sprintf("Supported Targets (%d)", len(targets))),
	)
	if filter != "" {
		header += "  " + StyleSubtitle.Render("filter: "+filter)
	}
	b.WriteString(header + "\n\n")

	if termWidth <= 0 {
		termWidth = TerminalWidth()
	}
	colHdr := fmt.Sprintf("  %-17s %-11s %-16s %-13s %9s %9s  %s",
		"CPU", "SERIES", "CORE", "FPU", "FLASH", "RAM", "PACKAGE")
	b.WriteString(StyleTableHeader.Width(max(84, termWidth-2)).Render(colHdr) + "\n")

	pkgMax := max(36, termWidth-84)

	for _, t := range targets {
		flashStr := "-"
		if t.FlashBytes > 0 {
			flashStr = elfimg.FormatBytes(t.FlashBytes)
		}
		ramStr := "-"
		if t.RAMBytes > 0 {
			ramStr = elfimg.FormatBytes(t.RAMBytes)
		}
		fpuStr := t.FPU
		if fpuStr == "" || fpuStr == "nofpu" {
			fpuStr = "none"
		}
		coreStr := t.Core
		if t.NumCores > 1 {
			coreStr = fmt.Sprintf("%dx %s", t.NumCores, t.Core)
		}
		b.WriteString(fmt.Sprintf("  %s %-11s %-16s %-13s %9s %9s  %s\n",
			StyleAccent.Render(fmt.Sprintf("%-17s", t.CPU)),
			t.Series,
			coreStr,
			fpuStr,
			flashStr,
			ramStr,
			StyleSubtitle.Render(truncateStr(t.Package, pkgMax)),
		))
	}

	return strings.TrimRight(b.String(), "\n")
}

// RenderDoctorReport renders a styled toolchain & probe diagnostic summary.
func RenderDoctorReport(ver string, checks []DoctorItem, termWidth int) string {
	cardWidth := cardInnerWidth(termWidth)
	innerContentW := max(48, cardWidth-2)

	var b strings.Builder
	hdrParts := []string{StyleBrand.Render("Doctor")}
	if ver != "" {
		hdrParts = append(hdrParts, StyleSubtitle.Render(ver))
	}
	hdrParts = append(hdrParts, doctorSummaryLine(checks))
	b.WriteString(strings.Join(hdrParts, "  ") + "\n\n")

	const prefixCols = 32 // "  " (2) + badge (6) + "  " (2) + label (20) + "  " (2)
	detailWidth := max(20, innerContentW-prefixCols)
	detailStyle := StyleSubtitle.Width(detailWidth)

	for _, c := range checks {
		badge := StatusBadge(c.Status)
		label := StyleTitle.Render(fmt.Sprintf("%-20s", truncateStr(c.Name, 20)))
		prefix := fmt.Sprintf("  %s  %s  ", badge, label)
		wrapped := detailStyle.Render(c.Detail)
		lines := strings.Split(wrapped, "\n")
		b.WriteString(prefix + lines[0] + "\n")
		for _, cont := range lines[1:] {
			b.WriteString(strings.Repeat(" ", prefixCols) + cont + "\n")
		}
	}

	return StyleCard.Width(cardWidth).Render(strings.TrimRight(b.String(), "\n"))
}

func doctorSummaryLine(checks []DoctorItem) string {
	var okN, warnN, failN int
	for _, c := range checks {
		switch strings.ToUpper(c.Status) {
		case "OK":
			okN++
		case "WARN":
			warnN++
		case "FAIL":
			failN++
		}
	}
	parts := []string{StyleSuccess.Render(fmt.Sprintf("%d ok", okN))}
	if warnN > 0 {
		parts = append(parts, StyleWarn.Render(fmt.Sprintf("%d warnings", warnN)))
	}
	if failN > 0 {
		parts = append(parts, StyleDanger.Render(fmt.Sprintf("%d failed", failN)))
	}
	return strings.Join(parts, StyleMuted.Render(" • "))
}

// RenderEnvReport renders resolved SiGo environment variables as a styled card.
func RenderEnvReport(ver string, pairs []EnvItem, termWidth int) string {
	cardWidth := cardInnerWidth(termWidth)
	innerContentW := max(48, cardWidth-2)

	var b strings.Builder
	if ver != "" {
		b.WriteString(fmt.Sprintf("%s  %s\n\n",
			StyleBrand.Render("Environment"),
			StyleSubtitle.Render(ver),
		))
	} else {
		b.WriteString(StyleBrand.Render("Environment") + "\n\n")
	}

	keyW := 14
	for _, p := range pairs {
		if len(p.Key) > keyW {
			keyW = len(p.Key)
		}
	}
	prefixCols := 2 + keyW + 2
	valWidth := max(20, innerContentW-prefixCols)
	valWrapStyle := StyleSubtitle.Width(valWidth)

	for _, p := range pairs {
		keyCell := StyleAccent.Render(fmt.Sprintf("%-*s", keyW, p.Key))
		if p.Value == "" {
			b.WriteString(fmt.Sprintf("  %s  %s\n", keyCell, StyleMuted.Render("(unset)")))
			continue
		}
		wrapped := valWrapStyle.Render(p.Value)
		lines := strings.Split(wrapped, "\n")
		b.WriteString(fmt.Sprintf("  %s  %s\n", keyCell, lines[0]))
		for _, cont := range lines[1:] {
			b.WriteString(strings.Repeat(" ", prefixCols) + cont + "\n")
		}
	}

	return StyleCard.Width(cardWidth).Render(strings.TrimRight(b.String(), "\n"))
}

func truncateStr(s string, maxLen int) string {
	if maxLen <= 0 || len(s) <= maxLen {
		return s
	}
	if maxLen <= 3 {
		return s[:maxLen]
	}
	return s[:maxLen-1] + "…"
}

// truncateLeft shortens s to maxLen by dropping its start, keeping the end
// (the most specific part of a path) visible.
func truncateLeft(s string, maxLen int) string {
	if maxLen <= 0 || len(s) <= maxLen {
		return s
	}
	if maxLen <= 3 {
		return s[len(s)-maxLen:]
	}
	return "…" + s[len(s)-maxLen+1:]
}
