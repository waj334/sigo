package tui

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/charmbracelet/lipgloss"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

var imageBarColors = []lipgloss.AdaptiveColor{ColorAccent, ColorCyan, ColorSuccess, ColorWarn, ColorPurple, ColorDanger}

func imageColor(i int) lipgloss.AdaptiveColor { return imageBarColors[i%len(imageBarColors)] }

// RenderRegionGauge colors the occupied part by firmware image when a
// multi-image report is available, retaining a single-color gauge otherwise.
func RenderRegionGauge(reg elfimg.RegionUsage, width int) string {
	if len(reg.Images) == 0 || reg.Size == 0 {
		return RenderGaugeBar(reg.Percent, width)
	}
	if width < 6 {
		width = 6
	}
	remaining := width
	var b strings.Builder
	for _, image := range reg.Images {
		cells := int(math.Round(float64(image.Used) * float64(width) / float64(reg.Size)))
		if image.Used > 0 && cells == 0 {
			cells = 1
		}
		if cells > remaining {
			cells = remaining
		}
		if cells <= 0 {
			continue
		}
		b.WriteString(lipgloss.NewStyle().Foreground(imageColor(image.Index)).Render(strings.Repeat("█", cells)))
		remaining -= cells
	}
	if remaining > 0 {
		b.WriteString(lipgloss.NewStyle().Foreground(ColorMuted).Render(strings.Repeat("░", remaining)))
	}
	return b.String()
}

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
	// SoftFloatTags and HardFloatTags are the build tags a build of the
	// target sets with softfp and hardfp, the same on a part without an FPU.
	SoftFloatTags []string
	HardFloatTags []string
}

// HasFPU reports whether the target has a hardware FPU.
func (t TargetItem) HasFPU() bool {
	return t.FPU != "" && t.FPU != "none" && t.FPU != "nofpu"
}

// DefaultFloat is the float mode selecting the target picks: hardfp on a part
// with an FPU.
func (t TargetItem) DefaultFloat() string {
	if t.HasFPU() {
		return "hardfp"
	}
	return "softfp"
}

// BuildTags returns the build tags a build of the target sets with floatMode.
func (t TargetItem) BuildTags(floatMode string) []string {
	if floatMode == "hardfp" && len(t.HardFloatTags) > 0 {
		return t.HardFloatTags
	}
	return t.SoftFloatTags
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
				bar := RenderRegionGauge(reg, barW)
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
	if len(r.Regions) > 0 {
		images := uniqueReportImages(r.Regions)
		if len(images) > 1 {
			b.WriteString("  ")
			for i, image := range images {
				if i > 0 {
					b.WriteString("  ")
				}
				b.WriteString(lipgloss.NewStyle().Foreground(imageColor(image.Index)).Render("■ ") + StyleSubtitle.Render(image.Name))
			}
			b.WriteByte('\n')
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
	if len(uniqueReportImages(r.Regions)) > 1 {
		type totals struct{ text, data, bss uint64 }
		byImage := make(map[string]*totals)
		var order []string
		for _, sec := range r.Sections {
			if sec.Image == "" {
				continue
			}
			t := byImage[sec.Image]
			if t == nil {
				t = &totals{}
				byImage[sec.Image] = t
				order = append(order, sec.Image)
			}
			switch {
			case sec.NoBits:
				t.bss += sec.Size
			case sec.Exec:
				t.text += sec.Size
			case sec.Write:
				t.data += sec.Size
			default:
				t.text += sec.Size
			}
		}
		for i, name := range order {
			t := byImage[name]
			b.WriteString(fmt.Sprintf("\n  %s text %s • data %s • bss %s • total %s",
				lipgloss.NewStyle().Foreground(imageColor(i)).Render(name),
				elfimg.FormatBytes(t.text), elfimg.FormatBytes(t.data), elfimg.FormatBytes(t.bss),
				elfimg.FormatBytes(t.text+t.data+t.bss)))
		}
	}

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
			sectionName := s.Name
			if s.Image != "" {
				sectionName = s.Image + ":" + sectionName
			}
			b.WriteString(fmt.Sprintf("  %-*s 0x%08X 0x%08X %9s  %s\n",
				secNameW,
				truncateStr(sectionName, secNameW),
				s.VMA,
				s.LMA,
				elfimg.FormatBytes(s.Size),
				kindStyled,
			))
		}
	}

	return StyleCard.Width(cardWidth).Render(strings.TrimRight(b.String(), "\n"))
}

func uniqueReportImages(regions []elfimg.RegionUsage) []elfimg.ImageRegionUsage {
	byIndex := make(map[int]elfimg.ImageRegionUsage)
	seen := make(map[string]bool)
	for _, reg := range regions {
		for _, image := range reg.Images {
			if image.Name != "" && !seen[image.Name] {
				seen[image.Name] = true
				byIndex[image.Index] = image
			}
		}
	}
	out := make([]elfimg.ImageRegionUsage, 0, len(byIndex))
	for i := 0; i < len(byIndex); i++ {
		if image, ok := byIndex[i]; ok {
			out = append(out, image)
		}
	}
	return out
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
	pkgW, tagsW := packageAndTagsWidths(targets, nil, termWidth-84)
	colHdr := fmt.Sprintf("  %-17s %-11s %-16s %-13s %9s %9s  %-*s  %s",
		"CPU", "SERIES", "CORE", "FPU", "FLASH", "RAM", pkgW, "PACKAGE", "TAGS")
	b.WriteString(StyleTableHeader.Width(max(84, termWidth-2)).Render(colHdr) + "\n")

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
		b.WriteString(fmt.Sprintf("  %s %-11s %-16s %-13s %9s %9s  %s  %s\n",
			StyleAccent.Render(fmt.Sprintf("%-17s", t.CPU)),
			t.Series,
			coreStr,
			fpuStr,
			flashStr,
			ramStr,
			StyleSubtitle.Render(fmt.Sprintf("%-*s", pkgW, truncateStr(t.Package, pkgW))),
			StyleMuted.Render(truncateStr(strings.Join(t.BuildTags(t.DefaultFloat()), ","), tagsW)),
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

// packageAndTagsWidths splits the room left of a targets table's fixed
// columns between the PACKAGE and TAGS columns: the package column takes at
// most half, and no more than its longest entry. idx, when non-nil, limits the
// rows considered to those indices.
func packageAndTagsWidths(targets []TargetItem, idx []int, room int) (pkgW, tagsW int) {
	longest := len("PACKAGE")
	consider := func(t TargetItem) {
		longest = max(longest, len(t.Package))
	}
	if idx != nil {
		for _, i := range idx {
			consider(targets[i])
		}
	} else {
		for _, t := range targets {
			consider(t)
		}
	}
	room = max(room, 40)
	pkgW = min(longest, max(20, room/2))
	tagsW = max(16, room-pkgW-2)
	return pkgW, tagsW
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
