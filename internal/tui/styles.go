package tui

import (
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"golang.org/x/term"
)

// Adaptive color palette that works cleanly on both light and dark terminals.
var (
	ColorAccent  = lipgloss.AdaptiveColor{Light: "#0066CC", Dark: "#58A6FF"}
	ColorCyan    = lipgloss.AdaptiveColor{Light: "#087EA4", Dark: "#39C5CF"}
	ColorSuccess = lipgloss.AdaptiveColor{Light: "#1A7F37", Dark: "#3FB950"}
	ColorWarn    = lipgloss.AdaptiveColor{Light: "#9A6700", Dark: "#D29922"}
	ColorDanger  = lipgloss.AdaptiveColor{Light: "#CF222E", Dark: "#F85149"}
	ColorPurple  = lipgloss.AdaptiveColor{Light: "#8250DF", Dark: "#BC8CFF"}
	ColorText    = lipgloss.AdaptiveColor{Light: "#1F2328", Dark: "#E6EDF3"}
	ColorSubtle  = lipgloss.AdaptiveColor{Light: "#57606A", Dark: "#8B949E"}
	ColorMuted   = lipgloss.AdaptiveColor{Light: "#8C959F", Dark: "#484F58"}
	ColorBorder  = lipgloss.AdaptiveColor{Light: "#D0D7DE", Dark: "#30363D"}
	ColorPanelBg = lipgloss.AdaptiveColor{Light: "#F6F8FA", Dark: "#161B22"}

	StyleBrand = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#FFFFFF")).
			Background(lipgloss.Color("#0969DA")).
			Padding(0, 1)

	StyleActionBadge = lipgloss.NewStyle().
				Bold(true).
				Foreground(ColorCyan).
				Padding(0, 1)

	StyleTitle = lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorText)

	StyleSubtitle = lipgloss.NewStyle().
			Foreground(ColorSubtle)

	StyleMuted = lipgloss.NewStyle().
			Foreground(ColorMuted)

	StyleAccent = lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorAccent)

	StyleSuccess = lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorSuccess)

	StyleWarn = lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorWarn)

	StyleDanger = lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorDanger)

	StyleCard = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(ColorBorder).
			Padding(0, 1)

	StyleActiveCard = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(ColorAccent).
			Padding(0, 1)

	StyleTableHeader = lipgloss.NewStyle().
				Bold(true).
				Foreground(ColorSubtle).
				BorderStyle(lipgloss.NormalBorder()).
				BorderBottom(true).
				BorderForeground(ColorBorder)

	StylePill = lipgloss.NewStyle().
			Foreground(ColorAccent).
			Bold(true)
)

// IsInteractive reports whether interactive TUI rendering should be used for
// standard output/error.
func IsInteractive(noTUI bool) bool {
	if noTUI {
		return false
	}
	if strings.EqualFold(os.Getenv("TERM"), "dumb") || os.Getenv("SIGO_NO_TUI") == "1" {
		return false
	}
	return term.IsTerminal(int(os.Stdout.Fd())) && term.IsTerminal(int(os.Stderr.Fd()))
}

// TerminalWidth returns the detected terminal width, clamped to a sensible
// default when unavailable.
func TerminalWidth() int {
	if w, _, err := term.GetSize(int(os.Stdout.Fd())); err == nil && w > 0 {
		return w
	}
	return 100
}

// RenderGaugeBar renders a smooth horizontal usage bar of width cells for a
// percentage in [0, 100+].
func RenderGaugeBar(percent float64, width int) string {
	if width < 6 {
		width = 6
	}
	clamped := math.Max(0, math.Min(100, percent))
	blocks := []rune{' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉', '█'}

	totalEighths := int(math.Round((clamped / 100.0) * float64(width*8)))
	fullCells := totalEighths / 8
	remEighths := totalEighths % 8

	var filled strings.Builder
	for i := 0; i < fullCells && i < width; i++ {
		filled.WriteRune('█')
	}
	usedCells := fullCells
	if remEighths > 0 && usedCells < width {
		filled.WriteRune(blocks[remEighths])
		usedCells++
	}

	emptyCount := width - usedCells
	if emptyCount < 0 {
		emptyCount = 0
	}
	empty := strings.Repeat("░", emptyCount)

	barColor := ColorSuccess
	switch {
	case percent >= 90.0:
		barColor = ColorDanger
	case percent >= 70.0:
		barColor = ColorWarn
	}

	fg := lipgloss.NewStyle().Foreground(barColor)
	bg := lipgloss.NewStyle().Foreground(ColorMuted)
	return fg.Render(filled.String()) + bg.Render(empty)
}

// StatusBadge renders a compact OK / WARN / INFO / FAIL badge.
func StatusBadge(status string) string {
	switch strings.ToUpper(strings.TrimSpace(status)) {
	case "OK", "PASS":
		return StyleSuccess.Render("✓ OK  ")
	case "WARN":
		return StyleWarn.Render("! WARN")
	case "FAIL":
		return StyleDanger.Render("✗ FAIL")
	default:
		return StyleAccent.Render("i INFO")
	}
}

// FormatDuration renders a concise human-readable duration (e.g. "0.14s", "2.81s").
func FormatDuration(seconds float64) string {
	if seconds < 0.005 {
		return "<0.01s"
	}
	return fmt.Sprintf("%.2fs", seconds)
}
