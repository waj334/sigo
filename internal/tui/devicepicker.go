package tui

import (
	"context"
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"pkg.si-go.dev/sigo/programmer"
)

// FormatCandidateRow formats a single CandidateDevice row with aligned columns.
func FormatCandidateRow(c programmer.CandidateDevice, selected bool, maxWidth int) string {
	cursor := "   "
	idStyle := StyleSubtitle
	if selected {
		cursor = StyleAccent.Render(" ▸ ")
		idStyle = StyleTitle
	}

	id := c.ID
	if id == "" {
		id = c.Port
	}
	line := cursor + idStyle.Render(fmt.Sprintf("%-16s", truncateStr(id, 16)))

	if vp := c.VIDPID(); vp != "" {
		line += " " + lipgloss.NewStyle().Foreground(ColorCyan).Render(fmt.Sprintf("%-9s", vp))
	} else {
		line += " " + StyleMuted.Render(fmt.Sprintf("%-9s", "["+nonEmpty(c.Kind, "dev")+"]"))
	}

	var descParts []string
	if c.Product != "" {
		descParts = append(descParts, c.Product)
	}
	if c.Serial != "" && c.Serial != id {
		descParts = append(descParts, "SN: "+c.Serial)
	}
	desc := strings.Join(descParts, " • ")
	badge := ""
	if c.Recommended {
		badge = " " + StyleSuccess.Render("[recommended]")
	}

	availDesc := maxWidth - 32 - lipgloss.Width(badge)
	if availDesc < 12 {
		availDesc = 12
	}
	if desc != "" {
		line += " " + StyleSubtitle.Render(truncateStr(desc, availDesc))
	}
	line += badge
	return line
}

// RenderDevicePickerCard renders a bordered device selection card for use in
// either the full-screen TUI dashboard or standalone prompts.
func RenderDevicePickerCard(
	title, subtitle string,
	candidates []programmer.CandidateDevice,
	cursor int,
	includeAutoOption bool,
	currentDeviceID string,
	width int,
) string {
	cardW := min(max(52, width-4), 104)
	innerW := cardW - 4

	var b strings.Builder
	b.WriteString(StyleTitle.Render(title) + "\n")
	if subtitle != "" {
		b.WriteString(StyleMuted.Render(subtitle) + "\n")
	}
	b.WriteByte('\n')

	totalRows := len(candidates)
	if includeAutoOption {
		totalRows++
	}

	if totalRows == 0 {
		b.WriteString("   " + StyleMuted.Render("No connected USB serial ports, UF2 volumes, or debug probes detected.") + "\n")
	} else {
		rowIdx := 0
		if includeAutoOption {
			sel := cursor == 0
			cur := "   "
			st := StyleSubtitle
			if sel {
				cur = StyleAccent.Render(" ▸ ")
				st = StyleTitle
			}
			autoTag := ""
			if currentDeviceID == "" {
				autoTag = " " + StyleSuccess.Render("[active]")
			}
			b.WriteString(cur + st.Render("(auto)") + "  " + StyleMuted.Render("Auto-detect when single device; ask when multiple") + autoTag + "\n")
			rowIdx = 1
		}

		for i, c := range candidates {
			sel := cursor == i+rowIdx
			row := FormatCandidateRow(c, sel, innerW)
			if includeAutoOption && currentDeviceID != "" {
				if _, matched := c.MatchesSelector(currentDeviceID); matched {
					row += " " + StyleAccent.Render("[active]")
				}
			}
			b.WriteString(row + "\n")
		}
	}

	b.WriteByte('\n')
	b.WriteString(StyleMuted.Render(" [↑/↓] move • [Enter] select • [Esc] cancel"))
	return StyleActiveCard.Width(cardW).Render(b.String())
}

type inlineDevicePickerModel struct {
	driver     string
	candidates []programmer.CandidateDevice
	cursor     int
	chosen     *programmer.CandidateDevice
	cancelled  bool
	width      int
}

func (m inlineDevicePickerModel) Init() tea.Cmd { return nil }

func (m inlineDevicePickerModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		if msg.Width > 0 {
			m.width = msg.Width
		}
	case tea.KeyMsg:
		switch msg.String() {
		case "up", "k":
			if m.cursor > 0 {
				m.cursor--
			}
		case "down", "j":
			if m.cursor+1 < len(m.candidates) {
				m.cursor++
			}
		case "enter":
			if m.cursor >= 0 && m.cursor < len(m.candidates) {
				c := m.candidates[m.cursor]
				m.chosen = &c
			}
			return m, tea.Quit
		case "esc", "q", "ctrl+c":
			m.cancelled = true
			return m, tea.Quit
		}
	}
	return m, nil
}

func (m inlineDevicePickerModel) View() string {
	if m.chosen != nil {
		return fmt.Sprintf("  %s Selected target device: %s\n",
			StyleSuccess.Render("✓"),
			StyleAccent.Render(m.chosen.Summary()),
		)
	}
	if m.cancelled {
		return fmt.Sprintf("  %s Device selection cancelled.\n", StyleDanger.Render("✗"))
	}

	title := fmt.Sprintf("Select Target Device (%s)", m.driver)
	subtitle := "Multiple candidate devices are connected — choose one (or pass --device-id / -d on CLI):"
	return RenderDevicePickerCard(title, subtitle, m.candidates, m.cursor, false, "", m.width) + "\n"
}

// PromptDeviceSelection displays an interactive terminal picker when multiple
// candidate target devices are connected during `sigoc flash`.
func PromptDeviceSelection(ctx context.Context, driver string, candidates []programmer.CandidateDevice) (programmer.CandidateDevice, error) {
	if len(candidates) == 0 {
		return programmer.CandidateDevice{}, programmer.ErrDeviceSelectionCancelled
	}
	cursor := 0
	for i, c := range candidates {
		if c.Recommended {
			cursor = i
			break
		}
	}
	m := inlineDevicePickerModel{
		driver:     driver,
		candidates: candidates,
		cursor:     cursor,
		width:      TerminalWidth(),
	}
	p := tea.NewProgram(m, tea.WithContext(ctx))
	finalModel, err := p.Run()
	if err != nil {
		return programmer.CandidateDevice{}, err
	}
	res, ok := finalModel.(inlineDevicePickerModel)
	if !ok || res.cancelled || res.chosen == nil {
		return programmer.CandidateDevice{}, programmer.ErrDeviceSelectionCancelled
	}
	return *res.chosen, nil
}
