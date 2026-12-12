package tui

import (
	"encoding/base64"
	"fmt"
	"io"
	"os"

	"github.com/atotto/clipboard"
	tea "github.com/charmbracelet/bubbletea"
)

// clipboardMsg reports the outcome of copying text to the clipboard.
type clipboardMsg struct {
	what string // what was copied, for the status line
	via  string // "clipboard" or "terminal (OSC 52)"
	err  error
}

// writeSystemClipboard and writeTerminal are variables so tests can stub
// them.
var (
	writeSystemClipboard = clipboard.WriteAll
	writeTerminal        = func(seq string) error {
		_, err := io.WriteString(os.Stdout, seq)
		return err
	}
)

// osc52 returns the terminal escape sequence that sets the system clipboard
// to text, which terminals such as kitty, WezTerm, iTerm2, Alacritty, foot and
// Windows Terminal honor, including over SSH.
func osc52(text string) string {
	return "\x1b]52;c;" + base64.StdEncoding.EncodeToString([]byte(text)) + "\a"
}

// copyToClipboard copies text with the platform's clipboard tool (xclip, xsel
// or wl-copy on Linux, pbcopy on macOS, the Win32 API on Windows) and falls
// back to OSC 52 when none is available, as in an SSH session.
func copyToClipboard(text, what string) tea.Cmd {
	return func() tea.Msg {
		if err := writeSystemClipboard(text); err == nil {
			return clipboardMsg{what: what, via: "clipboard"}
		}
		if err := writeTerminal(osc52(text)); err != nil {
			return clipboardMsg{what: what, err: fmt.Errorf("no clipboard tool found and the terminal write failed: %w", err)}
		}
		return clipboardMsg{what: what, via: "terminal (OSC 52)"}
	}
}
