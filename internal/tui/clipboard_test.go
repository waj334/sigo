package tui

import (
	"context"
	"encoding/base64"
	"errors"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
)

func stubClipboard(t *testing.T, systemErr error) (system, terminal *string) {
	t.Helper()
	oldSystem, oldTerminal := writeSystemClipboard, writeTerminal
	t.Cleanup(func() { writeSystemClipboard, writeTerminal = oldSystem, oldTerminal })
	system, terminal = new(string), new(string)
	writeSystemClipboard = func(s string) error {
		if systemErr != nil {
			return systemErr
		}
		*system = s
		return nil
	}
	writeTerminal = func(seq string) error {
		*terminal = seq
		return nil
	}
	return system, terminal
}

func tagsTestModel(t *testing.T) *dashboardModel {
	t.Helper()
	backend := DashboardBackend{
		StartDir:        t.TempDir(),
		ProgrammerNames: []string{"openocd"},
		DiscoverTargets: func() ([]TargetItem, error) {
			return []TargetItem{
				{CPU: "atsamd21g18a", Series: "atsamd21", Core: "cortex-m0plus", FPU: "none", Package: "pkg.si-go.dev/chip/atsamd21",
					SoftFloatTags: []string{"baremetal", "atsamd21", "atsamd21g18a", "softfp", "arm", "soft_float"},
					HardFloatTags: []string{"baremetal", "atsamd21", "atsamd21g18a", "softfp", "arm", "soft_float"}},
				{CPU: "stm32h747xi", Series: "stm32h747", Core: "cortex-m7", FPU: "fpv5-d16", Package: "pkg.si-go.dev/chip/stm32h747",
					SoftFloatTags: []string{"baremetal", "stm32h747", "stm32h747xi", "softfp", "arm", "soft_float", "smp"},
					HardFloatTags: []string{"baremetal", "fpu", "stm32h747", "stm32h747xi", "hardfp", "arm", "fpregs", "smp"}},
			}, nil
		},
	}
	m := newDashboardModel(context.Background(), backend)
	m.Update(tea.WindowSizeMsg{Width: 220, Height: 36})
	m.Update(m.loadCatalogCmd()())
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'2'}})
	return m
}

func TestTargetsTabShowsBuildTags(t *testing.T) {
	m := tagsTestModel(t)
	view := m.View()
	for _, want := range []string{"TAGS", "baremetal,atsamd21,atsamd21g18a,softfp,arm,soft_float", "baremetal,fpu,stm32h747,stm32h747xi,hardfp"} {
		if !strings.Contains(view, want) {
			t.Errorf("targets tab missing %q:\n%s", want, view)
		}
	}
}

func TestCopyTargetBuildTags(t *testing.T) {
	system, terminal := stubClipboard(t, nil)
	m := tagsTestModel(t)

	m.Update(tea.KeyMsg{Type: tea.KeyDown})
	_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'y'}})
	if cmd == nil {
		t.Fatal("y returned no command")
	}
	m.Update(cmd())
	if want := "baremetal,fpu,stm32h747,stm32h747xi,hardfp,arm,fpregs,smp"; *system != want {
		t.Errorf("clipboard = %q, want %q", *system, want)
	}
	if *terminal != "" {
		t.Errorf("OSC 52 sent although the system clipboard worked: %q", *terminal)
	}
	if !strings.Contains(m.statusLine, "8 build tags of stm32h747xi (hardfp, comma-separated)") {
		t.Errorf("status line = %q", m.statusLine)
	}

	// Y copies them space-separated, and the selected CPU's tags follow the
	// selected float mode.
	m.cpu, m.floatMode = "stm32h747xi", "softfp"
	_, cmd = m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'Y'}})
	m.Update(cmd())
	if want := "baremetal stm32h747 stm32h747xi softfp arm soft_float smp"; *system != want {
		t.Errorf("clipboard with softfp selected = %q, want %q", *system, want)
	}
}

func TestCopyFallsBackToOSC52(t *testing.T) {
	_, terminal := stubClipboard(t, errors.New("no clipboard utilities available"))
	msg := copyToClipboard("baremetal,arm", "tags")().(clipboardMsg)
	if msg.err != nil || msg.via != "terminal (OSC 52)" {
		t.Fatalf("got %+v", msg)
	}
	want := "\x1b]52;c;" + base64.StdEncoding.EncodeToString([]byte("baremetal,arm")) + "\a"
	if *terminal != want {
		t.Errorf("terminal got %q, want %q", *terminal, want)
	}
}

func TestTargetsTabFocusesSelectedCPU(t *testing.T) {
	m := tagsTestModel(t)
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'1'}})
	m.cpu = "stm32h747xi"
	m.targetCursor = 0
	for _, key := range []tea.KeyMsg{
		{Type: tea.KeyRunes, Runes: []rune{'2'}},
		{Type: tea.KeyRunes, Runes: []rune{'c'}},
		{Type: tea.KeyTab},
	} {
		m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'1'}})
		m.targetCursor = 0
		if key.Type == tea.KeyTab {
			// Tab from the workspace lands on the targets tab.
			m.tab = tabWorkspace
		}
		m.Update(key)
		if m.tab != tabTargets {
			t.Fatalf("%v: tab = %v", key, m.tab)
		}
		if got := m.targets[m.filteredTargets[m.targetCursor]].CPU; got != "stm32h747xi" {
			t.Errorf("%v: cursor on %q, want stm32h747xi", key, got)
		}
	}

	// Moving within the tab is not overridden.
	m.Update(tea.KeyMsg{Type: tea.KeyUp})
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'2'}})
	if got := m.targets[m.filteredTargets[m.targetCursor]].CPU; got != "atsamd21g18a" {
		t.Errorf("cursor reset within the tab: on %q", got)
	}
}
