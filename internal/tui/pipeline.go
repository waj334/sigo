package tui

import (
	"bytes"
	"context"
	"fmt"
	"runtime/debug"
	"strings"
	"sync"
	"time"

	"github.com/charmbracelet/bubbles/spinner"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// PipelineConfig configures the header and summary display of an inline CLI
// pipeline (e.g. `sigoc build`, `sigoc flash`, `sigoc size`).
type PipelineConfig struct {
	Action    string // e.g. "BUILD", "FLASH", "SIZE", "TEST"
	Target    string // package or image label
	CPU       string
	Float     string
	Opt       string
	Output    string
	ShowSize  bool
	MaxLogs   int
	TermWidth int
}

// StageUpdate communicates stage transitions to a running pipeline view.
type StageUpdate struct {
	Name       string
	Status     string // "started", "done", "failed"
	Duration   time.Duration
	Detail     string
	SizeReport *elfimg.SizeReport
}

// PipelineSink receives stage updates and streaming log lines from background
// compiler or programmer tasks.
type PipelineSink interface {
	Stage(u StageUpdate)
	LogLine(line string)
}

type stageEntry struct {
	name      string
	status    string // "running", "done", "failed"
	startedAt time.Time
	duration  time.Duration
	detail    string
}

type pipelineDoneMsg struct {
	err     error
	elapsed time.Duration
}

type pipelineStageMsg StageUpdate
type pipelineLogMsg string

type programSink struct {
	send func(tea.Msg)
}

func (s *programSink) Stage(u StageUpdate) {
	if s != nil && s.send != nil {
		s.send(pipelineStageMsg(u))
	}
}

func (s *programSink) LogLine(line string) {
	trimmed := strings.TrimRight(line, "\r\n")
	if trimmed == "" {
		return
	}
	if s != nil && s.send != nil {
		s.send(pipelineLogMsg(trimmed))
	}
}

// LogWriter adapts an io.Writer stream (such as clang/ld.lld/openocd output)
// into line-buffered PipelineSink.LogLine calls.
type LogWriter struct {
	mu   sync.Mutex
	buf  bytes.Buffer
	sink PipelineSink
}

func NewLogWriter(sink PipelineSink) *LogWriter {
	return &LogWriter{sink: sink}
}

func (w *LogWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	total := len(p)
	for len(p) > 0 {
		idx := bytes.IndexAny(p, "\r\n")
		if idx < 0 {
			w.buf.Write(p)
			break
		}
		w.buf.Write(p[:idx])
		line := strings.TrimSpace(w.buf.String())
		w.buf.Reset()
		if line != "" && w.sink != nil {
			w.sink.LogLine(line)
		}
		p = p[idx+1:]
	}
	return total, nil
}

func (w *LogWriter) Flush() {
	w.mu.Lock()
	defer w.mu.Unlock()
	line := strings.TrimSpace(w.buf.String())
	w.buf.Reset()
	if line != "" && w.sink != nil {
		w.sink.LogLine(line)
	}
}

type inlinePipelineModel struct {
	cfg        PipelineConfig
	cancel     context.CancelFunc
	spin       spinner.Model
	stages     []stageEntry
	logs       []string
	sizeReport *elfimg.SizeReport
	done       bool
	err        error
	elapsed    time.Duration
	width      int
}

func newInlinePipelineModel(cfg PipelineConfig, cancel context.CancelFunc) inlinePipelineModel {
	sp := spinner.New()
	sp.Spinner = spinner.MiniDot
	sp.Style = lipgloss.NewStyle().Foreground(ColorCyan)
	if cfg.MaxLogs <= 0 {
		cfg.MaxLogs = 6
	}
	w := cfg.TermWidth
	if w <= 0 {
		w = TerminalWidth()
	}
	return inlinePipelineModel{
		cfg:    cfg,
		cancel: cancel,
		spin:   sp,
		width:  w,
	}
}

func (m inlinePipelineModel) Init() tea.Cmd {
	return m.spin.Tick
}

func (m inlinePipelineModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		if msg.Width > 0 {
			m.width = msg.Width
		}
		return m, nil

	case tea.KeyMsg:
		if msg.String() == "ctrl+c" {
			if m.cancel != nil {
				m.cancel()
			}
			return m, tea.Quit
		}

	case spinner.TickMsg:
		if m.done {
			return m, nil
		}
		var cmd tea.Cmd
		m.spin, cmd = m.spin.Update(msg)
		return m, cmd

	case pipelineStageMsg:
		if msg.SizeReport != nil {
			m.sizeReport = msg.SizeReport
		}
		if msg.Name == "Build" {
			return m, nil
		}
		idx := -1
		for i := range m.stages {
			if m.stages[i].name == msg.Name {
				idx = i
				break
			}
		}
		switch msg.Status {
		case "started":
			if idx < 0 {
				m.stages = append(m.stages, stageEntry{
					name:      msg.Name,
					status:    "running",
					startedAt: time.Now(),
					detail:    msg.Detail,
				})
			} else {
				m.stages[idx].status = "running"
				m.stages[idx].startedAt = time.Now()
				if msg.Detail != "" {
					m.stages[idx].detail = msg.Detail
				}
			}
		case "done":
			if idx < 0 {
				m.stages = append(m.stages, stageEntry{
					name:     msg.Name,
					status:   "done",
					duration: msg.Duration,
					detail:   msg.Detail,
				})
			} else {
				m.stages[idx].status = "done"
				m.stages[idx].duration = msg.Duration
				if msg.Detail != "" {
					m.stages[idx].detail = msg.Detail
				}
			}
		case "failed":
			if idx < 0 {
				m.stages = append(m.stages, stageEntry{
					name:     msg.Name,
					status:   "failed",
					duration: msg.Duration,
					detail:   msg.Detail,
				})
			} else {
				m.stages[idx].status = "failed"
				m.stages[idx].duration = msg.Duration
				if msg.Detail != "" {
					m.stages[idx].detail = msg.Detail
				}
			}
		}
		return m, nil

	case pipelineLogMsg:
		m.logs = append(m.logs, string(msg))
		if len(m.logs) > 200 {
			m.logs = m.logs[len(m.logs)-200:]
		}
		return m, nil

	case pipelineDoneMsg:
		m.done = true
		m.err = msg.err
		m.elapsed = msg.elapsed
		// Mark any still-running stage as failed if overall pipeline failed.
		if m.err != nil {
			for i := range m.stages {
				if m.stages[i].status == "running" {
					m.stages[i].status = "failed"
					m.stages[i].duration = time.Since(m.stages[i].startedAt)
				}
			}
		}
		return m, tea.Quit
	}
	return m, nil
}

func (m inlinePipelineModel) View() string {
	var b strings.Builder

	// Top header line
	b.WriteString(StyleBrand.Render("SiGo"))
	if m.cfg.Action != "" {
		b.WriteString(" " + StyleActionBadge.Render(m.cfg.Action))
	}
	if m.cfg.Target != "" {
		b.WriteString(" " + StyleTitle.Render(m.cfg.Target))
	}
	var pills []string
	if m.cfg.CPU != "" {
		pills = append(pills, m.cfg.CPU)
	}
	if m.cfg.Float != "" {
		pills = append(pills, m.cfg.Float)
	}
	if m.cfg.Opt != "" {
		pills = append(pills, "-O"+m.cfg.Opt)
	}
	if len(pills) > 0 {
		b.WriteString("  " + StyleSubtitle.Render("["+strings.Join(pills, " • ")+"]"))
	}
	b.WriteByte('\n')

	// Stages checklist
	for _, st := range m.stages {
		var icon string
		var nameStyled string
		var durStr string
		switch st.status {
		case "running":
			icon = m.spin.View()
			nameStyled = StyleTitle.Render(fmt.Sprintf("%-30s", st.name))
			durStr = StyleSubtitle.Render(FormatDuration(time.Since(st.startedAt).Seconds()))
		case "done":
			icon = StyleSuccess.Render("✓")
			nameStyled = StyleSubtitle.Render(fmt.Sprintf("%-30s", st.name))
			durStr = StyleMuted.Render(fmt.Sprintf("%6s", FormatDuration(st.duration.Seconds())))
		case "failed":
			icon = StyleDanger.Render("✗")
			nameStyled = StyleDanger.Render(fmt.Sprintf("%-30s", st.name))
			durStr = StyleDanger.Render(fmt.Sprintf("%6s", FormatDuration(st.duration.Seconds())))
		}
		line := fmt.Sprintf("  %s %s %s", icon, nameStyled, durStr)
		if st.detail != "" {
			line += "  " + StyleMuted.Render(st.detail)
		}
		b.WriteString(line + "\n")
	}

	// Live log tail while running (or when an error occurred)
	if len(m.logs) > 0 && (!m.done || m.err != nil) {
		limit := m.cfg.MaxLogs
		if m.err != nil && limit < 12 {
			limit = 12
		}
		start := 0
		if len(m.logs) > limit {
			start = len(m.logs) - limit
		}
		b.WriteByte('\n')
		for _, line := range m.logs[start:] {
			b.WriteString("    " + StyleSubtitle.Render(truncateStr(line, m.width-6)) + "\n")
		}
	}

	// Completion summary
	if m.done {
		if m.err == nil {
			outInfo := ""
			if m.cfg.Output != "" {
				outInfo = " → " + StyleAccent.Render(m.cfg.Output)
			}
			b.WriteString(fmt.Sprintf("\n  %s %s%s %s\n",
				StyleSuccess.Render("✓"),
				StyleTitle.Render("Completed"),
				outInfo,
				StyleSubtitle.Render("("+FormatDuration(m.elapsed.Seconds())+")"),
			))
			if m.cfg.ShowSize && m.sizeReport != nil {
				b.WriteString("\n" + RenderSizeReport(m.sizeReport, false, m.width) + "\n")
			}
		} else {
			b.WriteString(fmt.Sprintf("\n  %s %s\n",
				StyleDanger.Render("✗"),
				StyleDanger.Render("Failed ("+FormatDuration(m.elapsed.Seconds())+")"),
			))
		}
	}

	return b.String()
}

// RunPipeline runs fn in a background goroutine while rendering an animated
// inline Bubble Tea checklist of compiler/programmer stages.
func RunPipeline(ctx context.Context, cfg PipelineConfig, fn func(ctx context.Context, sink PipelineSink) error) error {
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	model := newInlinePipelineModel(cfg, cancel)
	// The checklist reads no keys, so leave the terminal out of raw mode: if
	// the compiler crashes in C code, nothing restores it, and a raw terminal
	// garbles the crash report and the shell after it. Ctrl+C still arrives
	// as SIGINT, which ends the program with ErrInterrupted.
	p := tea.NewProgram(model, tea.WithContext(runCtx), tea.WithInput(nil))

	sink := &programSink{send: p.Send}
	errCh := make(chan error, 1)

	go func() {
		start := time.Now()
		var err error
		func() {
			// Report a panic as a failure so the program can restore the
			// terminal before it is printed.
			defer func() {
				if r := recover(); r != nil {
					err = fmt.Errorf("panic: %v\n\n%s", r, debug.Stack())
				}
			}()
			err = fn(runCtx, sink)
		}()
		p.Send(pipelineDoneMsg{
			err:     err,
			elapsed: time.Since(start),
		})
		errCh <- err
	}()

	_, progErr := p.Run()
	// Stop fn if the program ended first (Ctrl+C).
	cancel()
	fnErr := <-errCh
	if fnErr != nil {
		return fnErr
	}
	return progErr
}
