package tui

import (
	"context"
	"fmt"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/spinner"
	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// BuildRequestParams holds the user-configured build & flash parameters from
// the interactive TUI dashboard.
type BuildRequestParams struct {
	Package      PackageItem
	CPU          string
	Float        string
	Opt          string
	Debug        bool
	Programmer   string
	Probe        string
	DeviceID     string
	Output       string
	SelectDevice programmer.DeviceSelectorFunc

	// AllCores builds (or flashes) every core of a multi-core target.yaml in
	// order, like `sigoc build` without --core. CPU, Float and Output are
	// then taken from each core's entry; Opt, Debug, Programmer and Probe
	// still apply to all of them.
	AllCores bool
}

// DashboardBackend decouples the full-screen Bubble Tea UI from compiler CGo
// internals so the TUI can be tested independently and driven cleanly from cmd/sigoc.
type DashboardBackend struct {
	Version         string
	StartDir        string
	ProgrammerNames []string

	DiscoverTargets func() ([]TargetItem, error)
	DiscoverDevices func() []programmer.CandidateDevice
	RunDoctor       func() ([]DoctorItem, bool)
	ListEnv         func() []EnvItem

	Build func(ctx context.Context, params BuildRequestParams, sink PipelineSink) (*elfimg.SizeReport, string, error)
	Flash func(ctx context.Context, params BuildRequestParams, sink PipelineSink) (*elfimg.SizeReport, string, error)
	Size  func(ctx context.Context, params BuildRequestParams, sink PipelineSink) (*elfimg.SizeReport, error)
}

type dashboardTab int

const (
	tabWorkspace dashboardTab = iota
	tabTargets
	tabMemory
	tabToolchain
)

type inputMode int

const (
	inputNone inputMode = iota
	inputFilterPackages
	inputFilterTargets
	inputEditProbe
	inputEditOutput
	inputSelectConfigDevice
	inputSelectJobDevice
)

type devicePromptReply struct {
	chosen programmer.CandidateDevice
	err    error
}

type devicePromptMsg struct {
	driver     string
	candidates []programmer.CandidateDevice
	replyCh    chan devicePromptReply
}

type asyncLoadedDataMsg struct {
	targets []TargetItem
	doctor  []DoctorItem
	env     []EnvItem
}

type jobFinishedMsg struct {
	action     string
	sizeReport *elfimg.SizeReport
	artifact   string
	err        error
	elapsed    time.Duration
}

type statusNoticeMsg string

var optCycle = []string{"0", "1", "2", "3", "s", "z"}

type dashboardModel struct {
	backend DashboardBackend
	ctx     context.Context

	width  int
	height int
	tab    dashboardTab

	// Workspace packages
	workspaceRoot   string
	workspaceLoaded bool          // packages holds workspaceRoot's packages
	packages        []PackageItem // every package of the workspace, for filtering
	pkgCache        map[string]*PackageItem
	pkgDir          string   // absolute folder being browsed
	pkgRows         []pkgRow // rows of the packages pane (see rebuildPackageRows)
	pkgCursor       int
	pkgFilter       string

	// Targets catalog
	targets         []TargetItem
	filteredTargets []int
	targetCursor    int
	targetFilter    string

	// Active build/flash configuration
	cpu        string
	floatMode  string
	opt        string
	debug      bool
	progName   string
	probe      string
	outputPath string
	allCores   bool // build/flash every core of a multi-core target.yaml

	// Running job state
	running    bool
	jobAction  string
	jobCancel  context.CancelFunc
	stages     []stageEntry
	logs       []string
	logView    viewport.Model
	spin       spinner.Model
	statusLine string
	lastErr    error

	// Memory report tab
	sizeReport *elfimg.SizeReport
	secOffset  int
	sortByAddr bool

	// Toolchain tab
	doctor     []DoctorItem
	envVars    []EnvItem
	toolScroll int

	// Text input for search/probe/output editing & device selection modal
	mode             inputMode
	input            textinput.Model
	deviceCandidates []programmer.CandidateDevice
	deviceCursor     int
	devicePrompt     *devicePromptMsg

	// Program Send hook for streaming job messages
	send func(tea.Msg)
}

func newDashboardModel(ctx context.Context, backend DashboardBackend) *dashboardModel {
	sp := spinner.New()
	sp.Spinner = spinner.MiniDot
	sp.Style = lipgloss.NewStyle().Foreground(ColorCyan)

	ti := textinput.New()
	ti.CharLimit = 128

	vp := viewport.New(60, 14)

	progNames := backend.ProgrammerNames
	if len(progNames) == 0 {
		progNames = []string{"auto", "openocd", "jlink", "probe-rs", "stlink", "dfu", "bossac", "uf2", "qemu"}
	} else {
		withAuto := []string{"auto"}
		for _, p := range progNames {
			if p != "auto" {
				withAuto = append(withAuto, p)
			}
		}
		progNames = withAuto
	}
	backend.ProgrammerNames = progNames

	m := &dashboardModel{
		backend:   backend,
		ctx:       ctx,
		width:     110,
		height:    32,
		tab:       tabWorkspace,
		floatMode: "softfp",
		opt:       "s",
		progName:  "auto",
		logView:   vp,
		spin:      sp,
		input:     ti,
	}
	m.pkgCache = map[string]*PackageItem{}
	m.browsePackages(startPackageDir(backend.StartDir), "")
	return m
}

func (m *dashboardModel) Init() tea.Cmd {
	return tea.Batch(
		m.spin.Tick,
		m.loadCatalogCmd(),
	)
}

func (m *dashboardModel) loadCatalogCmd() tea.Cmd {
	return func() tea.Msg {
		var targets []TargetItem
		if m.backend.DiscoverTargets != nil {
			targets, _ = m.backend.DiscoverTargets()
		}
		var doc []DoctorItem
		if m.backend.RunDoctor != nil {
			doc, _ = m.backend.RunDoctor()
		}
		var env []EnvItem
		if m.backend.ListEnv != nil {
			env = m.backend.ListEnv()
		}
		return asyncLoadedDataMsg{
			targets: targets,
			doctor:  doc,
			env:     env,
		}
	}
}

func (m *dashboardModel) rebuildTargetFilter() {
	m.filteredTargets = m.filteredTargets[:0]
	q := strings.ToLower(strings.TrimSpace(m.targetFilter))
	for i, t := range m.targets {
		hay := strings.ToLower(t.CPU + " " + t.Series + " " + t.Core + " " + t.FPU + " " + t.Package)
		if q == "" || strings.Contains(hay, q) {
			m.filteredTargets = append(m.filteredTargets, i)
		}
	}
	if m.targetCursor >= len(m.filteredTargets) {
		m.targetCursor = max(0, len(m.filteredTargets)-1)
	}
}

// selectedPackage returns the package under the cursor; a folder that is
// not a main package (including "..") selects nothing.
func (m *dashboardModel) selectedPackage() (PackageItem, bool) {
	if m.pkgCursor < 0 || m.pkgCursor >= len(m.pkgRows) || m.pkgRows[m.pkgCursor].pkg == nil {
		return PackageItem{}, false
	}
	return *m.pkgRows[m.pkgCursor].pkg, true
}

func (m *dashboardModel) applySelectedPackageDefaults() {
	pkg, ok := m.selectedPackage()
	if !ok {
		return
	}
	m.allCores = pkg.Config.IsMultiCore()
	if pkg.Config != nil {
		cfg := pkg.Config
		if cfg.CPU != "" {
			m.cpu = cfg.CPU
		} else if pkg.InferredCPU != "" {
			m.cpu = pkg.InferredCPU
		}
		if cfg.Float != "" {
			m.floatMode = cfg.Float
		} else if pkg.InferredFloat != "" {
			m.floatMode = pkg.InferredFloat
		}
		if cfg.Optimization != "" {
			m.opt = strings.TrimPrefix(cfg.Optimization, "-O")
		}
		if cfg.Debug != nil {
			m.debug = *cfg.Debug
		}
		if cfg.Flash.Programmer != "" {
			m.progName = cfg.Flash.Programmer
		} else if pkg.InferredProgrammer != "" {
			m.progName = pkg.InferredProgrammer
		}
		if cfg.Flash.DeviceID != "" {
			m.probe = cfg.Flash.DeviceID
		} else if cfg.Flash.Probe != "" {
			m.probe = cfg.Flash.Probe
		} else {
			m.probe = ""
		}
		// In a multi-core target.yaml the top-level output is the combined
		// image; each core builds to its own output.
		if cfg.Output != "" && !cfg.IsMultiCore() {
			m.outputPath = cfg.Output
		} else {
			m.outputPath = ""
		}
		return
	}

	if pkg.InferredCPU != "" {
		m.cpu = pkg.InferredCPU
	}
	if pkg.InferredFloat != "" {
		m.floatMode = pkg.InferredFloat
	}
	if pkg.InferredProgrammer != "" {
		m.progName = pkg.InferredProgrammer
	} else {
		m.progName = "auto"
	}
	m.probe = ""
	m.outputPath = ""
}

func (m *dashboardModel) workspaceColumnWidths() (leftW, rightW int) {
	// Two bordered columns separated by a 1-space gutter consume 5 border+gap cells.
	avail := max(76, m.width-5)
	leftW = min(64, max(34, avail*32/100))
	rightW = max(42, avail-leftW)
	return leftW, rightW
}

func (m *dashboardModel) resizeViewports() {
	_, rightW := m.workspaceColumnWidths()
	logH := max(6, m.height-19)
	if m.sizeReport != nil {
		logH = max(5, m.height-24)
	}
	m.logView.Width = max(20, rightW-2)
	m.logView.Height = logH
	m.syncLogViewport()
}

func (m *dashboardModel) syncLogViewport() {
	if len(m.logs) == 0 {
		m.logView.SetContent(StyleMuted.Render("No build or programmer logs yet. Press 'b' to build or 'r' to flash."))
		return
	}
	m.logView.SetContent(strings.Join(m.logs, "\n"))
	m.logView.GotoBottom()
}

func (m *dashboardModel) startJob(action string) tea.Cmd {
	if m.running {
		m.statusLine = "A job is already running (press 'x' to cancel)."
		return nil
	}
	pkg, ok := m.selectedPackage()
	if !ok {
		m.statusLine = "No Go main package selected."
		return nil
	}
	// The memory view shows one image, so SIZE always uses the selected CPU.
	allCores := m.allCores && action != "SIZE" && pkg.Config.IsMultiCore()
	if m.cpu == "" && !allCores {
		m.statusLine = "Select a target CPU first (press 'c' or switch to [2] Targets)."
		return nil
	}

	jobCtx, cancel := context.WithCancel(m.ctx)
	m.running = true
	m.jobAction = action
	m.jobCancel = cancel
	m.stages = nil
	m.logs = nil
	m.lastErr = nil
	if allCores {
		m.statusLine = fmt.Sprintf("%s %s for all cores (%s)…", action, pkg.Label, coreNames(pkg.Config))
	} else {
		m.statusLine = fmt.Sprintf("%s %s for %s…", action, pkg.Label, m.cpu)
	}
	m.syncLogViewport()

	params := BuildRequestParams{
		Package:      pkg,
		CPU:          m.cpu,
		Float:        m.floatMode,
		Opt:          m.opt,
		Debug:        m.debug,
		Programmer:   m.progName,
		Probe:        m.probe,
		DeviceID:     m.probe,
		Output:       m.outputPath,
		AllCores:     allCores,
		SelectDevice: m.selectDeviceFromJob,
	}
	sink := &programSink{send: m.send}

	return func() tea.Msg {
		start := time.Now()
		var (
			rep      *elfimg.SizeReport
			artifact string
			err      error
		)
		switch action {
		case "BUILD":
			if m.backend.Build != nil {
				rep, artifact, err = m.backend.Build(jobCtx, params, sink)
			}
		case "FLASH":
			if m.backend.Flash != nil {
				rep, artifact, err = m.backend.Flash(jobCtx, params, sink)
			}
		case "SIZE":
			if m.backend.Size != nil {
				rep, err = m.backend.Size(jobCtx, params, sink)
			}
		}
		return jobFinishedMsg{
			action:     action,
			sizeReport: rep,
			artifact:   artifact,
			err:        err,
			elapsed:    time.Since(start),
		}
	}
}

func (m *dashboardModel) saveSelectedTargetYAML() {
	pkg, ok := m.selectedPackage()
	if !ok {
		m.statusLine = "No package selected to save target.yaml."
		return
	}
	cfg := &programmer.TargetConfigFile{}
	if pkg.Config != nil {
		*cfg = *pkg.Config
	}
	// In a multi-core target.yaml the CPU, float and output belong to each
	// core's entry, so only the shared settings are written.
	if !cfg.IsMultiCore() {
		cfg.CPU = m.cpu
		cfg.Float = m.floatMode
		if m.outputPath != "" {
			cfg.Output = m.outputPath
		}
	}
	cfg.Optimization = m.opt
	dbg := m.debug
	cfg.Debug = &dbg
	if m.progName != "" && m.progName != "auto" {
		cfg.Flash.Programmer = m.progName
	}
	if m.probe != "" {
		cfg.Flash.DeviceID = m.probe
	}
	outPath := pkg.YAMLPath
	if outPath == "" {
		outPath = filepath.Join(pkg.Dir, "target.yaml")
	}
	if err := SaveTargetYAML(outPath, cfg); err != nil {
		m.statusLine = fmt.Sprintf("Failed to save target.yaml: %v", err)
		return
	}
	update := func(p *PackageItem) {
		p.HasTargetYAML = true
		p.YAMLPath = outPath
		p.Config = cfg
	}
	update(m.pkgRows[m.pkgCursor].pkg)
	if cached := m.pkgCache[pkg.Dir]; cached != nil {
		update(cached)
	}
	for i := range m.packages {
		if m.packages[i].Dir == pkg.Dir {
			update(&m.packages[i])
		}
	}
	m.statusLine = fmt.Sprintf("Saved %s", outPath)
}

func (m *dashboardModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
		m.resizeViewports()
		return m, nil

	case spinner.TickMsg:
		var cmd tea.Cmd
		m.spin, cmd = m.spin.Update(msg)
		return m, cmd

	case clipboardMsg:
		if msg.err != nil {
			m.statusLine = fmt.Sprintf("Could not copy %s: %v", msg.what, msg.err)
		} else {
			m.statusLine = fmt.Sprintf("Copied %s to the %s.", msg.what, msg.via)
		}
		return m, nil

	case asyncLoadedDataMsg:
		m.targets = msg.targets
		m.doctor = msg.doctor
		m.envVars = msg.env
		m.rebuildTargetFilter()
		if m.cpu == "" && len(m.targets) > 0 {
			m.cpu = m.targets[0].CPU
		}
		return m, nil

	case pipelineStageMsg:
		if msg.SizeReport != nil {
			m.sizeReport = msg.SizeReport
			m.resizeViewports()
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
				})
			} else {
				m.stages[idx].status = "failed"
				m.stages[idx].duration = msg.Duration
			}
		}
		return m, nil

	case pipelineLogMsg:
		m.logs = append(m.logs, string(msg))
		if len(m.logs) > 500 {
			m.logs = m.logs[len(m.logs)-500:]
		}
		m.syncLogViewport()
		return m, nil

	case devicePromptMsg:
		m.devicePrompt = &msg
		m.deviceCandidates = msg.candidates
		m.deviceCursor = 0
		for i, c := range msg.candidates {
			if c.Recommended {
				m.deviceCursor = i
				break
			}
		}
		m.mode = inputSelectJobDevice
		m.statusLine = fmt.Sprintf("Multiple target devices detected for %s — select a device to continue flashing.", msg.driver)
		return m, nil

	case jobFinishedMsg:
		m.running = false
		m.jobCancel = nil
		if m.devicePrompt != nil {
			m.devicePrompt = nil
		}
		if m.mode == inputSelectJobDevice {
			m.mode = inputNone
		}
		if msg.sizeReport != nil {
			m.sizeReport = msg.sizeReport
			m.resizeViewports()
		}
		if msg.err != nil {
			m.lastErr = msg.err
			m.logs = append(m.logs, "ERROR: "+msg.err.Error())
			m.syncLogViewport()
			for i := range m.stages {
				if m.stages[i].status == "running" {
					m.stages[i].status = "failed"
					m.stages[i].duration = time.Since(m.stages[i].startedAt)
				}
			}
			m.statusLine = fmt.Sprintf("%s failed (%s)", msg.action, FormatDuration(msg.elapsed.Seconds()))
		} else {
			m.lastErr = nil
			target := msg.artifact
			if target != "" {
				m.statusLine = fmt.Sprintf("%s succeeded → %s (%s)", msg.action, target, FormatDuration(msg.elapsed.Seconds()))
			} else {
				m.statusLine = fmt.Sprintf("%s succeeded (%s)", msg.action, FormatDuration(msg.elapsed.Seconds()))
			}
			if msg.action == "SIZE" {
				m.tab = tabMemory
			}
		}
		return m, nil

	case tea.KeyMsg:
		if m.mode != inputNone {
			return m.handleInputKey(msg)
		}
		prevTab := m.tab
		model, cmd := m.handleNormalKey(msg)
		if m.tab == tabTargets && prevTab != tabTargets {
			m.focusSelectedTarget()
		}
		return model, cmd
	}

	return m, nil
}

// focusSelectedTarget moves the targets cursor to the selected CPU, which
// scrolls the list to it, when the CPU is among the listed targets.
func (m *dashboardModel) focusSelectedTarget() {
	for i, idx := range m.filteredTargets {
		if m.targets[idx].CPU == m.cpu {
			m.targetCursor = i
			return
		}
	}
}

func (m *dashboardModel) selectDeviceFromJob(ctx context.Context, driver string, candidates []programmer.CandidateDevice) (programmer.CandidateDevice, error) {
	if m.send == nil {
		return programmer.CandidateDevice{}, &programmer.AmbiguousDeviceError{
			Driver:     driver,
			Candidates: candidates,
		}
	}
	replyCh := make(chan devicePromptReply, 1)
	m.send(devicePromptMsg{
		driver:     driver,
		candidates: candidates,
		replyCh:    replyCh,
	})
	select {
	case <-ctx.Done():
		return programmer.CandidateDevice{}, ctx.Err()
	case res := <-replyCh:
		return res.chosen, res.err
	}
}

func (m *dashboardModel) discoverDevices() []programmer.CandidateDevice {
	if m.backend.DiscoverDevices != nil {
		return m.backend.DiscoverDevices()
	}
	return programmer.DiscoverAllConnectedDevices()
}

func (m *dashboardModel) openConfigDevicePicker() {
	cands := m.discoverDevices()
	m.deviceCandidates = cands
	m.deviceCursor = 0
	if m.probe != "" {
		for i, c := range cands {
			if _, ok := c.MatchesSelector(m.probe); ok {
				m.deviceCursor = i + 1
				break
			}
		}
	}
	m.mode = inputSelectConfigDevice
}

func (m *dashboardModel) handleDevicePickerKey(msg tea.KeyMsg) (tea.Model, tea.Cmd) {
	isConfig := m.mode == inputSelectConfigDevice
	total := len(m.deviceCandidates)
	if isConfig {
		total++ // Row 0 is "(auto)"
	}

	cancelJobPrompt := func() {
		if m.devicePrompt != nil {
			select {
			case m.devicePrompt.replyCh <- devicePromptReply{err: programmer.ErrDeviceSelectionCancelled}:
			default:
			}
			m.devicePrompt = nil
		}
		m.mode = inputNone
	}

	switch msg.String() {
	case "ctrl+c":
		if !isConfig {
			cancelJobPrompt()
		}
		if m.jobCancel != nil {
			m.jobCancel()
		}
		return m, tea.Quit

	case "esc", "x":
		if isConfig {
			m.mode = inputNone
		} else {
			cancelJobPrompt()
			m.statusLine = "Device selection cancelled."
		}
		return m, nil

	case "up", "k":
		if m.deviceCursor > 0 {
			m.deviceCursor--
		}
		return m, nil

	case "down", "j":
		if m.deviceCursor+1 < total {
			m.deviceCursor++
		}
		return m, nil

	case "enter":
		if isConfig {
			if m.deviceCursor <= 0 || len(m.deviceCandidates) == 0 {
				m.probe = ""
				m.statusLine = "Device ID set to (auto)"
			} else if idx := m.deviceCursor - 1; idx < len(m.deviceCandidates) {
				chosen := m.deviceCandidates[idx]
				m.probe = nonEmpty(chosen.ID, chosen.Port)
				m.statusLine = fmt.Sprintf("Device ID set to %q", m.probe)
			}
			m.mode = inputNone
			return m, nil
		}

		if m.devicePrompt != nil && m.deviceCursor >= 0 && m.deviceCursor < len(m.deviceCandidates) {
			chosen := m.deviceCandidates[m.deviceCursor]
			select {
			case m.devicePrompt.replyCh <- devicePromptReply{chosen: chosen}:
			default:
			}
			m.statusLine = fmt.Sprintf("Flashing selected device %s…", nonEmpty(chosen.ID, chosen.Port))
		}
		m.devicePrompt = nil
		m.mode = inputNone
		return m, nil
	}
	return m, nil
}

func (m *dashboardModel) handleInputKey(msg tea.KeyMsg) (tea.Model, tea.Cmd) {
	if m.mode == inputSelectJobDevice || m.mode == inputSelectConfigDevice {
		return m.handleDevicePickerKey(msg)
	}
	switch msg.String() {
	case "esc":
		m.mode = inputNone
		m.input.Blur()
		return m, nil
	case "enter":
		val := strings.TrimSpace(m.input.Value())
		switch m.mode {
		case inputFilterPackages:
			m.pkgFilter = val
			m.rebuildPackageRows()
			m.applySelectedPackageDefaults()
		case inputFilterTargets:
			m.targetFilter = val
			m.rebuildTargetFilter()
		case inputEditProbe:
			m.probe = val
			if m.probe == "" {
				m.statusLine = "Device ID set to (auto)"
			} else {
				m.statusLine = fmt.Sprintf("Device ID set to %q", m.probe)
			}
		case inputEditOutput:
			m.outputPath = val
			m.statusLine = fmt.Sprintf("Output set to %q", m.outputPath)
		}
		m.mode = inputNone
		m.input.Blur()
		return m, nil
	}

	var cmd tea.Cmd
	m.input, cmd = m.input.Update(msg)
	switch m.mode {
	case inputFilterPackages:
		m.pkgFilter = m.input.Value()
		m.rebuildPackageRows()
		m.applySelectedPackageDefaults()
	case inputFilterTargets:
		m.targetFilter = m.input.Value()
		m.rebuildTargetFilter()
	}
	return m, cmd
}

func (m *dashboardModel) handleNormalKey(msg tea.KeyMsg) (tea.Model, tea.Cmd) {
	key := msg.String()
	switch key {
	case "ctrl+c", "q":
		if m.jobCancel != nil {
			m.jobCancel()
		}
		return m, tea.Quit

	case "1":
		m.tab = tabWorkspace
		return m, nil
	case "2", "c":
		m.tab = tabTargets
		return m, nil
	case "3":
		m.tab = tabMemory
		return m, nil
	case "4":
		m.tab = tabToolchain
		return m, nil
	case "tab":
		m.tab = (m.tab + 1) % 4
		return m, nil
	case "shift+tab":
		m.tab = (m.tab + 3) % 4
		return m, nil

	case "x":
		if m.running && m.jobCancel != nil {
			m.jobCancel()
			m.statusLine = "Cancelling active job…"
		}
		return m, nil

	case "a":
		pkg, ok := m.selectedPackage()
		if !ok || !pkg.Config.IsMultiCore() {
			m.statusLine = "The selected package's target.yaml has no 'cores:' list."
			return m, nil
		}
		m.allCores = !m.allCores
		if m.allCores {
			m.statusLine = fmt.Sprintf("Build and flash all cores (%s)", coreNames(pkg.Config))
		} else {
			m.statusLine = fmt.Sprintf("Build and flash %s only", nonEmpty(m.cpu, "the selected CPU"))
		}
		return m, nil
	case "b":
		m.tab = tabWorkspace
		return m, m.startJob("BUILD")
	case "r", "F":
		m.tab = tabWorkspace
		return m, m.startJob("FLASH")
	case "s":
		if m.tab == tabMemory && m.sizeReport != nil {
			// Re-analyze on explicit 's' press as well.
		}
		return m, m.startJob("SIZE")
	}

	switch m.tab {
	case tabWorkspace:
		switch key {
		case "up", "k":
			if m.pkgCursor > 0 {
				m.pkgCursor--
				m.applySelectedPackageDefaults()
			}
		case "down", "j":
			if m.pkgCursor+1 < len(m.pkgRows) {
				m.pkgCursor++
				m.applySelectedPackageDefaults()
			}
		case "enter", "right", "l":
			m.openPackageRow()
		case "left", "h", "backspace":
			m.closePackageFolder()
		case "pgup":
			m.logView.HalfPageUp()
		case "pgdown":
			m.logView.HalfPageDown()
		case "/":
			m.mode = inputFilterPackages
			m.input.Prompt = "Filter packages: "
			m.input.SetValue(m.pkgFilter)
			m.input.Focus()
			return m, textinput.Blink
		case "f":
			if m.floatMode == "hardfp" {
				m.floatMode = "softfp"
			} else {
				m.floatMode = "hardfp"
			}
		case "o":
			idx := 0
			for i, v := range optCycle {
				if v == m.opt {
					idx = (i + 1) % len(optCycle)
					break
				}
			}
			m.opt = optCycle[idx]
		case "g":
			m.debug = !m.debug
		case "p":
			idx := 0
			for i, v := range m.backend.ProgrammerNames {
				if v == m.progName {
					idx = (i + 1) % len(m.backend.ProgrammerNames)
					break
				}
			}
			m.progName = m.backend.ProgrammerNames[idx]
		case "d":
			m.openConfigDevicePicker()
			return m, nil
		case "P":
			m.mode = inputEditProbe
			m.input.Prompt = "Device ID / Probe: "
			m.input.SetValue(m.probe)
			m.input.Focus()
			return m, textinput.Blink
		case "O":
			m.mode = inputEditOutput
			m.input.Prompt = "Output File Path: "
			m.input.SetValue(m.outputPath)
			m.input.Focus()
			return m, textinput.Blink
		case "w":
			m.saveSelectedTargetYAML()
		}

	case tabTargets:
		switch key {
		case "up", "k":
			if m.targetCursor > 0 {
				m.targetCursor--
			}
		case "down", "j":
			if m.targetCursor+1 < len(m.filteredTargets) {
				m.targetCursor++
			}
		case "pgup":
			m.targetCursor = max(0, m.targetCursor-10)
		case "pgdown":
			m.targetCursor = min(max(0, len(m.filteredTargets)-1), m.targetCursor+10)
		case "/":
			m.mode = inputFilterTargets
			m.input.Prompt = "Filter targets: "
			m.input.SetValue(m.targetFilter)
			m.input.Focus()
			return m, textinput.Blink
		case "enter":
			if len(m.filteredTargets) > 0 && m.targetCursor < len(m.filteredTargets) {
				chosen := m.targets[m.filteredTargets[m.targetCursor]]
				m.cpu = chosen.CPU
				m.allCores = false // an explicitly chosen CPU builds one image
				if chosen.FPU != "" && chosen.FPU != "nofpu" {
					m.floatMode = "hardfp"
				} else {
					m.floatMode = "softfp"
				}
				if chosen.Programmer != "" {
					m.progName = chosen.Programmer
				}
				m.statusLine = fmt.Sprintf("Selected target %s (%s, %s)", chosen.CPU, chosen.Core, m.floatMode)
				m.tab = tabWorkspace
			}
		case "y", "Y":
			// y copies the tags comma-separated, as -tags= takes them
			// (gopls buildFlags in VS Code); Y space-separated, as GoLand's
			// Custom tags field takes them.
			if len(m.filteredTargets) > 0 && m.targetCursor < len(m.filteredTargets) {
				t := m.targets[m.filteredTargets[m.targetCursor]]
				float := m.targetFloat(t)
				tags := t.BuildTags(float)
				if len(tags) == 0 {
					m.statusLine = fmt.Sprintf("No build tags known for %s.", t.CPU)
					return m, nil
				}
				sep, form := ",", "comma"
				if key == "Y" {
					sep, form = " ", "space"
				}
				return m, copyToClipboard(strings.Join(tags, sep), fmt.Sprintf("the %d build tags of %s (%s, %s-separated)", len(tags), t.CPU, float, form))
			}
		}

	case tabMemory:
		switch key {
		case "up", "k":
			if m.secOffset > 0 {
				m.secOffset--
			}
		case "down", "j":
			if m.sizeReport != nil && m.secOffset+1 < len(m.sizeReport.Sections) {
				m.secOffset++
			}
		case "o":
			m.sortByAddr = !m.sortByAddr
			m.secOffset = 0
		}

	case tabToolchain:
		switch key {
		case "d", "R":
			m.statusLine = "Refreshing toolchain diagnostics…"
			return m, m.loadCatalogCmd()
		case "up", "k":
			if m.toolScroll > 0 {
				m.toolScroll--
			}
		case "down", "j":
			m.toolScroll++
		}
	}

	return m, nil
}

func (m *dashboardModel) View() string {
	var b strings.Builder

	// Top application bar
	b.WriteString(m.renderHeaderBar() + "\n")
	b.WriteString(m.renderTabBar() + "\n\n")

	bodyHeight := max(12, m.height-7)
	switch m.tab {
	case tabWorkspace:
		b.WriteString(m.renderWorkspaceTab(bodyHeight))
	case tabTargets:
		b.WriteString(m.renderTargetsTab(bodyHeight))
	case tabMemory:
		b.WriteString(m.renderMemoryTab(bodyHeight))
	case tabToolchain:
		b.WriteString(m.renderToolchainTab(bodyHeight))
	}

	b.WriteByte('\n')
	b.WriteString(m.renderFooterBar())
	return b.String()
}

func (m *dashboardModel) renderHeaderBar() string {
	left := fmt.Sprintf("%s  %s  %s",
		StyleBrand.Render("SiGo"),
		StyleSubtitle.Render(m.backend.Version),
		StyleMuted.Render(truncateStr(displayPath(nonEmpty(m.workspaceRoot, m.pkgDir)), max(20, m.width/3))),
	)

	var status string
	if m.running {
		status = m.spin.View() + " " + StyleAccent.Render(m.jobAction+" RUNNING")
	} else if m.lastErr != nil {
		status = StyleDanger.Render("● ERROR")
	} else {
		status = StyleSuccess.Render("● READY")
	}

	cpuPill := m.cpu
	if cpuPill == "" {
		cpuPill = "no-cpu"
	}
	if m.allCores {
		cpuPill = "all cores"
	}
	right := fmt.Sprintf("%s  %s",
		StyleSubtitle.Render(fmt.Sprintf("[%s • %s • -O%s • %s]", cpuPill, m.floatMode, m.opt, m.progName)),
		status,
	)

	gap := m.width - lipgloss.Width(left) - lipgloss.Width(right) - 2
	if gap < 2 {
		gap = 2
	}
	return left + strings.Repeat(" ", gap) + right
}

func (m *dashboardModel) renderTabBar() string {
	tabs := []struct {
		id    dashboardTab
		label string
	}{
		{tabWorkspace, "1 Workspace & Build"},
		{tabTargets, fmt.Sprintf("2 Targets (%d)", len(m.targets))},
		{tabMemory, "3 Memory"},
		{tabToolchain, "4 Toolchain"},
	}

	activeTab := lipgloss.NewStyle().
		Bold(true).
		Foreground(lipgloss.Color("#FFFFFF")).
		Background(ColorAccent).
		Padding(0, 2)

	inactiveTab := lipgloss.NewStyle().
		Foreground(ColorSubtle).
		Padding(0, 2)

	var rendered []string
	for _, t := range tabs {
		if m.tab == t.id {
			rendered = append(rendered, activeTab.Render(t.label))
		} else {
			rendered = append(rendered, inactiveTab.Render(t.label))
		}
	}
	return strings.Join(rendered, " ")
}

func (m *dashboardModel) renderWorkspaceTab(bodyHeight int) string {
	leftW, rightW := m.workspaceColumnWidths()

	// Left top: package list
	pkgBoxH := max(6, bodyHeight-11)
	var pkgBuf strings.Builder
	var pkgTitle string
	if m.pkgFilter != "" {
		pkgTitle = fmt.Sprintf("Packages (%d)", len(m.pkgRows)) + "  " + StyleAccent.Render("/"+m.pkgFilter)
	} else {
		pkgTitle = "Packages  " + StyleAccent.Render(truncateLeft(displayPath(m.pkgDir), max(10, leftW-16)))
	}
	pkgBuf.WriteString(StyleTitle.Render(pkgTitle) + "\n")

	if len(m.pkgRows) == 0 {
		pkgBuf.WriteString(StyleMuted.Render("  No matching main packages found."))
	} else {
		visibleRows := max(3, pkgBoxH-2)
		start := 0
		if m.pkgCursor >= visibleRows {
			start = m.pkgCursor - visibleRows + 1
		}
		end := min(len(m.pkgRows), start+visibleRows)
		for i := start; i < end; i++ {
			row := m.pkgRows[i]
			cursor := "  "
			nameStyle := StyleSubtitle
			if i == m.pkgCursor {
				cursor = StyleAccent.Render("▸ ")
				nameStyle = StyleTitle
			}
			name := row.name
			if m.pkgFilter == "" {
				name += "/"
			}
			suffix := ""
			if row.pkg != nil {
				suffix += " " + lipgloss.NewStyle().Foreground(ColorCyan).Render("[main]")
				if row.pkg.HasTargetYAML {
					suffix += " " + lipgloss.NewStyle().Foreground(ColorSuccess).Render("[yaml]")
				}
			} else if m.pkgFilter == "" {
				nameStyle = StyleMuted
				if i == m.pkgCursor {
					nameStyle = StyleTitle
				}
			}
			maxLabel := leftW - 10 - lipgloss.Width(suffix)
			pkgBuf.WriteString(cursor + nameStyle.Render(truncateStr(name, maxLabel)) + suffix + "\n")
		}
	}
	pkgCard := StyleActiveCard.Width(leftW).Render(strings.TrimRight(pkgBuf.String(), "\n"))

	// Left bottom: build & flash configuration
	var cfgBuf strings.Builder
	cfgBuf.WriteString(StyleTitle.Render("Target & Build Settings") + "\n")
	dbgStr := "off"
	if m.debug {
		dbgStr = "on (-g)"
	}
	probeStr := m.probe
	if probeStr == "" {
		probeStr = "(auto)"
	}
	outStr := m.outputPath
	if outStr == "" {
		outStr = "(default)"
	}
	cpuStr := nonEmpty(m.cpu, "(select)")
	if m.allCores {
		if pkg, ok := m.selectedPackage(); ok {
			cpuStr = "all cores: " + coreNames(pkg.Config)
		}
		outStr = "(per core, from target.yaml)"
	}
	rows := [][3]string{
		{"[c]", "CPU", truncateStr(cpuStr, leftW-20)},
		{"[f]", "Float", m.floatMode},
		{"[o]", "Optimize", "-O" + m.opt},
		{"[g]", "Debug", dbgStr},
		{"[p]", "Programmer", m.progName},
		{"[d/P]", "Device ID", truncateStr(probeStr, leftW-20)},
		{"[O]", "Output", truncateStr(outStr, leftW-20)},
	}
	for _, r := range rows {
		cfgBuf.WriteString(fmt.Sprintf(" %s %-11s %s\n",
			StyleMuted.Render(r[0]),
			StyleSubtitle.Render(r[1]+":"),
			StyleAccent.Render(r[2]),
		))
	}
	cfgCard := StyleCard.Width(leftW).Render(strings.TrimRight(cfgBuf.String(), "\n"))

	leftCol := lipgloss.JoinVertical(lipgloss.Left, pkgCard, cfgCard)

	// Right column: active device picker modal (if open) + pipeline stages + compact memory + logs
	var rightParts []string

	switch m.mode {
	case inputSelectJobDevice:
		drv := m.progName
		if m.devicePrompt != nil && m.devicePrompt.driver != "" {
			drv = m.devicePrompt.driver
		}
		rightParts = append(rightParts, RenderDevicePickerCard(
			fmt.Sprintf("Select Target Device (%s)", drv),
			"Multiple candidate devices are connected — choose which device to program:",
			m.deviceCandidates,
			m.deviceCursor,
			false,
			"",
			rightW+4,
		))
	case inputSelectConfigDevice:
		rightParts = append(rightParts, RenderDevicePickerCard(
			"Select Target Device ID",
			"Pin a connected device for flashing, or keep (auto) to ask when multiple devices are connected:",
			m.deviceCandidates,
			m.deviceCursor,
			true,
			m.probe,
			rightW+4,
		))
	}

	var stageBuf strings.Builder
	hdr := StyleTitle.Render("Compiler & Programmer Pipeline")
	if pkg, ok := m.selectedPackage(); ok {
		hdr += "  " + StyleSubtitle.Render(pkg.Label)
	}
	stageBuf.WriteString(hdr + "\n")
	if len(m.stages) == 0 {
		stageBuf.WriteString(StyleMuted.Render("  Ready — press [b] Build, [r] Build & Flash, [s] Analyze Size, or [w] Save target.yaml"))
	} else {
		for _, st := range m.stages {
			var icon, label, dur string
			switch st.status {
			case "running":
				icon = m.spin.View()
				label = StyleTitle.Render(fmt.Sprintf("%-28s", st.name))
				dur = StyleSubtitle.Render(FormatDuration(time.Since(st.startedAt).Seconds()))
			case "done":
				icon = StyleSuccess.Render("✓")
				label = StyleSubtitle.Render(fmt.Sprintf("%-28s", st.name))
				dur = StyleMuted.Render(fmt.Sprintf("%6s", FormatDuration(st.duration.Seconds())))
			case "failed":
				icon = StyleDanger.Render("✗")
				label = StyleDanger.Render(fmt.Sprintf("%-28s", st.name))
				dur = StyleDanger.Render(fmt.Sprintf("%6s", FormatDuration(st.duration.Seconds())))
			}
			line := fmt.Sprintf("  %s %s %s", icon, label, dur)
			if st.detail != "" {
				line += "  " + StyleMuted.Render(truncateStr(st.detail, max(12, rightW-46)))
			}
			stageBuf.WriteString(line + "\n")
		}
	}
	rightParts = append(rightParts, StyleCard.Width(rightW).Render(strings.TrimRight(stageBuf.String(), "\n")))

	// Compact memory bars if a SizeReport exists
	if m.sizeReport != nil && len(m.sizeReport.Regions) > 0 {
		var memBuf strings.Builder
		memBuf.WriteString(StyleTitle.Render("Latest Memory Usage") + "  " + StyleMuted.Render("(press [3] for sections)") + "\n")
		barW := max(10, rightW-44)
		shown := 0
		for _, reg := range m.sizeReport.Regions {
			if reg.Size == 0 || shown >= 3 {
				continue
			}
			memBuf.WriteString(fmt.Sprintf("  %-10s %s %5.1f%%  %s / %s\n",
				truncateStr(reg.Name, 10),
				RenderRegionGauge(reg, barW),
				reg.Percent,
				elfimg.FormatBytes(reg.Used),
				elfimg.FormatBytes(reg.Size),
			))
			shown++
		}
		rightParts = append(rightParts, StyleCard.Width(rightW).Render(strings.TrimRight(memBuf.String(), "\n")))
	}

	// Logs card
	m.logView.Width = max(20, rightW-4)
	usedH := 0
	for _, p := range rightParts {
		usedH += lipgloss.Height(p)
	}
	m.logView.Height = max(4, bodyHeight-usedH-3)
	logCard := StyleCard.Width(rightW).Render(
		StyleTitle.Render("Output & Diagnostics") + "\n" + m.logView.View(),
	)
	rightParts = append(rightParts, logCard)

	rightCol := lipgloss.JoinVertical(lipgloss.Left, rightParts...)
	return lipgloss.JoinHorizontal(lipgloss.Top, leftCol, " ", rightCol)
}

// targetFloat is the float mode a target's build tags are shown and copied
// for: the selected float mode for the selected CPU, otherwise the mode
// selecting the target would pick.
func (m *dashboardModel) targetFloat(t TargetItem) string {
	if t.CPU == m.cpu && m.floatMode != "" {
		return m.floatMode
	}
	return t.DefaultFloat()
}

func (m *dashboardModel) renderTargetsTab(bodyHeight int) string {
	cardW := cardInnerWidth(m.width)
	innerW := max(54, cardW-2)
	var b strings.Builder

	title := fmt.Sprintf("Target MCU Catalog (%d matched)", len(m.filteredTargets))
	if m.targetFilter != "" {
		title += "  " + StyleAccent.Render("/"+m.targetFilter)
	}
	b.WriteString(StyleTitle.Render(title) + "  " + StyleMuted.Render("(Enter to select target, y/Y to copy its build tags comma/space-separated, / to search)") + "\n\n")

	pkgW, tagsW := packageAndTagsWidths(m.targets, m.filteredTargets, innerW-81)
	hdr := fmt.Sprintf("   %-16s %-11s %-13s %-13s %9s %9s  %-*s  %s",
		"CPU", "SERIES", "CORE", "FPU", "FLASH", "RAM", pkgW, "PACKAGE", "TAGS")
	b.WriteString(StyleTableHeader.Width(innerW).Render(hdr) + "\n")

	rowsAvail := max(5, bodyHeight-6)
	start := 0
	if m.targetCursor >= rowsAvail {
		start = m.targetCursor - rowsAvail + 1
	}
	end := min(len(m.filteredTargets), start+rowsAvail)

	for i := start; i < end; i++ {
		t := m.targets[m.filteredTargets[i]]
		cursor := "   "
		cpuCell := fmt.Sprintf("%-16s", t.CPU)
		if i == m.targetCursor {
			cursor = StyleAccent.Render(" ▸ ")
			cpuCell = StyleAccent.Render(cpuCell)
		} else {
			cpuCell = StyleTitle.Render(cpuCell)
		}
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
		b.WriteString(fmt.Sprintf("%s%s %-11s %-13s %-13s %9s %9s  %s  %s\n",
			cursor, cpuCell, t.Series, t.Core, fpuStr, flashStr, ramStr,
			StyleSubtitle.Render(fmt.Sprintf("%-*s", pkgW, truncateStr(t.Package, pkgW))),
			StyleMuted.Render(truncateStr(strings.Join(t.BuildTags(m.targetFloat(t)), ","), tagsW)),
		))
	}

	return StyleCard.Width(cardW).Render(strings.TrimRight(b.String(), "\n"))
}

func (m *dashboardModel) renderMemoryTab(bodyHeight int) string {
	if m.sizeReport == nil {
		cardW := cardInnerWidth(m.width)
		msg := StyleSubtitle.Render("No firmware size report loaded yet.\nPress [s] or [b] to build the selected package and inspect Flash, RAM, and ELF sections.")
		return StyleCard.Width(cardW).Render(msg)
	}

	topCard := RenderSizeReport(m.sizeReport, false, m.width)
	if len(m.sizeReport.Sections) == 0 {
		return topCard
	}

	cardW := cardInnerWidth(m.width)
	innerW := max(54, cardW-2)
	secs := make([]elfimg.SectionUsage, len(m.sizeReport.Sections))
	copy(secs, m.sizeReport.Sections)
	sortLabel := "size desc"
	if m.sortByAddr {
		sortLabel = "VMA asc"
		sort.SliceStable(secs, func(i, j int) bool {
			return secs[i].VMA < secs[j].VMA
		})
	} else {
		sort.SliceStable(secs, func(i, j int) bool {
			return secs[i].Size > secs[j].Size
		})
	}

	secNameW := max(26, innerW-54)
	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("%s  %s\n\n",
		StyleTitle.Render(fmt.Sprintf("ELF Sections (%d)", len(secs))),
		StyleMuted.Render(fmt.Sprintf("sorted by %s — press [o] to toggle sort, [↑/↓] to scroll", sortLabel)),
	))
	sb.WriteString(StyleTableHeader.Width(innerW).Render(fmt.Sprintf("  %-*s %-10s %-10s %11s %7s  %s", secNameW, "SECTION", "VMA", "LMA", "SIZE", "SHARE", "TYPE")) + "\n")

	rowsAvail := max(4, bodyHeight-lipgloss.Height(topCard)-6)
	start := min(m.secOffset, max(0, len(secs)-1))
	end := min(len(secs), start+rowsAvail)
	for i := start; i < end; i++ {
		s := secs[i]
		pct := 0.0
		if m.sizeReport.Total > 0 {
			pct = float64(s.Size) * 100.0 / float64(m.sizeReport.Total)
		}
		kind := "rodata"
		switch {
		case s.NoBits:
			kind = "bss"
		case s.Exec:
			kind = "code"
		case s.Write:
			kind = "data"
		}
		sectionName := s.Name
		if s.Image != "" {
			sectionName = s.Image + ":" + sectionName
		}
		sb.WriteString(fmt.Sprintf("  %-*s 0x%08X 0x%08X %9s %6.1f%%  %s\n",
			secNameW,
			truncateStr(sectionName, secNameW),
			s.VMA,
			s.LMA,
			elfimg.FormatBytes(s.Size),
			pct,
			StyleSubtitle.Render(kind),
		))
	}

	secCard := StyleCard.Width(cardW).Render(strings.TrimRight(sb.String(), "\n"))
	return lipgloss.JoinVertical(lipgloss.Left, topCard, secCard)
}

func (m *dashboardModel) renderToolchainTab(_ int) string {
	docCard := RenderDoctorReport("", m.doctor, m.width)
	envCard := RenderEnvReport("", m.envVars, m.width)
	return lipgloss.JoinVertical(lipgloss.Left, docCard, envCard)
}

func (m *dashboardModel) renderFooterBar() string {
	if m.mode == inputSelectJobDevice || m.mode == inputSelectConfigDevice {
		notice := ""
		if m.statusLine != "" {
			notice = StyleSubtitle.Render(m.statusLine) + "\n"
		}
		return notice + StyleMuted.Render("[↑/↓] select device • [Enter] confirm • [Esc] cancel")
	}
	if m.mode != inputNone {
		return StyleActiveCard.Width(max(40, m.width-2)).Render(
			m.input.View() + "  " + StyleMuted.Render("(Enter confirm • Esc cancel)"),
		)
	}

	var keys string
	switch m.tab {
	case tabWorkspace:
		keys = "[←/→] folders • [b] build • [r] flash • [s] size • [c] pick cpu • [d] pick device • [P] device id • [f] float • [o] opt • [p] prog • [w] save yaml • [/] filter • [q] quit"
	case tabTargets:
		keys = "[↑/↓] navigate • [/] search • [Enter] select target • [y] copy tags (-tags=) • [Y] copy tags (GoLand) • [1-4] switch tab • [q] quit"
	case tabMemory:
		keys = "[s] analyze selected package • [o] toggle sort • [↑/↓] scroll sections • [1-4] switch tab • [q] quit"
	case tabToolchain:
		keys = "[d] re-run doctor • [1-4] switch tab • [q] quit"
	}
	if m.running {
		keys = "[x] cancel running job • " + keys
	}

	notice := ""
	if m.statusLine != "" {
		notice = StyleSubtitle.Render(m.statusLine) + "\n"
	}
	return notice + StyleMuted.Render(truncateStr(keys, m.width))
}

func nonEmpty(s, fallback string) string {
	if s == "" {
		return fallback
	}
	return s
}

// RunDashboard launches the full-screen interactive SiGo TUI.
func RunDashboard(ctx context.Context, backend DashboardBackend) error {
	m := newDashboardModel(ctx, backend)
	p := tea.NewProgram(m, tea.WithAltScreen(), tea.WithContext(ctx))
	m.send = p.Send
	_, err := p.Run()
	return err
}

// coreNames lists the cores of a multi-core target.yaml, e.g. "cm7, cm4".
func coreNames(cfg *programmer.TargetConfigFile) string {
	cores, err := cfg.ExpandCores("")
	if err != nil {
		return ""
	}
	names := make([]string, 0, len(cores))
	for _, c := range cores {
		names = append(names, c.Name)
	}
	return strings.Join(names, ", ")
}
