package tui

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func TestRenderViews(t *testing.T) {
	rep := &elfimg.SizeReport{
		Path:         "firmware.elf",
		CPU:          "stm32h747xi",
		Optimization: "s",
		Text:         24576,
		Data:         1024,
		BSS:          4096,
		Total:        29696,
		Regions: []elfimg.RegionUsage{
			{Name: "FLASH", Origin: 0x08000000, Used: 25600, Size: 1024 * 1024, Percent: 2.44, NonVolatile: true},
			{Name: "RAM", Origin: 0x24000000, Used: 5120, Size: 512 * 1024, Percent: 0.98, NonVolatile: false},
		},
		Sections: []elfimg.SectionUsage{
			{Name: ".text", VMA: 0x08000000, LMA: 0x08000000, Size: 24576, Exec: true},
			{Name: ".data", VMA: 0x24000000, LMA: 0x08006000, Size: 1024, Write: true},
			{Name: ".bss", VMA: 0x24000400, LMA: 0x24000400, Size: 4096, NoBits: true, Write: true},
		},
	}

	sizeView := RenderSizeReport(rep, true, 100)
	for _, want := range []string{"Memory Footprint", "stm32h747xi", "FLASH", "RAM", ".text", ".bss"} {
		if !strings.Contains(sizeView, want) {
			t.Errorf("RenderSizeReport missing %q:\n%s", want, sizeView)
		}
	}

	targetsView := RenderTargetsTable([]TargetItem{
		{CPU: "stm32h747xi", Series: "STM32H7x7", Core: "cortex-m7", FPU: "fpv5-d16", FlashBytes: 2 * 1024 * 1024, RAMBytes: 512 * 1024, Package: "pkg.si-go.dev/chip/stm32"},
	}, "stm32", 100)
	if !strings.Contains(targetsView, "stm32h747xi") || !strings.Contains(targetsView, "STM32H7x7") {
		t.Errorf("unexpected RenderTargetsTable output:\n%s", targetsView)
	}

	docView := RenderDoctorReport("v0.1.0", []DoctorItem{
		{Name: "SIGOROOT", Status: "OK", Required: true, Detail: "/opt/sigo"},
		{Name: "Sysroots", Status: "WARN", Required: false, Detail: "partial"},
	}, 100)
	if !strings.Contains(docView, "Doctor") || !strings.Contains(docView, "SIGOROOT") || !strings.Contains(docView, "1 ok") {
		t.Errorf("unexpected RenderDoctorReport output:\n%s", docView)
	}

	envView := RenderEnvReport("v0.1.0", []EnvItem{
		{Key: "SIGOROOT", Value: "/opt/sigo"},
		{Key: "GOPROXY", Value: ""},
	}, 100)
	if !strings.Contains(envView, "Environment") || !strings.Contains(envView, "SIGOROOT") || !strings.Contains(envView, "(unset)") {
		t.Errorf("unexpected RenderEnvReport output:\n%s", envView)
	}

	// Verify full-width expansion on wide terminals (e.g. 200 columns).
	const wideCols = 200
	for name, rendered := range map[string]string{
		"size":   RenderSizeReport(rep, true, wideCols),
		"doctor": RenderDoctorReport("", []DoctorItem{{Name: "Sysroots", Status: "OK", Detail: strings.Repeat("armv7em-fp, ", 10)}}, wideCols),
		"env":    RenderEnvReport("", []EnvItem{{Key: "SIGOROOT", Value: "/opt/sigo"}}, wideCols),
	} {
		if gotW := lipgloss.Width(rendered); gotW != wideCols {
			t.Errorf("%s outer width = %d, want %d", name, gotW, wideCols)
		}
	}
}

type captureSink struct {
	stages []StageUpdate
	lines  []string
}

func (c *captureSink) Stage(u StageUpdate) { c.stages = append(c.stages, u) }
func (c *captureSink) LogLine(l string)    { c.lines = append(c.lines, l) }

func TestLogWriterLineBuffering(t *testing.T) {
	sink := &captureSink{}
	lw := NewLogWriter(sink)

	_, _ = lw.Write([]byte("first "))
	_, _ = lw.Write([]byte("line\r\nsec"))
	_, _ = lw.Write([]byte("ond line\ntrailing"))
	lw.Flush()

	want := []string{"first line", "second line", "trailing"}
	if len(sink.lines) != len(want) {
		t.Fatalf("got %d lines (%v), want %v", len(sink.lines), sink.lines, want)
	}
	for i := range want {
		if sink.lines[i] != want[i] {
			t.Errorf("line[%d] = %q, want %q", i, sink.lines[i], want[i])
		}
	}
}

func TestInlinePipelineModelLifecycle(t *testing.T) {
	m := newInlinePipelineModel(PipelineConfig{
		Action:    "BUILD",
		Target:    "./blinky",
		CPU:       "atsamd21g18a",
		Float:     "softfp",
		Opt:       "s",
		Output:    "blinky.elf",
		ShowSize:  true,
		TermWidth: 96,
	}, func() {})

	next, _ := m.Update(pipelineStageMsg{Name: "Parsing packages", Status: "started"})
	m = next.(inlinePipelineModel)
	if !strings.Contains(m.View(), "Parsing packages") {
		t.Fatalf("expected running stage in View:\n%s", m.View())
	}

	next, _ = m.Update(pipelineStageMsg{
		Name:     "Parsing packages",
		Status:   "done",
		Duration: 140 * time.Millisecond,
		SizeReport: &elfimg.SizeReport{
			Path: "blinky.elf",
			Text: 4096,
			Regions: []elfimg.RegionUsage{
				{Name: "FLASH", Used: 4096, Size: 262144, Percent: 1.56, NonVolatile: true},
			},
		},
	})
	m = next.(inlinePipelineModel)

	next, _ = m.Update(pipelineDoneMsg{elapsed: 900 * time.Millisecond})
	m = next.(inlinePipelineModel)

	out := m.View()
	for _, want := range []string{"Completed", "blinky.elf", "Memory Footprint", "FLASH"} {
		if !strings.Contains(out, want) {
			t.Errorf("completed pipeline View missing %q:\n%s", want, out)
		}
	}

	// Verify failure marks running stage as failed.
	failModel := newInlinePipelineModel(PipelineConfig{Action: "FLASH", Target: "fw.elf"}, nil)
	next, _ = failModel.Update(pipelineStageMsg{Name: "Programming device", Status: "started"})
	failModel = next.(inlinePipelineModel)
	next, _ = failModel.Update(pipelineLogMsg("Error: no probe found"))
	failModel = next.(inlinePipelineModel)
	next, _ = failModel.Update(pipelineDoneMsg{err: errors.New("probe missing"), elapsed: 50 * time.Millisecond})
	failModel = next.(inlinePipelineModel)
	if !strings.Contains(failModel.View(), "Failed") || !strings.Contains(failModel.View(), "no probe found") {
		t.Errorf("expected failure details in View:\n%s", failModel.View())
	}
}

func TestDiscoverWorkspacePackagesAndSaveYAML(t *testing.T) {
	tmp := t.TempDir()
	if err := os.WriteFile(filepath.Join(tmp, "go.mod"), []byte("module example.com/fw\n\ngo 1.25\n"), 0644); err != nil {
		t.Fatal(err)
	}

	appA := filepath.Join(tmp, "cmd", "sensor")
	if err := os.MkdirAll(appA, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(appA, "main.go"), []byte(`//go:build stm32h7x7
package main
func main() {}
`), 0644); err != nil {
		t.Fatal(err)
	}

	appB := filepath.Join(tmp, "boards", "feather")
	if err := os.MkdirAll(appB, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(appB, "main.go"), []byte("package main\nfunc main() {}\n"), 0644); err != nil {
		t.Fatal(err)
	}
	yamlCfg := &programmer.TargetConfigFile{
		CPU:          "atsamd21g18a",
		Float:        "softfp",
		Optimization: "z",
	}
	yamlPath := filepath.Join(appB, "target.yaml")
	if err := SaveTargetYAML(yamlPath, yamlCfg); err != nil {
		t.Fatalf("SaveTargetYAML: %v", err)
	}

	wsRoot, items := DiscoverWorkspacePackages(tmp)
	if wsRoot != tmp {
		t.Fatalf("wsRoot = %q, want %q", wsRoot, tmp)
	}
	if len(items) != 2 {
		t.Fatalf("discovered %d packages (%+v), want 2", len(items), items)
	}

	// items are sorted alphabetically: boards/feather then cmd/sensor.
	if !items[0].HasTargetYAML || items[0].Config == nil || items[0].Config.CPU != "atsamd21g18a" {
		t.Errorf("expected boards/feather target.yaml to load, got %+v", items[0])
	}
	if items[1].InferredCPU != "stm32h747xi" || items[1].InferredFloat != "hardfp" {
		t.Errorf("expected cmd/sensor to infer stm32h747xi/hardfp, got %+v", items[1])
	}
}

func TestDashboardInteractions(t *testing.T) {
	tmp := t.TempDir()
	_ = os.WriteFile(filepath.Join(tmp, "go.mod"), []byte("module example.com/demo\n\ngo 1.25\n"), 0644)
	pkgDir := filepath.Join(tmp, "blinky")
	_ = os.MkdirAll(pkgDir, 0755)
	_ = os.WriteFile(filepath.Join(pkgDir, "main.go"), []byte("package main\nfunc main() {}\n"), 0644)

	var builtParams BuildRequestParams
	backend := DashboardBackend{
		Version:         "v0.1.0-test",
		StartDir:        tmp,
		ProgrammerNames: []string{"openocd", "bossac", "qemu"},
		DiscoverTargets: func() ([]TargetItem, error) {
			return []TargetItem{
				{CPU: "atsamd21g18a", Series: "ATSAMD21", Core: "cortex-m0plus", FPU: "nofpu", FlashBytes: 262144, RAMBytes: 32768, Programmer: "bossac"},
				{CPU: "stm32h747xi", Series: "STM32H7x7", Core: "cortex-m7", FPU: "fpv5-d16", FlashBytes: 2097152, RAMBytes: 524288, Programmer: "openocd"},
			}, nil
		},
		RunDoctor: func() ([]DoctorItem, bool) {
			return []DoctorItem{{Name: "SIGOROOT", Status: "OK", Detail: "/sigo"}}, false
		},
		ListEnv: func() []EnvItem {
			return []EnvItem{{Key: "SIGOROOT", Value: "/sigo"}}
		},
		Build: func(_ context.Context, params BuildRequestParams, _ PipelineSink) (*elfimg.SizeReport, string, error) {
			builtParams = params
			return &elfimg.SizeReport{
				Path:  "blinky.elf",
				CPU:   params.CPU,
				Text:  8192,
				Total: 8192,
				Regions: []elfimg.RegionUsage{
					{Name: "FLASH", Used: 8192, Size: 2097152, Percent: 0.39, NonVolatile: true},
				},
				Sections: []elfimg.SectionUsage{
					{Name: ".text", VMA: 0x08000000, LMA: 0x08000000, Size: 8192, Exec: true},
				},
			}, "blinky.elf", nil
		},
	}

	m := newDashboardModel(context.Background(), backend)
	m.Update(tea.WindowSizeMsg{Width: 120, Height: 36})

	// Load catalog data.
	catMsg := m.loadCatalogCmd()()
	m.Update(catMsg)

	// Switch to Targets tab ('2'), move down to stm32h747xi, press Enter.
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'2'}})
	if m.tab != tabTargets {
		t.Fatalf("expected tabTargets, got %v", m.tab)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.tab != tabWorkspace || m.cpu != "stm32h747xi" || m.floatMode != "hardfp" {
		t.Fatalf("expected target selection to set stm32h747xi/hardfp and return to workspace, got tab=%v cpu=%q float=%q", m.tab, m.cpu, m.floatMode)
	}

	// Trigger build ('b') and execute returned tea.Cmd synchronously.
	_, buildCmd := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'b'}})
	if buildCmd == nil {
		t.Fatal("expected non-nil buildCmd")
	}
	finMsg := buildCmd()
	m.Update(finMsg)
	if builtParams.CPU != "stm32h747xi" || m.sizeReport == nil {
		t.Fatalf("expected build to populate sizeReport for stm32h747xi, got cpu=%q report=%v", builtParams.CPU, m.sizeReport)
	}

	// Save target.yaml ('w') and verify file exists.
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'w'}})
	if _, err := os.Stat(filepath.Join(pkgDir, "target.yaml")); err != nil {
		t.Fatalf("expected target.yaml to be saved: %v", err)
	}

	// Render all four tabs on a wide 200-column terminal and verify full-width utilization.
	m.Update(tea.WindowSizeMsg{Width: 200, Height: 40})
	for _, tabKey := range []rune{'1', '2', '3', '4'} {
		m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{tabKey}})
		view := m.View()
		if view == "" {
			t.Errorf("empty view on tab %c", tabKey)
		}
		if gotW := lipgloss.Width(view); gotW < 198 || gotW > 200 {
			t.Errorf("tab %c width = %d on 200-col terminal, want 198..200", tabKey, gotW)
		}
	}
}

func TestDashboardAllCores(t *testing.T) {
	tmp := t.TempDir()
	write := func(rel, body string) {
		t.Helper()
		p := filepath.Join(tmp, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("go.mod", "module example.com/amp\n\ngo 1.25\n")
	write("main.go", "package main\nfunc main() {}\n")
	write("cm4/main.go", "package main\nfunc main() {}\n")
	write("target.yaml", `float: hardfp
cores:
  - name: cm7
    package: .
    cpu: stm32h747xi-cm7
  - name: cm4
    package: ./cm4
    cpu: stm32h747xi-cm4
`)

	var got []BuildRequestParams
	record := func(_ context.Context, p BuildRequestParams, _ PipelineSink) (*elfimg.SizeReport, string, error) {
		got = append(got, p)
		return nil, "", nil
	}
	backend := DashboardBackend{
		StartDir: tmp,
		Build:    record,
		Flash:    record,
		Size: func(ctx context.Context, p BuildRequestParams, s PipelineSink) (*elfimg.SizeReport, error) {
			_, _, err := record(ctx, p, s)
			return nil, err
		},
	}
	m := newDashboardModel(context.Background(), backend)
	m.Update(tea.WindowSizeMsg{Width: 120, Height: 36})

	root := -1
	for i, row := range m.pkgRows {
		if row.pkg != nil && row.pkg.Dir == tmp {
			root = i
		}
	}
	if root < 0 {
		t.Fatal("root package not discovered")
	}
	m.pkgCursor = root
	m.applySelectedPackageDefaults()

	if !m.allCores || m.cpu != "stm32h747xi-cm7" {
		t.Fatalf("multi-core package: allCores=%v cpu=%q, want all cores with the cm7 CPU as default", m.allCores, m.cpu)
	}
	if !strings.Contains(m.View(), "all cores") {
		t.Error("view does not show all-cores mode")
	}

	run := func(key rune) BuildRequestParams {
		t.Helper()
		_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{key}})
		if cmd == nil {
			t.Fatalf("key %q started no job: %s", key, m.statusLine)
		}
		m.Update(cmd())
		return got[len(got)-1]
	}
	if p := run('b'); !p.AllCores {
		t.Error("build did not request all cores")
	}
	if p := run('r'); !p.AllCores {
		t.Error("flash did not request all cores")
	}
	if p := run('s'); p.AllCores || p.CPU != "stm32h747xi-cm7" {
		t.Errorf("size should analyze one image: AllCores=%v CPU=%q", p.AllCores, p.CPU)
	}

	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'a'}})
	if m.allCores {
		t.Fatal("'a' did not switch to single-core mode")
	}
	if p := run('b'); p.AllCores || p.CPU != "stm32h747xi-cm7" {
		t.Errorf("single-core build: AllCores=%v CPU=%q", p.AllCores, p.CPU)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'a'}})
	if !m.allCores {
		t.Fatal("'a' did not switch back to all cores")
	}
}

func TestPackageBrowsing(t *testing.T) {
	tmp := t.TempDir()
	write := func(rel, content string) {
		t.Helper()
		p := filepath.Join(tmp, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0644); err != nil {
			t.Fatal(err)
		}
	}
	const mainGo = "package main\nfunc main() {}\n"
	// A release bundle: bin/ holds no module; examples/ is one.
	write("bundle/bin/sigoc", "")
	write("bundle/examples/go.mod", "module example.com/fw\n\ngo 1.25\n")
	write("bundle/examples/blinky/main.go", mainGo)
	write("bundle/examples/blinky/target.yaml", "opt: z\n")
	write("bundle/examples/lib/lib.go", "package lib\n")
	write("bundle/examples/st/hello/main.go", mainGo)
	bundle := filepath.Join(tmp, "bundle")
	bin := filepath.Join(bundle, "bin")
	examples := filepath.Join(bundle, "examples")

	m := newDashboardModel(context.Background(), DashboardBackend{StartDir: bin})
	m.Update(tea.WindowSizeMsg{Width: 120, Height: 36})
	key := func(k tea.KeyMsg) { m.Update(k) }
	names := func() string {
		var out []string
		for _, r := range m.pkgRows {
			out = append(out, r.name)
		}
		return strings.Join(out, ",")
	}
	expect := func(dir, rows string) {
		t.Helper()
		if m.pkgDir != dir || names() != rows {
			t.Fatalf("browsing %q rows %s, want %q rows %s", m.pkgDir, names(), dir, rows)
		}
	}
	selected := func() string {
		if pkg, ok := m.selectedPackage(); ok {
			return pkg.Dir
		}
		return ""
	}

	// Outside any module: only "." and "..", and nothing to filter.
	expect(bin, ".,..")
	if selected() != "" || len(m.packages) != 0 {
		t.Fatalf("selected %q with %d packages outside any module", selected(), len(m.packages))
	}
	view := m.View()
	if !strings.Contains(view, "./") || !strings.Contains(view, "../") {
		t.Errorf("view lacks . and ..:\n%s", view)
	}

	// ".." goes up with the cursor on the folder left.
	key(tea.KeyMsg{Type: tea.KeyDown})
	key(tea.KeyMsg{Type: tea.KeyEnter})
	expect(bundle, ".,..,bin,examples")
	if m.pkgCursor != 2 {
		t.Fatalf("cursor %d after going up, want 2 (bin)", m.pkgCursor)
	}

	// Entering a module selects its first package and loads the workspace.
	key(tea.KeyMsg{Type: tea.KeyDown})
	key(tea.KeyMsg{Type: tea.KeyRight})
	expect(examples, ".,..,blinky,lib,st")
	if selected() != filepath.Join(examples, "blinky") || !m.pkgRows[m.pkgCursor].pkg.HasTargetYAML {
		t.Fatalf("selected %q, want blinky with its target.yaml", selected())
	}
	if len(m.packages) != 2 {
		t.Fatalf("loaded %d packages, want 2", len(m.packages))
	}
	if m.pkgRows[3].pkg != nil {
		t.Error("lib is not a main package")
	}

	// "." in a package folder selects that package.
	key(tea.KeyMsg{Type: tea.KeyDown})
	key(tea.KeyMsg{Type: tea.KeyDown})
	key(tea.KeyMsg{Type: tea.KeyEnter})
	expect(filepath.Join(examples, "st"), ".,..,hello")
	key(tea.KeyMsg{Type: tea.KeyEnter})
	expect(filepath.Join(examples, "st", "hello"), ".,..")
	if m.pkgCursor != 0 || selected() != filepath.Join(examples, "st", "hello") {
		t.Fatalf("cursor %d selected %q, want . as the hello package", m.pkgCursor, selected())
	}
	key(tea.KeyMsg{Type: tea.KeyBackspace})
	key(tea.KeyMsg{Type: tea.KeyLeft})
	expect(examples, ".,..,blinky,lib,st")
	if m.pkgCursor != 4 {
		t.Fatalf("cursor %d, want 4 (st)", m.pkgCursor)
	}

	// Filtering lists packages by label; Enter browses to the match.
	m.pkgFilter = "hello"
	m.rebuildPackageRows()
	if names() != "st/hello" {
		t.Fatalf("filtered rows %s", names())
	}
	key(tea.KeyMsg{Type: tea.KeyEnter})
	expect(filepath.Join(examples, "st"), ".,..,hello")
	if m.pkgFilter != "" || selected() != filepath.Join(examples, "st", "hello") {
		t.Fatalf("filter %q selected %q after opening a match", m.pkgFilter, selected())
	}
}

func TestDashboardDeviceSelectionPromptAndPicker(t *testing.T) {
	tmp := t.TempDir()
	_ = os.WriteFile(filepath.Join(tmp, "go.mod"), []byte("module example.com/devpick\n\ngo 1.25\n"), 0o644)
	pkgDir := filepath.Join(tmp, "feather")
	_ = os.MkdirAll(pkgDir, 0o755)
	_ = os.WriteFile(filepath.Join(pkgDir, "main.go"), []byte("//go:build atsamd21g18a\npackage main\nfunc main() {}\n"), 0o644)

	candidates := []programmer.CandidateDevice{
		{ID: "COM5", Port: "COM5", VID: "2e8a", PID: "000a", Product: "RP2040 USB CDC", Kind: "serial"},
		{ID: "COM8", Port: "COM8", VID: "239a", PID: "800b", Serial: "993A1B2C", Product: "Adafruit Feather M0", Kind: "serial", Recommended: true},
	}

	var flashedDeviceID string
	msgCh := make(chan tea.Msg, 8)

	backend := DashboardBackend{
		StartDir: tmp,
		DiscoverDevices: func() []programmer.CandidateDevice {
			return candidates
		},
		Flash: func(ctx context.Context, params BuildRequestParams, _ PipelineSink) (*elfimg.SizeReport, string, error) {
			if params.DeviceID != "" {
				flashedDeviceID = params.DeviceID
				return nil, "bossac", nil
			}
			chosen, err := params.SelectDevice(ctx, "bossac", candidates)
			if err != nil {
				return nil, "", err
			}
			flashedDeviceID = chosen.ID
			return nil, "bossac", nil
		},
	}

	m := newDashboardModel(context.Background(), backend)
	m.send = func(msg tea.Msg) { msgCh <- msg }
	m.Update(tea.WindowSizeMsg{Width: 120, Height: 36})

	// Select the feather package row.
	for i, row := range m.pkgRows {
		if row.pkg != nil {
			m.pkgCursor = i
			m.applySelectedPackageDefaults()
			break
		}
	}
	m.cpu = "atsamd21g18a"

	// 1. Start FLASH with auto device ID -> background job requests disambiguation via m.send.
	_, flashCmd := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'r'}})
	if flashCmd == nil {
		t.Fatalf("expected non-nil flashCmd (status=%s)", m.statusLine)
	}

	doneCh := make(chan tea.Msg, 1)
	go func() {
		doneCh <- flashCmd()
	}()

	promptMsg := <-msgCh
	m.Update(promptMsg)
	if m.mode != inputSelectJobDevice {
		t.Fatalf("expected inputSelectJobDevice, got %v", m.mode)
	}
	// Cursor must pre-select the Recommended candidate (index 1 = COM8).
	if m.deviceCursor != 1 {
		t.Fatalf("expected recommended candidate index 1 pre-selected, got %d", m.deviceCursor)
	}
	view := m.View()
	if !strings.Contains(view, "Select Target Device (bossac)") || !strings.Contains(view, "COM8") {
		t.Fatalf("expected device picker modal in View(), got:\n%s", view)
	}

	// Confirm COM8 with Enter.
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	finMsg := <-doneCh
	m.Update(finMsg)
	if m.lastErr != nil || flashedDeviceID != "COM8" {
		t.Fatalf("expected FLASH to succeed on COM8, got device=%q err=%v", flashedDeviceID, m.lastErr)
	}

	// 2. Open manual device picker ('d'), select COM5 (row 1; row 0 is "(auto)"), and save target.yaml.
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'d'}})
	if m.mode != inputSelectConfigDevice {
		t.Fatalf("expected inputSelectConfigDevice, got %v", m.mode)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyDown}) // move from (auto) -> COM5
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.probe != "COM5" {
		t.Fatalf("expected m.probe = COM5, got %q", m.probe)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'w'}})
	loadedCfg, err := programmer.LoadTargetConfig(filepath.Join(pkgDir, "target.yaml"))
	if err != nil || loadedCfg.Flash.DeviceID != "COM5" {
		t.Fatalf("expected saved target.yaml flash.deviceId=COM5, got cfg=%+v err=%v", loadedCfg, err)
	}
}
