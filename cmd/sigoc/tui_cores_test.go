package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/internal/tui"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

type recordSink struct {
	stages, logs []string
}

func (s *recordSink) Stage(u tui.StageUpdate) { s.stages = append(s.stages, u.Name) }
func (s *recordSink) LogLine(line string)     { s.logs = append(s.logs, line) }

func twoCoreProject(t *testing.T) tui.PackageItem {
	t.Helper()
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "cm4"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := &programmer.TargetConfigFile{
		Float:       "hardfp",
		BaseDir:     root,
		FallbackDir: root,
		Cores: []programmer.CoreTargetYAMLConfig{
			{Name: "cm7", Package: ".", CPU: "stm32h747xi-cm7", Tags: []string{"enable_tls"}, Output: "./bin/cm7.elf"},
			{Name: "cm4", Package: "./cm4", CPU: "stm32h747xi-cm4", Float: "softfp", Output: "./bin/cm4.elf"},
		},
	}
	return tui.PackageItem{Label: "app", Dir: root, ModuleRoot: root, RelPkg: ".", HasTargetYAML: true, Config: cfg}
}

func TestForEachDashboardCore(t *testing.T) {
	pkg := twoCoreProject(t)
	params := tui.BuildRequestParams{
		Package: pkg, CPU: "stm32h747xi-cm7", Float: "hardfp", Opt: "z",
		Output: "ignored.elf", AllCores: true,
	}

	type call struct {
		cpu, float, relPkg, output string
		tags                       []string
		all                        bool
	}
	var calls []call
	job := func(_ context.Context, p tui.BuildRequestParams, sink tui.PipelineSink) (*elfimg.SizeReport, string, error) {
		cfg := dashboardConfig(p)
		calls = append(calls, call{p.CPU, p.Float, p.Package.RelPkg, p.Output, cfg.Tags, p.AllCores})
		sink.Stage(tui.StageUpdate{Name: "Linking", Status: "done"})
		sink.LogLine("ok")
		return &elfimg.SizeReport{Path: p.CPU}, filepath.Base(cfg.Output), nil
	}
	sink := &recordSink{}
	rep, artifacts, err := forEachDashboardCore(context.Background(), params, sink, job)
	if err != nil {
		t.Fatal(err)
	}

	if len(calls) != 2 {
		t.Fatalf("job ran %d times, want 2", len(calls))
	}
	cm7, cm4 := calls[0], calls[1]
	if cm7.cpu != "stm32h747xi-cm7" || cm7.relPkg != "." || cm7.float != "hardfp" ||
		len(cm7.tags) != 1 || cm7.tags[0] != "enable_tls" {
		t.Errorf("cm7 run = %+v", cm7)
	}
	if cm4.cpu != "stm32h747xi-cm4" || cm4.relPkg != "./cm4" || cm4.float != "softfp" || len(cm4.tags) != 0 {
		t.Errorf("cm4 run = %+v", cm4)
	}
	for _, c := range calls {
		if c.output != "" || c.all {
			t.Errorf("per-core run kept Output %q / AllCores %v", c.output, c.all)
		}
	}
	if artifacts != "cm7.elf, cm4.elf" {
		t.Errorf("artifacts = %q", artifacts)
	}
	if rep == nil || rep.Path != "stm32h747xi-cm4" {
		t.Errorf("report should be the last core's, got %+v", rep)
	}
	if strings.Join(sink.stages, "|") != "[cm7] Linking|[cm4] Linking" ||
		strings.Join(sink.logs, "|") != "[cm7] ok|[cm4] ok" {
		t.Errorf("stages %v, logs %v: want per-core prefixes", sink.stages, sink.logs)
	}
}

func TestForEachDashboardCoreStopsOnError(t *testing.T) {
	params := tui.BuildRequestParams{Package: twoCoreProject(t), AllCores: true}
	ran := 0
	boom := errors.New("link failed")
	job := func(context.Context, tui.BuildRequestParams, tui.PipelineSink) (*elfimg.SizeReport, string, error) {
		ran++
		return nil, "", boom
	}
	_, _, err := forEachDashboardCore(context.Background(), params, &recordSink{}, job)
	if !errors.Is(err, boom) || !strings.Contains(err.Error(), "core cm7") {
		t.Fatalf("err = %v, want the cm7 failure", err)
	}
	if ran != 1 {
		t.Fatalf("job ran %d times after the first core failed", ran)
	}
}
