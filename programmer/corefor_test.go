package programmer

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestCoreFor(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "cm4"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := &TargetConfigFile{
		Float:     "hardfp",
		StackSize: 4096,
		Tags:      []string{"common"},
		Output:    "./bin/firmware.elf", // combined image
		BaseDir:   root,
		Cores: []CoreTargetYAMLConfig{
			{Name: "cm7", Package: ".", CPU: "stm32h747xi-cm7", StackSize: 32768, Tags: []string{"enable_tls"}, Output: "./bin/cm7.elf"},
			{Name: "cm4", Package: "./cm4", CPU: "stm32h747xi-cm4", Output: "./bin/cm4.elf"},
		},
	}

	tests := []struct {
		name, dir, cpu string
		want           string // core name, or "" for the top-level config
	}{
		{"root package, its CPU", root, "stm32h747xi-cm7", "cm7"},
		{"root package, CPU not chosen", root, "", "cm7"},
		{"cm4 package, its CPU", filepath.Join(root, "cm4"), "stm32h747xi-cm4", "cm4"},
		// The package decides when the CPU belongs to another core.
		{"cm4 package, cm7 CPU", filepath.Join(root, "cm4"), "STM32H747XI-CM7", "cm4"},
		{"other package, cm4 CPU", filepath.Join(root, "tools"), "stm32h747xi-cm4", "cm4"},
		{"other package, core name", filepath.Join(root, "tools"), "cm7", "cm7"},
		{"no match", filepath.Join(root, "tools"), "rp2040", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := cfg.CoreFor(tt.dir, tt.cpu)
			if tt.want == "" {
				// The top-level settings, minus the combined image's path.
				if got.Name != "" || got.Float != cfg.Float || len(got.Cores) != len(cfg.Cores) {
					t.Fatalf("got core %q, want the top-level config", got.Name)
				}
				if got.Output != "" {
					t.Fatalf("unmatched build would write the combined image %q", got.Output)
				}
				if cfg.Output != "./bin/firmware.elf" {
					t.Fatal("CoreFor modified the config")
				}
				return
			}
			if got == cfg || got.Name != tt.want {
				t.Fatalf("got %q, want core %q", got.Name, tt.want)
			}
		})
	}

	cm7 := cfg.CoreFor(root, "stm32h747xi-cm7")
	if !slices.Equal(cm7.Tags, []string{"common", "enable_tls"}) {
		t.Errorf("cm7 tags = %v, want top-level tags plus the core's", cm7.Tags)
	}
	if cm7.StackSize != 32768 || cm7.Float != "hardfp" || cm7.Output != "./bin/cm7.elf" {
		t.Errorf("cm7 merged settings wrong: stack %d, float %q, output %q", cm7.StackSize, cm7.Float, cm7.Output)
	}
	cm4 := cfg.CoreFor(filepath.Join(root, "cm4"), "")
	if cm4.StackSize != 4096 || !slices.Equal(cm4.Tags, []string{"common"}) {
		t.Errorf("cm4 should inherit top-level stack and tags only: stack %d, tags %v", cm4.StackSize, cm4.Tags)
	}

	if got := cfg.CombinedOutput(); got != filepath.Join(root, "bin", "firmware.elf") {
		t.Errorf("CombinedOutput = %q", got)
	}
	if got := cm7.CombinedOutput(); got != "" {
		t.Errorf("a single core has no combined output, got %q", got)
	}

	single := &TargetConfigFile{CPU: "rp2040", Output: "fw.elf"}
	if single.CombinedOutput() != "" {
		t.Error("single-core config has no combined output")
	}
	if single.CoreFor(root, "stm32h747xi-cm7") != single {
		t.Error("single-core config should be returned as is")
	}
	var none *TargetConfigFile
	if none.CoreFor(root, "") != nil {
		t.Error("nil config should stay nil")
	}
}

func TestTargetYAMLGC(t *testing.T) {
	dir := t.TempDir()
	valid := filepath.Join(dir, "valid.yaml")
	if err := os.WriteFile(valid, []byte("gc: none\ncores:\n  - name: cm7\n    cpu: stm32h747xi-cm7\n    gc: default\n  - name: cm4\n    cpu: stm32h747xi-cm4\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadTargetConfig(valid)
	if err != nil {
		t.Fatalf("LoadTargetConfig(valid): %v", err)
	}
	if cfg.GC != "none" {
		t.Fatalf("top-level GC = %q, want none", cfg.GC)
	}
	cores, err := cfg.ExpandCores("")
	if err != nil {
		t.Fatalf("ExpandCores: %v", err)
	}
	if cores[0].GC != "default" {
		t.Errorf("cm7 GC = %q, want default (core override)", cores[0].GC)
	}
	if cores[1].GC != "none" {
		t.Errorf("cm4 GC = %q, want none (inherited)", cores[1].GC)
	}

	invalid := filepath.Join(dir, "invalid.yaml")
	if err := os.WriteFile(invalid, []byte("cpu: rp2040\ngc: bogus\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadTargetConfig(invalid); err == nil {
		t.Fatal("expected LoadTargetConfig to reject invalid gc value")
	}
}
