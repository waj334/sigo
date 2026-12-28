package programmer

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestTargetConfigSafetyInheritanceAndSchema(t *testing.T) {
	dir := t.TempDir()
	yamlPath := filepath.Join(dir, "target.yaml")
	content := `safety: check
gc: none
cores:
  - name: cm7
    cpu: stm32h747xi-cm7
    safety: strict
  - name: cm4
    cpu: stm32h747xi-cm4
`
	if err := os.WriteFile(yamlPath, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadTargetConfig(yamlPath)
	if err != nil {
		t.Fatalf("LoadTargetConfig: %v", err)
	}
	if cfg.Safety != "check" {
		t.Fatalf("top-level safety = %q, want check", cfg.Safety)
	}
	cores, err := cfg.ExpandCores("")
	if err != nil {
		t.Fatalf("ExpandCores: %v", err)
	}
	if len(cores) != 2 {
		t.Fatalf("expected 2 cores, got %d", len(cores))
	}
	if cores[0].Safety != "strict" {
		t.Errorf("cm7 safety = %q, want strict", cores[0].Safety)
	}
	if cores[1].Safety != "check" {
		t.Errorf("cm4 safety = %q, want inherited check", cores[1].Safety)
	}

	schema := TargetSchema(nil)
	props := schema["properties"].(map[string]any)
	safetyProp, ok := props["safety"].(map[string]any)
	if !ok {
		t.Fatal("TargetSchema missing safety property")
	}
	enumVals, ok := safetyProp["enum"].([]any)
	if !ok {
		t.Fatalf("safety property missing enum: %#v", safetyProp)
	}
	var gotEnum []string
	for _, v := range enumVals {
		gotEnum = append(gotEnum, v.(string))
	}
	for _, want := range []string{"off", "check", "strict"} {
		if !slices.Contains(gotEnum, want) {
			t.Errorf("safety schema enum %v missing %q", gotEnum, want)
		}
	}
}
