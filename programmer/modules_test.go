package programmer

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"gopkg.in/yaml.v3"
)

func TestModulesCYAMLSchemaAndResolution(t *testing.T) {
	dir := t.TempDir()
	cfgYAML := `cpu: stm32h747xi-cm7
modules:
  C:
    - name: hal-sdk
      cflags:
        - -DSTM32H747xx
        - -DUSE_HAL_DRIVER
        - -Ivendor/cmsis/Include
        - -I
        - vendor/hal/Inc
        - -I/opt/sdk/include
        - -isystem
        - vendor/sys
        - -Wno-unused-parameter
      ldflags:
        - -Lvendor/hal/lib
        - -L
        - vendor/cmsis/lib
        - -L/opt/sdk/lib
        - -lstm32hal
        - -lmylib.a
        - -l
        - myother.a
        - -Tvendor/hal/rom.ld
        - -Wl,-Lvendor/wl/lib,--gc-sections
        - vendor/hal/extra.a
cores:
  - name: cm7
    cpu: stm32h747xi-cm7
    modules:
      C:
        - cflags:
            - -Ivendor/cm7/inc
          ldflags:
            - -Lvendor/cm7/lib
            - -lcm7.a
`
	cfgPath := filepath.Join(dir, "target.yaml")
	if err := os.WriteFile(cfgPath, []byte(cfgYAML), 0o644); err != nil {
		t.Fatal(err)
	}

	// Validate against generated JSON schema.
	schema := roundTrip(t, TargetSchema(nil))
	var doc any
	if err := yaml.Unmarshal([]byte(cfgYAML), &doc); err != nil {
		t.Fatal(err)
	}
	if errs := validate(schema, doc, ""); len(errs) > 0 {
		t.Fatalf("schema rejected valid modules.C target.yaml: %v", errs)
	}

	// Reject lowercase modules.c, legacy cModules, includeDirs, defines, and libs.
	badDocs := []struct {
		name string
		doc  map[string]any
	}{
		{
			name: "lowercase modules.c",
			doc: map[string]any{
				"cpu":     "stm32h747xi-cm7",
				"modules": map[string]any{"c": []any{map[string]any{"cflags": []any{"-Iinc"}}}},
			},
		},
		{
			name: "legacy cModules",
			doc: map[string]any{
				"cpu":      "stm32h747xi-cm7",
				"cModules": []any{map[string]any{"cflags": []any{"-Iinc"}}},
			},
		},
		{
			name: "removed includeDirs",
			doc: map[string]any{
				"cpu":     "stm32h747xi-cm7",
				"modules": map[string]any{"C": []any{map[string]any{"includeDirs": []any{"inc"}}}},
			},
		},
		{
			name: "removed defines",
			doc: map[string]any{
				"cpu":     "stm32h747xi-cm7",
				"modules": map[string]any{"C": []any{map[string]any{"defines": []any{"FOO=1"}}}},
			},
		},
		{
			name: "removed libs",
			doc: map[string]any{
				"cpu":     "stm32h747xi-cm7",
				"modules": map[string]any{"C": []any{map[string]any{"libs": []any{"hal"}}}},
			},
		},
	}
	for _, tc := range badDocs {
		if errs := validate(schema, tc.doc, ""); len(errs) == 0 {
			t.Errorf("expected schema to reject %s", tc.name)
		}
	}

	// Load and verify ExpandCores inheritance and relative path resolution.
	cfg, err := LoadTargetConfig(cfgPath)
	if err != nil {
		t.Fatalf("LoadTargetConfig: %v", err)
	}
	cores, err := cfg.ExpandCores("cm7")
	if err != nil || len(cores) != 1 {
		t.Fatalf("ExpandCores(cm7) = %d, %v", len(cores), err)
	}
	mods := cores[0].ResolvedCModules()
	if len(mods) != 2 {
		t.Fatalf("got %d resolved C modules, want 2: %+v", len(mods), mods)
	}

	wantCFlags0 := []string{
		"-DSTM32H747xx",
		"-DUSE_HAL_DRIVER",
		"-I" + filepath.Join(dir, "vendor", "cmsis", "Include"),
		"-I" + filepath.Join(dir, "vendor", "hal", "Inc"),
		"-I/opt/sdk/include",
		"-isystem", filepath.Join(dir, "vendor", "sys"),
		"-Wno-unused-parameter",
	}
	if !reflect.DeepEqual(mods[0].CFlags, wantCFlags0) {
		t.Fatalf("mods[0].CFlags = %#v, want %#v", mods[0].CFlags, wantCFlags0)
	}

	wantLDFlags0 := []string{
		"-L" + filepath.Join(dir, "vendor", "hal", "lib"),
		"-L" + filepath.Join(dir, "vendor", "cmsis", "lib"),
		"-L/opt/sdk/lib",
		"-lstm32hal",
		"-lmylib.a",
		"-lmyother.a",
		"-T" + filepath.Join(dir, "vendor", "hal", "rom.ld"),
		"-Wl,-L" + filepath.Join(dir, "vendor", "wl", "lib") + ",--gc-sections",
		filepath.Join(dir, "vendor", "hal", "extra.a"),
	}
	if !reflect.DeepEqual(mods[0].LDFlags, wantLDFlags0) {
		t.Fatalf("mods[0].LDFlags = %#v, want %#v", mods[0].LDFlags, wantLDFlags0)
	}

	wantCFlags1 := []string{"-I" + filepath.Join(dir, "vendor", "cm7", "inc")}
	if !reflect.DeepEqual(mods[1].CFlags, wantCFlags1) {
		t.Fatalf("mods[1].CFlags = %#v, want %#v", mods[1].CFlags, wantCFlags1)
	}
	wantLDFlags1 := []string{"-L" + filepath.Join(dir, "vendor", "cm7", "lib"), "-lcm7.a"}
	if !reflect.DeepEqual(mods[1].LDFlags, wantLDFlags1) {
		t.Fatalf("mods[1].LDFlags = %#v, want %#v", mods[1].LDFlags, wantLDFlags1)
	}
}
