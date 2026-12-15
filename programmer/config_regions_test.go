package programmer

import (
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

func TestLinkerOverrides(t *testing.T) {
	var cfg TargetConfigFile
	src := `
cpu: stm32h750vb
regions:
  text: QSPI
linkerDefines:
  FOO: "1"
cores:
  - name: a
    regions:
      ram: DTCM
    linkerDefines:
      BAR: x
  - name: b
`
	if err := yaml.Unmarshal([]byte(src), &cfg); err != nil {
		t.Fatal(err)
	}
	got, err := cfg.LinkerOverrides()
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got["TEXT_REGION"] != "QSPI" || got["FOO"] != "1" {
		t.Errorf("top level: %v", got)
	}

	cores, err := cfg.ExpandCores("")
	if err != nil {
		t.Fatal(err)
	}
	a, _ := cores[0].LinkerOverrides()
	if a["TEXT_REGION"] != "QSPI" || a["RAM_REGION"] != "DTCM" || a["FOO"] != "1" || a["BAR"] != "x" {
		t.Errorf("core a: %v", a)
	}
	b, _ := cores[1].LinkerOverrides()
	if _, ok := b["BAR"]; ok || b["TEXT_REGION"] != "QSPI" {
		t.Errorf("core b: %v", b)
	}
	if cfg.LinkerDefines["BAR"] != "" {
		t.Error("a core's linkerDefines leaked into the top level")
	}

	cfg.LinkerDefines["TEXT_REGION"] = "FLASH"
	if _, err := cfg.LinkerOverrides(); err == nil || !strings.Contains(err.Error(), "TEXT_REGION") {
		t.Errorf("conflict: err %v", err)
	}
}
