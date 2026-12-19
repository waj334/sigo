package programmer

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// fakeOpenOCD writes an executable that prints version as OpenOCD does.
func fakeOpenOCD(t *testing.T, path, version string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("#!/bin/sh\necho '"+version+"' >&2\n"), 0o755); err != nil {
		t.Fatal(err)
	}
}

func TestOpenOCDForTarget(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell-script fakes")
	}
	dir := t.TempDir()
	upstream := filepath.Join(dir, "bin", "openocd")
	fakeOpenOCD(t, upstream, "Open On-Chip Debugger 0.12.0+dev-01514-g21fa2de70 (2024-02-07-19:19)")
	tools := filepath.Join(dir, "espressif")
	esp := filepath.Join(tools, "tools", "openocd-esp32", "v0.12.0-esp32-20250707", "openocd-esp32", "bin", "openocd")
	fakeOpenOCD(t, esp, "Open On-Chip Debugger v0.12.0-esp32-20250707 (2025-07-07-14:47)")

	env := map[string]string{"PATH": filepath.Dir(upstream), "IDF_TOOLS_PATH": tools, "HOME": dir}
	esp32s3 := &elfimg.TargetMetadata{CPU: "esp32s3"}
	esp32s3.Flash.ESPChip = "esp32s3"
	rp2040 := &elfimg.TargetMetadata{CPU: "rp2040"}

	if got, ok := OpenOCDForTarget(esp32s3, env); !ok || got != esp {
		t.Errorf("esp32s3: got %q, %v; want Espressif's %q", got, ok, esp)
	}
	if got, ok := OpenOCDForTarget(rp2040, env); !ok || got != upstream {
		t.Errorf("rp2040: got %q, %v; want %q", got, ok, upstream)
	}
	if !isEspressifOpenOCD(esp) || isEspressifOpenOCD(upstream) {
		t.Error("isEspressifOpenOCD tells the fork from upstream wrongly")
	}

	// Only upstream OpenOCD: programming an ESP image fails plainly.
	env["IDF_TOOLS_PATH"] = filepath.Join(dir, "empty")
	if got, _ := OpenOCDForTarget(esp32s3, env); got != upstream {
		t.Errorf("esp32s3 without the fork: got %q, want %q", got, upstream)
	}
	_, err := (&openocdDriver{}).Plan(&Request{
		Target:        esp32s3,
		Image:         Image{Path: filepath.Join(dir, "fw.elf"), Format: elfimg.FormatELF},
		Env:           env,
		OpenOCDConfig: OpenOCDYAMLConfig{Target: "esp32s3"},
	})
	if err == nil || !strings.Contains(err.Error(), "Espressif's OpenOCD") {
		t.Errorf("Plan with upstream OpenOCD: %v", err)
	}
}

func TestOpenOCDAdapterSerial(t *testing.T) {
	for probe, want := range map[string]string{
		"":                      "",
		"jlink":                 "",
		"303a:1001":             "",
		"303a:1001:F4:12:FA:01": "F4:12:FA:01",
		"ABC123":                "ABC123",
		// A port that isn't there has no USB serial number to give.
		"/dev/sigo-nonexistent": "",
		"COM250":                "",
	} {
		if got := OpenOCDAdapterSerial(probe); got != want {
			t.Errorf("OpenOCDAdapterSerial(%q) = %q, want %q", probe, got, want)
		}
	}
}

func TestProbeRsSelector(t *testing.T) {
	for probe, want := range map[string]string{
		"":                      "",
		"303a:1001":             "303a:1001",
		"303a:1001:F4:12:FA:01": "303a:1001:F4:12:FA:01",
		// A port that isn't there names no probe.
		"/dev/sigo-nonexistent": "",
		"COM250":                "",
	} {
		if got := ProbeRsSelector(probe); got != want {
			t.Errorf("ProbeRsSelector(%q) = %q, want %q", probe, got, want)
		}
	}
}

// TestOpenOCDForTargetNeedsScripts checks that without Espressif's
// OpenOCD, an ESP chip gets the first OpenOCD that has its scripts: not
// OpenOCD 0.12.0 on PATH (Ubuntu's, without esp_usb_jtag), but the Arduino
// one after it.
func TestOpenOCDForTargetNeedsScripts(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell-script fakes")
	}
	dir := t.TempDir()
	apt := filepath.Join(dir, "bin", "openocd")
	if err := os.MkdirAll(filepath.Dir(apt), 0o755); err != nil {
		t.Fatal(err)
	}
	// Like OpenOCD 0.12.0: 'find interface/esp_usb_jtag.cfg' fails.
	script := "#!/bin/sh\ncase \"$*\" in *esp_usb_jtag*) exit 1;; esac\necho 'Open On-Chip Debugger 0.12.0' >&2\n"
	if err := os.WriteFile(apt, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	arduino := filepath.Join(dir, ".arduino15", "packages", "SiliconLabs", "tools", "openocd", "0.12.0-arduino1-static", "bin", "openocd")
	fakeOpenOCD(t, arduino, "Open On-Chip Debugger 0.12.0+dev-01514-g21fa2de70 (2024-02-07-19:19)")

	env := map[string]string{"PATH": filepath.Dir(apt), "IDF_TOOLS_PATH": filepath.Join(dir, "none"), "HOME": dir}
	esp32s3 := &elfimg.TargetMetadata{CPU: "esp32s3"}
	esp32s3.Flash.ESPChip = "esp32s3"
	esp32s3.Flash.OpenOCDTarget = "esp32s3"
	esp32s3.Flash.OpenOCDInterface = "interface/esp_usb_jtag.cfg"
	if got, ok := OpenOCDForTarget(esp32s3, env); !ok || got != arduino {
		t.Errorf("got %q, %v; want the Arduino OpenOCD %q", got, ok, arduino)
	}
	// An S2 debugged over another adapter needs no esp_usb_jtag.
	esp32s2 := &elfimg.TargetMetadata{CPU: "esp32s2"}
	esp32s2.Flash.ESPChip = "esp32s2"
	esp32s2.Flash.OpenOCDTarget = "esp32s2"
	esp32s2.Flash.OpenOCDInterface = "interface/ftdi/esp32_devkitj_v1.cfg"
	if got, _ := OpenOCDForTarget(esp32s2, env); got != apt {
		t.Errorf("esp32s2: got %q, want PATH's %q", got, apt)
	}
	// OPENOCD is taken as it is.
	env["OPENOCD"] = apt
	if got, _ := OpenOCDForTarget(esp32s3, env); got != apt {
		t.Errorf("with OPENOCD: got %q, want %q", got, apt)
	}
}
