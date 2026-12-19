package programmer

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// Espressif's OpenOCD (openocd-esp32) is a fork: it alone has program_esp,
// which programs an ESP image, and complete Xtensa ESP32 support. Upstream
// OpenOCD builds, such as the ones other Arduino cores install, have
// neither.

// OpenOCDForTarget returns the OpenOCD to use with meta: on an Espressif
// chip, Espressif's OpenOCD when one is installed, else whichever OpenOCD
// the openocd programmer finds.
//
// Of the others, it takes the first that has the chip's target and
// interface scripts: OpenOCD 0.12.0 (Ubuntu's and Debian's openocd) has
// the ESP32 targets but predates the esp_usb_jtag driver of the -S3's and
// -C3's built-in USB JTAG. OPENOCD, when set, is used as it is.
func OpenOCDForTarget(meta *elfimg.TargetMetadata, env map[string]string) (string, bool) {
	if meta == nil || meta.Flash.ESPChip == "" || env["OPENOCD"] != "" {
		return (&openocdDriver{}).Available(env)
	}
	if bin, ok := findEspressifOpenOCD(env); ok {
		return bin, true
	}
	var candidates []string
	if p, err := lookPathWithEnv("openocd", env); err == nil {
		candidates = append(candidates, p)
	}
	if p, ok := findArduinoTool("openocd", "openocd", env); ok {
		candidates = append(candidates, p)
	}
	if len(candidates) == 0 {
		return "", false
	}
	var scripts []string
	targetCfg := NormalizeOpenOCDTargetCfg(meta.Flash.OpenOCDTarget)
	if targetCfg != "" {
		scripts = append(scripts, targetCfg)
	}
	iface := meta.Flash.OpenOCDInterface
	if iface == "" {
		iface = DefaultOpenOCDInterfaceCfgForProbe(meta, targetCfg, "")
	}
	if iface != "" {
		scripts = append(scripts, iface)
	}
	for _, bin := range candidates {
		if openOCDHasScripts(bin, scripts) {
			return bin, true
		}
	}
	// None has them: the first, whose error says what's missing.
	return candidates[0], true
}

var openOCDScriptsCache sync.Map // path + scripts → bool

// openOCDHasScripts reports whether the OpenOCD at bin finds every one of
// scripts (such as interface/esp_usb_jtag.cfg) on its search path.
func openOCDHasScripts(bin string, scripts []string) bool {
	key := bin + "\x00" + strings.Join(scripts, "\x00")
	if v, ok := openOCDScriptsCache.Load(key); ok {
		return v.(bool)
	}
	args := make([]string, 0, 2*len(scripts)+2)
	for _, s := range scripts {
		args = append(args, "-c", "find "+s)
	}
	args = append(args, "-c", "shutdown")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	ok := exec.CommandContext(ctx, bin, args...).Run() == nil
	openOCDScriptsCache.Store(key, ok)
	return ok
}

// findEspressifOpenOCD looks for Espressif's OpenOCD: on PATH, in ESP-IDF's
// tools directory (IDF_TOOLS_PATH, default ~/.espressif) and in the Arduino
// esp32 core's tools.
func findEspressifOpenOCD(env map[string]string) (string, bool) {
	exe := "openocd"
	if runtime.GOOS == "windows" {
		exe = "openocd.exe"
	}
	if p, err := lookPathWithEnv("openocd", env); err == nil && isEspressifOpenOCD(p) {
		return p, true
	}
	toolsDir := env["IDF_TOOLS_PATH"]
	if toolsDir == "" {
		toolsDir = os.Getenv("IDF_TOOLS_PATH")
	}
	if toolsDir == "" {
		if home, err := os.UserHomeDir(); err == nil {
			toolsDir = filepath.Join(home, ".espressif")
		}
	}
	if toolsDir != "" {
		// <tools>/tools/openocd-esp32/<version>/openocd-esp32/bin/openocd
		matches, _ := filepath.Glob(filepath.Join(toolsDir, "tools", "openocd-esp32", "*", "openocd-esp32", "bin", exe))
		sort.Strings(matches)
		for i := len(matches) - 1; i >= 0; i-- {
			if isExecutableFile(matches[i]) {
				return matches[i], true
			}
		}
	}
	return findArduinoTool("openocd-esp32", "openocd", env)
}

var espOpenOCDCache sync.Map // path → bool

// isEspressifOpenOCD reports whether the OpenOCD at bin is Espressif's,
// whose version names esp32 (for example v0.12.0-esp32-20250707).
// IsEspressifOpenOCD reports whether bin is Espressif's OpenOCD
// (openocd-esp32), which can place software breakpoints in an ESP32's
// flash; upstream OpenOCD makes every ESP32 breakpoint a hardware one.
func IsEspressifOpenOCD(bin string) bool { return isEspressifOpenOCD(bin) }

func isEspressifOpenOCD(bin string) bool {
	if v, ok := espOpenOCDCache.Load(bin); ok {
		return v.(bool)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, _ := exec.CommandContext(ctx, bin, "--version").CombinedOutput()
	esp := strings.Contains(strings.ToLower(string(out)), "esp32")
	espOpenOCDCache.Store(bin, esp)
	return esp
}
