package programmer

import (
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

func envLookupCI(env map[string]string, key string) string {
	if env != nil {
		if v, ok := env[key]; ok && strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
		for k, v := range env {
			if strings.EqualFold(k, key) && strings.TrimSpace(v) != "" {
				return strings.TrimSpace(v)
			}
		}
	}
	return strings.TrimSpace(os.Getenv(key))
}

// arduinoDataDirs returns candidate Arduino IDE / arduino-cli data directories
// (containing a "packages/<vendor>/tools/<tool>/<version>" hierarchy) ordered
// from highest to lowest priority.
func arduinoDataDirs(env map[string]string) []string {
	var dirs []string
	seen := map[string]struct{}{}
	add := func(p string) {
		p = strings.TrimSpace(p)
		if p == "" {
			return
		}
		clean := filepath.Clean(p)
		if _, dup := seen[clean]; dup {
			return
		}
		seen[clean] = struct{}{}
		dirs = append(dirs, clean)
	}

	get := func(k string) string {
		return envLookupCI(env, k)
	}

	if custom := get("ARDUINO_DATA_DIR"); custom != "" {
		add(custom)
	}

	home := get("HOME")
	if home == "" {
		home = get("USERPROFILE")
	}
	if home == "" {
		if h, err := os.UserHomeDir(); err == nil {
			home = h
		}
	}

	switch runtime.GOOS {
	case "windows":
		if localAppData := get("LOCALAPPDATA"); localAppData != "" {
			add(filepath.Join(localAppData, "Arduino15"))
		}
		if home != "" {
			add(filepath.Join(home, "AppData", "Local", "Arduino15"))
			add(filepath.Join(home, "Documents", "ArduinoData"))
		}
	case "darwin":
		if home != "" {
			add(filepath.Join(home, "Library", "Arduino15"))
			add(filepath.Join(home, ".arduino15"))
		}
	default:
		if home != "" {
			add(filepath.Join(home, ".arduino15"))
			add(filepath.Join(home, "snap", "arduino-cli", "current", ".arduino15"))
			add(filepath.Join(home, ".var", "app", "cc.arduino.IDE2", "data", "arduino15"))
		}
	}

	return dirs
}

type arduinoToolCandidate struct {
	path    string
	vendor  string
	version string
}

// findArduinoTool searches standard Arduino IDE / arduino-cli package
// directories for an installed tool binary (such as bossac, dfu-util, or
// openocd), preferring the newest installed version.
func findArduinoTool(toolDir, binName string, env map[string]string) (string, bool) {
	exeNames := []string{binName}
	if runtime.GOOS == "windows" && !strings.HasSuffix(strings.ToLower(binName), ".exe") {
		exeNames = []string{binName + ".exe", binName}
	}

	var candidates []arduinoToolCandidate
	for _, root := range arduinoDataDirs(env) {
		pkgsDir := filepath.Join(root, "packages")
		vendors, err := os.ReadDir(pkgsDir)
		if err != nil {
			continue
		}
		for _, vEntry := range vendors {
			if !vEntry.IsDir() {
				continue
			}
			versionsDir := filepath.Join(pkgsDir, vEntry.Name(), "tools", toolDir)
			verEntries, err := os.ReadDir(versionsDir)
			if err != nil {
				continue
			}
			for _, verEntry := range verEntries {
				if !verEntry.IsDir() {
					continue
				}
				verRoot := filepath.Join(versionsDir, verEntry.Name())
				for _, exe := range exeNames {
					for _, rel := range []string{exe, filepath.Join("bin", exe)} {
						cand := filepath.Join(verRoot, rel)
						if isExecutableFile(cand) {
							candidates = append(candidates, arduinoToolCandidate{
								path:    cand,
								vendor:  vEntry.Name(),
								version: verEntry.Name(),
							})
							break
						}
					}
				}
			}
		}
	}

	if len(candidates) > 0 {
		sort.SliceStable(candidates, func(i, j int) bool {
			cmp := compareVersionStrings(candidates[i].version, candidates[j].version)
			if cmp != 0 {
				return cmp > 0 // descending (newest first)
			}
			return vendorPriority(candidates[i].vendor) < vendorPriority(candidates[j].vendor)
		})
		return candidates[0].path, true
	}

	if runtime.GOOS == "darwin" && toolDir == "bossac" {
		legacyMac := "/Applications/Arduino.app/Contents/Java/hardware/tools/bossac"
		if isExecutableFile(legacyMac) {
			return legacyMac, true
		}
	}

	return "", false
}

// findBossacTool locates bossac when it is not on PATH, checking Arduino IDE /
// arduino-cli packages first and then standard standalone BOSSA, package
// manager, and PlatformIO installation directories on Windows, macOS, and Linux.
func findBossacTool(env map[string]string) (string, bool) {
	if p, ok := findArduinoTool("bossac", "bossac", env); ok {
		return p, true
	}
	return findStandaloneBossacForOS(runtime.GOOS, env)
}

func findStandaloneBossacForOS(goos string, env map[string]string) (string, bool) {
	for _, cand := range defaultBossacCandidatePaths(goos, env) {
		if isExecutableFileForOS(goos, cand) {
			return cand, true
		}
	}
	return "", false
}

// defaultBossacCandidatePaths returns well-known non-PATH installation paths
// for Shumatech BOSSA (bossac / bossac.exe) across Windows, macOS, and Linux.
func defaultBossacCandidatePaths(goos string, env map[string]string) []string {
	var out []string
	seen := map[string]struct{}{}
	add := func(p string) {
		p = strings.TrimSpace(p)
		if p == "" {
			return
		}
		clean := filepath.Clean(p)
		if _, dup := seen[clean]; dup {
			return
		}
		seen[clean] = struct{}{}
		out = append(out, clean)
	}

	exe := "bossac"
	if goos == "windows" {
		exe = "bossac.exe"
	}

	get := func(k string) string {
		return envLookupCI(env, k)
	}

	home := get("HOME")
	if home == "" {
		home = get("USERPROFILE")
	}
	if home == "" {
		if h, err := os.UserHomeDir(); err == nil {
			home = h
		}
	}

	if bossaDir := get("BOSSA_DIR"); bossaDir != "" {
		add(filepath.Join(bossaDir, exe))
		add(filepath.Join(bossaDir, "bin", exe))
	}

	addPlatformIO := func(baseHome string) {
		if baseHome == "" {
			return
		}
		matches, err := filepath.Glob(filepath.Join(baseHome, ".platformio", "packages", "tool-bossac*"))
		if err != nil || len(matches) == 0 {
			return
		}
		sort.Sort(sort.Reverse(sort.StringSlice(matches)))
		for _, m := range matches {
			add(filepath.Join(m, exe))
			add(filepath.Join(m, "bin", exe))
		}
	}

	switch goos {
	case "windows":
		// Official Shumatech BOSSA .msi installer defaults to
		// "C:\Program Files (x86)\BOSSA\bossac.exe" (even for x64 builds) or
		// "C:\Program Files\BOSSA\bossac.exe" without updating PATH.
		for _, pfKey := range []string{"ProgramFiles(x86)", "ProgramFiles", "ProgramW6432"} {
			if pf := get(pfKey); pf != "" {
				add(filepath.Join(pf, "BOSSA", exe))
				add(filepath.Join(pf, "BOSSA", "bin", exe))
			}
		}
		add(`C:\Program Files (x86)\BOSSA\bossac.exe`)
		add(`C:\Program Files\BOSSA\bossac.exe`)

		if localAppData := get("LOCALAPPDATA"); localAppData != "" {
			add(filepath.Join(localAppData, "Programs", "BOSSA", exe))
			add(filepath.Join(localAppData, "BOSSA", exe))
		}
		if home != "" {
			add(filepath.Join(home, "AppData", "Local", "Programs", "BOSSA", exe))
			add(filepath.Join(home, "scoop", "apps", "bossa", "current", exe))
			add(filepath.Join(home, "scoop", "shims", exe))
		}
		if scoop := get("SCOOP"); scoop != "" {
			add(filepath.Join(scoop, "apps", "bossa", "current", exe))
			add(filepath.Join(scoop, "shims", exe))
		}
		if choco := get("ChocolateyInstall"); choco != "" {
			add(filepath.Join(choco, "bin", exe))
		}
		add(`C:\ProgramData\chocolatey\bin\bossac.exe`)
		add(`C:\BOSSA\bossac.exe`)
		add(`C:\BOSSA\bin\bossac.exe`)
		addPlatformIO(home)

		for _, pfKey := range []string{"ProgramFiles(x86)", "ProgramFiles"} {
			if pf := get(pfKey); pf != "" {
				add(filepath.Join(pf, "Arduino", "hardware", "tools", exe))
			}
		}
		add(`C:\Program Files (x86)\Arduino\hardware\tools\bossac.exe`)
		add(`C:\Program Files\Arduino\hardware\tools\bossac.exe`)

	case "darwin":
		if brewPrefix := get("HOMEBREW_PREFIX"); brewPrefix != "" {
			add(filepath.Join(brewPrefix, "bin", exe))
		}
		add("/opt/homebrew/bin/bossac")
		add("/usr/local/bin/bossac")
		add("/opt/local/bin/bossac")
		add("/Applications/BOSSA.app/Contents/MacOS/bossac")
		add("/Applications/BOSSA/bossac")
		add("/Applications/bossac")
		if home != "" {
			add(filepath.Join(home, "Applications", "BOSSA.app", "Contents", "MacOS", exe))
			add(filepath.Join(home, "Applications", "BOSSA", exe))
			add(filepath.Join(home, "Applications", exe))
			add(filepath.Join(home, ".local", "bin", exe))
			add(filepath.Join(home, "bin", exe))
			add(filepath.Join(home, ".nix-profile", "bin", exe))
		}
		add("/Volumes/BOSSA/bossac")
		addPlatformIO(home)
		add("/Applications/Arduino.app/Contents/Java/hardware/tools/bossac")
		if home != "" {
			add(filepath.Join(home, "Applications", "Arduino.app", "Contents", "Java", "hardware", "tools", exe))
		}

	default:
		if home != "" {
			add(filepath.Join(home, ".local", "bin", exe))
			add(filepath.Join(home, "bin", exe))
			add(filepath.Join(home, ".linuxbrew", "bin", exe))
			add(filepath.Join(home, ".nix-profile", "bin", exe))
		}
		add("/usr/local/bin/bossac")
		add("/opt/bossa/bin/bossac")
		add("/opt/bossa/bossac")
		add("/opt/BOSSA/bin/bossac")
		add("/opt/BOSSA/bossac")
		add("/snap/bin/bossac")
		add("/home/linuxbrew/.linuxbrew/bin/bossac")
		add("/usr/bin/bossac")
		addPlatformIO(home)
		add("/opt/arduino/hardware/tools/bossac")
	}

	return out
}

func isExecutableFile(path string) bool {
	return isExecutableFileForOS(runtime.GOOS, path)
}

func isExecutableFileForOS(goos, path string) bool {
	info, err := os.Stat(path)
	if err != nil || info.IsDir() {
		return false
	}
	if goos == "windows" {
		return true
	}
	return info.Mode()&0o111 != 0
}

func vendorPriority(vendor string) int {
	switch strings.ToLower(vendor) {
	case "arduino":
		return 0
	case "adafruit":
		return 1
	default:
		return 2
	}
}

// compareVersionStrings performs a natural numeric-segment comparison of tool
// version directory names (e.g. "1.9.1-arduino2" > "1.8.0" > "1.7.0").
func compareVersionStrings(a, b string) int {
	ta := splitVersionTokens(a)
	tb := splitVersionTokens(b)
	for i := 0; i < len(ta) && i < len(tb); i++ {
		if ta[i] == tb[i] {
			continue
		}
		na, errA := strconv.Atoi(ta[i])
		nb, errB := strconv.Atoi(tb[i])
		if errA == nil && errB == nil {
			if na != nb {
				if na < nb {
					return -1
				}
				return 1
			}
			continue
		}
		if ta[i] < tb[i] {
			return -1
		}
		return 1
	}
	if len(ta) < len(tb) {
		return -1
	}
	if len(ta) > len(tb) {
		return 1
	}
	return 0
}

func splitVersionTokens(s string) []string {
	var tokens []string
	var cur strings.Builder
	lastDigit := false
	for idx, r := range s {
		if r == '.' || r == '-' || r == '_' || r == '+' {
			if cur.Len() > 0 {
				tokens = append(tokens, cur.String())
				cur.Reset()
			}
			continue
		}
		isDigit := unicode.IsDigit(r)
		if idx > 0 && cur.Len() > 0 && isDigit != lastDigit {
			tokens = append(tokens, cur.String())
			cur.Reset()
		}
		cur.WriteRune(unicode.ToLower(r))
		lastDigit = isDigit
	}
	if cur.Len() > 0 {
		tokens = append(tokens, cur.String())
	}
	return tokens
}
