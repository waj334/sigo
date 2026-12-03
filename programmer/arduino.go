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
		if env != nil {
			if v, ok := env[k]; ok && strings.TrimSpace(v) != "" {
				return strings.TrimSpace(v)
			}
		}
		return strings.TrimSpace(os.Getenv(k))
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

func isExecutableFile(path string) bool {
	info, err := os.Stat(path)
	if err != nil || info.IsDir() {
		return false
	}
	if runtime.GOOS == "windows" {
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
