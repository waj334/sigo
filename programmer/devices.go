package programmer

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// ErrDeviceSelectionCancelled is returned when the user dismisses an interactive
// target device picker without selecting a device.
var ErrDeviceSelectionCancelled = errors.New("device selection cancelled")

// DeviceSelectorFunc prompts the user to choose one device when multiple
// candidate target devices are connected and no --device-id / --probe was given.
type DeviceSelectorFunc func(ctx context.Context, driver string, candidates []CandidateDevice) (CandidateDevice, error)

// CandidateDevice describes an attached physical target port, bootloader volume,
// USB HID/DFU interface, or hardware debug probe.
type CandidateDevice struct {
	ID          string   // Primary selector value accepted by --device-id
	Port        string   // OS device path, mount root, HID path, or probe selector
	AltPorts    []string // Additional composite CDC interfaces on the same USB device
	VID         string   // Lowercase 4-digit hex USB vendor ID, if known
	PID         string   // Lowercase 4-digit hex USB product ID, if known
	Serial      string   // USB serial number, if known
	Product     string   // Human-readable device / board / volume name
	Kind        string   // "serial", "uf2", "halfkay", "dfu", "probe"
	Recommended bool     // True when hardware/metadata heuristics match the target
}

// VIDPID returns "vid:pid" when USB identifiers are known, or "".
func (c CandidateDevice) VIDPID() string {
	if c.VID != "" && c.PID != "" {
		return c.VID + ":" + c.PID
	}
	return ""
}

// Summary returns a concise one-line description suitable for CLI/TUI display.
func (c CandidateDevice) Summary() string {
	var details []string
	if vp := c.VIDPID(); vp != "" {
		details = append(details, vp)
	}
	if c.Product != "" {
		details = append(details, c.Product)
	}
	if c.Serial != "" {
		details = append(details, "SN: "+c.Serial)
	}
	label := c.ID
	if label == "" {
		label = c.Port
	}
	if len(details) > 0 {
		label += "  (" + strings.Join(details, ", ") + ")"
	}
	if c.Recommended {
		label += " [recommended]"
	}
	return label
}

// AmbiguousDeviceError is returned when multiple candidate target devices match
// and interactive selection is unavailable (e.g. non-TUI CLI without --device-id).
type AmbiguousDeviceError struct {
	Driver     string
	Selector   string
	Candidates []CandidateDevice
}

func (e *AmbiguousDeviceError) Error() string {
	var b strings.Builder
	if e.Selector != "" {
		fmt.Fprintf(&b, "multiple connected %s devices match %q; pass a more specific --device-id (-d):", e.Driver, e.Selector)
	} else {
		fmt.Fprintf(&b, "multiple candidate target devices found for %s; pass --device-id (-d) to disambiguate:", e.Driver)
	}
	for _, c := range e.Candidates {
		b.WriteString("\n  --device-id ")
		b.WriteString(c.Summary())
	}
	return b.String()
}

// enumerateSerialPortsFn allows unit tests to inject deterministic port tables.
var enumerateSerialPortsFn = listSerialPorts

// enumerateUF2MountsFn allows unit tests to inject deterministic UF2 volumes.
var enumerateUF2MountsFn = listUF2Mounts

// enumerateJLinkProbesFn allows unit tests to inject deterministic USB J-Link probes.
var enumerateJLinkProbesFn = listJLinkUSBProbes

// readUF2InfoFn reads INFO_UF2.TXT from a mounted UF2 directory.
var readUF2InfoFn = func(dir string) string {
	b, err := os.ReadFile(filepath.Join(dir, "INFO_UF2.TXT"))
	if err != nil {
		return ""
	}
	return string(b)
}

func isGenericOSSerialProduct(prod string) bool {
	s := strings.ToLower(strings.TrimSpace(prod))
	if s == "" {
		return true
	}
	// Windows usbser.sys commonly reports "USB Serial Device (COMx)".
	if strings.HasPrefix(s, "usb serial device") || strings.HasPrefix(s, "usb serial port") ||
		s == "usb serial" || strings.HasPrefix(s, "communications port") {
		return true
	}
	return false
}

func knownUSBDeviceLabel(vid, pid string) string {
	vid = strings.ToLower(strings.TrimSpace(vid))
	pid = strings.ToLower(strings.TrimSpace(pid))
	lowPID := clearUSB8000Bit(pid)

	switch vid {
	case "16c0":
		switch pid {
		case "0478":
			return "PJRC Teensy HalfKay Bootloader"
		case "0483":
			return "PJRC Teensy USB Serial"
		case "048b":
			return "PJRC Teensy Dual Serial"
		case "048c":
			return "PJRC Teensy Triple Serial"
		default:
			return "PJRC Teensy"
		}
	case "2e8a":
		switch pid {
		case "0003":
			return "RP2040 UF2 BootROM"
		case "0009":
			return "RP2350 USB CDC"
		case "000a":
			return "RP2040 USB CDC"
		case "000c":
			return "Raspberry Pi Debug Probe"
		default:
			return "Raspberry Pi RP2xxx"
		}
	case "303a":
		switch pid {
		case "1001":
			return "Espressif USB Serial/JTAG"
		case "0002":
			return "ESP32-S2 ROM USB-OTG"
		case "80c2":
			return "Wemos Lolin S2 Mini"
		default:
			return "Espressif ESP32 USB"
		}
	case "239a":
		isBoot := strings.HasPrefix(pid, "00")
		var name string
		switch lowPID {
		case "000b", "0015":
			name = "Adafruit Feather M0"
		case "001b":
			name = "Adafruit Feather M0 Express"
		case "000f":
			name = "Adafruit ItsyBitsy M0"
		case "001e":
			name = "Adafruit Trinket M0"
		case "00cb":
			name = "Adafruit QT Py M0"
		case "0022":
			name = "Adafruit Feather M4"
		case "0029", "002a":
			name = "Adafruit Feather nRF52840"
		case "0051", "0052":
			name = "Adafruit ItsyBitsy nRF52840"
		case "0087", "0088":
			name = "Adafruit Feather nRF52840 Sense"
		default:
			name = "Adafruit USB Board"
		}
		if isBoot {
			name += " Bootloader"
		}
		return name
	case "2886":
		isBoot := strings.HasPrefix(pid, "00")
		var name string
		switch lowPID {
		case "002f":
			name = "Seeed XIAO SAMD21"
		case "0044", "0045":
			name = "Seeed XIAO nRF52840"
		case "0042":
			name = "Seeed XIAO RP2040"
		case "0058":
			name = "Seeed XIAO RP2350"
		default:
			name = "Seeed Studio Board"
		}
		if isBoot {
			name += " Bootloader"
		}
		return name
	case "2341":
		switch pid {
		case "004d":
			return "Arduino Zero SAM-BA Bootloader"
		case "804d":
			return "Arduino Zero"
		case "0057":
			return "Arduino Nano 33 IoT Bootloader"
		case "8057":
			return "Arduino Nano 33 IoT"
		case "005a", "805a":
			return "Arduino Nano 33 BLE"
		case "005e", "805e":
			return "Arduino Nano RP2040 Connect"
		case "0070", "8070":
			return "Arduino Nano ESP32"
		case "0266", "0366", "0466":
			return "Arduino GIGA R1 WiFi"
		case "025b", "035b", "045b":
			return "Arduino Portenta H7"
		case "0043", "0243":
			return "Arduino Uno"
		case "0042":
			return "Arduino Mega"
		default:
			return "Arduino Board"
		}
	case "03eb":
		if pid == "6124" {
			return "Microchip SAM-BA Bootloader"
		}
		return "Microchip/Atmel USB"
	case "0483":
		switch {
		case pid == "df11":
			return "STM32 ROM DFU Bootloader"
		case pid == "5740":
			return "STM32 Virtual COM Port"
		case strings.HasPrefix(pid, "374") || strings.HasPrefix(pid, "375"):
			return "ST-LINK Debug Probe"
		default:
			return "STM32 USB Device"
		}
	case "1915":
		if pid == "521f" {
			return "Nordic nRF52 SDFU Bootloader"
		}
		return "Nordic Semiconductor USB"
	case "1366":
		return "SEGGER J-Link"
	case "0d28":
		return "ARM DAPLink / CMSIS-DAP"
	case "10c4":
		return "Silicon Labs CP210x UART Bridge"
	case "1a86":
		return "WCH CH34x/CH9102 UART Bridge"
	case "0403":
		return "FTDI USB UART"
	case "067b":
		return "Prolific USB UART"
	default:
		return ""
	}
}

func friendlyPortProduct(p serialPortInfo) string {
	known := knownUSBDeviceLabel(p.VID, p.PID)
	if !isGenericOSSerialProduct(p.Product) {
		// Strip trailing "(COM8)" Windows appends to friendly names since Port is shown separately.
		clean := strings.TrimSpace(p.Product)
		if idx := strings.LastIndex(clean, "(COM"); idx > 0 && strings.HasSuffix(clean, ")") {
			clean = strings.TrimSpace(clean[:idx])
		}
		if clean != "" {
			return clean
		}
	}
	return known
}

func hasUniqueHardwareSerial(p serialPortInfo) bool {
	if p.VID == "" || len(p.SerialNumber) < 6 {
		return false
	}
	if classifyUSBPortFamily(p.VID, p.PID) == portFamilyUARTBridge {
		return false
	}
	trimmed := strings.TrimLeft(p.SerialNumber, "0")
	return len(trimmed) >= 4 && trimmed != "1" && trimmed != "1234" && trimmed != "123456"
}

type compositeSerialPort struct {
	primary  serialPortInfo
	altPorts []string
}

func dedupPhysicalSerialPorts(ports []serialPortInfo) []compositeSerialPort {
	var out []compositeSerialPort
	byUSBKey := map[string]int{}
	for _, p := range ports {
		if hasUniqueHardwareSerial(p) {
			key := p.VID + ":" + p.PID + ":" + strings.ToUpper(p.SerialNumber)
			if idx, exists := byUSBKey[key]; exists {
				out[idx].altPorts = append(out[idx].altPorts, p.Name)
				continue
			}
			byUSBKey[key] = len(out)
		}
		out = append(out, compositeSerialPort{primary: p})
	}
	return out
}

func normalizeMountRootForCompare(p string) string {
	s := strings.TrimSpace(p)
	if s == "" {
		return ""
	}
	if runtime.GOOS == "windows" {
		s = strings.ReplaceAll(s, "/", `\`)
		if len(s) == 2 && s[1] == ':' {
			s += `\`
		}
		return strings.ToUpper(filepath.Clean(s))
	}
	return filepath.Clean(s)
}

// MatchesSelector reports whether c matches a user-supplied --device-id / --probe
// selector (port name, UF2 mount path, USB serial number, VID:PID, or VID:PID:SERIAL),
// returning the specific matched port/path when matched.
func (c CandidateDevice) MatchesSelector(selector string) (string, bool) {
	sel := strings.TrimSpace(selector)
	if sel == "" {
		return "", false
	}

	// 1. Exact ID or port match (including composite secondary CDC ports).
	if strings.EqualFold(c.ID, sel) || strings.EqualFold(c.Port, sel) {
		return c.Port, true
	}
	if c.Kind == "serial" {
		normSel := normalizeSerialPortPath(sel)
		if normSel != "" && normalizeSerialPortPath(c.Port) == normSel {
			return c.Port, true
		}
		for _, alt := range c.AltPorts {
			if strings.EqualFold(alt, sel) || (normSel != "" && normalizeSerialPortPath(alt) == normSel) {
				return alt, true
			}
		}
	}
	if c.Kind == "uf2" {
		if normalizeMountRootForCompare(c.Port) == normalizeMountRootForCompare(sel) {
			return c.Port, true
		}
	}

	// 2. USB serial number match (exact or leading-zero trimmed, e.g. J-Link SN).
	if c.Serial != "" {
		if strings.EqualFold(c.Serial, sel) {
			return c.Port, true
		}
		trimC := strings.TrimLeft(c.Serial, "0")
		trimS := strings.TrimLeft(sel, "0")
		if trimC != "" && strings.EqualFold(trimC, trimS) {
			return c.Port, true
		}
	}

	// 3. VID:PID or VID:PID:SERIAL match.
	parts := strings.Split(strings.ToLower(sel), ":")
	if (len(parts) == 2 || len(parts) == 3) && len(parts[0]) == 4 && len(parts[1]) == 4 && c.VID != "" && c.PID != "" {
		vidMatch := c.VID == parts[0]
		pidMatch := c.PID == parts[1] || clearUSB8000Bit(c.PID) == clearUSB8000Bit(parts[1])
		if vidMatch && pidMatch {
			if len(parts) == 2 {
				return c.Port, true
			}
			if c.Serial != "" && (strings.EqualFold(c.Serial, parts[2]) ||
				strings.EqualFold(strings.TrimLeft(c.Serial, "0"), strings.TrimLeft(parts[2], "0"))) {
				return c.Port, true
			}
		}
	}

	return "", false
}

// MatchCandidateDevices filters candidates to those matching selector.
func MatchCandidateDevices(candidates []CandidateDevice, selector string) []CandidateDevice {
	var matched []CandidateDevice
	for _, c := range candidates {
		if matchedPort, ok := c.MatchesSelector(selector); ok {
			cp := c
			cp.Port = matchedPort
			if cp.Kind == "serial" {
				cp.ID = matchedPort
			}
			matched = append(matched, cp)
		}
	}
	return matched
}

func parseUF2InfoSummary(infoText string) string {
	var model, boardID string
	for _, line := range strings.Split(infoText, "\n") {
		line = strings.TrimSpace(line)
		if v, ok := strings.CutPrefix(line, "Model:"); ok {
			model = strings.TrimSpace(v)
		} else if v, ok := strings.CutPrefix(line, "Board-ID:"); ok {
			boardID = strings.TrimSpace(v)
		}
	}
	switch {
	case model != "" && boardID != "" && !strings.EqualFold(model, boardID):
		return fmt.Sprintf("%s [%s]", model, boardID)
	case model != "":
		return model
	case boardID != "":
		return boardID
	default:
		return "UF2 Bootloader Volume"
	}
}

func buildSerialCandidates(ports []serialPortInfo, meta *elfimg.TargetMetadata, driverName string, espChip string) []CandidateDevice {
	if len(ports) == 0 {
		return nil
	}

	anyUSB := false
	for _, p := range ports {
		if p.IsUSB || p.VID != "" {
			anyUSB = true
			break
		}
	}

	wantFamily := targetPortFamily(meta)
	switch driverName {
	case "bossac":
		if wantFamily == portFamilyUnknown {
			wantFamily = portFamilySAMD
		}
	case "teensy":
		wantFamily = portFamilyTeensy
	case "espserial", "esptool":
		wantFamily = portFamilyESP
	case "nrfdfu":
		wantFamily = portFamilyNRF52
	}

	var wantVID, wantPID string
	if meta != nil {
		wantVID, wantPID = splitVIDPID(meta.Flash.USBVidPid)
		if wantVID == "" && meta.Flash.DFUVidPid != "" {
			wantVID, _ = splitVIDPID(meta.Flash.DFUVidPid)
		}
	}

	deduped := dedupPhysicalSerialPorts(ports)
	type rankedCandidate struct {
		cand       CandidateDevice
		rank       int
		exactMatch bool
		famMatch   bool
	}
	var ranked []rankedCandidate
	hasExactBoard := false
	hasFamilyMatch := false

	for _, entry := range deduped {
		p := entry.primary
		if !p.IsUSB && p.VID == "" && (anyUSB || runtime.GOOS == "windows") {
			continue
		}

		fam := classifyUSBPortFamily(p.VID, p.PID)
		// Exclude hardware SWD/JTAG debug probe virtual COM ports from bootloader
		// auto-reset candidate lists so an attached J-Link or ST-LINK does not
		// trigger a disambiguation prompt when only one target board is connected.
		if fam == portFamilyDebugProbe {
			continue
		}

		rank := 20
		exactBoard := false
		famMatch := false

		switch {
		case wantFamily == portFamilyESP:
			if fam == portFamilyESP && isESPChipCompatibleUSB(espChip, p.VID, p.PID) {
				famMatch = true
				exact, sameVID := isMatchingBoardUSBPort(p.VID, p.PID, wantVID, wantPID)
				switch {
				case exact:
					rank = 0
					exactBoard = true
				case p.VID == "303a" && isESPROMLoaderUSB(p.PID):
					rank = 1
				case sameVID:
					rank = 2
				default:
					rank = 3
				}
			} else if fam == portFamilyUARTBridge {
				famMatch = true
				rank = 5
			} else if fam == portFamilyUnknown {
				rank = 10
			}
		case wantFamily != portFamilyUnknown:
			if fam == wantFamily {
				famMatch = true
				exact, sameVID := isMatchingBoardUSBPort(p.VID, p.PID, wantVID, wantPID)
				isBoot := isActiveBootloaderForFamily(wantFamily, p.VID, p.PID)
				switch {
				case exact && isBoot:
					rank = 0
					exactBoard = true
				case exact:
					rank = 1
					exactBoard = true
				case sameVendorAndBoot(sameVID, isBoot):
					rank = 2
				case isBoot:
					rank = 3
				case sameVID:
					rank = 4
				default:
					rank = 5
				}
			} else if fam == portFamilyUnknown {
				rank = 10
			}
		default:
			if fam != portFamilyUARTBridge && fam != portFamilyOtherMCU {
				rank = 5
			}
		}

		if exactBoard {
			hasExactBoard = true
		}
		if famMatch {
			hasFamilyMatch = true
		}

		prod := friendlyPortProduct(p)
		if len(entry.altPorts) > 0 && prod != "" {
			prod += " (ports: " + p.Name + ", " + strings.Join(entry.altPorts, ", ") + ")"
		}
		ranked = append(ranked, rankedCandidate{
			cand: CandidateDevice{
				ID:       p.Name,
				Port:     p.Name,
				AltPorts: entry.altPorts,
				VID:      p.VID,
				PID:      p.PID,
				Serial:   p.SerialNumber,
				Product:  prod,
				Kind:     "serial",
			},
			rank:       rank,
			exactMatch: exactBoard,
			famMatch:   famMatch,
		})
	}

	if len(ranked) == 0 {
		return nil
	}

	sort.SliceStable(ranked, func(i, j int) bool {
		if ranked[i].rank != ranked[j].rank {
			return ranked[i].rank < ranked[j].rank
		}
		return serialPortSortLess(ranked[i].cand.Port, ranked[j].cand.Port)
	})

	out := make([]CandidateDevice, len(ranked))
	for i := range ranked {
		c := ranked[i].cand
		switch {
		case hasExactBoard:
			c.Recommended = ranked[i].exactMatch
		case hasFamilyMatch:
			c.Recommended = ranked[i].famMatch
		}
		out[i] = c
	}
	return out
}

func sameVendorAndBoot(sameVID, isBoot bool) bool {
	return sameVID && isBoot
}

func buildUF2MountCandidates(mounts []string, readInfo func(string) string, meta *elfimg.TargetMetadata) []CandidateDevice {
	if len(mounts) == 0 {
		return nil
	}
	wantFamily := targetPortFamily(meta)
	type rankedMount struct {
		cand CandidateDevice
		rank int
	}
	var ranked []rankedMount
	hasMatch := false
	for _, m := range mounts {
		info := ""
		if readInfo != nil {
			info = readInfo(m)
		}
		volFamily := classifyUF2InfoFamily(info)
		rank := 2
		matched := false
		if wantFamily != portFamilyUnknown {
			if volFamily == wantFamily {
				rank = 0
				matched = true
				hasMatch = true
			} else if volFamily == portFamilyUnknown {
				rank = 1
			}
		}
		ranked = append(ranked, rankedMount{
			cand: CandidateDevice{
				ID:          m,
				Port:        m,
				Product:     parseUF2InfoSummary(info),
				Kind:        "uf2",
				Recommended: matched,
			},
			rank: rank,
		})
	}
	sort.SliceStable(ranked, func(i, j int) bool {
		return ranked[i].rank < ranked[j].rank
	})
	out := make([]CandidateDevice, len(ranked))
	for i, r := range ranked {
		if !hasMatch && wantFamily == portFamilyUnknown {
			r.cand.Recommended = false
		}
		out[i] = r.cand
	}
	return out
}

var dfuFoundLineRe = regexp.MustCompile(`Found DFU:\s*\[([0-9a-fA-F]{4}):([0-9a-fA-F]{4})\][^\n]*?path="([^"]*)"[^\n]*?serial="([^"]*)"`)

func parseDFUUtilCandidates(output string) []CandidateDevice {
	var out []CandidateDevice
	seen := map[string]bool{}
	for _, m := range dfuFoundLineRe.FindAllStringSubmatch(output, -1) {
		vid := strings.ToLower(m[1])
		pid := strings.ToLower(m[2])
		usbPath := strings.TrimSpace(m[3])
		serial := strings.TrimSpace(m[4])
		if strings.EqualFold(serial, "UNKNOWN") {
			serial = ""
		}
		key := vid + ":" + pid + ":" + serial + ":" + usbPath
		if seen[key] {
			continue
		}
		seen[key] = true
		id := serial
		if id == "" {
			id = vid + ":" + pid
		}
		prod := knownUSBDeviceLabel(vid, pid)
		if prod == "" {
			prod = "USB DFU Bootloader"
		}
		if usbPath != "" {
			prod += " [path " + usbPath + "]"
		}
		out = append(out, CandidateDevice{
			ID:          id,
			Port:        id,
			VID:         vid,
			PID:         pid,
			Serial:      serial,
			Product:     prod,
			Kind:        "dfu",
			Recommended: true,
		})
	}
	return out
}

func listActiveDFUCandidates(ctx context.Context, dfuBin, vidPid string) []CandidateDevice {
	if dfuBin == "" {
		return nil
	}
	probeCtx, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
	defer cancel()
	args := []string{"-l"}
	if vidPid != "" {
		args = append(args, "-d", vidPid)
	}
	out, err := exec.CommandContext(probeCtx, dfuBin, args...).CombinedOutput()
	if err != nil {
		return nil
	}
	return parseDFUUtilCandidates(string(out))
}

var probeRsListLineRe = regexp.MustCompile(`^\[\d+\]:\s*(.+?)\s*--\s*([0-9a-fA-F]{4}):([0-9a-fA-F]{4})(?::([^\s(]+))?`)

func parseProbeRsListCandidates(output string) []CandidateDevice {
	var out []CandidateDevice
	for _, rawLine := range strings.Split(output, "\n") {
		line := strings.TrimSpace(rawLine)
		m := probeRsListLineRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		name := strings.TrimSpace(m[1])
		vid := strings.ToLower(m[2])
		pid := strings.ToLower(m[3])
		serial := strings.TrimSpace(m[4])
		selector := vid + ":" + pid
		if serial != "" {
			selector += ":" + serial
		}
		out = append(out, CandidateDevice{
			ID:      selector,
			Port:    selector,
			VID:     vid,
			PID:     pid,
			Serial:  serial,
			Product: name,
			Kind:    "probe",
		})
	}
	return out
}

func listProbeRsCandidates(ctx context.Context, probeRsBin string) []CandidateDevice {
	if probeRsBin == "" {
		return nil
	}
	probeCtx, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
	defer cancel()
	out, err := exec.CommandContext(probeCtx, probeRsBin, "list").CombinedOutput()
	if err != nil {
		return nil
	}
	return parseProbeRsListCandidates(string(out))
}

var (
	jlinkProbeTagRe  = regexp.MustCompile(`<ProbeInfo\b[^>]*>`)
	jlinkProbeSNRe   = regexp.MustCompile(`\bSerialNumber="([^"]+)"`)
	jlinkProbeProdRe = regexp.MustCompile(`\bProductName="([^"]*)"`)
	jlinkProbeNickRe = regexp.MustCompile(`\bNickName="([^"]*)"`)
)

func parseJLinkProbeListXML(output string) []CandidateDevice {
	var out []CandidateDevice
	seen := map[string]bool{}
	for _, tag := range jlinkProbeTagRe.FindAllString(output, -1) {
		m := jlinkProbeSNRe.FindStringSubmatch(tag)
		if m == nil {
			continue
		}
		sn := strings.TrimSpace(m[1])
		if trimmed := strings.TrimLeft(sn, "0"); trimmed != "" {
			sn = trimmed
		}
		if sn == "" || seen[strings.ToUpper(sn)] {
			continue
		}
		seen[strings.ToUpper(sn)] = true

		prod := ""
		if pm := jlinkProbeProdRe.FindStringSubmatch(tag); pm != nil {
			prod = strings.TrimSpace(pm[1])
		}
		if prod == "" {
			prod = "SEGGER J-Link"
		}
		if nm := jlinkProbeNickRe.FindStringSubmatch(tag); nm != nil {
			if nick := strings.TrimSpace(nm[1]); nick != "" {
				prod += " [" + nick + "]"
			}
		}
		out = append(out, CandidateDevice{
			ID:      sn,
			Port:    sn,
			VID:     "1366",
			Serial:  sn,
			Product: prod,
			Kind:    "probe",
		})
	}
	return out
}

func listJLinkUSBProbes(ctx context.Context, env map[string]string) []CandidateDevice {
	bin, ok := FindJLinkGDBServer(env)
	if !ok || bin == "" {
		return nil
	}
	probeCtx, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
	defer cancel()
	out, err := exec.CommandContext(probeCtx, bin, "-listprobes", "USB").CombinedOutput()
	if err != nil && len(out) == 0 {
		return nil
	}
	return parseJLinkProbeListXML(string(out))
}

func mergeJLinkCandidates(vcpCands, usbCands []CandidateDevice) []CandidateDevice {
	if len(usbCands) == 0 {
		return vcpCands
	}
	out := make([]CandidateDevice, 0, len(vcpCands)+len(usbCands))
	bySerial := map[string]int{}
	for _, c := range vcpCands {
		key := strings.ToUpper(strings.TrimLeft(c.Serial, "0"))
		if key != "" {
			bySerial[key] = len(out)
		}
		out = append(out, c)
	}
	for _, u := range usbCands {
		key := strings.ToUpper(strings.TrimLeft(u.Serial, "0"))
		if key != "" {
			if idx, exists := bySerial[key]; exists {
				if (out[idx].Product == "" || out[idx].Product == "SEGGER J-Link") && u.Product != "" {
					out[idx].Product = u.Product
				}
				continue
			}
			bySerial[key] = len(out)
		}
		out = append(out, u)
	}
	return out
}

func listDebugProbeSerialVCPs(ports []serialPortInfo, wantVID string) []CandidateDevice {
	var out []CandidateDevice
	seen := map[string]bool{}
	for _, p := range ports {
		if classifyUSBPortFamily(p.VID, p.PID) != portFamilyDebugProbe {
			continue
		}
		if wantVID != "" && p.VID != wantVID {
			continue
		}
		if p.SerialNumber == "" {
			continue
		}
		sn := p.SerialNumber
		if p.VID == "1366" {
			// J-Link USB iSerialNumber pads 12 digits with leading zeros while
			// JLinkExe -SelectEmuBySN accepts the decimal serial number.
			if trimmed := strings.TrimLeft(sn, "0"); trimmed != "" {
				sn = trimmed
			}
		}
		key := p.VID + ":" + strings.ToUpper(sn)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, CandidateDevice{
			ID:      sn,
			Port:    sn,
			VID:     p.VID,
			PID:     p.PID,
			Serial:  sn,
			Product: friendlyPortProduct(p),
			Kind:    "probe",
		})
	}
	return out
}

// DiscoverCandidates enumerates candidate target devices for the given request
// and resolved driver without modifying req.
func DiscoverCandidates(ctx context.Context, driver Driver, req *Request) []CandidateDevice {
	if driver == nil || req == nil {
		return nil
	}
	ports := enumerateSerialPortsFn()
	switch driver.Name() {
	case "qemu":
		return nil

	case "bossac", "nrfdfu":
		return buildSerialCandidates(ports, req.Target, driver.Name(), "")

	case "espserial", "esptool":
		return buildSerialCandidates(ports, req.Target, driver.Name(), resolveESPTargetChip(req))

	case "teensy":
		hk := listHalfKayHIDCandidates()
		serialCands := buildSerialCandidates(ports, req.Target, "teensy", "")
		if len(hk) > 0 {
			// Also include any other running PJRC Teensy serial boards so two
			// attached Teensys (one in HalfKay, one running serial) can still be
			// disambiguated.
			var extraTeensy []CandidateDevice
			for _, sc := range serialCands {
				if sc.VID == "16c0" {
					extraTeensy = append(extraTeensy, sc)
				}
			}
			return append(hk, extraTeensy...)
		}
		return serialCands

	case "uf2":
		uf2Target := effectiveUF2Target(req)
		mounts := buildUF2MountCandidates(enumerateUF2MountsFn(), readUF2InfoFn, uf2Target)
		if len(mounts) > 0 {
			// If at least one mounted UF2 volume matches the target family (or
			// target family is unknown), return mounted UF2 volumes; if the only
			// mounted UF2 volume belongs to a different MCU family, also include
			// USB serial ports so the target board can be 1200-bps reset.
			wantFam := targetPortFamily(uf2Target)
			hasCompatibleMount := wantFam == portFamilyUnknown
			for _, m := range mounts {
				if m.Recommended {
					hasCompatibleMount = true
					break
				}
			}
			if hasCompatibleMount {
				return mounts
			}
			return append(mounts, buildSerialCandidates(ports, uf2Target, "uf2", "")...)
		}
		return buildSerialCandidates(ports, uf2Target, "uf2", "")

	case "dfu":
		vidPid := req.DFUConfig.VidPid
		if vidPid == "" && req.Target != nil {
			vidPid = req.Target.Flash.DFUVidPid
		}
		if nativeDFUSupported() && envLookupCI(req.Env, "DFU_UTIL") == "" {
			if active := listNativeDFUCandidates(vidPid); len(active) > 0 {
				return active
			}
		} else if bin, ok := driver.Available(req.Env); ok {
			if active := listActiveDFUCandidates(ctx, bin, vidPid); len(active) > 0 {
				return active
			}
		}
		dfuMeta := elfimg.TargetMetadata{Series: "stm32"}
		if req.Target != nil {
			dfuMeta = *req.Target
		}
		if vidPid != "" && dfuMeta.Flash.DFUVidPid == "" {
			dfuMeta.Flash.DFUVidPid = vidPid
		}
		return buildSerialCandidates(ports, &dfuMeta, "dfu", "")

	case "probe-rs":
		if bin, ok := driver.Available(req.Env); ok {
			if probes := listProbeRsCandidates(ctx, bin); len(probes) > 0 {
				return probes
			}
		}
		return listDebugProbeSerialVCPs(ports, "")

	case "jlink":
		return mergeJLinkCandidates(
			listDebugProbeSerialVCPs(ports, "1366"),
			enumerateJLinkProbesFn(ctx, req.Env),
		)

	case "stlink", "cubeprog":
		return listDebugProbeSerialVCPs(ports, "0483")

	case "openocd":
		return listDebugProbeSerialVCPs(ports, "")

	default:
		return nil
	}
}

// DiscoverAllConnectedDevices lists all currently attached UF2 volumes, HalfKay
// bootloaders, USB DFU bootloaders, USB serial devices, and debug-probe VCPs on
// the host for TUI browsing.
func DiscoverAllConnectedDevices() []CandidateDevice {
	var out []CandidateDevice
	out = append(out, buildUF2MountCandidates(enumerateUF2MountsFn(), readUF2InfoFn, nil)...)
	out = append(out, listHalfKayHIDCandidates()...)
	out = append(out, listNativeDFUCandidates("")...)
	ports := enumerateSerialPortsFn()
	out = append(out, buildSerialCandidates(ports, nil, "", "")...)
	out = append(out, listDebugProbeSerialVCPs(ports, "")...)
	return out
}

func looksLikeDirectDevicePathOrProbe(sel, driverName string) bool {
	s := strings.TrimSpace(sel)
	if s == "" {
		return false
	}
	switch driverName {
	case "jlink", "probe-rs", "openocd", "stlink", "cubeprog", "dfu":
		return true
	}
	if strings.HasPrefix(s, "/") || strings.HasPrefix(s, `\\.\`) {
		return true
	}
	if len(s) >= 2 && s[1] == ':' {
		return true
	}
	up := strings.ToUpper(s)
	if strings.HasPrefix(up, "COM") && len(up) > 3 {
		return true
	}
	if info, err := os.Stat(s); err == nil && info.IsDir() {
		return true
	}
	return false
}

func applyResolvedCandidate(driverName string, req *Request, cand CandidateDevice) {
	cp := cand
	req.resolvedDevice = &cp
	req.deviceResolved = true

	switch driverName {
	case "dfu":
		if cand.Kind == "dfu" && cand.Serial != "" {
			req.Probe = cand.Serial
		} else if cand.Kind == "serial" {
			// Keep req.Probe clear so dfu-util does not pass -S COMx; dfuDriver.Execute
			// uses req.resolvedDevice.Port for the 1200-bps reset.
			if strings.EqualFold(req.Probe, cand.Port) || req.Probe == req.DeviceID {
				req.Probe = ""
			}
		}
	case "teensy":
		if cand.Kind == "serial" {
			req.Probe = cand.Port
		}
	case "jlink", "stlink", "cubeprog":
		if cand.Serial != "" {
			req.Probe = cand.Serial
		} else {
			req.Probe = cand.Port
		}
	default:
		req.Probe = cand.Port
	}
}

// ResolveTargetDevice discovers candidate devices for req, matches any explicit
// --device-id / --probe selector, and invokes req.SelectDevice (or returns
// AmbiguousDeviceError) when multiple candidate devices are connected.
// It is idempotent once resolved for a Request.
func ResolveTargetDevice(ctx context.Context, req *Request) error {
	if req == nil || req.deviceResolved {
		return nil
	}
	if req.Image.Format == "" && req.Image.Path != "" {
		if fmtType, err := elfimg.DetectFormat(req.Image.Path); err == nil {
			req.Image.Format = fmtType
		}
	}
	if req.Image.Format == elfimg.FormatELF && req.Target == nil && req.Image.Path != "" {
		if meta, err := elfimg.ReadTargetMetadata(req.Image.Path); err == nil {
			req.Target = meta
		}
	}

	driver, err := SelectDriver(req)
	if err != nil {
		return err
	}
	return resolveTargetDeviceForDriver(ctx, driver, req)
}

func resolveTargetDeviceForDriver(ctx context.Context, driver Driver, req *Request) error {
	if req == nil || driver == nil || req.deviceResolved {
		return nil
	}
	if driver.Name() == "qemu" {
		req.deviceResolved = true
		return nil
	}

	selector := strings.TrimSpace(req.DeviceID)
	if selector == "" {
		selector = strings.TrimSpace(req.Probe)
	}

	if req.DryRun {
		if selector != "" && req.Probe == "" {
			req.Probe = selector
		}
		req.deviceResolved = true
		return nil
	}

	candidates := DiscoverCandidates(ctx, driver, req)

	if selector != "" {
		matches := MatchCandidateDevices(candidates, selector)
		switch len(matches) {
		case 1:
			applyResolvedCandidate(driver.Name(), req, matches[0])
			return nil
		case 0:
			if looksLikeDirectDevicePathOrProbe(selector, driver.Name()) || len(candidates) == 0 {
				if req.Probe == "" {
					req.Probe = selector
				}
				req.deviceResolved = true
				return nil
			}
			var avail []string
			for _, c := range candidates {
				avail = append(avail, c.Summary())
			}
			return fmt.Errorf("no connected %s device matches %q (connected: %s)", driver.Name(), selector, strings.Join(avail, "; "))
		default:
			if req.SelectDevice != nil {
				chosen, err := req.SelectDevice(ctx, driver.Name(), matches)
				if err != nil {
					return err
				}
				applyResolvedCandidate(driver.Name(), req, chosen)
				return nil
			}
			return &AmbiguousDeviceError{
				Driver:     driver.Name(),
				Selector:   selector,
				Candidates: matches,
			}
		}
	}

	switch len(candidates) {
	case 0:
		req.deviceResolved = true
		return nil
	case 1:
		applyResolvedCandidate(driver.Name(), req, candidates[0])
		return nil
	default:
		if req.SelectDevice != nil {
			chosen, err := req.SelectDevice(ctx, driver.Name(), candidates)
			if err != nil {
				return err
			}
			applyResolvedCandidate(driver.Name(), req, chosen)
			return nil
		}
		return &AmbiguousDeviceError{
			Driver:     driver.Name(),
			Candidates: candidates,
		}
	}
}
