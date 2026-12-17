package programmer

import (
	"fmt"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"go.bug.st/serial"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

const serialDefaultReadTimeout = 100 * time.Millisecond

type serialPortInfo struct {
	Name         string
	IsUSB        bool
	VID          string // lowercase 4-digit hex (e.g. "2e8a"), or ""
	PID          string // lowercase 4-digit hex (e.g. "000a"), or ""
	SerialNumber string
	Product      string
}

func normalizeSerialPortPath(devPath string) string {
	p := strings.TrimSpace(devPath)
	if p == "" {
		return ""
	}
	if runtime.GOOS == "windows" {
		p = strings.TrimPrefix(p, `\\.\`)
		p = strings.TrimSuffix(p, ":")
		return strings.ToUpper(p)
	}
	if !strings.HasPrefix(p, "/") {
		return "/dev/" + p
	}
	return p
}

func serialPortSortLess(a, b string) bool {
	ua, ub := strings.ToUpper(a), strings.ToUpper(b)
	if strings.HasPrefix(ua, "COM") && strings.HasPrefix(ub, "COM") {
		na, errA := strconv.Atoi(strings.TrimPrefix(ua, "COM"))
		nb, errB := strconv.Atoi(strings.TrimPrefix(ub, "COM"))
		if errA == nil && errB == nil && na != nb {
			return na < nb
		}
	}
	return a < b
}

// isCandidateHostSerialName filters out non-device legacy tty nodes on Unix
// (such as /dev/ttyS0..ttyS31 motherboard UART stubs) when enumerating
// ports without USB metadata.
func isCandidateHostSerialName(name string, isUSB bool) bool {
	if name == "" {
		return false
	}
	if isUSB || runtime.GOOS == "windows" {
		return true
	}
	return strings.HasPrefix(name, "/dev/ttyACM") ||
		strings.HasPrefix(name, "/dev/ttyUSB") ||
		strings.HasPrefix(name, "/dev/cu.usbmodem") ||
		strings.HasPrefix(name, "/dev/cu.usbserial") ||
		strings.HasPrefix(name, "/dev/cu.SLAB") ||
		strings.HasPrefix(name, "/dev/cu.wchusbserial")
}

// listSerialPorts enumerates attached serial ports across Linux, macOS, and
// Windows with USB VID/PID metadata via go.bug.st/serial/enumerator, falling
// back to serial.GetPortsList() when detailed USB enumeration is unavailable.
func listSerialPorts() []serialPortInfo {
	detailed, err := enumerateDetailedSerialPorts()
	if err == nil && len(detailed) > 0 {
		out := make([]serialPortInfo, 0, len(detailed))
		seen := map[string]bool{}
		for _, d := range detailed {
			if d == nil || !isCandidateHostSerialName(d.Name, d.IsUSB) {
				continue
			}
			key := normalizeSerialPortPath(d.Name)
			if seen[key] {
				continue
			}
			seen[key] = true
			out = append(out, serialPortInfo{
				Name:         d.Name,
				IsUSB:        d.IsUSB,
				VID:          strings.ToLower(strings.TrimSpace(d.VID)),
				PID:          strings.ToLower(strings.TrimSpace(d.PID)),
				SerialNumber: strings.TrimSpace(d.SerialNumber),
				Product:      strings.TrimSpace(d.Product),
			})
		}
		sort.Slice(out, func(i, j int) bool {
			return serialPortSortLess(out[i].Name, out[j].Name)
		})
		return out
	}

	names, err := serial.GetPortsList()
	if err != nil || len(names) == 0 {
		return nil
	}
	var out []serialPortInfo
	seen := map[string]bool{}
	for _, n := range names {
		if !isCandidateHostSerialName(n, false) {
			continue
		}
		key := normalizeSerialPortPath(n)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, serialPortInfo{Name: n})
	}
	sort.Slice(out, func(i, j int) bool {
		return serialPortSortLess(out[i].Name, out[j].Name)
	})
	return out
}

func platformSerialCandidates() []string {
	ports := listSerialPorts()
	out := make([]string, 0, len(ports))
	for _, p := range ports {
		out = append(out, p.Name)
	}
	return out
}

func platformUSBPortVIDPID(devPath string) (string, string) {
	want := normalizeSerialPortPath(devPath)
	if want == "" {
		return "", ""
	}
	for _, p := range listSerialPorts() {
		if normalizeSerialPortPath(p.Name) == want {
			return p.VID, p.PID
		}
	}
	return "", ""
}

type usbPortFamily uint8

const (
	portFamilyUnknown usbPortFamily = iota
	portFamilyRP
	portFamilySAMD
	portFamilyNRF52
	portFamilySTM32
	portFamilyESP
	portFamilyTeensy
	portFamilyUARTBridge
	portFamilyDebugProbe
	portFamilyOtherMCU
)

func clearUSB8000Bit(pid string) string {
	if len(pid) == 4 && pid[0] == '8' {
		return "0" + pid[1:]
	}
	return pid
}

func splitVIDPID(vidPid string) (string, string) {
	vidPid = strings.ToLower(strings.TrimSpace(vidPid))
	vid, pid, ok := strings.Cut(vidPid, ":")
	if !ok {
		return "", ""
	}
	return strings.TrimSpace(vid), strings.TrimSpace(pid)
}

// classifyUSBPortFamily maps a USB VID:PID pair to its device family so that
// multi-board setups never touch or program an unrelated connected board.
func classifyUSBPortFamily(vid, pid string) usbPortFamily {
	vid = strings.ToLower(strings.TrimSpace(vid))
	pid = strings.ToLower(strings.TrimSpace(pid))
	if vid == "" {
		return portFamilyUnknown
	}
	lowPID := clearUSB8000Bit(pid)

	switch vid {
	case "16c0": // PJRC Teensy
		return portFamilyTeensy
	case "2e8a": // Raspberry Pi RP2040 / RP2350
		return portFamilyRP
	case "303a": // Espressif native USB Serial/JTAG & USB-OTG
		return portFamilyESP
	case "1915": // Nordic Semiconductor
		return portFamilyNRF52
	case "1366", "0d28": // SEGGER J-Link VCOM, ARM DAPLink CMSIS-DAP VCOM
		return portFamilyDebugProbe
	case "10c4", "1a86", "0403", "067b": // CP210x, CH34x/CH9102, FTDI, Prolific
		return portFamilyUARTBridge
	case "0483": // STMicroelectronics
		if strings.HasPrefix(pid, "374") || strings.HasPrefix(pid, "375") {
			return portFamilyDebugProbe // ST-LINK/V2-1 & ST-LINK/V3 onboard VCP
		}
		return portFamilySTM32
	case "03eb": // Atmel / Microchip
		if strings.HasPrefix(pid, "21") {
			return portFamilyDebugProbe // Atmel EDBG / mEDBG / nEDBG VCP
		}
		return portFamilySAMD
	case "1b4f": // SparkFun
		if lowPID == "0026" {
			return portFamilyRP // SparkFun Pro Micro RP2040
		}
		return portFamilySAMD
	case "2886": // Seeed Studio
		switch lowPID {
		case "0044", "0045":
			return portFamilyNRF52 // XIAO nRF52840 / Sense
		case "0042", "0058":
			return portFamilyRP // XIAO RP2040 / RP2350
		case "0046", "0056":
			return portFamilyESP // XIAO ESP32C3 / ESP32S3
		default:
			return portFamilySAMD // XIAO SAMD21 (802f/002f), Seeeduino Zero, Wio Terminal
		}
	case "239a": // Adafruit
		switch lowPID {
		case "0029", "002a", "003f", "0040", "0045", "0046", "0051", "0052",
			"0071", "0072", "0087", "0088", "009f", "00a0", "00b3", "00b4":
			return portFamilyNRF52 // Feather / ItsyBitsy / CLUE / CPlay / Sense nRF52840
		case "00f1", "00f2", "00f3", "00f4", "00f5", "00f6", "00f7", "00f8",
			"0105", "0107", "0109", "010b":
			return portFamilyRP // Adafruit RP2040 / RP2350 boards under 239a
		case "00cd", "00ce", "00df", "00e0", "0111", "0112", "0119", "011a", "0123", "0124":
			return portFamilyESP // Adafruit ESP32-S2 / ESP32-S3 boards
		default:
			return portFamilySAMD // Feather / ItsyBitsy / Trinket / QT Py / Metro M0 & M4
		}
	case "2341": // Arduino
		switch pid {
		case "0266", "0366", "0466", "8266", // GIGA R1 WiFi (STM32H747XI)
			"025b", "035b", "045b", "825b", // Portenta H7 (STM32H747XI)
			"0164", "0264", "0364", // Opta (STM32H747XI)
			"015f", "025f", "035f": // Nicla Vision (STM32H747XI)
			return portFamilySTM32
		case "005a", "805a": // Nano 33 BLE / Sense
			return portFamilyNRF52
		case "005e", "805e", "015e", "025e": // Nano RP2040 Connect
			return portFamilyRP
		case "0070", "8070", "0074", "8074": // Nano ESP32
			return portFamilyESP
		case "004d", "804d", "024d", "824d", // Zero
			"004e", "804e", "004f", "804f", "0050", "8050", "0051", "8051",
			"0052", "8052", "0053", "8053", "0054", "8054", "0055", "8055",
			"0056", "8056", "0057", "8057", "0059", "8059": // MKR family & Nano 33 IoT
			return portFamilySAMD
		default:
			return portFamilyOtherMCU // Classic AVR / Renesas Uno, Mega, Leonardo, Uno R4, Due
		}
	default:
		return portFamilyUnknown
	}
}

func uf2FamilyIDToPortFamily(familyID uint32) usbPortFamily {
	switch familyID {
	case 0xE48BFF56, 0xE48BFF57, 0xE48BFF58, 0xE48BFF59, 0xE48BFF5A:
		return portFamilyRP
	case 0xADA52840, 0x621E937A, 0x72721D4E:
		return portFamilyNRF52
	case 0x68ED2B88, 0x55114460, 0x647824B6:
		return portFamilySAMD
	case 0xBFDD4EEE, 0xC47E5767, 0xD42BA06C, 0x2B88D29C, 0x540DDF62, 0x332726F6:
		return portFamilyESP
	default:
		return portFamilyUnknown
	}
}

func targetPortFamily(meta *elfimg.TargetMetadata) usbPortFamily {
	if meta == nil {
		return portFamilyUnknown
	}
	cpu := strings.ToLower(strings.TrimSpace(meta.CPU))
	series := strings.ToLower(strings.TrimSpace(meta.Series))

	if meta.Flash.ESPChip != "" || strings.HasPrefix(cpu, "esp32") || strings.HasPrefix(series, "esp32") {
		return portFamilyESP
	}
	if isNRF52Target(meta) {
		return portFamilyNRF52
	}
	if hasMaskROMUF2(meta) {
		return portFamilyRP
	}
	if _, ok := teensyModelFor(meta); ok {
		return portFamilyTeensy
	}
	if strings.HasPrefix(cpu, "atsam") || strings.HasPrefix(cpu, "samd") || strings.HasPrefix(cpu, "same") ||
		strings.HasPrefix(series, "atsam") || strings.HasPrefix(series, "samd") || strings.HasPrefix(series, "same") {
		return portFamilySAMD
	}
	if strings.HasPrefix(cpu, "stm32") || strings.HasPrefix(series, "stm32") {
		return portFamilySTM32
	}
	if fam := uf2FamilyIDToPortFamily(meta.Flash.UF2FamilyID); fam != portFamilyUnknown {
		return fam
	}
	if vid, pid := splitVIDPID(meta.Flash.USBVidPid); vid != "" {
		if fam := classifyUSBPortFamily(vid, pid); fam != portFamilyUnknown {
			return fam
		}
	}
	if vid, pid := splitVIDPID(meta.Flash.DFUVidPid); vid != "" {
		if fam := classifyUSBPortFamily(vid, pid); fam != portFamilyUnknown {
			return fam
		}
	}
	return portFamilyUnknown
}

// findTeensySerialPort returns the first USB CDC serial port belonging to a
// running PJRC Teensy USB device (vendor 0x16C0), or "".
func findTeensySerialPort() string {
	return matchTeensySerialPort(listSerialPorts())
}

func matchTeensySerialPort(ports []serialPortInfo) string {
	wantVID := fmt.Sprintf("%04x", pjrcVID)
	for _, p := range ports {
		if p.VID == wantVID {
			return p.Name
		}
	}
	return ""
}

// isKnownNRFSerialDFUPort reports whether a USB VID/PID pair belongs to an
// already-active Adafruit/Nordic nRF52 Serial DFU bootloader.
func isKnownNRFSerialDFUPort(vid, pid string) bool {
	if classifyUSBPortFamily(vid, pid) != portFamilyNRF52 {
		return false
	}
	vid = strings.ToLower(strings.TrimSpace(vid))
	pid = strings.ToLower(strings.TrimSpace(pid))
	switch vid {
	case "1915":
		return pid == "521f"
	case "2886", "239a", "2341":
		return strings.HasPrefix(pid, "00")
	default:
		return false
	}
}

// findNRFSerialDFUPortForTarget returns an attached USB CDC port already running
// an Adafruit/Nordic nRF52 Serial DFU bootloader, preferring one matching meta's
// board USB VID/PID when multiple nRF52 boards are connected.
func findNRFSerialDFUPortForTarget(meta *elfimg.TargetMetadata) string {
	return matchNRFSerialDFUPortForTarget(listSerialPorts(), meta)
}

func matchNRFSerialDFUPort(ports []serialPortInfo) string {
	return matchNRFSerialDFUPortForTarget(ports, nil)
}

func matchNRFSerialDFUPortForTarget(ports []serialPortInfo, meta *elfimg.TargetMetadata) string {
	var wantVID, wantPID string
	if meta != nil {
		wantVID, wantPID = splitVIDPID(meta.Flash.USBVidPid)
	}
	var best string
	bestRank := 99
	for _, p := range ports {
		if !isKnownNRFSerialDFUPort(p.VID, p.PID) {
			continue
		}
		rank := 2
		if wantVID != "" {
			if exact, sameVID := isMatchingBoardUSBPort(p.VID, p.PID, wantVID, wantPID); exact {
				rank = 0
			} else if sameVID {
				rank = 1
			}
		}
		if rank < bestRank {
			bestRank = rank
			best = p.Name
		}
	}
	return best
}

func isMatchingBoardUSBPort(portVID, portPID, wantVID, wantPID string) (exactBoard bool, sameVendor bool) {
	if wantVID == "" || portVID != wantVID {
		return false, false
	}
	if wantPID == "" {
		return false, true
	}
	if portPID == wantPID || clearUSB8000Bit(portPID) == clearUSB8000Bit(wantPID) {
		return true, true
	}
	// Adafruit Feather M0 enumerates as 239a:800b in app mode and 239a:001b (v2
	// bootloader), 239a:0015, or 239a:000b in SAM-BA bootloader mode.
	if wantVID == "239a" && clearUSB8000Bit(wantPID) == "000b" {
		switch clearUSB8000Bit(portPID) {
		case "000b", "0015", "001b":
			return true, true
		}
	}
	return false, true
}

func isActiveBootloaderForFamily(fam usbPortFamily, vid, pid string) bool {
	switch fam {
	case portFamilySAMD:
		return isKnownSAMBABootloaderPort(vid, pid)
	case portFamilyNRF52:
		return isKnownNRFSerialDFUPort(vid, pid)
	case portFamilyESP:
		return vid == "303a" && isESPROMLoaderUSB(pid)
	default:
		return false
	}
}

func listCandidateBossacPortsForTarget(meta *elfimg.TargetMetadata) []string {
	if targetPortFamily(meta) == portFamilyUnknown {
		// bossac is exclusively a Microchip SAM-BA programmer; filter for SAMD
		// ports even when flashing a standalone .bin without ELF metadata.
		meta = &elfimg.TargetMetadata{Series: "atsamd21"}
	}
	return listCandidateSerialPortsForTarget(meta)
}

func listCandidateDFUPortsForTarget(meta *elfimg.TargetMetadata, dfuVidPid string) []string {
	return prioritizeSerialPortsForDFU(listSerialPorts(), meta, dfuVidPid)
}

func prioritizeSerialPortsForDFU(ports []serialPortInfo, meta *elfimg.TargetMetadata, dfuVidPid string) []string {
	eff := elfimg.TargetMetadata{Series: "stm32"}
	if meta != nil {
		eff = *meta
	}
	if dfuVidPid != "" && eff.Flash.DFUVidPid == "" {
		eff.Flash.DFUVidPid = dfuVidPid
	}
	if eff.Flash.USBVidPid == "" && eff.Flash.DFUVidPid != "" {
		if vid, _ := splitVIDPID(eff.Flash.DFUVidPid); vid != "" {
			eff.Flash.USBVidPid = vid + ":"
		}
	}
	return prioritizeSerialPortsForTarget(ports, &eff)
}

func listCandidateSerialPortsForTarget(meta *elfimg.TargetMetadata) []string {
	return prioritizeSerialPortsForTarget(listSerialPorts(), meta)
}

func prioritizeSerialPortsForTarget(ports []serialPortInfo, meta *elfimg.TargetMetadata) []string {
	if len(ports) == 0 {
		return nil
	}

	wantFamily := targetPortFamily(meta)
	var wantVID, wantPID string
	if meta != nil {
		wantVID, wantPID = splitVIDPID(meta.Flash.USBVidPid)
		if wantVID == "" && meta.Flash.DFUVidPid != "" {
			wantVID, _ = splitVIDPID(meta.Flash.DFUVidPid)
		}
	}

	anyUSBMetadata := false
	for _, p := range ports {
		if p.IsUSB || p.VID != "" {
			anyUSBMetadata = true
			break
		}
	}

	type scoredPort struct {
		name string
		rank int
	}
	var candidates []scoredPort

	for _, p := range ports {
		if !p.IsUSB && p.VID == "" {
			// When USB enumeration is active (or on Windows where USB CDC ports
			// always report IsUSB=true via the registry), non-USB ports are
			// Bluetooth links or legacy UARTs and must never be touched.
			if anyUSBMetadata || runtime.GOOS == "windows" {
				continue
			}
			candidates = append(candidates, scoredPort{name: p.Name, rank: 7})
			continue
		}

		fam := classifyUSBPortFamily(p.VID, p.PID)
		if wantFamily != portFamilyUnknown {
			switch {
			case fam == wantFamily:
				exact, sameVendor := isMatchingBoardUSBPort(p.VID, p.PID, wantVID, wantPID)
				isBoot := isActiveBootloaderForFamily(wantFamily, p.VID, p.PID)
				var rank int
				switch {
				case exact && isBoot:
					rank = 0
				case exact:
					rank = 1
				case sameVendor && isBoot:
					rank = 2
				case isBoot:
					rank = 3
				case sameVendor:
					rank = 4
				default:
					rank = 5
				}
				candidates = append(candidates, scoredPort{name: p.Name, rank: rank})
			case wantFamily == portFamilyESP && fam == portFamilyUARTBridge:
				candidates = append(candidates, scoredPort{name: p.Name, rank: 5})
			case fam == portFamilyUnknown:
				// Custom VID:PID user firmware on an unidentified USB CDC port.
				candidates = append(candidates, scoredPort{name: p.Name, rank: 6})
			default:
				// Positively identified as a different MCU family, UART bridge,
				// or debug probe VCP: strictly exclude so we never reset the
				// wrong connected board.
				continue
			}
		} else {
			// Generic fallback when target family is unspecified (e.g. raw UF2
			// without family ID): allow native-USB MCU CDC ports, exclude known
			// non-UF2 ports (Teensy HalfKay CDC, UART bridges, debug probes).
			switch fam {
			case portFamilyRP, portFamilySAMD, portFamilyNRF52, portFamilySTM32, portFamilyESP:
				candidates = append(candidates, scoredPort{name: p.Name, rank: 1})
			case portFamilyUnknown:
				candidates = append(candidates, scoredPort{name: p.Name, rank: 2})
			default:
				continue
			}
		}
	}

	if len(candidates) == 0 {
		return nil
	}

	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].rank != candidates[j].rank {
			return candidates[i].rank < candidates[j].rank
		}
		return serialPortSortLess(candidates[i].name, candidates[j].name)
	})

	out := make([]string, len(candidates))
	for i, c := range candidates {
		out[i] = c.name
	}
	return out
}

// isKnownSAMBABootloaderPort reports whether a USB VID/PID pair belongs to an
// already-active SAM-BA (BOSSA) bootloader rather than running user firmware.
// Arduino, Adafruit, and Seeed SAMD boards clear the 0x8000 PID bit in
// bootloader mode (e.g. 239a:800b app -> 239a:000b/0015 SAM-BA bootloader).
func isKnownSAMBABootloaderPort(vid, pid string) bool {
	if classifyUSBPortFamily(vid, pid) != portFamilySAMD {
		return false
	}
	vid = strings.ToLower(strings.TrimSpace(vid))
	pid = strings.ToLower(strings.TrimSpace(pid))
	switch vid {
	case "03eb":
		return pid == "6124" || pid == "2402"
	case "2341":
		return strings.HasPrefix(pid, "00") || strings.HasPrefix(pid, "02")
	case "239a", "2886":
		return strings.HasPrefix(pid, "00")
	case "1b4f":
		return strings.HasPrefix(pid, "0")
	default:
		return false
	}
}

// touchSerial1200bps opens devPath at 1200 baud, drops DTR, and closes it to
// trigger the Arduino/Adafruit/Pico USB CDC 1200-bps bootloader auto-reset.
func touchSerial1200bps(devPath string) error {
	return touchSerialBaud(devPath, 1200)
}

// touchSerialBaud opens devPath at baud, drops DTR, and closes it: the USB CDC
// control-line touch firmware watches for to reboot into its bootloader (1200
// baud on Arduino/UF2/ESP boards, 134 baud on PJRC Teensy).
func touchSerialBaud(devPath string, baud int) error {
	portName := normalizeSerialPortPath(devPath)
	if portName == "" {
		return fmt.Errorf("empty serial port path")
	}
	p, err := serial.Open(portName, &serial.Mode{
		BaudRate: baud,
		DataBits: 8,
		Parity:   serial.NoParity,
		StopBits: serial.OneStopBit,
	})
	if err != nil {
		return err
	}
	time.Sleep(20 * time.Millisecond)
	if runtime.GOOS != "windows" {
		// On POSIX systems explicitly drop DTR before close. On Windows,
		// go.bug.st/serial's SetDTR(false) clears DTR_CONTROL_ENABLE via
		// SetCommState without sending a USB control packet, which prevents
		// usbser.sys from sending SET_CONTROL_LINE_STATE(DTR=0) on CloseHandle;
		// closing with DTR_CONTROL_ENABLE active lets usbser.sys emit DTR=0 on
		// CloseHandle (matching arduino-cli's TouchSerialPortAt1200bps).
		_ = p.SetDTR(false)
		time.Sleep(50 * time.Millisecond)
	}
	err = p.Close()
	time.Sleep(50 * time.Millisecond)
	return err
}
