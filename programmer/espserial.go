package programmer

import (
	"bytes"
	"compress/zlib"
	"context"
	"crypto/md5"
	"encoding/binary"
	hexpkg "encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// ESP ROM serial bootloader protocol constants (per Espressif's Apache-2.0
// serial protocol specification).
const (
	espCmdFlashBegin     = 0x02
	espCmdFlashData      = 0x03
	espCmdSync           = 0x08
	espCmdWriteReg       = 0x09
	espCmdReadReg        = 0x0A
	espCmdSPISetParams   = 0x0B
	espCmdSPIAttach      = 0x0D
	espCmdReadFlashROM   = 0x0E
	espCmdChangeBaudrate = 0x0F
	espCmdFlashDeflBegin = 0x10
	espCmdFlashDeflData  = 0x11
	espCmdSPIFlashMD5    = 0x13

	espDirRequest  = 0x00
	espDirResponse = 0x01

	espSLIPDelimiter = 0xC0
	espSLIPEscape    = 0xDB
	espSLIPEscEnd    = 0xDC
	espSLIPEscEsc    = 0xDD

	espROMFlashBlockSize = 1024
	espROMReadBlockSize  = 64
	espSectorSize        = 4096
	espDefaultBaud       = 115200
	espFastBaud          = 460800
	espDefaultFlashSize  = 4 << 20

	espChipMagicRegAddr = 0x40001000
	espSPIReadIDCmd     = 0x9F
)

type espPort interface {
	Read(p []byte) (int, error)
	Write(p []byte) (int, error)
	FlushInput() error
	SetBaud(baud int) error
	SetDTRRTS(dtr, rts bool) error
	IsUSBSerialJTAG() bool
	Close() error
}

type espTargetSpec struct {
	name             string
	magicValues      []uint32
	efuseBase        uint32
	spiConfigEfuse   bool
	spiBase          uint32
	spiUsrOff        uint32
	spiUsr1Off       uint32
	spiUsr2Off       uint32
	spiMOSIDLenOff   uint32
	spiMISODLenOff   uint32
	spiW0Off         uint32
	encryptBeginFlag bool
	// uncompressedWrite marks chips (original ESP32 mask ROM) whose ROM
	// FLASH_DEFL_DATA implementation can overflow past the region end into
	// adjacent sectors across consecutive writes. Use uncompressed
	// FLASH_BEGIN + FLASH_DATA (matching esptool --no-stub's default).
	uncompressedWrite bool
	// ck8mBaudWorkaround marks chips (original ESP32 mask ROM) whose ROM
	// CHANGE_BAUDRATE divides by a CK_8M-calibrated XTAL estimate and
	// requires esptool's frequency-drift scaling before switching baud.
	ck8mBaudWorkaround bool
	// forceDownloadReg holds the RTC flag (bit 0) that makes the ROM stay
	// in the loader across resets; firmware such as Arduino's sets it to
	// reach the loader. Zero for chips without one.
	forceDownloadReg uint32

	// rtcWdtConfig0Reg, rtcWdtConfig1Reg and rtcWdtProtectReg trigger an
	// RTC watchdog system reset on chips whose ROM USB-OTG loader (303a:0002)
	// has no hardware DTR/RTS reset circuit.
	rtcWdtConfig0Reg uint32
	rtcWdtConfig1Reg uint32
	rtcWdtProtectReg uint32
}

var espTargetSpecs = map[string]espTargetSpec{
	"esp32": {
		name:               "ESP32",
		magicValues:        []uint32{0x00F01D83},
		efuseBase:          0x3FF5A000,
		spiConfigEfuse:     false,
		spiBase:            0x3FF42000,
		spiUsrOff:          0x1C,
		spiUsr1Off:         0x20,
		spiUsr2Off:         0x24,
		spiMOSIDLenOff:     0x28,
		spiMISODLenOff:     0x2C,
		spiW0Off:           0x80,
		encryptBeginFlag:   false,
		uncompressedWrite:  true,
		ck8mBaudWorkaround: true,
	},
	"esp32c3": {
		name:             "ESP32-C3",
		magicValues:      []uint32{0x6921506F, 0x1B31506F, 0x4881606F, 0x4361606F},
		efuseBase:        0x60008800,
		spiConfigEfuse:   true,
		spiBase:          0x60002000,
		spiUsrOff:        0x18,
		spiUsr1Off:       0x1C,
		spiUsr2Off:       0x20,
		spiMOSIDLenOff:   0x24,
		spiMISODLenOff:   0x28,
		spiW0Off:         0x58,
		encryptBeginFlag: true,
	},
	"esp32s2": {
		name:             "ESP32-S2",
		magicValues:      []uint32{0x000007C6},
		forceDownloadReg: 0x3F408128, // RTC_CNTL_OPTION1_REG
		rtcWdtConfig0Reg: 0x3F408094, // RTC_CNTL_WDTCONFIG0_REG
		rtcWdtConfig1Reg: 0x3F408098, // RTC_CNTL_WDTCONFIG1_REG
		rtcWdtProtectReg: 0x3F4080AC, // RTC_CNTL_WDTWPROTECT_REG
		efuseBase:        0x3F41A000,
		spiConfigEfuse:   false,
		spiBase:          0x3F402000,
		spiUsrOff:        0x18,
		spiUsr1Off:       0x1C,
		spiUsr2Off:       0x20,
		spiMOSIDLenOff:   0x24,
		spiMISODLenOff:   0x28,
		spiW0Off:         0x58,
		encryptBeginFlag: true,
	},
	"esp32s3": {
		name:             "ESP32-S3",
		magicValues:      []uint32{0x00000009},
		forceDownloadReg: 0x6000812C, // RTC_CNTL_OPTION1_REG
		efuseBase:        0x60007000,
		spiConfigEfuse:   true,
		spiBase:          0x60002000,
		spiUsrOff:        0x18,
		spiUsr1Off:       0x1C,
		spiUsr2Off:       0x20,
		spiMOSIDLenOff:   0x24,
		spiMISODLenOff:   0x28,
		spiW0Off:         0x58,
		encryptBeginFlag: true,
	},
	"esp32c6": {
		name:             "ESP32-C6",
		magicValues:      []uint32{0x2CE0806F},
		efuseBase:        0,
		spiConfigEfuse:   false,
		spiBase:          0x60003000,
		spiUsrOff:        0x18,
		spiUsr1Off:       0x1C,
		spiUsr2Off:       0x20,
		spiMOSIDLenOff:   0x24,
		spiMISODLenOff:   0x28,
		spiW0Off:         0x58,
		encryptBeginFlag: true,
	},
}

// espserialDriver flashes Espressif chips directly over UART or native USB
// Serial/JTAG using SiGo's built-in Go implementation of the ROM serial
// bootloader protocol (no Python or esptool required).
type espserialDriver struct{}

func init() {
	registerDriver(&espserialDriver{})
}

func (d *espserialDriver) Name() string { return "espserial" }

func (d *espserialDriver) Available(_ map[string]string) (string, bool) {
	if !espSerialSupported() {
		return "", false
	}
	return "espserial (built-in)", true
}

func (d *espserialDriver) resolveChip(req *Request) string {
	chip := ""
	if req.Target != nil {
		chip = req.Target.Flash.ESPChip
	}
	if chip == "" && req.DeviceOverride != "" {
		chip = strings.ToLower(strings.ReplaceAll(req.DeviceOverride, "-", ""))
	}
	if chip == "" && req.Target != nil {
		chip = strings.ToLower(req.Target.CPU)
	}
	return chip
}

func (d *espserialDriver) Plan(req *Request) (*Plan, error) {
	if req.Image.Format != elfimg.FormatELF {
		return nil, fmt.Errorf("espserial programmer requires an ELF image (got %s)", req.Image.Format)
	}
	chip := d.resolveChip(req)
	opts, err := espImageOptions(chip)
	if err != nil {
		return nil, fmt.Errorf("espserial: unsupported chip %q", chip)
	}
	if _, ok := espTargetSpecs[chip]; !ok {
		return nil, fmt.Errorf("espserial: unsupported chip %q", chip)
	}
	port, err := espSerialPort(req)
	if err != nil {
		return nil, fmt.Errorf("espserial: %w", err)
	}

	workDir := req.WorkDir
	if workDir == "" {
		workDir = filepath.Dir(req.Image.Path)
	}
	appPath := filepath.Join(workDir, "app.bin")

	baudArg := fmt.Sprintf("%d", espFastBaud)
	if isEspressifUSBPort(port) {
		baudArg = fmt.Sprintf("%d (USB-Serial/JTAG)", espDefaultBaud)
	}

	if req.WriteBootloader {
		bootOff, _, bErr := elfimg.ESPBootloader(chip, opts)
		if bErr != nil {
			return nil, bErr
		}
		bootPath := filepath.Join(workDir, "bootloader.bin")
		partPath := filepath.Join(workDir, "partitions.bin")
		parts := elfimg.DefaultESPPartitions(espDefaultFlashSize)
		appPart, _ := elfimg.ESPBootApp(parts)
		steps := []CommandStep{
			{
				Binary: "espserial",
				Args: []string{
					"--chip", chip, "--port", port, "--baud", baudArg,
					"write-deflated",
					hex(bootOff), bootPath,
					hex(elfimg.ESPPartitionTableOffset), partPath,
					hex(appPart.Offset), appPath,
				},
			},
		}
		return &Plan{
			Driver:     d.Name(),
			TargetDesc: fmt.Sprintf("%s on %s", chip, port),
			StagedFiles: []StagedFile{
				{Path: bootPath, Description: "ESP second-stage bootloader"},
				{Path: partPath, Description: "ESP default single-app partition table"},
				{Path: appPath, Description: "ESP app image converted from " + filepath.Base(req.Image.Path)},
			},
			Steps: steps,
		}, nil
	}

	return &Plan{
		Driver:     d.Name(),
		TargetDesc: fmt.Sprintf("%s on %s", chip, port),
		StagedFiles: []StagedFile{
			{Path: appPath, Description: "ESP app image converted from " + filepath.Base(req.Image.Path)},
		},
		Steps: []CommandStep{
			{
				Binary: "espserial",
				Args:   []string{"--chip", chip, "--port", port, "--baud", baudArg, "read-partitions", hex(elfimg.ESPPartitionTableOffset)},
			},
			{
				Binary: "espserial",
				Args:   []string{"--chip", chip, "--port", port, "write-deflated", "<app partition offset>", appPath},
			},
			{
				Binary: "espserial",
				Args:   []string{"--chip", chip, "--port", port, "write-deflated", "<otadata offset>", "<otadata selecting ota_0>"},
			},
		},
	}, nil
}

func (d *espserialDriver) Execute(ctx context.Context, req *Request, plan *Plan) error {
	chip := d.resolveChip(req)
	spec := espTargetSpecs[chip]
	opts, err := espImageOptions(chip)
	if err != nil {
		return err
	}
	portPath, err := espSerialPort(req)
	if err != nil {
		return err
	}

	if isAppUSBCDCPort(portPath) {
		// The port belongs to the running firmware's own USB stack (an
		// Arduino sketch on the S3's USB-OTG), which has no DTR/RTS
		// reset circuit: ask it to reboot into the ROM loader.
		if req.Stdout != nil {
			fmt.Fprintf(req.Stdout, "Triggering 1200-bps ROM loader reset on %s...\n", portPath)
		}
		if p, ok := touchIntoESPROMLoader(ctx, portPath, chip); ok {
			portPath = p
		}
	}

	usbJTAG := isEspressifUSBPort(portPath)
	port, err := openESPPort(portPath, espDefaultBaud, usbJTAG)
	if err != nil {
		return fmt.Errorf("espserial: opening %s: %w", portPath, err)
	}
	defer func() {
		if port != nil {
			_ = port.Close()
		}
	}()

	session := &espROMSession{
		port:     port,
		portPath: portPath,
		spec:     spec,
	}
	if err := session.connect(ctx); err != nil {
		return fmt.Errorf("espserial: connecting to %s on %s: %w", spec.name, portPath, err)
	}
	// Keep session.port in sync with defer Close if USB-Serial/JTAG re-opened on reset.
	port = session.port

	if !session.port.IsUSBSerialJTAG() {
		if err := session.changeBaud(ctx, espFastBaud); err != nil {
			// Fall back to 115200 if the bridge rejects 460800.
			_ = session.port.SetBaud(espDefaultBaud)
		}
	}

	flashSize, err := session.initFlash(ctx)
	if err != nil {
		return fmt.Errorf("espserial: initializing SPI flash: %w", err)
	}
	opts.FlashSize = elfimg.ESPFlashSizeCode(flashSize)

	appImg, err := elfimg.EncodeESPImage(req.Image.Path, opts)
	if err != nil {
		return err
	}

	if req.EraseMode == EraseChip {
		return errors.New("espserial: full chip erase requires --write-bootloader or esptool; use --erase sector (default)")
	}

	type flashRegion struct {
		label  string
		offset uint32
		data   []byte
	}
	var regions []flashRegion

	if req.WriteBootloader {
		bootOff, bootImg, bErr := elfimg.ESPBootloader(chip, opts)
		if bErr != nil {
			return bErr
		}
		parts := elfimg.DefaultESPPartitions(flashSize)
		appPart, _ := elfimg.ESPBootApp(parts)
		if uint32(len(appImg)) > appPart.Size {
			return fmt.Errorf("espserial: app (%d bytes) exceeds partition %q (%d bytes)", len(appImg), appPart.Label, appPart.Size)
		}
		partImg, pErr := elfimg.EncodeESPPartitionTable(parts)
		if pErr != nil {
			return pErr
		}
		if len(plan.StagedFiles) >= 3 {
			_ = os.WriteFile(plan.StagedFiles[0].Path, bootImg, 0o644)
			_ = os.WriteFile(plan.StagedFiles[1].Path, partImg, 0o644)
			_ = os.WriteFile(plan.StagedFiles[2].Path, appImg, 0o644)
		}
		regions = []flashRegion{
			{label: "bootloader", offset: bootOff, data: bootImg},
			{label: "partition-table", offset: elfimg.ESPPartitionTableOffset, data: partImg},
			{label: appPart.Label, offset: appPart.Offset, data: appImg},
		}
	} else {
		if len(plan.StagedFiles) >= 1 {
			_ = os.WriteFile(plan.StagedFiles[0].Path, appImg, 0o644)
		}
		partRaw, rErr := session.readPartitionTable(ctx)
		if rErr != nil {
			return fmt.Errorf("espserial: reading partition table: %w", rErr)
		}
		parts, pErr := elfimg.ParseESPPartitionTable(partRaw)
		if pErr != nil {
			return fmt.Errorf("espserial: %w (pass --write-bootloader to initialize a blank chip)", pErr)
		}
		appPart, selectOTA, ok := elfimg.ESPAppTarget(parts)
		if !ok {
			return errors.New("espserial: partition table has no factory or ota_0 app partition")
		}
		if uint32(len(appImg)) > appPart.Size {
			return fmt.Errorf("espserial: app (%d bytes) exceeds partition %q (%d bytes)", len(appImg), appPart.Label, appPart.Size)
		}
		regions = []flashRegion{
			{label: appPart.Label, offset: appPart.Offset, data: appImg},
		}
		if ota, hasOTA := elfimg.ESPOTAData(parts); hasOTA {
			if selectOTA {
				// Point otadata at ota_0 after the app is written, so an
				// interrupted flash leaves the previous selection.
				regions = append(regions, flashRegion{label: "otadata", offset: ota.Offset, data: elfimg.ESPOTADataSelectingOTA0(ota.Size)})
			} else if err := session.eraseRegion(ctx, ota.Offset, ota.Size); err != nil {
				return fmt.Errorf("espserial: erasing otadata at %#x: %w", ota.Offset, err)
			}
		}
	}

	for _, reg := range regions {
		if req.Stdout != nil {
			fmt.Fprintf(req.Stdout, "Writing %d bytes to %s at %#x\n", len(reg.data), reg.label, reg.offset)
		}
		if err := session.writeRegion(ctx, reg.offset, reg.data); err != nil {
			return fmt.Errorf("espserial: writing %s at %#x: %w", reg.label, reg.offset, err)
		}
		if req.Verify {
			if err := session.verifyMD5(ctx, reg.offset, reg.data); err != nil {
				return fmt.Errorf("espserial: verifying %s at %#x: %w", reg.label, reg.offset, err)
			}
		}
	}

	if req.Reset {
		if spec.forceDownloadReg != 0 {
			// Clear FORCE_DOWNLOAD_BOOT, or the reset lands in the
			// loader again.
			if err := session.writeReg(ctx, spec.forceDownloadReg, 0, 1, 0); err != nil {
				return fmt.Errorf("espserial: clearing the forced download flag: %w", err)
			}
		}
		if spec.rtcWdtProtectReg != 0 && isESPUSBOTGLoaderPort(portPath) {
			if err := session.watchdogReset(ctx); err != nil {
				return fmt.Errorf("espserial: watchdog reset on %s: %w", portPath, err)
			}
		} else if err := session.hardReset(); err != nil {
			return fmt.Errorf("espserial: resetting target: %w", err)
		}
	}
	return nil
}

// discoverESPSerialPort selects the highest-priority connected ESP32 USB serial
// port across all supported Espressif variants.
func discoverESPSerialPort() string {
	return discoverESPSerialPortForTarget("", "")
}

// discoverESPSerialPortForTarget selects the highest-priority connected USB
// serial port compatible with chip (e.g. "esp32s2", "esp32s3", "esp32c3",
// "esp32c6"), preferring exact board USB VID:PID matches, Espressif native USB
// Serial/JTAG or USB-OTG ports (303a), and UART bridges (CP210x 10c4,
// CH34x/CH9102 1a86, FTDI 0403, Prolific 067b), while strictly excluding ports
// belonging to non-ESP native-USB MCU families or debug probes.
func discoverESPSerialPortForTarget(chip, wantUSBVidPid string) string {
	return matchESPSerialPort(listSerialPorts(), chip, wantUSBVidPid)
}

func isESPChipCompatibleUSB(chip, vid, pid string) bool {
	chip = strings.ToLower(strings.TrimSpace(chip))
	if vid != "303a" {
		return true
	}
	switch chip {
	case "esp32":
		// The original ESP32 has no native USB peripheral; it always uses an
		// external USB-to-UART bridge rather than Espressif USB VID 303a.
		return false
	case "esp32s2":
		// ESP32-S2 has USB-OTG (ROM 303a:0002 or app CDC) and NO hardware
		// USB-Serial/JTAG controller (303a:1001).
		return pid != "1001"
	case "esp32c3", "esp32c6":
		// ESP32-C3 and ESP32-C6 have USB-Serial/JTAG (303a:1001) and NO USB-OTG
		// ROM loader (303a:0002).
		return pid == "" || pid == "1001"
	default:
		return true
	}
}

func matchESPSerialPort(ports []serialPortInfo, chip, wantUSBVidPid string) string {
	if len(ports) == 0 {
		return ""
	}
	wantVID, wantPID := splitVIDPID(wantUSBVidPid)
	anyUSB := false
	for _, p := range ports {
		if p.IsUSB || p.VID != "" {
			anyUSB = true
			break
		}
	}

	best := ""
	bestScore := 0
	for _, p := range ports {
		s := espPortScore(p, chip, wantVID, wantPID, anyUSB)
		if s > bestScore {
			bestScore = s
			best = p.Name
		}
	}
	return best
}

func espPortScore(p serialPortInfo, chip, wantVID, wantPID string, anyUSB bool) int {
	if !p.IsUSB && p.VID == "" {
		if anyUSB {
			return -1
		}
		if strings.Contains(p.Name, "usbserial") || strings.Contains(p.Name, "SLAB") ||
			strings.Contains(p.Name, "wchusbserial") || strings.HasPrefix(p.Name, "/dev/ttyUSB") {
			return 20
		}
		if strings.Contains(p.Name, "usbmodem") || strings.HasPrefix(p.Name, "/dev/ttyACM") {
			return 15
		}
		return -1
	}

	fam := classifyUSBPortFamily(p.VID, p.PID)
	switch fam {
	case portFamilyESP:
		if !isESPChipCompatibleUSB(chip, p.VID, p.PID) {
			return -1
		}
		if exact, sameVID := isMatchingBoardUSBPort(p.VID, p.PID, wantVID, wantPID); exact {
			return 130
		} else if sameVID && p.VID != "303a" {
			return 115
		}
		if p.VID == "303a" && isESPROMLoaderUSB(p.PID) {
			return 120
		}
		return 105
	case portFamilyUARTBridge:
		return 80
	case portFamilyUnknown:
		return 10
	default:
		// Positively identified as Teensy, RP2040/RP2350, SAMD, nRF52, STM32,
		// or a hardware debug probe VCP (J-Link, ST-LINK, DAPLink, EDBG).
		return -1
	}
}

func isEspressifUSBPort(portPath string) bool {
	return usbVendorID(portPath) == "303a"
}

// isESPROMLoaderUSB reports whether an Espressif (303a) USB product ID is
// one the chip's ROM presents: the USB Serial/JTAG controller of the C3, C6
// and S3 (1001), which is there whatever runs, or the ESP32-S2's ROM USB-OTG
// CDC loader (0002), which appears only in download mode.
func isESPROMLoaderUSB(product string) bool {
	return product == "1001" || product == "0002"
}

func isESPUSBOTGLoaderPort(portPath string) bool {
	return usbVendorID(portPath) == "303a" && usbProductID(portPath) == "0002"
}

// isAppUSBCDCPort reports whether portPath is a USB CDC port of firmware
// running on the chip, rather than a UART bridge or a ROM loader port:
// Arduino's ESP32 boards (vendor 2341, e.g. Nano ESP32 2341:0070), Adafruit/Seeed
// ESP32 boards, and Espressif's USB-OTG CDC (303a, any product but the ROM's).
func isAppUSBCDCPort(portPath string) bool {
	vid, pid := platformUSBPortVIDPID(portPath)
	if classifyUSBPortFamily(vid, pid) != portFamilyESP {
		return false
	}
	if vid == "303a" {
		return !isESPROMLoaderUSB(pid)
	}
	return true
}

// touchIntoESPROMLoader asks the firmware behind portPath to reboot into the
// ROM loader with the Arduino 1200-bps touch (DTR dropped at 1200 baud),
// then waits for the chip's ROM loader port (USB Serial/JTAG, or the
// ESP32-S2's USB-OTG CDC) to appear and returns it.
func touchIntoESPROMLoader(ctx context.Context, portPath, chip string) (string, bool) {
	before := map[string]bool{}
	for _, p := range listSerialPorts() {
		before[normalizeSerialPortPath(p.Name)] = true
	}
	_ = touchSerial1200bps(portPath)
	deadline := time.Now().Add(8 * time.Second)
	for time.Now().Before(deadline) && ctx.Err() == nil {
		time.Sleep(250 * time.Millisecond)
		var fallback string
		for _, p := range listSerialPorts() {
			if p.VID != "303a" || !isESPROMLoaderUSB(p.PID) || !isESPChipCompatibleUSB(chip, p.VID, p.PID) {
				continue
			}
			if !before[normalizeSerialPortPath(p.Name)] {
				time.Sleep(300 * time.Millisecond)
				return p.Name, true
			}
			if fallback == "" {
				fallback = p.Name
			}
		}
		if fallback != "" {
			time.Sleep(300 * time.Millisecond)
			return fallback, true
		}
	}
	return "", false
}

func usbVendorID(portPath string) string {
	vid, _ := platformUSBPortVIDPID(portPath)
	return vid
}

func usbProductID(portPath string) string {
	_, pid := platformUSBPortVIDPID(portPath)
	return pid
}

type espROMSession struct {
	port     espPort
	portPath string
	spec     espTargetSpec
	rxBuf    []byte
}

func espChecksum(data []byte) uint32 {
	c := byte(0xEF)
	for _, b := range data {
		c ^= b
	}
	return uint32(c)
}

func slipEncode(pkt []byte) []byte {
	out := make([]byte, 0, len(pkt)+16)
	out = append(out, espSLIPDelimiter)
	for _, b := range pkt {
		switch b {
		case espSLIPDelimiter:
			out = append(out, espSLIPEscape, espSLIPEscEnd)
		case espSLIPEscape:
			out = append(out, espSLIPEscape, espSLIPEscEsc)
		default:
			out = append(out, b)
		}
	}
	out = append(out, espSLIPDelimiter)
	return out
}

func buildESPRequest(cmd byte, payload []byte, data []byte, checksum uint32) []byte {
	totalPayload := len(payload) + len(data)
	pkt := make([]byte, 8+totalPayload)
	pkt[0] = espDirRequest
	pkt[1] = cmd
	binary.LittleEndian.PutUint16(pkt[2:4], uint16(totalPayload))
	binary.LittleEndian.PutUint32(pkt[4:8], checksum)
	copy(pkt[8:], payload)
	copy(pkt[8+len(payload):], data)
	return slipEncode(pkt)
}

func (s *espROMSession) writeAll(ctx context.Context, raw []byte) error {
	for len(raw) > 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := s.port.Write(raw)
		if err != nil {
			return err
		}
		raw = raw[n:]
	}
	return nil
}

func (s *espROMSession) nextByte(ctx context.Context, deadline time.Time) (byte, error) {
	var scratch [256]byte
	for len(s.rxBuf) == 0 {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if time.Now().After(deadline) {
			return 0, os.ErrDeadlineExceeded
		}
		n, err := s.port.Read(scratch[:])
		if err != nil {
			return 0, err
		}
		if n > 0 {
			s.rxBuf = append(s.rxBuf, scratch[:n]...)
		}
	}
	b := s.rxBuf[0]
	s.rxBuf = s.rxBuf[1:]
	return b, nil
}

func (s *espROMSession) readSLIPPacket(ctx context.Context, deadline time.Time) ([]byte, error) {
	// Wait for opening 0xC0 delimiter, ignoring any boot ROM text beforehand.
	for {
		b, err := s.nextByte(ctx, deadline)
		if err != nil {
			return nil, err
		}
		if b == espSLIPDelimiter {
			break
		}
	}

	var pkt []byte
	for {
		b, err := s.nextByte(ctx, deadline)
		if err != nil {
			return nil, err
		}
		switch b {
		case espSLIPDelimiter:
			if len(pkt) == 0 {
				// Consecutive 0xC0 delimiters between frames: stay in frame.
				continue
			}
			return pkt, nil
		case espSLIPEscape:
			esc, err := s.nextByte(ctx, deadline)
			if err != nil {
				return nil, err
			}
			switch esc {
			case espSLIPEscEnd:
				pkt = append(pkt, espSLIPDelimiter)
			case espSLIPEscEsc:
				pkt = append(pkt, espSLIPEscape)
			default:
				return nil, fmt.Errorf("invalid SLIP escape 0x%02x", esc)
			}
		default:
			pkt = append(pkt, b)
		}
	}
}

type espWriteError struct {
	err error
}

func (e *espWriteError) Error() string { return e.err.Error() }
func (e *espWriteError) Unwrap() error { return e.err }

func (s *espROMSession) sendCommand(
	ctx context.Context,
	cmd byte,
	payload []byte,
	data []byte,
	checksum uint32,
	respDataLen int,
	timeout time.Duration,
) (uint32, []byte, error) {
	frame := buildESPRequest(cmd, payload, data, checksum)
	if err := s.writeAll(ctx, frame); err != nil {
		return 0, nil, &espWriteError{err: err}
	}

	deadline := time.Now().Add(timeout)
	minLen := 8 + respDataLen + 2
	for {
		pkt, err := s.readSLIPPacket(ctx, deadline)
		if err != nil {
			return 0, nil, err
		}
		if len(pkt) < minLen || pkt[0] != espDirResponse || pkt[1] != cmd {
			continue
		}
		val := binary.LittleEndian.Uint32(pkt[4:8])
		respData := pkt[8 : 8+respDataLen]
		status := pkt[8+respDataLen:]
		if status[0] != 0 {
			return 0, nil, fmt.Errorf("ROM command 0x%02x failed (error code 0x%02x)", cmd, status[1])
		}
		return val, respData, nil
	}
}

// reopenUSBSerialJTAG closes a stale USB-Serial/JTAG handle after chip reset
// causes USB CDC re-enumeration, waits for the device node (or a reassigned
// 303a:1001 port) to reappear, and opens a fresh handle in idle (0,0) state.
func (s *espROMSession) reopenUSBSerialJTAG() error {
	if s.portPath == "" {
		return errors.New("no serial port path to reopen")
	}
	_ = s.port.Close()
	deadline := time.Now().Add(2500 * time.Millisecond)
	for {
		cand := s.portPath
		if _, err := os.Stat(cand); err != nil {
			for _, p := range listSerialPorts() {
				if p.VID == "303a" && p.PID == "1001" {
					cand = p.Name
					break
				}
			}
		}
		if reopened, err := openESPPort(cand, espDefaultBaud, true); err == nil {
			_ = reopened.SetDTRRTS(false, false)
			s.port = reopened
			s.portPath = cand
			s.rxBuf = s.rxBuf[:0]
			return nil
		}
		if time.Now().After(deadline) {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	return fmt.Errorf("failed to reopen %s after USB-Serial/JTAG reset", s.portPath)
}

func (s *espROMSession) enterBootloader() error {
	if s.port.IsUSBSerialJTAG() {
		// Native USB Serial/JTAG internal reset state machine (per Espressif TRM
		// & esptool USBJTAGSerialReset):
		//   1. (DTR=0, RTS=0): clear / idle
		//   2. (DTR=1, RTS=0): latch internal GPIO0/IO9 download override low
		//   3. (DTR=1, RTS=1) -> (DTR=0, RTS=1): pulse USB_UART_CHIP_RESET without
		//      passing through (0, 0), which would clear the download-mode latch
		//   4. (DTR=0, RTS=0): release chip out of reset into ROM download mode
		_ = s.port.SetDTRRTS(false, false)
		time.Sleep(100 * time.Millisecond)
		if err := s.port.SetDTRRTS(true, false); err != nil {
			if reopenErr := s.reopenUSBSerialJTAG(); reopenErr != nil {
				return err
			}
			_ = s.port.SetDTRRTS(false, false)
			time.Sleep(100 * time.Millisecond)
			if err := s.port.SetDTRRTS(true, false); err != nil {
				return err
			}
		}
		time.Sleep(100 * time.Millisecond)
		resetErr := s.port.SetDTRRTS(false, true)
		time.Sleep(100 * time.Millisecond)
		releaseErr := s.port.SetDTRRTS(false, false)
		time.Sleep(150 * time.Millisecond)
		if resetErr != nil || releaseErr != nil || s.port.FlushInput() != nil {
			if err := s.reopenUSBSerialJTAG(); err != nil {
				if resetErr != nil {
					return resetErr
				}
				return err
			}
		}
	} else {
		// Classic dual-transistor UART bridge auto-reset circuit:
		// DTR=0,RTS=1 holds EN=0; DTR=1,RTS=0 releases EN=1 while holding IO9=0.
		_ = s.port.SetDTRRTS(false, false)
		if err := s.port.SetDTRRTS(false, true); err != nil {
			return err
		}
		time.Sleep(100 * time.Millisecond)
		if err := s.port.SetDTRRTS(true, false); err != nil {
			return err
		}
		time.Sleep(50 * time.Millisecond)
		if err := s.port.SetDTRRTS(false, false); err != nil {
			return err
		}
		time.Sleep(50 * time.Millisecond)
	}
	s.rxBuf = s.rxBuf[:0]
	return s.port.FlushInput()
}

func (s *espROMSession) hardReset() error {
	// Ensure RTS starts low so (DTR=0, RTS=1) produces a clean rising edge for
	// the USB-Serial/JTAG chip-reset detector.
	_ = s.port.SetDTRRTS(false, false)
	time.Sleep(50 * time.Millisecond)
	if err := s.port.SetDTRRTS(false, true); err != nil {
		return err
	}
	if s.port.IsUSBSerialJTAG() {
		// A native USB port needs longer to act on the line state (as esptool
		// waits). Ignore errors on the release write in case the newly booted
		// firmware detached or re-initialized the USB PHY during reset.
		time.Sleep(200 * time.Millisecond)
		_ = s.port.SetDTRRTS(false, false)
		time.Sleep(200 * time.Millisecond)
		return nil
	}
	time.Sleep(100 * time.Millisecond)
	return s.port.SetDTRRTS(false, false)
}

func (s *espROMSession) watchdogReset(ctx context.Context) error {
	const (
		rtcWdtWKey    uint32 = 0x50D83AA1
		rtcWdtEnable  uint32 = (1 << 31) | (5 << 28) | (1 << 8) | 2
		rtcWdtTimeout uint32 = 2000
	)
	if err := s.writeReg(ctx, s.spec.rtcWdtProtectReg, rtcWdtWKey, 0xFFFFFFFF, 0); err != nil {
		return err
	}
	if err := s.writeReg(ctx, s.spec.rtcWdtConfig1Reg, rtcWdtTimeout, 0xFFFFFFFF, 0); err != nil {
		return err
	}
	if err := s.writeReg(ctx, s.spec.rtcWdtConfig0Reg, rtcWdtEnable, 0xFFFFFFFF, 0); err != nil {
		return err
	}
	_ = s.writeReg(ctx, s.spec.rtcWdtProtectReg, 0, 0xFFFFFFFF, 0)
	time.Sleep(500 * time.Millisecond)
	return nil
}

func (s *espROMSession) syncOnce(ctx context.Context) error {
	var syncPayload [36]byte
	syncPayload[0] = 0x07
	syncPayload[1] = 0x07
	syncPayload[2] = 0x12
	syncPayload[3] = 0x20
	for i := 4; i < len(syncPayload); i++ {
		syncPayload[i] = 0x55
	}

	reopened := false
	for range 8 {
		_, _, err := s.sendCommand(ctx, espCmdSync, syncPayload[:], nil, 0, 0, 150*time.Millisecond)
		if err == nil {
			// Drain remaining sync replies emitted by the ROM loader.
			drainDeadline := time.Now().Add(80 * time.Millisecond)
			for {
				if _, dErr := s.readSLIPPacket(ctx, drainDeadline); dErr != nil {
					break
				}
			}
			s.rxBuf = s.rxBuf[:0]
			_ = s.port.FlushInput()
			return nil
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if !errors.Is(err, os.ErrDeadlineExceeded) {
			// A non-timeout error on USB-Serial/JTAG typically means the USB CDC
			// handle disconnected while the chip re-enumerated into ROM mode.
			if s.port.IsUSBSerialJTAG() && !reopened && s.portPath != "" {
				reopened = true
				if rErr := s.reopenUSBSerialJTAG(); rErr == nil {
					continue
				}
			}
		}
		var writeErr *espWriteError
		if errors.As(err, &writeErr) {
			// Bulk OUT writes timed out or failed: target is not draining RX,
			// so discard queued bytes and let connect() re-trigger bootloader reset.
			_ = s.port.FlushInput()
			break
		}
	}
	return errors.New("timed out waiting for ROM bootloader sync")
}

func (s *espROMSession) connect(ctx context.Context) error {
	var lastErr error
	for attempt := range 4 {
		if attempt > 0 {
			time.Sleep(100 * time.Millisecond)
		}
		if err := s.enterBootloader(); err != nil {
			lastErr = err
			continue
		}
		if err := s.syncOnce(ctx); err != nil {
			lastErr = err
			continue
		}
		if len(s.spec.magicValues) > 0 {
			magic, err := s.readReg(ctx, espChipMagicRegAddr)
			if err != nil {
				return err
			}
			matched := false
			for _, want := range s.spec.magicValues {
				if magic == want {
					matched = true
					break
				}
			}
			if !matched {
				return fmt.Errorf("unexpected chip magic %#08x (target is not %s)", magic, s.spec.name)
			}
		}
		return nil
	}
	return lastErr
}

func (s *espROMSession) readReg(ctx context.Context, addr uint32) (uint32, error) {
	var payload [4]byte
	binary.LittleEndian.PutUint32(payload[:], addr)
	val, _, err := s.sendCommand(ctx, espCmdReadReg, payload[:], nil, 0, 0, time.Second)
	return val, err
}

func (s *espROMSession) writeReg(ctx context.Context, addr, val, mask, delayUs uint32) error {
	var payload [16]byte
	binary.LittleEndian.PutUint32(payload[0:], addr)
	binary.LittleEndian.PutUint32(payload[4:], val)
	binary.LittleEndian.PutUint32(payload[8:], mask)
	binary.LittleEndian.PutUint32(payload[12:], delayUs)
	_, _, err := s.sendCommand(ctx, espCmdWriteReg, payload[:], nil, 0, 0, time.Second)
	return err
}

func (s *espROMSession) changeBaud(ctx context.Context, newBaud int) error {
	romBaud := uint32(newBaud)
	if s.spec.ck8mBaudWorkaround {
		// Match esptool's ESP32ROM.change_baud workaround for CK_8M drift.
		const (
			esp32RTCCaliCfg1 = 0x3FF5F06C
			esp32EfuseRdata4 = 0x3FF5A010
		)
		if caliReg, err := s.readReg(ctx, esp32RTCCaliCfg1); err == nil {
			if efuse4, err := s.readReg(ctx, esp32EfuseRdata4); err == nil {
				cali := uint64((caliReg >> 7) & 0x01FFFFFF)
				ck8m := uint64(efuse4 & 0xFF)
				romFreq := cali * 15625 * ck8m / 40
				if romFreq > 0 {
					validFreq := uint64(26_000_000)
					if romFreq > 33_000_000 {
						validFreq = 40_000_000
					}
					romBaud = uint32(uint64(newBaud) * romFreq / validFreq)
				}
			}
		}
	}
	var payload [8]byte
	binary.LittleEndian.PutUint32(payload[0:], romBaud)
	// Second word is 0 for ROM bootloader (oldBaud is only used by stub).
	if _, _, err := s.sendCommand(ctx, espCmdChangeBaudrate, payload[:], nil, 0, 0, time.Second); err != nil {
		return err
	}
	time.Sleep(25 * time.Millisecond)
	if err := s.port.SetBaud(newBaud); err != nil {
		return err
	}
	time.Sleep(25 * time.Millisecond)
	s.rxBuf = s.rxBuf[:0]
	return s.port.FlushInput()
}

func (s *espROMSession) readSPIConfigFromEfuse(ctx context.Context) (uint32, error) {
	if !s.spec.spiConfigEfuse || s.spec.efuseBase == 0 {
		return 0, nil
	}
	// ESP32-C3 / ESP32-S3 eFuse SPI pin configuration in RD_MAC_SPI_SYS_3/4 (words 18 & 19).
	w1, err := s.readReg(ctx, s.spec.efuseBase+0x44+(2*4))
	if err != nil {
		return 0, err
	}
	w2, err := s.readReg(ctx, s.spec.efuseBase+0x44+(3*4))
	if err != nil {
		return 0, err
	}
	pins := ((w1 >> 16) | ((w2 & 0xFFFFF) << 16)) & 0x3FFFFFFF
	if pins == 0 || pins == 0x3FFFFFFF {
		return 0, nil
	}
	return pins, nil
}

func (s *espROMSession) spiAttach(ctx context.Context) error {
	cfg, err := s.readSPIConfigFromEfuse(ctx)
	if err != nil {
		return err
	}
	var payload [8]byte
	binary.LittleEndian.PutUint32(payload[0:], cfg)
	_, _, err = s.sendCommand(ctx, espCmdSPIAttach, payload[:], nil, 0, 0, time.Second)
	return err
}

func (s *espROMSession) detectFlashSize(ctx context.Context) (uint32, error) {
	const (
		spiUsrCmd     = 1 << 31
		spiUsrMISO    = 1 << 28
		spiCSKeepMask = (1 << 6) | (1 << 7) // SPI_CS_SETUP | SPI_CS_HOLD
		spiCmdUsr     = 1 << 18
		cmdLenShift   = 28
	)
	base := s.spec.spiBase
	oldUsr, err := s.readReg(ctx, base+s.spec.spiUsrOff)
	if err != nil {
		return 0, err
	}
	oldUsr2, err := s.readReg(ctx, base+s.spec.spiUsr2Off)
	if err != nil {
		return 0, err
	}
	oldMOSIDLen, err := s.readReg(ctx, base+s.spec.spiMOSIDLenOff)
	if err != nil {
		return 0, err
	}
	oldMISODLen, err := s.readReg(ctx, base+s.spec.spiMISODLenOff)
	if err != nil {
		return 0, err
	}
	defer func() {
		_ = s.writeReg(ctx, base+s.spec.spiUsrOff, oldUsr, 0xFFFFFFFF, 0)
		_ = s.writeReg(ctx, base+s.spec.spiUsr2Off, oldUsr2, 0xFFFFFFFF, 0)
		_ = s.writeReg(ctx, base+s.spec.spiMOSIDLenOff, oldMOSIDLen, 0xFFFFFFFF, 0)
		_ = s.writeReg(ctx, base+s.spec.spiMISODLenOff, oldMISODLen, 0xFFFFFFFF, 0)
	}()

	if err := s.writeReg(ctx, base+s.spec.spiMOSIDLenOff, 0, 0xFFFFFFFF, 0); err != nil {
		return 0, err
	}
	if err := s.writeReg(ctx, base+s.spec.spiMISODLenOff, 24-1, 0xFFFFFFFF, 0); err != nil {
		return 0, err
	}
	if err := s.writeReg(ctx, base+s.spec.spiUsrOff, (oldUsr&spiCSKeepMask)|spiUsrCmd|spiUsrMISO, 0xFFFFFFFF, 0); err != nil {
		return 0, err
	}
	if err := s.writeReg(ctx, base+s.spec.spiUsr2Off, (7<<cmdLenShift)|espSPIReadIDCmd, 0xFFFFFFFF, 0); err != nil {
		return 0, err
	}
	if err := s.writeReg(ctx, base+s.spec.spiW0Off, 0, 0xFFFFFFFF, 0); err != nil {
		return 0, err
	}
	if err := s.writeReg(ctx, base, spiCmdUsr, 0xFFFFFFFF, 0); err != nil {
		return 0, err
	}

	for range 10 {
		cmdVal, rErr := s.readReg(ctx, base)
		if rErr != nil {
			return 0, rErr
		}
		if cmdVal&spiCmdUsr == 0 {
			jedec, wErr := s.readReg(ctx, base+s.spec.spiW0Off)
			if wErr != nil {
				return 0, wErr
			}
			capID := byte(jedec >> 16)
			switch capID {
			case 0x12, 0x32:
				return 256 << 10, nil
			case 0x13, 0x33:
				return 512 << 10, nil
			case 0x14, 0x34:
				return 1 << 20, nil
			case 0x15, 0x35:
				return 2 << 20, nil
			case 0x16, 0x36:
				return 4 << 20, nil
			case 0x17, 0x37:
				return 8 << 20, nil
			case 0x18, 0x38:
				return 16 << 20, nil
			case 0x19, 0x39:
				return 32 << 20, nil
			}
			return espDefaultFlashSize, nil
		}
	}
	return espDefaultFlashSize, nil
}

func (s *espROMSession) spiSetParams(ctx context.Context, totalSize uint32) error {
	var payload [24]byte
	binary.LittleEndian.PutUint32(payload[0:], 0)
	binary.LittleEndian.PutUint32(payload[4:], totalSize)
	binary.LittleEndian.PutUint32(payload[8:], 64*1024)
	binary.LittleEndian.PutUint32(payload[12:], 4*1024)
	binary.LittleEndian.PutUint32(payload[16:], 256)
	binary.LittleEndian.PutUint32(payload[20:], 0xFFFF)
	_, _, err := s.sendCommand(ctx, espCmdSPISetParams, payload[:], nil, 0, 0, time.Second)
	return err
}

func (s *espROMSession) initFlash(ctx context.Context) (uint32, error) {
	if err := s.spiAttach(ctx); err != nil {
		return 0, err
	}
	flashSize, err := s.detectFlashSize(ctx)
	if err != nil || flashSize == 0 {
		flashSize = espDefaultFlashSize
	}
	if err := s.spiSetParams(ctx, flashSize); err != nil {
		return 0, err
	}
	return flashSize, nil
}

func (s *espROMSession) readFlashROMBlock(ctx context.Context, alignedOffset uint32) ([]byte, error) {
	var payload [8]byte
	binary.LittleEndian.PutUint32(payload[0:], alignedOffset)
	binary.LittleEndian.PutUint32(payload[4:], espROMReadBlockSize)
	_, data, err := s.sendCommand(ctx, espCmdReadFlashROM, payload[:], nil, 0, espROMReadBlockSize, 2*time.Second)
	if err != nil {
		return nil, err
	}
	out := make([]byte, espROMReadBlockSize)
	copy(out, data)
	return out, nil
}

// readPartitionTable reads 64-byte blocks starting at 0x8000 until the MD5 or
// 0xFFFF terminator entry is reached (avoiding unnecessary reads of trailing
// 0xFF padding).
func (s *espROMSession) readPartitionTable(ctx context.Context) ([]byte, error) {
	out := make([]byte, 0, 256)
	for off := uint32(0); off < elfimg.ESPPartitionTableSize; off += espROMReadBlockSize {
		blk, err := s.readFlashROMBlock(ctx, elfimg.ESPPartitionTableOffset+off)
		if err != nil {
			return nil, err
		}
		out = append(out, blk...)
		// Check both 32-byte entries inside the 64-byte block for terminator magic.
		for entryOff := 0; entryOff+32 <= len(blk); entryOff += 32 {
			magic := binary.LittleEndian.Uint16(blk[entryOff:])
			if magic == 0xEBEB || magic == 0xFFFF {
				return out, nil
			}
		}
	}
	return out, nil
}

func eraseTimeout(size uint32) time.Duration {
	secs := max(int(size)/(128*1024)+3, 5)
	return time.Duration(secs) * time.Second
}

func (s *espROMSession) flashBeginPayload(eraseSize, numBlocks, blockSize, offset uint32) []byte {
	n := 16
	if s.spec.encryptBeginFlag {
		n = 20
	}
	payload := make([]byte, n)
	binary.LittleEndian.PutUint32(payload[0:], eraseSize)
	binary.LittleEndian.PutUint32(payload[4:], numBlocks)
	binary.LittleEndian.PutUint32(payload[8:], blockSize)
	binary.LittleEndian.PutUint32(payload[12:], offset)
	return payload
}

func (s *espROMSession) eraseRegion(ctx context.Context, offset, size uint32) error {
	if offset%espSectorSize != 0 || size%espSectorSize != 0 {
		return fmt.Errorf("erase region %#x+%#x is not 4 KB sector aligned", offset, size)
	}
	var numBlocks uint32
	if s.spec.uncompressedWrite {
		numBlocks = size / espROMFlashBlockSize
	}
	payload := s.flashBeginPayload(size, numBlocks, espROMFlashBlockSize, offset)
	_, _, err := s.sendCommand(ctx, espCmdFlashBegin, payload, nil, 0, 0, eraseTimeout(size))
	return err
}

func (s *espROMSession) writeRegion(ctx context.Context, offset uint32, raw []byte) error {
	if s.spec.uncompressedWrite {
		return s.writeUncompressed(ctx, offset, raw)
	}
	return s.writeDeflated(ctx, offset, raw)
}

func (s *espROMSession) writeUncompressed(ctx context.Context, offset uint32, raw []byte) error {
	if len(raw) == 0 {
		return nil
	}
	if offset%4 != 0 {
		return fmt.Errorf("flash offset %#x must be 4-byte aligned", offset)
	}

	size := uint32(len(raw))
	numBlocks := (size + espROMFlashBlockSize - 1) / espROMFlashBlockSize
	beginPayload := s.flashBeginPayload(size, numBlocks, espROMFlashBlockSize, offset)
	if _, _, err := s.sendCommand(ctx, espCmdFlashBegin, beginPayload, nil, 0, 0, eraseTimeout(size)); err != nil {
		return err
	}

	var block [espROMFlashBlockSize]byte
	for seq := uint32(0); seq < numBlocks; seq++ {
		start := int(seq) * espROMFlashBlockSize
		end := min(start+espROMFlashBlockSize, len(raw))
		n := copy(block[:], raw[start:end])
		for i := n; i < len(block); i++ {
			block[i] = 0xFF
		}

		var dataHdr [16]byte
		binary.LittleEndian.PutUint32(dataHdr[0:], espROMFlashBlockSize)
		binary.LittleEndian.PutUint32(dataHdr[4:], seq)

		var sendErr error
		for attempt := range 3 {
			if attempt > 0 {
				time.Sleep(25 * time.Millisecond)
			}
			_, _, sendErr = s.sendCommand(
				ctx,
				espCmdFlashData,
				dataHdr[:],
				block[:],
				espChecksum(block[:]),
				0,
				5*time.Second,
			)
			if sendErr == nil {
				break
			}
		}
		if sendErr != nil {
			return fmt.Errorf("flash block %d/%d: %w", seq+1, numBlocks, sendErr)
		}
	}
	return nil
}

func compressZlib(data []byte) ([]byte, error) {
	var buf bytes.Buffer
	zw, err := zlib.NewWriterLevel(&buf, zlib.BestCompression)
	if err != nil {
		return nil, err
	}
	if _, err := zw.Write(data); err != nil {
		_ = zw.Close()
		return nil, err
	}
	if err := zw.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func (s *espROMSession) writeDeflated(ctx context.Context, offset uint32, raw []byte) error {
	if len(raw) == 0 {
		return nil
	}
	if offset%4 != 0 {
		return fmt.Errorf("flash offset %#x must be 4-byte aligned", offset)
	}

	compressed, err := compressZlib(raw)
	if err != nil {
		return err
	}
	uncompressedSize := uint32(len(raw))
	numBlocks := (uint32(len(compressed)) + espROMFlashBlockSize - 1) / espROMFlashBlockSize

	writeSize := ((uncompressedSize + espROMFlashBlockSize - 1) / espROMFlashBlockSize) * espROMFlashBlockSize
	beginPayload := s.flashBeginPayload(writeSize, numBlocks, espROMFlashBlockSize, offset)
	if _, _, err := s.sendCommand(ctx, espCmdFlashDeflBegin, beginPayload, nil, 0, 0, eraseTimeout(uncompressedSize)); err != nil {
		return err
	}

	// Note: Do NOT send FLASH_DEFL_END afterwards in ROM mode; doing so exits
	// the ROM command loop and breaks subsequent commands (such as MD5 verify).
	for seq := uint32(0); seq < numBlocks; seq++ {
		start := int(seq) * espROMFlashBlockSize
		end := min(start+espROMFlashBlockSize, len(compressed))
		chunk := compressed[start:end]

		var dataHdr [16]byte
		binary.LittleEndian.PutUint32(dataHdr[0:], uint32(len(chunk)))
		binary.LittleEndian.PutUint32(dataHdr[4:], seq)
		// dataHdr[8:16] = 0

		var sendErr error
		for attempt := range 3 {
			if attempt > 0 {
				time.Sleep(25 * time.Millisecond)
			}
			_, _, sendErr = s.sendCommand(
				ctx,
				espCmdFlashDeflData,
				dataHdr[:],
				chunk,
				espChecksum(chunk),
				0,
				5*time.Second,
			)
			if sendErr == nil {
				break
			}
		}
		if sendErr != nil {
			return fmt.Errorf("deflate block %d/%d: %w", seq+1, numBlocks, sendErr)
		}
	}
	return nil
}

func (s *espROMSession) verifyMD5(ctx context.Context, offset uint32, raw []byte) error {
	var payload [16]byte
	binary.LittleEndian.PutUint32(payload[0:], offset)
	binary.LittleEndian.PutUint32(payload[4:], uint32(len(raw)))

	_, respData, err := s.sendCommand(ctx, espCmdSPIFlashMD5, payload[:], nil, 0, 32, 5*time.Second)
	if err != nil {
		return err
	}
	sum := md5.Sum(raw)
	wantHex := hexpkg.EncodeToString(sum[:])
	gotHex := strings.ToLower(string(respData))
	if gotHex != wantHex {
		return fmt.Errorf("MD5 mismatch: device reported %s, expected %s", gotHex, wantHex)
	}
	return nil
}
