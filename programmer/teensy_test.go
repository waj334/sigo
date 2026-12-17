package programmer

import (
	"bytes"
	"errors"
	"testing"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func TestHalfKayBlocks(t *testing.T) {
	model := teensyModel{name: "test", flashBase: 0x60000000, codeSize: 8 * 1024, blockSize: 1024}
	boot := bytes.Repeat([]byte{0xA5}, 100)
	app := []byte{1, 2, 3}
	blocks, err := halfKayBlocks(model, []elfimg.Segment{
		{Addr: 0x60000000 + 4*1024, Data: app}, // block 4
		{Addr: 0x60000000, Data: boot},         // block 0
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(blocks) != 2 || blocks[0].offset != 0 || blocks[1].offset != 4*1024 {
		t.Fatalf("blocks at %v, want offsets 0 and 4096 (blank blocks skipped)", offsets(blocks))
	}
	if !bytes.Equal(blocks[0].data[:100], boot) || blocks[0].data[100] != 0xFF {
		t.Fatal("block 0 should hold the boot data, padded with 0xFF")
	}
	if !bytes.Equal(blocks[1].data[:3], app) || len(blocks[1].data) != 1024 {
		t.Fatal("block 4 should hold the app data in a full block")
	}

	if _, err := halfKayBlocks(model, []elfimg.Segment{{Addr: 0x60000000 + 8*1024 - 1, Data: []byte{1, 2}}}); err == nil {
		t.Fatal("a segment past codeSize must be rejected")
	}
	if _, err := halfKayBlocks(model, []elfimg.Segment{{Addr: 0x20000000, Data: []byte{1}}}); err == nil {
		t.Fatal("a segment below the flash base must be rejected")
	}
}

func TestHalfKayFirstBlockAlwaysWritten(t *testing.T) {
	model := teensyModel{name: "test", flashBase: 0x60000000, codeSize: 4096, blockSize: 1024}
	blocks, err := halfKayBlocks(model, []elfimg.Segment{{Addr: 0x60000400, Data: []byte{7}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(blocks) != 2 || blocks[0].offset != 0 {
		t.Fatalf("blocks at %v; the blank first block must still be written to start the erase", offsets(blocks))
	}
}

func TestHalfKayReport(t *testing.T) {
	model := teensyModel{blockSize: 1024}
	r := halfKayReport(model, 0x123456, []byte{9})
	if len(r) != 1088 || r[0] != 0x56 || r[1] != 0x34 || r[2] != 0x12 || r[3] != 0 || r[64] != 9 {
		t.Fatalf("report header % x, data[0] %x, len %d", r[:4], r[64], len(r))
	}
	reboot := halfKayReport(model, halfKayRebootAddr, nil)
	if reboot[0] != 0xFF || reboot[1] != 0xFF || reboot[2] != 0xFF {
		t.Fatal("reboot report must start with 0xFFFFFF")
	}
}

func TestHalfKayHostDiscoveryHelpers(t *testing.T) {
	ports := []serialPortInfo{
		{Name: "COM3", IsUSB: false},
		{Name: "COM7", IsUSB: true, VID: "2e8a", PID: "000a"},
		{Name: "COM12", IsUSB: true, VID: "16c0", PID: "048b"},
		{Name: "COM9", IsUSB: true, VID: "2886", PID: "0045"},
	}
	if got := matchTeensySerialPort(ports); got != "COM12" {
		t.Fatalf("matchTeensySerialPort = %q, want COM12", got)
	}
	if got := matchNRFSerialDFUPort(ports); got != "COM9" {
		t.Fatalf("matchNRFSerialDFUPort = %q, want COM9", got)
	}
	rpOrdered := prioritizeSerialPortsForTarget(ports, &elfimg.TargetMetadata{CPU: "rp2040"})
	if len(rpOrdered) == 0 || rpOrdered[0] != "COM7" {
		t.Fatalf("prioritizeSerialPortsForTarget(rp2040) = %v, want COM7 first", rpOrdered)
	}
	for _, p := range rpOrdered {
		if p == "COM12" {
			t.Fatalf("prioritizeSerialPortsForTarget(rp2040) should exclude Teensy port COM12: %v", rpOrdered)
		}
	}
	nrfOrdered := prioritizeSerialPortsForTarget(ports, &elfimg.TargetMetadata{CPU: "nrf52840"})
	if len(nrfOrdered) == 0 || nrfOrdered[0] != "COM9" {
		t.Fatalf("prioritizeSerialPortsForTarget(nrf52840) = %v, want COM9 first", nrfOrdered)
	}

	if !isHalfKayDisconnectErr(errors.New("hid_write/GetOverlappedResult: (0x0000048F) The device is not connected.")) {
		t.Fatal("Windows ERROR_DEVICE_NOT_CONNECTED must be recognized as reboot disconnect")
	}
	if !isHalfKayDisconnectErr(errors.New("IOHIDDeviceSetReport failed: (0xE00002D9) device is not attached")) {
		t.Fatal("macOS kIOReturnNotAttached must be recognized as reboot disconnect")
	}
	if !isHalfKayDisconnectErr(errors.New("No such device")) {
		t.Fatal("Linux ENODEV must be recognized as reboot disconnect")
	}
	if isHalfKayDisconnectErr(errors.New("WriteFile: (0x0000001F) A device attached to the system is not functioning.")) {
		t.Fatal("Windows ERROR_GEN_FAILURE (USB STALL) must NOT be treated as disconnect")
	}
	if isHalfKayDisconnectErr(errors.New("Broken pipe")) {
		t.Fatal("Linux EPIPE (USB STALL) must NOT be treated as disconnect")
	}
}

func TestMultiBoardSerialPortSelection(t *testing.T) {
	allBoards := []serialPortInfo{
		{Name: "COM3", IsUSB: false},                           // Bluetooth virtual COM
		{Name: "COM4", IsUSB: true, VID: "10c4", PID: "ea60"},  // CP2102 UART bridge
		{Name: "COM5", IsUSB: true, VID: "2e8a", PID: "000a"},  // Waveshare RP2040
		{Name: "COM6", IsUSB: true, VID: "16c0", PID: "048b"},  // PJRC Teensy 4.1
		{Name: "COM7", IsUSB: true, VID: "2886", PID: "8045"},  // Seeed XIAO nRF52840
		{Name: "COM8", IsUSB: true, VID: "239a", PID: "800b"},  // Adafruit Feather M0 WiFi
		{Name: "COM9", IsUSB: true, VID: "303a", PID: "80c2"},  // Wemos S2 Mini (ESP32-S2 app CDC)
		{Name: "COM10", IsUSB: true, VID: "303a", PID: "1001"}, // ESP32-C3 USB-Serial/JTAG
		{Name: "COM11", IsUSB: true, VID: "2341", PID: "0266"}, // Arduino GIGA R1 WiFi (STM32H7)
		{Name: "COM12", IsUSB: true, VID: "2886", PID: "802f"}, // Seeed XIAO SAMD21
		{Name: "COM13", IsUSB: true, VID: "239a", PID: "80cb"}, // Adafruit QT Py M0
		{Name: "COM14", IsUSB: true, VID: "2341", PID: "0043"}, // Arduino Uno R3 (AVR)
		{Name: "COM15", IsUSB: true, VID: "1366", PID: "1020"}, // SEGGER J-Link VCOM
		{Name: "COM16", IsUSB: true, VID: "0483", PID: "374b"}, // ST-LINK/V2-1 VCP
	}

	// 1. Disambiguating multiple SAMD21 boards alongside RP2040, Teensy, nRF52, ESP32, and STM32.
	featherM0 := prioritizeSerialPortsForTarget(allBoards, &elfimg.TargetMetadata{
		CPU:   "atsamd21g18a",
		Flash: elfimg.FlashSpec{USBVidPid: "239a:800b"},
	})
	if len(featherM0) != 3 || featherM0[0] != "COM8" {
		t.Fatalf("Feather M0 candidates = %v, want [COM8 COM13 COM12]", featherM0)
	}

	qtpyM0 := prioritizeSerialPortsForTarget(allBoards, &elfimg.TargetMetadata{
		CPU:   "atsamd21g18a",
		Flash: elfimg.FlashSpec{USBVidPid: "239a:80cb"},
	})
	if len(qtpyM0) != 3 || qtpyM0[0] != "COM13" {
		t.Fatalf("QT Py M0 candidates = %v, want [COM13 COM8 COM12]", qtpyM0)
	}

	xiaoSAMD := prioritizeSerialPortsForTarget(allBoards, &elfimg.TargetMetadata{
		CPU:   "atsamd21g18a",
		Flash: elfimg.FlashSpec{USBVidPid: "2886:802f"},
	})
	if len(xiaoSAMD) != 3 || xiaoSAMD[0] != "COM12" {
		t.Fatalf("XIAO SAMD21 candidates = %v, want [COM12 COM8 COM13]", xiaoSAMD)
	}

	// Without board USBVidPid (e.g. standalone ELF), Feather M0 on COM8 is still chosen
	// ahead of lower-numbered RP2040 (COM5), Teensy (COM6), and XIAO nRF52840 (COM7).
	mixedFour := []serialPortInfo{
		{Name: "COM3", IsUSB: false},
		{Name: "COM5", IsUSB: true, VID: "2e8a", PID: "000a"},
		{Name: "COM6", IsUSB: true, VID: "16c0", PID: "048b"},
		{Name: "COM7", IsUSB: true, VID: "2886", PID: "8045"},
		{Name: "COM8", IsUSB: true, VID: "239a", PID: "800b"},
	}
	samdOnly := prioritizeSerialPortsForTarget(mixedFour, &elfimg.TargetMetadata{CPU: "atsamd21g18a"})
	if len(samdOnly) != 1 || samdOnly[0] != "COM8" {
		t.Fatalf("atsamd21g18a candidates = %v, want [COM8]", samdOnly)
	}

	// When no SAMD board is connected, never fall back to resetting RP2040, Teensy, or nRF52.
	noSAMD := prioritizeSerialPortsForTarget(mixedFour[:4], &elfimg.TargetMetadata{CPU: "atsamd21g18a"})
	if len(noSAMD) != 0 {
		t.Fatalf("atsamd21g18a without SAMD attached = %v, want empty", noSAMD)
	}

	// 2. RP2040, nRF52840, STM32 DFU, and Teensy each isolate their own family.
	rp := prioritizeSerialPortsForTarget(allBoards, &elfimg.TargetMetadata{CPU: "rp2040"})
	if len(rp) != 1 || rp[0] != "COM5" {
		t.Fatalf("rp2040 candidates = %v, want [COM5]", rp)
	}

	nrf := prioritizeSerialPortsForTarget(allBoards, &elfimg.TargetMetadata{CPU: "nrf52840"})
	if len(nrf) != 1 || nrf[0] != "COM7" {
		t.Fatalf("nrf52840 candidates = %v, want [COM7]", nrf)
	}

	stm32 := prioritizeSerialPortsForDFU(allBoards, &elfimg.TargetMetadata{CPU: "stm32h747xi"}, "2341:0366")
	if len(stm32) != 1 || stm32[0] != "COM11" {
		t.Fatalf("stm32h747xi DFU candidates = %v, want [COM11]", stm32)
	}

	if got := matchTeensySerialPort(allBoards); got != "COM6" {
		t.Fatalf("matchTeensySerialPort = %q, want COM6", got)
	}

	// 3. ESP32 variant disambiguation & exclusion of non-ESP boards.
	if got := matchESPSerialPort(allBoards, "esp32s2", "303a:80c2"); got != "COM9" {
		t.Fatalf("matchESPSerialPort(esp32s2) = %q, want COM9", got)
	}
	if got := matchESPSerialPort(allBoards, "esp32c3", ""); got != "COM10" {
		t.Fatalf("matchESPSerialPort(esp32c3) = %q, want COM10", got)
	}
	nonESPOnly := []serialPortInfo{
		{Name: "COM3", IsUSB: false},
		{Name: "COM5", IsUSB: true, VID: "2e8a", PID: "000a"},
		{Name: "COM6", IsUSB: true, VID: "16c0", PID: "048b"},
		{Name: "COM8", IsUSB: true, VID: "239a", PID: "800b"},
		{Name: "COM15", IsUSB: true, VID: "1366", PID: "1020"},
		{Name: "COM16", IsUSB: true, VID: "0483", PID: "374b"},
	}
	if got := matchESPSerialPort(nonESPOnly, "esp32s3", ""); got != "" {
		t.Fatalf("matchESPSerialPort(non-ESP boards only) = %q, want empty", got)
	}

	// 4. Bootloader PID classification must never cross-contaminate SAM-BA vs nRF52 DFU vs Uno R3.
	if !isKnownSAMBABootloaderPort("239a", "0015") || !isKnownSAMBABootloaderPort("2886", "002f") {
		t.Fatal("Feather M0 (239a:0015) and XIAO SAMD21 (2886:002f) must be recognized as SAM-BA bootloaders")
	}
	if isKnownSAMBABootloaderPort("2886", "0045") || isKnownSAMBABootloaderPort("239a", "0029") || isKnownSAMBABootloaderPort("2341", "0043") {
		t.Fatal("XIAO nRF52 DFU (2886:0045), Feather nRF52 DFU (239a:0029), and Uno R3 (2341:0043) must NOT be classified as SAM-BA")
	}
	if isKnownNRFSerialDFUPort("239a", "0015") || isKnownNRFSerialDFUPort("2886", "002f") {
		t.Fatal("Feather M0 SAM-BA (239a:0015) and XIAO SAMD21 SAM-BA (2886:002f) must NOT be classified as nRF52 Serial DFU")
	}
	if !isKnownNRFSerialDFUPort("2886", "0045") || !isKnownNRFSerialDFUPort("239a", "0029") {
		t.Fatal("XIAO nRF52 (2886:0045) and Feather nRF52 (239a:0029) must be recognized as nRF52 Serial DFU")
	}

	// 5. Post-1200-bps SAM-BA re-enumeration (COM8 239a:800b -> COM17 239a:0015) ignores other boards.
	before := map[string]serialPortInfo{}
	for _, p := range mixedFour {
		before[normalizeSerialPortPath(p.Name)] = p
	}
	// Even if an nRF52 DFU bootloader (2886:0045) was already present on COM7, only the newly
	// enumerated Feather M0 SAM-BA bootloader (COM17 239a:0015) is selected.
	before[normalizeSerialPortPath("COM7")] = serialPortInfo{Name: "COM7", IsUSB: true, VID: "2886", PID: "0045"}
	after := []serialPortInfo{
		{Name: "COM3", IsUSB: false},
		{Name: "COM5", IsUSB: true, VID: "2e8a", PID: "000a"},
		{Name: "COM6", IsUSB: true, VID: "16c0", PID: "048b"},
		{Name: "COM7", IsUSB: true, VID: "2886", PID: "0045"},
		{Name: "COM17", IsUSB: true, VID: "239a", PID: "0015"},
	}
	if got := selectReenumeratedSAMBAPort(before, after, "COM8", normalizeSerialPortPath("COM8"), "239a", true, false); got != "COM17" {
		t.Fatalf("selectReenumeratedSAMBAPort = %q, want COM17", got)
	}

	// 6. Multi-volume UF2 mount selection matches INFO_UF2.TXT against target family.
	mounts := []string{`D:\`, `E:\`}
	infoByMount := map[string]string{
		`D:\`: "UF2 Bootloader 0.6.1 lib/nrfx\nModel: Seeed XIAO nRF52840\nBoard-ID: Seeed_XIAO_nRF52840_Sense\n",
		`E:\`: "UF2 Bootloader v3.0\nModel: Raspberry Pi RP2\nBoard-ID: RPI-RP2\n",
	}
	readInfo := func(m string) string { return infoByMount[m] }
	if got := selectUF2MountForTarget(mounts, readInfo, &elfimg.TargetMetadata{CPU: "rp2040"}); got != `E:\` {
		t.Fatalf("selectUF2MountForTarget(rp2040) = %q, want E:\\", got)
	}
	if got := selectUF2MountForTarget(mounts, readInfo, &elfimg.TargetMetadata{CPU: "nrf52840"}); got != `D:\` {
		t.Fatalf("selectUF2MountForTarget(nrf52840) = %q, want D:\\", got)
	}
	if got := selectUF2MountForTarget(mounts, readInfo, &elfimg.TargetMetadata{CPU: "atsamd21g18a"}); got != "" {
		t.Fatalf("selectUF2MountForTarget(atsamd21g18a) = %q, want empty when only RP2040+nRF52 UF2 drives exist", got)
	}
}

func offsets(blocks []halfKayBlock) []int {
	var o []int
	for _, b := range blocks {
		o = append(o, b.offset)
	}
	return o
}
