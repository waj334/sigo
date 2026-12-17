package programmer

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func withMockHardwareEnumeration(
	t *testing.T,
	ports []serialPortInfo,
	mounts []string,
	uf2Info map[string]string,
) {
	t.Helper()
	origPorts := enumerateSerialPortsFn
	origMounts := enumerateUF2MountsFn
	origReadInfo := readUF2InfoFn
	origJLink := enumerateJLinkProbesFn

	enumerateSerialPortsFn = func() []serialPortInfo { return ports }
	enumerateUF2MountsFn = func() []string { return mounts }
	readUF2InfoFn = func(dir string) string { return uf2Info[dir] }
	enumerateJLinkProbesFn = func(context.Context, map[string]string) []CandidateDevice { return nil }

	t.Cleanup(func() {
		enumerateSerialPortsFn = origPorts
		enumerateUF2MountsFn = origMounts
		readUF2InfoFn = origReadInfo
		enumerateJLinkProbesFn = origJLink
	})
}

func TestResolveTargetDeviceDisambiguation(t *testing.T) {
	benchPorts := []serialPortInfo{
		{Name: "COM3", IsUSB: false}, // Bluetooth (ignored)
		{Name: "COM5", IsUSB: true, VID: "2e8a", PID: "000a", SerialNumber: "E6614103E74A282E", Product: "USB Serial Device (COM5)"},
		{Name: "COM6", IsUSB: true, VID: "16c0", PID: "048b", SerialNumber: "15482910", Product: "USB Serial Device (COM6)"},
		{Name: "COM7", IsUSB: true, VID: "16c0", PID: "048b", SerialNumber: "15482910", Product: "USB Serial Device (COM7)"}, // Same Teensy Dual Serial
		{Name: "COM8", IsUSB: true, VID: "239a", PID: "800b", SerialNumber: "993A1B2C", Product: "USB Serial Device (COM8)"},
		{Name: "COM12", IsUSB: true, VID: "2886", PID: "802f", SerialNumber: "5120A911", Product: "Seeed XIAO M0"},
		{Name: "COM15", IsUSB: true, VID: "1366", PID: "1020", SerialNumber: "000801046519", Product: "J-Link"}, // Debug probe VCOM (excluded from bootloader auto-reset)
	}
	withMockHardwareEnumeration(t, benchPorts, nil, nil)

	featherMeta := &elfimg.TargetMetadata{
		CPU:    "atsamd21g18a",
		Series: "atsamd21",
		Flash:  elfimg.FlashSpec{DefaultProgrammer: "bossac", USBVidPid: "239a:800b"},
	}

	// 1. Multiple devices without --device-id and without interactive SelectDevice must NOT guess.
	reqNoID := &Request{
		Programmer: "bossac",
		Target:     featherMeta,
	}
	err := ResolveTargetDevice(context.Background(), reqNoID)
	var ambErr *AmbiguousDeviceError
	if !errors.As(err, &ambErr) {
		t.Fatalf("expected AmbiguousDeviceError when 4 boards are connected, got: %v", err)
	}
	// Teensy Dual Serial COM6+COM7 must be deduplicated into 1 physical candidate,
	// Bluetooth COM3 and J-Link VCOM COM15 excluded -> 4 physical boards (COM8, COM12, COM5, COM6).
	if len(ambErr.Candidates) != 4 {
		t.Fatalf("expected 4 physical candidates (COM8, COM12, COM5, COM6), got %d: %+v", len(ambErr.Candidates), ambErr.Candidates)
	}
	if ambErr.Candidates[0].Port != "COM8" || !ambErr.Candidates[0].Recommended {
		t.Fatalf("expected COM8 Feather M0 first and Recommended, got %+v", ambErr.Candidates[0])
	}
	if ambErr.Candidates[1].Port != "COM12" || ambErr.Candidates[1].Recommended {
		t.Fatalf("expected COM12 XIAO SAMD21 second and non-recommended (since exact USBVidPid matched COM8), got %+v", ambErr.Candidates[1])
	}
	if !strings.Contains(ambErr.Error(), "--device-id") {
		t.Fatalf("AmbiguousDeviceError should mention --device-id: %s", ambErr.Error())
	}

	// 2. Interactive SelectDevice callback receives ranked candidates and resolves user's choice.
	reqTUI := &Request{
		Programmer: "bossac",
		Target:     featherMeta,
		SelectDevice: func(_ context.Context, drv string, cands []CandidateDevice) (CandidateDevice, error) {
			if drv != "bossac" || len(cands) != 4 {
				t.Fatalf("unexpected SelectDevice args: drv=%q len=%d", drv, len(cands))
			}
			// Simulate user picking the second SAMD board (COM12 XIAO SAMD21).
			return cands[1], nil
		},
	}
	if err := ResolveTargetDevice(context.Background(), reqTUI); err != nil {
		t.Fatalf("ResolveTargetDevice with SelectDevice failed: %v", err)
	}
	if reqTUI.Probe != "COM12" {
		t.Fatalf("reqTUI.Probe = %q, want COM12", reqTUI.Probe)
	}

	// 3. Explicit --device-id by port, secondary composite port, USB serial number, or VID:PID.
	cases := []struct {
		name     string
		deviceID string
		wantPort string
	}{
		{name: "by COM port", deviceID: "COM8", wantPort: "COM8"},
		{name: "by USB serial number", deviceID: "5120A911", wantPort: "COM12"},
		{name: "by VID:PID", deviceID: "239a:800b", wantPort: "COM8"},
		{name: "by VID:PID:SERIAL", deviceID: "2e8a:000a:E6614103E74A282E", wantPort: "COM5"},
		{name: "by composite secondary Teensy port", deviceID: "COM7", wantPort: "COM7"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := &Request{
				Programmer: "bossac",
				Target:     featherMeta,
				DeviceID:   tc.deviceID,
			}
			if err := ResolveTargetDevice(context.Background(), r); err != nil {
				t.Fatalf("ResolveTargetDevice(%q) error: %v", tc.deviceID, err)
			}
			if r.Probe != tc.wantPort {
				t.Fatalf("ResolveTargetDevice(%q) Probe = %q, want %q", tc.deviceID, r.Probe, tc.wantPort)
			}
		})
	}

	// 4. Ambiguous VID:PID when two identical RP2040 boards are attached requires serial or port.
	twoPicos := []serialPortInfo{
		{Name: "COM5", IsUSB: true, VID: "2e8a", PID: "000a", SerialNumber: "E6614103E74A282E"},
		{Name: "COM9", IsUSB: true, VID: "2e8a", PID: "000a", SerialNumber: "E661640843229137"},
	}
	withMockHardwareEnumeration(t, twoPicos, nil, nil)

	rpMeta := &elfimg.TargetMetadata{
		CPU:   "rp2040",
		Flash: elfimg.FlashSpec{DefaultProgrammer: "uf2", UF2FamilyID: 0xE48BFF56},
	}
	ambByVIDPID := &Request{
		Programmer: "uf2",
		Target:     rpMeta,
		DeviceID:   "2e8a:000a",
	}
	if err := ResolveTargetDevice(context.Background(), ambByVIDPID); !errors.As(err, &ambErr) {
		t.Fatalf("expected AmbiguousDeviceError when two 2e8a:000a boards match --device-id 2e8a:000a, got: %v", err)
	}

	exactBySN := &Request{
		Programmer: "uf2",
		Target:     rpMeta,
		DeviceID:   "E661640843229137",
	}
	if err := ResolveTargetDevice(context.Background(), exactBySN); err != nil || exactBySN.Probe != "COM9" {
		t.Fatalf("expected serial disambiguation to resolve COM9, got probe=%q err=%v", exactBySN.Probe, err)
	}

	// 5. Single connected board resolves automatically without prompting.
	withMockHardwareEnumeration(t, twoPicos[:1], nil, nil)
	singleReq := &Request{
		Programmer: "uf2",
		Target:     rpMeta,
	}
	if err := ResolveTargetDevice(context.Background(), singleReq); err != nil || singleReq.Probe != "COM5" {
		t.Fatalf("expected single board to auto-resolve COM5, got probe=%q err=%v", singleReq.Probe, err)
	}
}

func TestMultiUF2VolumeDisambiguation(t *testing.T) {
	mounts := []string{`D:\`, `E:\`}
	infos := map[string]string{
		`D:\`: "UF2 Bootloader v3.0\nModel: Raspberry Pi RP2\nBoard-ID: RPI-RP2\n",
		`E:\`: "UF2 Bootloader v3.0\nModel: Raspberry Pi RP2\nBoard-ID: RPI-RP2\n",
	}
	withMockHardwareEnumeration(t, nil, mounts, infos)

	rpMeta := &elfimg.TargetMetadata{
		CPU:   "rp2040",
		Flash: elfimg.FlashSpec{DefaultProgrammer: "uf2", UF2FamilyID: 0xE48BFF56},
	}

	var ambErr *AmbiguousDeviceError
	if err := ResolveTargetDevice(context.Background(), &Request{Programmer: "uf2", Target: rpMeta}); !errors.As(err, &ambErr) {
		t.Fatalf("expected AmbiguousDeviceError for two UF2 drives, got: %v", err)
	}
	if len(ambErr.Candidates) != 2 {
		t.Fatalf("expected 2 UF2 candidates, got %d", len(ambErr.Candidates))
	}

	chosenReq := &Request{
		Programmer: "uf2",
		Target:     rpMeta,
		DeviceID:   `E:\`,
	}
	if err := ResolveTargetDevice(context.Background(), chosenReq); err != nil || chosenReq.Probe != `E:\` {
		t.Fatalf("expected --device-id E:\\ to resolve E:\\, got probe=%q err=%v", chosenReq.Probe, err)
	}
}

func TestParseDFUAndProbeRsCandidates(t *testing.T) {
	dfuOut := `dfu-util 0.11
Found DFU: [0483:df11] ver=2200, devnum=12, cfg=1, intf=0, path="1-2", alt=0, name="@Internal Flash /0x08000000", serial="2057359A524D"
Found DFU: [0483:df11] ver=2200, devnum=12, cfg=1, intf=0, path="1-2", alt=1, name="@Option Bytes /0x5200201C", serial="2057359A524D"
Found DFU: [2341:0366] ver=0200, devnum=15, cfg=1, intf=0, path="1-4", alt=0, name="@Internal Flash /0x08000000", serial="0039002A3133"
`
	dfuCands := parseDFUUtilCandidates(dfuOut)
	if len(dfuCands) != 2 {
		t.Fatalf("expected 2 deduplicated DFU devices, got %d: %+v", len(dfuCands), dfuCands)
	}
	if dfuCands[0].Serial != "2057359A524D" || dfuCands[1].Serial != "0039002A3133" {
		t.Fatalf("unexpected DFU serials: %+v", dfuCands)
	}

	prsOut := `The following debug probes were found:
[0]: J-Link (J-Link) -- 1366:1020:000801046519 (J-Link)
[1]: STLink V2-1 -- 0483:374b:066DFF555055878281173216 (ST-LINK)
`
	prsCands := parseProbeRsListCandidates(prsOut)
	if len(prsCands) != 2 {
		t.Fatalf("expected 2 probe-rs candidates, got %d: %+v", len(prsCands), prsCands)
	}
	if _, ok := prsCands[0].MatchesSelector("801046519"); !ok {
		t.Fatalf("expected J-Link candidate %+v to match unpadded serial 801046519", prsCands[0])
	}

	jlinkXML := `<ProbeList>
  <ProbeInfo Name="J-Link[0]" SerialNumber="000602001721" Type="USB" ProductName="J-Link PLUS" NickName="" />
  <ProbeInfo Name="J-Link[1]" SerialNumber="801046519" Type="USB" ProductName="J-Link EDU Mini" NickName="Bench2" />
</ProbeList>`
	jlinkCands := parseJLinkProbeListXML(jlinkXML)
	if len(jlinkCands) != 2 {
		t.Fatalf("expected 2 J-Link XML candidates, got %d: %+v", len(jlinkCands), jlinkCands)
	}
	if jlinkCands[0].Serial != "602001721" || jlinkCands[0].Product != "J-Link PLUS" {
		t.Fatalf("unexpected first J-Link candidate: %+v", jlinkCands[0])
	}
	if jlinkCands[1].Serial != "801046519" || jlinkCands[1].Product != "J-Link EDU Mini [Bench2]" {
		t.Fatalf("unexpected second J-Link candidate: %+v", jlinkCands[1])
	}
}

func TestBossacCOM6ToCOM10Handoff(t *testing.T) {
	before := map[string]serialPortInfo{
		normalizeSerialPortPath("COM3"): {Name: "COM3", IsUSB: false},
		normalizeSerialPortPath("COM5"): {Name: "COM5", IsUSB: true, VID: "2e8a", PID: "000a"},
		normalizeSerialPortPath("COM6"): {Name: "COM6", IsUSB: true, VID: "239a", PID: "800b"},
	}
	origKey := normalizeSerialPortPath("COM6")

	// 1. Standard Feather M0 v2 bootloader re-enumeration: COM6 (239a:800b) -> COM10 (239a:001b).
	afterBoot := []serialPortInfo{
		{Name: "COM3", IsUSB: false},
		{Name: "COM5", IsUSB: true, VID: "2e8a", PID: "000a"},
		{Name: "COM10", IsUSB: true, VID: "239a", PID: "001b"},
	}
	if got := selectReenumeratedSAMBAPort(before, afterBoot, "COM6", origKey, "239a", true, false); got != "COM10" {
		t.Fatalf("COM6 -> COM10 (239a:001b) = %q, want COM10", got)
	}

	// 2. Fallback enumeration without USB VID:PID metadata during Windows SetupDi transition.
	afterFallback := []serialPortInfo{
		{Name: "COM3"},
		{Name: "COM5"},
		{Name: "COM10"},
	}
	if got := selectReenumeratedSAMBAPort(before, afterFallback, "COM6", origKey, "239a", true, false); got != "COM10" {
		t.Fatalf("COM6 -> COM10 (fallback metadata) = %q, want COM10", got)
	}

	// 3. App bounce-back (COM6 detaches and re-appears with app VID:PID 239a:800b) must NOT be mistaken for SAM-BA.
	afterBounce := []serialPortInfo{
		{Name: "COM3", IsUSB: false},
		{Name: "COM5", IsUSB: true, VID: "2e8a", PID: "000a"},
		{Name: "COM6", IsUSB: true, VID: "239a", PID: "800b"},
	}
	if got := selectReenumeratedSAMBAPort(before, afterBounce, "COM6", origKey, "239a", true, true); got != "" {
		t.Fatalf("app bounce-back on COM6 returned %q, want empty", got)
	}

	// 4. End-to-end bossacDriver.Execute when --device-id COM6 was specified after the board
	//    had already reset onto COM10 (239a:001b): bossac must be invoked with --port=COM10.
	if runtime.GOOS != "windows" {
		tmp := t.TempDir()
		argsFile := filepath.Join(tmp, "bossac_args.txt")
		fakeBossac := filepath.Join(tmp, "bossac")
		script := "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"" + argsFile + "\"\nexit 0\n"
		if err := os.WriteFile(fakeBossac, []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}

		withMockHardwareEnumeration(t, afterBoot, nil, nil)
		drv := &bossacDriver{}
		var outBuf bytes.Buffer
		req := &Request{
			Programmer: "bossac",
			Probe:      "COM6",
			DeviceID:   "COM6",
			Image: Image{
				Format:   elfimg.FormatBin,
				Segments: []elfimg.Segment{{Addr: 0x2000, Data: []byte{1, 2, 3, 4}}},
			},
			Target:  &elfimg.TargetMetadata{CPU: "atsamd21g18a"},
			WorkDir: tmp,
			Env:     map[string]string{"BOSSAC": fakeBossac},
			Reset:   true,
			Verify:  true,
			Stdout:  &outBuf,
			Stderr:  &outBuf,
		}
		plan, err := drv.Plan(req)
		if err != nil {
			t.Fatalf("bossac.Plan: %v", err)
		}
		if err := drv.Execute(context.Background(), req, plan); err != nil {
			t.Fatalf("bossac.Execute: %v", err)
		}
		recorded, err := os.ReadFile(argsFile)
		if err != nil {
			t.Fatalf("reading recorded bossac args: %v", err)
		}
		if !strings.Contains(string(recorded), "--port=COM10") {
			t.Fatalf("expected bossac to receive --port=COM10, got:\n%s", string(recorded))
		}
	}
}
