package programmer

import (
	"bytes"
	"context"
	"encoding/binary"
	"strings"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func TestParseDfuSeMemoryLayout(t *testing.T) {
	// 1. STM32H750 / STM32H743 internal flash layout.
	h7, ok := parseDfuSeMemoryLayout("@Internal Flash   /0x08000000/16*128Kg")
	if !ok || h7.Name != "Internal Flash" || len(h7.Sectors) != 16 {
		t.Fatalf("unexpected H7 layout: ok=%v %+v", ok, h7)
	}
	if h7.Sectors[0].Start != 0x08000000 || h7.Sectors[0].Size != 128*1024 ||
		!h7.Sectors[0].Readable() || !h7.Sectors[0].Erasable() || !h7.Sectors[0].Writable() {
		t.Fatalf("unexpected H7 sector[0]: %+v", h7.Sectors[0])
	}

	// 2. STM32F4 heterogeneous sectors.
	f4, ok := parseDfuSeMemoryLayout("@Internal Flash  /0x08000000/04*016Kg,01*064Kg,07*128Kg")
	if !ok || len(f4.Sectors) != 12 {
		t.Fatalf("unexpected F4 layout: ok=%v len=%d", ok, len(f4.Sectors))
	}
	if f4.Sectors[4].Start != 0x08010000 || f4.Sectors[4].Size != 64*1024 {
		t.Fatalf("unexpected F4 sector[4]: %+v", f4.Sectors[4])
	}
	if f4.Sectors[5].Start != 0x08020000 || f4.Sectors[5].Size != 128*1024 {
		t.Fatalf("unexpected F4 sector[5]: %+v", f4.Sectors[5])
	}

	// 3. Arduino GIGA R1 protected bootloader sector ('a' = read-only) + writable app sectors ('g').
	giga, ok := parseDfuSeMemoryLayout("@Internal Flash  /0x08000000/01*128Ka,15*128Kg")
	if !ok || len(giga.Sectors) != 16 {
		t.Fatalf("unexpected GIGA layout: ok=%v", ok)
	}
	if _, err := giga.OverlappingSectors(0x08000000, 1024); err == nil || !strings.Contains(err.Error(), "write-protected") {
		t.Fatalf("expected write-protected error at 0x08000000, got: %v", err)
	}
	secs, err := giga.OverlappingSectors(0x08040000, 200*1024)
	if err != nil || len(secs) != 2 || secs[0].Start != 0x08040000 || secs[1].Start != 0x08060000 {
		t.Fatalf("unexpected GIGA app overlapping sectors: %+v (%v)", secs, err)
	}

	// 4. Option bytes with space byte-multiplier.
	opt, ok := parseDfuSeMemoryLayout("@Option Bytes   /0x5200201C/01*128 e")
	if !ok || len(opt.Sectors) != 1 || opt.Sectors[0].Size != 128 || opt.Sectors[0].Erasable() || !opt.Sectors[0].Writable() {
		t.Fatalf("unexpected Option Bytes layout: ok=%v %+v", ok, opt)
	}
}

func TestParseUSBConfigDFUInterfacesSharedFuncDesc(t *testing.T) {
	// Build a realistic STM32 ROM DFU Configuration Descriptor where alt 0 and
	// alt 1 share a single trailing 0x21 DFU Functional Descriptor.
	var cfg []byte
	// Config descriptor (9 bytes)
	cfg = append(cfg, 9, usbDescTypeConfig, 36, 0, 1, 1, 0, 0xC0, 50)
	// Interface 0 Alt 0 (Internal Flash, iInterface=4)
	cfg = append(cfg, 9, usbDescTypeInterface, 0, 0, 0, usbClassAppSpecific, usbSubClassDFU, usbProtocolDFUMode, 4)
	// Interface 0 Alt 1 (Option Bytes, iInterface=5)
	cfg = append(cfg, 9, usbDescTypeInterface, 0, 1, 0, usbClassAppSpecific, usbSubClassDFU, usbProtocolDFUMode, 5)
	// Shared DFU Functional Descriptor (wTransferSize=2048, bcdDFUVersion=0x011A)
	cfg = append(cfg, 9, usbDescTypeDFUFunc, 0x0B, 0xFF, 0x00, 0x00, 0x08, 0x1A, 0x01)

	alts := parseUSBConfigDFUInterfaces(cfg)
	if len(alts) != 2 {
		t.Fatalf("expected 2 DFU alt settings, got %d", len(alts))
	}
	for i, a := range alts {
		if !a.FuncDesc.Valid || a.FuncDesc.DFUVersion != dfuVersionDfuSe || a.EffectiveTransferSize() != 2048 {
			t.Fatalf("alt[%d] did not inherit shared DfuSe functional descriptor: %+v", i, a)
		}
	}
}

type mockDfuSeUSBDevice struct {
	info         dfuDeviceInfo
	flash        []byte
	flashBase    uint32
	curAlt       uint8
	state        uint8
	status       uint8
	addrPtr      uint32
	erasedPages  []uint32
	leftAtAddr   uint32
	leftManifest bool
}

func newMockSTM32H750DFU() *mockDfuSeUSBDevice {
	layout, _ := parseDfuSeMemoryLayout("@Internal Flash   /0x08000000/01*128Kg")
	optLayout, _ := parseDfuSeMemoryLayout("@Option Bytes   /0x5200201C/01*128 e")
	fd := dfuFunctionalDescriptor{
		Attributes:   dfuAttrCanDnload | dfuAttrCanUpload | dfuAttrWillDetach,
		TransferSize: 2048,
		DFUVersion:   dfuVersionDfuSe,
		Valid:        true,
	}
	info := dfuDeviceInfo{
		VID:     0x0483,
		PID:     0xDF11,
		Serial:  "200364500000",
		Product: "DFU in FS Mode",
		Path:    "mock-usb-0483-df11",
		AltSettings: []dfuAltInterfaceInfo{
			{
				InterfaceNumber:  0,
				AlternateSetting: 0,
				Protocol:         usbProtocolDFUMode,
				Name:             "@Internal Flash   /0x08000000/01*128Kg",
				FuncDesc:         fd,
				Layout:           layout,
			},
			{
				InterfaceNumber:  0,
				AlternateSetting: 1,
				Protocol:         usbProtocolDFUMode,
				Name:             "@Option Bytes   /0x5200201C/01*128 e",
				FuncDesc:         fd,
				Layout:           optLayout,
			},
		},
	}
	flash := bytes.Repeat([]byte{0xAA}, 128*1024) // dirty initial flash
	return &mockDfuSeUSBDevice{
		info:      info,
		flash:     flash,
		flashBase: 0x08000000,
		state:     dfuStateError, // start in dfuERROR to verify ensureIdle clears it
		status:    0x0B,
	}
}

func (m *mockDfuSeUSBDevice) Info() dfuDeviceInfo { return m.info }

func (m *mockDfuSeUSBDevice) ClaimAndSetAlt(_, alt uint8) error {
	m.curAlt = alt
	return nil
}

func (m *mockDfuSeUSBDevice) ControlOut(bmReq, bReq uint8, wVal, _ uint16, data []byte, _ time.Duration) error {
	if bmReq != dfuReqOut {
		return nil
	}
	switch bReq {
	case dfuCmdClrStatus, dfuCmdAbort:
		m.state = dfuStateIdle
		m.status = dfuStatusOK
	case dfuCmdDnload:
		if wVal == 0 {
			if len(data) == 0 {
				// DfuSe leave / manifestation trigger!
				m.leftAtAddr = m.addrPtr
				m.leftManifest = true
				m.state = dfuStateManifest
				return nil
			}
			switch data[0] {
			case dfuseCmdSetAddress:
				m.addrPtr = binary.LittleEndian.Uint32(data[1:5])
				m.state = dfuStateDnBusy
			case dfuseCmdErase:
				if len(data) == 5 {
					pg := binary.LittleEndian.Uint32(data[1:5])
					m.erasedPages = append(m.erasedPages, pg)
					off := int(pg - m.flashBase)
					for i := off; i < off+128*1024 && i < len(m.flash); i++ {
						m.flash[i] = 0xFF
					}
					m.state = dfuStateDnBusy
				}
			}
			return nil
		}
		// Data block (wVal >= 2): target address = addrPtr + (wVal - 2) * 2048
		if len(data)%32 != 0 {
			m.state = dfuStateError
			m.status = 0x06 // errPROG if unaligned on H7!
			return nil
		}
		dstAddr := m.addrPtr + uint32(wVal-2)*2048
		off := int(dstAddr - m.flashBase)
		for i, b := range data {
			// Flash programming can only clear bits from 1->0 (verifying erase happened first!)
			m.flash[off+i] &= b
		}
		m.state = dfuStateDnBusy
	}
	return nil
}

func (m *mockDfuSeUSBDevice) ControlIn(bmReq, bReq uint8, wVal, _ uint16, buf []byte, _ time.Duration) (int, error) {
	if bmReq != dfuReqIn {
		return 0, nil
	}
	switch bReq {
	case dfuCmdGetStatus:
		buf[0] = m.status
		// 1 ms bwPollTimeout when busy
		if m.state == dfuStateDnBusy {
			buf[1] = 1
			buf[2] = 0
			buf[3] = 0
			buf[4] = dfuStateDnBusy
			m.state = dfuStateDnloadIdle
		} else if m.state == dfuStateManifest {
			buf[1], buf[2], buf[3] = 1, 0, 0
			buf[4] = dfuStateManifest
		} else {
			buf[1], buf[2], buf[3] = 0, 0, 0
			buf[4] = m.state
		}
		buf[5] = 0
		return 6, nil

	case dfuCmdUpload:
		if wVal >= 2 {
			srcAddr := m.addrPtr + uint32(wVal-2)*2048
			off := int(srcAddr - m.flashBase)
			n := copy(buf, m.flash[off:])
			m.state = dfuStateUploadIdle
			return n, nil
		}
	}
	return 0, nil
}

func (m *mockDfuSeUSBDevice) ResetUSB() error { return nil }
func (m *mockDfuSeUSBDevice) Close() error    { return nil }

func TestNativeDfuSeEndToEndAndQSPIRection(t *testing.T) {
	mock := newMockSTM32H750DFU()

	origEnum := enumerateDFUDevicesFn
	origOpen := openDFUDeviceFn
	enumerateDFUDevicesFn = func() []dfuDeviceInfo { return []dfuDeviceInfo{mock.info} }
	openDFUDeviceFn = func(_ dfuDeviceInfo) (dfuUSBHandle, error) { return mock, nil }
	t.Cleanup(func() {
		enumerateDFUDevicesFn = origEnum
		openDFUDeviceFn = origOpen
	})

	// 4109 bytes (intentionally non-multiple of 2048 AND non-multiple of 32 bytes
	// to test multi-block DfuSe transfer + 32-byte STM32H7 flash-word tail padding + verify!)
	payload := make([]byte, 4109)
	for i := range payload {
		payload[i] = byte((i*37 + 13) & 0xFF)
	}

	var out bytes.Buffer
	drv := &dfuDriver{}
	req := &Request{
		Programmer: "dfu",
		Image: Image{
			Format:   elfimg.FormatELF,
			Segments: []elfimg.Segment{{Addr: 0x08000000, Data: payload}},
		},
		Target: &elfimg.TargetMetadata{
			CPU:   "stm32h750vb",
			Flash: elfimg.FlashSpec{DFUVidPid: "0483:df11"},
		},
		EraseMode: EraseSector,
		Verify:    true,
		Reset:     true,
		WorkDir:   t.TempDir(),
		Stdout:    &out,
		Stderr:    &out,
	}

	plan, err := drv.Plan(req)
	if err != nil {
		t.Fatalf("Plan failed: %v", err)
	}
	if err := executeNativeDFU(context.Background(), req, plan, drv); err != nil {
		t.Fatalf("executeNativeDFU failed: %v\nlog:\n%s", err, out.String())
	}

	if len(mock.erasedPages) != 1 || mock.erasedPages[0] != 0x08000000 {
		t.Fatalf("erasedPages = %#x, want [0x08000000]", mock.erasedPages)
	}
	if !bytes.Equal(mock.flash[:len(payload)], payload) {
		t.Fatal("programmed flash bytes do not match payload")
	}
	for i := len(payload); i < len(payload)+19; i++ {
		if mock.flash[i] != 0xFF {
			t.Fatalf("tail byte %d = 0x%02x, want 0xFF padding", i, mock.flash[i])
		}
	}
	if !mock.leftManifest || mock.leftAtAddr != 0x08000000 {
		t.Fatalf("expected DfuSe leave at 0x08000000, got left=%v addr=0x%08x", mock.leftManifest, mock.leftAtAddr)
	}

	// Verify attempting to program an unmapped external QSPI segment (0x90000000)
	// over STM32H750 ROM DFU (0483:df11) fails fast before erasing anything, with
	// a clear explanation pointing to SWD debug probes.
	qspiReq := *req
	qspiReq.Image = Image{
		Format:   elfimg.FormatELF,
		Segments: []elfimg.Segment{{Addr: 0x90000000, Data: []byte{1, 2, 3, 4}, External: true}},
	}
	err = executeNativeDFU(context.Background(), &qspiReq, plan, drv)
	if err == nil || !strings.Contains(err.Error(), "STM32 mask-ROM DFU only exposes on-chip memory") {
		t.Fatalf("expected ROM DFU QSPI diagnostic error, got: %v", err)
	}

	// Verify Windows driverless (Code 28) DFU device produces a clear Zadig/WinUSB error.
	enumerateDFUDevicesFn = func() []dfuDeviceInfo {
		return []dfuDeviceInfo{{
			VID:           0x0483,
			PID:           0xDF11,
			Serial:        "200364500000",
			Product:       "DFU in FS Mode",
			DriverMissing: true,
			DriverNote:    "Windows has no WinUSB driver installed for it (Device Manager Code 28)",
		}}
	}
	cands := listNativeDFUCandidates("0483:df11")
	if len(cands) != 1 || cands[0].Recommended || !strings.Contains(cands[0].Product, "Code 28") {
		t.Fatalf("unexpected driverless candidate: %+v", cands)
	}
	err = executeNativeDFU(context.Background(), req, plan, drv)
	if err == nil || !strings.Contains(err.Error(), "Zadig") || !strings.Contains(err.Error(), "200364500000") {
		t.Fatalf("expected actionable WinUSB/Zadig error, got: %v", err)
	}

	// Verify Windows multi-GUID symlink deduplication collapses GUID_DEVINTERFACE_USB_DEVICE,
	// ST WinUSB GUID, and Zadig custom GUID on the same physical USB instance.
	k1 := winUSBPhysicalDeviceKey(`\\?\usb#vid_0483&pid_df11#200364500000#{a5dcbf10-6530-11d2-901f-00c04fb951ed}`)
	k2 := winUSBPhysicalDeviceKey(`\\?\usb#vid_0483&pid_df11#200364500000#{722be14d-295f-46bb-8b74-1a180b509c97}`)
	if k1 != k2 || k1 != `\\?\usb#vid_0483&pid_df11#200364500000` {
		t.Fatalf("unexpected winUSBPhysicalDeviceKey: k1=%q k2=%q", k1, k2)
	}
}
