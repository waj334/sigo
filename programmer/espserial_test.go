package programmer

import (
	"bytes"
	"compress/zlib"
	"context"
	"crypto/md5"
	"encoding/binary"
	hexpkg "encoding/hex"
	"io"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func TestSLIPFramingRoundTrip(t *testing.T) {
	orig := []byte{0x00, 0x08, 0xC0, 0xDB, 0xDC, 0xDD, 0x55, 0xC0}
	wire := slipEncode(orig)
	if wire[0] != espSLIPDelimiter || wire[len(wire)-1] != espSLIPDelimiter {
		t.Fatalf("missing SLIP delimiters: %x", wire)
	}

	// Prepend boot ROM text noise and duplicate 0xC0 delimiters.
	stream := append([]byte("ESP-ROM:esp32c3-api1-20210207\r\n\xc0\xc0"), wire...)
	s := &espROMSession{rxBuf: stream}
	got, err := s.readSLIPPacket(context.Background(), time.Now().Add(3*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, orig) {
		t.Fatalf("decoded %x, want %x", got, orig)
	}
}

type mockESPRomPort struct {
	flash         []byte
	rx            bytes.Buffer
	tx            bytes.Buffer
	usbJTAG       bool
	baud          int
	dtrHistory    [][2]bool
	inflateBuf    bytes.Buffer
	inflateOff    uint32
	inflateSize   uint32
	spiW0         uint32
	spiUsr        uint32
	spiUsr2       uint32
	noEraseOnDefl bool
	eraseCount    int
}

func newMockESPRomPort(flashSize int, usbJTAG bool) *mockESPRomPort {
	flash := bytes.Repeat([]byte{0xFF}, flashSize)
	return &mockESPRomPort{
		flash:   flash,
		usbJTAG: usbJTAG,
		baud:    espDefaultBaud,
	}
}

func (m *mockESPRomPort) Read(p []byte) (int, error) {
	if m.rx.Len() == 0 {
		return 0, nil
	}
	return m.rx.Read(p)
}

func (m *mockESPRomPort) Write(p []byte) (int, error) {
	m.tx.Write(p)
	m.processRequests()
	return len(p), nil
}

func (m *mockESPRomPort) FlushInput() error {
	m.rx.Reset()
	return nil
}

func (m *mockESPRomPort) SetBaud(baud int) error {
	m.baud = baud
	return nil
}

func (m *mockESPRomPort) SetDTRRTS(dtr, rts bool) error {
	m.dtrHistory = append(m.dtrHistory, [2]bool{dtr, rts})
	return nil
}

func (m *mockESPRomPort) IsUSBSerialJTAG() bool { return m.usbJTAG }
func (m *mockESPRomPort) Close() error          { return nil }

func (m *mockESPRomPort) sendROMReply(cmd byte, val uint32, respData []byte, failed, errCode byte) {
	pkt := make([]byte, 8+len(respData)+4)
	pkt[0] = espDirResponse
	pkt[1] = cmd
	binary.LittleEndian.PutUint16(pkt[2:4], uint16(len(respData)+4))
	binary.LittleEndian.PutUint32(pkt[4:8], val)
	copy(pkt[8:], respData)
	pkt[8+len(respData)] = failed
	pkt[8+len(respData)+1] = errCode
	m.rx.Write(slipEncode(pkt))
}

func (m *mockESPRomPort) processRequests() {
	raw := m.tx.Bytes()
	for {
		start := bytes.IndexByte(raw, espSLIPDelimiter)
		if start < 0 {
			return
		}
		rest := raw[start+1:]
		end := bytes.IndexByte(rest, espSLIPDelimiter)
		if end < 0 {
			return
		}
		frame := rest[:end]
		m.tx.Next(start + 1 + end + 1)
		raw = m.tx.Bytes()
		if len(frame) == 0 {
			continue
		}
		var pkt []byte
		for i := 0; i < len(frame); i++ {
			if frame[i] == espSLIPEscape && i+1 < len(frame) {
				i++
				if frame[i] == espSLIPEscEnd {
					pkt = append(pkt, espSLIPDelimiter)
				} else {
					pkt = append(pkt, espSLIPEscape)
				}
			} else {
				pkt = append(pkt, frame[i])
			}
		}
		m.handleCommand(pkt)
	}
}

func (m *mockESPRomPort) handleCommand(pkt []byte) {
	cmd := pkt[1]
	checksum := binary.LittleEndian.Uint32(pkt[4:8])
	body := pkt[8:]
	switch cmd {
	case espCmdSync:
		// Emit multiple sync responses like real ROM hardware.
		m.sendROMReply(cmd, 0, nil, 0, 0)
		m.sendROMReply(cmd, 0, nil, 0, 0)
	case espCmdReadReg:
		addr := binary.LittleEndian.Uint32(body[0:4])
		var val uint32
		switch addr {
		case espChipMagicRegAddr:
			val = 0x1B31506F // ESP32-C3 eco3 (rev v0.3)
		case 0x60002000:
			val = 0 // SPI_CMD_USR cleared
		case 0x60002058:
			val = m.spiW0
		case 0x60002018:
			val = m.spiUsr
		case 0x60002020:
			val = m.spiUsr2
		}
		m.sendROMReply(cmd, val, nil, 0, 0)
	case espCmdWriteReg:
		addr := binary.LittleEndian.Uint32(body[0:4])
		val := binary.LittleEndian.Uint32(body[4:8])
		switch addr {
		case 0x60002018:
			m.spiUsr = val
		case 0x60002020:
			m.spiUsr2 = val
		case 0x60002000:
			if val&(1<<18) != 0 && (m.spiUsr2&0xFF) == espSPIReadIDCmd {
				m.spiW0 = 0x00164020 // 4 MB XMC JEDEC ID
			}
		}
		m.sendROMReply(cmd, 0, nil, 0, 0)
	case espCmdSPIAttach, espCmdSPISetParams, espCmdChangeBaudrate:
		m.sendROMReply(cmd, 0, nil, 0, 0)
	case espCmdReadFlashROM:
		off := binary.LittleEndian.Uint32(body[0:4])
		sz := binary.LittleEndian.Uint32(body[4:8])
		m.sendROMReply(cmd, 0, m.flash[off:off+sz], 0, 0)
	case espCmdFlashBegin:
		m.eraseCount++
		eraseSz := binary.LittleEndian.Uint32(body[0:4])
		m.inflateSize = eraseSz
		m.inflateOff = binary.LittleEndian.Uint32(body[12:16])
		aligned := ((eraseSz + espSectorSize - 1) / espSectorSize) * espSectorSize
		for i := m.inflateOff; i < m.inflateOff+aligned; i++ {
			m.flash[i] = 0xFF
		}
		m.sendROMReply(cmd, 0, nil, 0, 0)
	case espCmdFlashData:
		seq := binary.LittleEndian.Uint32(body[4:8])
		chunk := body[16:]
		if espChecksum(chunk) != checksum {
			m.sendROMReply(cmd, 0, nil, 1, 0x07)
			return
		}
		off := m.inflateOff + seq*espROMFlashBlockSize
		for i, b := range chunk {
			m.flash[off+uint32(i)] &= b
		}
		m.sendROMReply(cmd, 0, nil, 0, 0)
	case espCmdFlashDeflBegin:
		m.inflateSize = binary.LittleEndian.Uint32(body[0:4])
		m.inflateOff = binary.LittleEndian.Uint32(body[12:16])
		m.inflateBuf.Reset()
		if !m.noEraseOnDefl {
			for i := m.inflateOff; i < m.inflateOff+m.inflateSize; i++ {
				m.flash[i] = 0xFF
			}
		}
		m.sendROMReply(cmd, 0, nil, 0, 0)
	case espCmdFlashDeflData:
		chunk := body[16:]
		if espChecksum(chunk) != checksum {
			m.sendROMReply(cmd, 0, nil, 1, 0x07)
			return
		}
		m.inflateBuf.Write(chunk)
		zr, err := zlib.NewReader(bytes.NewReader(m.inflateBuf.Bytes()))
		if err == nil {
			decoded, rErr := io.ReadAll(zr)
			_ = zr.Close()
			if rErr == nil && uint32(len(decoded)) <= m.inflateSize {
				for i, b := range decoded {
					m.flash[m.inflateOff+uint32(i)] &= b
				}
			}
		}
		m.sendROMReply(cmd, 0, nil, 0, 0)
	case espCmdSPIFlashMD5:
		off := binary.LittleEndian.Uint32(body[0:4])
		sz := binary.LittleEndian.Uint32(body[4:8])
		sum := md5.Sum(m.flash[off : off+sz])
		m.sendROMReply(cmd, 0, []byte(hexpkg.EncodeToString(sum[:])), 0, 0)
	}
}

func TestESPROMSessionAppAndVerify(t *testing.T) {
	mock := newMockESPRomPort(4<<20, false)

	// Prepopulate a DevKitM-1 style partition table with otadata + ota_0, and
	// non-blank otadata bytes that must be erased.
	parts := []elfimg.ESPPartition{
		{Type: elfimg.ESPPartTypeData, Subtype: elfimg.ESPPartSubtypeNVS, Offset: 0x10000, Size: 0x6000, Label: "nvs"},
		{Type: elfimg.ESPPartTypeData, Subtype: elfimg.ESPPartSubtypeOTAData, Offset: 0x16000, Size: 0x2000, Label: "otadata"},
		{Type: elfimg.ESPPartTypeApp, Subtype: elfimg.ESPPartSubtypeOTA0, Offset: 0x20000, Size: 0x100000, Label: "ota_0"},
	}
	partBytes, err := elfimg.EncodeESPPartitionTable(parts)
	if err != nil {
		t.Fatal(err)
	}
	copy(mock.flash[elfimg.ESPPartitionTableOffset:], partBytes)
	mock.flash[0x16000] = 0x01 // stale otadata

	ctx := context.Background()
	s := &espROMSession{port: mock, spec: espTargetSpecs["esp32c3"]}
	if err := s.connect(ctx); err != nil {
		t.Fatal(err)
	}
	if err := s.changeBaud(ctx, espFastBaud); err != nil {
		t.Fatal(err)
	}
	if mock.baud != espFastBaud {
		t.Fatalf("baud = %d, want %d", mock.baud, espFastBaud)
	}
	flashSz, err := s.initFlash(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if flashSz != 4<<20 {
		t.Fatalf("flashSize = %#x, want 4 MB", flashSz)
	}

	readPT, err := s.readPartitionTable(ctx)
	if err != nil {
		t.Fatal(err)
	}
	decodedParts, err := elfimg.ParseESPPartitionTable(readPT)
	if err != nil {
		t.Fatal(err)
	}
	ota, ok := elfimg.ESPOTAData(decodedParts)
	if !ok {
		t.Fatal("missing otadata")
	}
	if err := s.eraseRegion(ctx, ota.Offset, ota.Size); err != nil {
		t.Fatal(err)
	}
	if mock.flash[0x16000] != 0xFF {
		t.Fatalf("otadata[0] = %#x, want 0xFF after erase", mock.flash[0x16000])
	}

	payload := bytes.Repeat([]byte("SiGo-ESP32C3-ROM-Test!"), 200)
	app, _ := elfimg.ESPBootApp(decodedParts)
	if err := s.writeDeflated(ctx, app.Offset, payload); err != nil {
		t.Fatal(err)
	}
	if err := s.verifyMD5(ctx, app.Offset, payload); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(mock.flash[app.Offset:app.Offset+uint32(len(payload))], payload) {
		t.Fatal("written flash contents mismatch")
	}
}

func TestESPROMLoaderUSBProducts(t *testing.T) {
	for product, want := range map[string]bool{
		"1001": true,  // USB Serial/JTAG (C3, C6, S3)
		"0002": true,  // ESP32-S2 ROM USB-OTG CDC loader
		"4001": false, // an app's TinyUSB CDC
		"":     false,
	} {
		if got := isESPROMLoaderUSB(product); got != want {
			t.Errorf("isESPROMLoaderUSB(%q) = %v, want %v", product, got, want)
		}
	}
	if _, ok := espTargetSpecs["esp32"]; !ok {
		t.Fatal("no esp32 target spec")
	}
	if _, err := espImageOptions("esp32"); err != nil {
		t.Fatal(err)
	}
	if spec := espTargetSpecs["esp32"]; spec.encryptBeginFlag {
		t.Fatal("esp32 ROM requires 16-byte FLASH_BEGIN/FLASH_DEFL_BEGIN (encryptBeginFlag must be false)")
	}
	if spec := espTargetSpecs["esp32"]; !spec.uncompressedWrite {
		t.Fatal("esp32 ROM requires uncompressed FLASH_BEGIN + FLASH_DATA writes")
	}
	if spec := espTargetSpecs["esp32"]; !spec.ck8mBaudWorkaround {
		t.Fatal("esp32 ROM requires CK_8M baud compensation")
	}
	if isESPChipCompatibleUSB("esp32", "303a", "1001") || isESPChipCompatibleUSB("esp32", "303a", "0002") {
		t.Fatal("esp32 has no native USB and must reject Espressif 303a ports")
	}
	if !isESPChipCompatibleUSB("esp32", "10c4", "ea60") {
		t.Fatal("esp32 must accept CP2102 UART bridge (10c4:ea60)")
	}
	if _, ok := espTargetSpecs["esp32s2"]; !ok {
		t.Fatal("no esp32s2 target spec")
	}
	if _, err := espImageOptions("esp32s2"); err != nil {
		t.Fatal(err)
	}
}

// usbJTAGStateSim models the ESP32-S3/C3/C6 USB_SERIAL_JTAG silicon reset &
// download-mode latch when driven even via sequential DTR/RTS packets:
//   - (DTR=1, RTS=0) latches downloadOverride = true
//   - (DTR=0, RTS=0) clears downloadOverride = false
//   - (DTR=1, RTS=1) holds downloadOverride unchanged
//   - rising edge of RTS into (DTR=0, RTS=1) triggers chip reset into ROM
//     download mode iff downloadOverride is true (else normal flash boot).
type usbJTAGStateSim struct {
	*mockESPRomPort
	curDTR           bool
	curRTS           bool
	downloadOverride bool
	inROMLoader      bool
	appResets        int
	romResets        int
}

func (u *usbJTAGStateSim) applyLines(dtr, rts bool) {
	prevWasReset := !u.curDTR && u.curRTS
	u.curDTR = dtr
	u.curRTS = rts

	switch {
	case dtr && !rts:
		u.downloadOverride = true
	case !dtr && !rts:
		u.downloadOverride = false
	case !dtr && rts && !prevWasReset:
		if u.downloadOverride {
			u.inROMLoader = true
			u.romResets++
		} else {
			u.inROMLoader = false
			u.appResets++
		}
	}
}

func (u *usbJTAGStateSim) SetDTRRTS(dtr, rts bool) error {
	// Simulate Windows/generic sequential updates: RTS first for (0,1)/(0,0)/(1,1),
	// DTR first for (1,0), proving no intermediate (0,0) clears downloadOverride.
	if dtr && !rts {
		u.applyLines(true, u.curRTS)
		u.applyLines(true, false)
	} else {
		u.applyLines(u.curDTR, rts)
		u.applyLines(dtr, rts)
	}
	return u.mockESPRomPort.SetDTRRTS(dtr, rts)
}

func (u *usbJTAGStateSim) Write(p []byte) (int, error) {
	if !u.inROMLoader {
		// Simulate running app firmware that never drains USB-Serial/JTAG RX.
		return 0, context.DeadlineExceeded
	}
	return u.mockESPRomPort.Write(p)
}

func TestUSBSerialJTAGResetStateMachine(t *testing.T) {
	// Start with DTR=1, RTS=1 as Linux cdc_acm and Windows CreateFile often open.
	sim := &usbJTAGStateSim{
		mockESPRomPort: newMockESPRomPort(4<<20, true),
		curDTR:         true,
		curRTS:         true,
	}
	s := &espROMSession{port: sim, spec: espTargetSpecs["esp32c3"]}
	if err := s.connect(context.Background()); err != nil {
		t.Fatalf("connect failed: %v (romResets=%d appResets=%d)", err, sim.romResets, sim.appResets)
	}
	if !sim.inROMLoader || sim.romResets != 1 || sim.appResets != 0 {
		t.Fatalf("after connect: inROM=%v romResets=%d appResets=%d", sim.inROMLoader, sim.romResets, sim.appResets)
	}

	// Simulate RTS accidentally high before hardReset to ensure hardReset creates
	// a clean (0,0)->(0,1) rising edge and boots back into the application.
	sim.curDTR = false
	sim.curRTS = true
	if err := s.hardReset(); err != nil {
		t.Fatalf("hardReset failed: %v", err)
	}
	if sim.inROMLoader || sim.appResets != 1 {
		t.Fatalf("after hardReset: inROM=%v appResets=%d, want app boot", sim.inROMLoader, sim.appResets)
	}
}

func TestESP32UncompressedWriteAdjacentRegions(t *testing.T) {
	mock := newMockESPRomPort(4<<20, false)
	// Pre-fill flash with non-blank bytes as on a factory-programmed ESP32.
	for i := 0xe000; i < 0x13000; i++ {
		mock.flash[i] = 0xAA
	}
	appPayload := make([]byte, 5000)
	for i := range appPayload {
		appPayload[i] = byte(i*31 + 0x55)
	}
	otaPayload := elfimg.ESPOTADataSelectingOTA0(0x2000)

	ctx := context.Background()
	s := &espROMSession{port: mock, spec: espTargetSpecs["esp32"]}
	if err := s.writeRegion(ctx, 0x10000, appPayload); err != nil {
		t.Fatalf("writeRegion(app) failed: %v", err)
	}
	if err := s.writeRegion(ctx, 0xe000, otaPayload); err != nil {
		t.Fatalf("writeRegion(otadata) failed: %v", err)
	}
	if mock.eraseCount != 2 {
		t.Fatalf("expected 2 FLASH_BEGIN erases, got %d", mock.eraseCount)
	}
	if err := s.verifyMD5(ctx, 0x10000, appPayload); err != nil {
		t.Fatalf("verifyMD5(app) failed after writing adjacent otadata: %v", err)
	}
	if err := s.verifyMD5(ctx, 0xe000, otaPayload); err != nil {
		t.Fatalf("verifyMD5(otadata) failed: %v", err)
	}
}
