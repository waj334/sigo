// Package cmsisdap implements a native CMSIS-DAP v1 (USB HID) and v2 (USB Bulk)
// debug backend for ARM Cortex-M targets (ADIv5 SWD, CoreSight MEM-AP, DHCSR,
// FPB/BPU, DWT, and CMSIS .FLM flash programming for GDB `load` / `vFlash*`).
package cmsisdap

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"strings"
	"time"

	"pkg.si-go.dev/sigo/debugger/usbtransport"
	"pkg.si-go.dev/sigo/programmer"
)

const (
	// Standard CMSIS-DAP v2 WinUSB DeviceInterfaceGUID.
	CMSISDAPv2WinUSBGUID = "{CDB3B5AD-293B-4663-AA36-1AAE46463776}"

	// CMSIS-DAP command IDs:
	cmdDAPInfo              uint8 = 0x00
	cmdDAPHostStatus        uint8 = 0x01
	cmdDAPConnect           uint8 = 0x02
	cmdDAPDisconnect        uint8 = 0x03
	cmdDAPTransferConfigure uint8 = 0x04
	cmdDAPTransfer          uint8 = 0x05
	cmdDAPTransferBlock     uint8 = 0x06
	cmdDAPResetTarget       uint8 = 0x0A
	cmdDAPSWJPins           uint8 = 0x10
	cmdDAPSWJClock          uint8 = 0x11
	cmdDAPSWJSequence       uint8 = 0x12
	cmdDAPSWDConfigure      uint8 = 0x13

	// DAP_Info IDs:
	infoIDVendorName   uint8 = 0x01
	infoIDProductName  uint8 = 0x02
	infoIDSerialNum    uint8 = 0x03
	infoIDFWVersion    uint8 = 0x04
	infoIDCapabilities uint8 = 0xF0
	infoIDPacketCount  uint8 = 0xFE
	infoIDPacketSize   uint8 = 0xFF

	// DAP_Connect ports:
	dapPortDefault uint8 = 0x00
	dapPortSWD     uint8 = 0x01
	dapPortJTAG    uint8 = 0x02

	// DAP status codes:
	dapOK    uint8 = 0x00
	dapError uint8 = 0xFF

	// DAP_Transfer request bits:
	TransferAPnDP uint8 = 1 << 0 // 0 = DP, 1 = AP
	TransferRnW   uint8 = 1 << 1 // 0 = Write, 1 = Read
	TransferA2    uint8 = 1 << 2
	TransferA3    uint8 = 1 << 3

	// DAP_Transfer response ACK codes:
	ACKOK       uint8 = 0x01
	ACKWait     uint8 = 0x02
	ACKFault    uint8 = 0x04
	ACKNoAck    uint8 = 0x07
	ACKMask     uint8 = 0x07
	ACKProtoErr uint8 = 1 << 3

	// SWJ pin bitmasks:
	pinNRESET uint8 = 1 << 7
)

// TransferOp describes a single 32-bit DP or AP register read/write in a DAP_Transfer batch.
type TransferOp struct {
	Request uint8  // TransferAPnDP | TransferRnW | (regAddr & 0x0C)
	Value   uint32 // Write value when (Request & TransferRnW) == 0
}

// ACKError reports a non-OK SWD/DAP transfer acknowledgement (WAIT, FAULT, NO_ACK, or protocol error).
type ACKError struct {
	ACK uint8
}

func (e *ACKError) Error() string {
	if (e.ACK & ACKProtoErr) != 0 {
		return fmt.Sprintf("SWD protocol parity error (resp=0x%02x)", e.ACK)
	}
	switch e.ACK & ACKMask {
	case ACKWait:
		return "SWD WAIT timeout"
	case ACKFault:
		return "SWD FAULT response"
	case ACKNoAck:
		return "SWD NO_ACK (target not responding)"
	default:
		return fmt.Sprintf("SWD transfer error (resp=0x%02x)", e.ACK)
	}
}

// IsFaultACK reports whether err is an SWD ACK_FAULT error.
func IsFaultACK(err error) bool {
	var ae *ACKError
	return errors.As(err, &ae) && (ae.ACK&ACKMask) == ACKFault
}

// Probe abstracts a CMSIS-DAP v1/v2 debug probe (or unit-test mock probe).
type Probe interface {
	PacketSize() int
	ConnectSWD() error
	Disconnect() error
	SWJClock(clockHz uint32) error
	SWJSequence(bitCount int, data []byte) error
	SWDConfigure(cfg uint8) error
	TransferConfigure(idleCycles uint8, waitRetry, matchRetry uint16) error
	Transfer(ops []TransferOp) ([]uint32, error)
	TransferBlockRead(req uint8, count int) ([]uint32, error)
	TransferBlockWrite(req uint8, words []uint32) error
	PulseResetPin() error
	Label() string
	Close() error
}

// wireTransport abstracts raw CMSIS-DAP command/response packet exchange over
// either USB Bulk (CMSIS-DAP v2) or USB HID reports (CMSIS-DAP v1).
type wireTransport interface {
	Exchange(req []byte, timeout time.Duration) ([]byte, error)
	MaxPacketSize() int
	SetPacketSize(n int)
	Label() string
	Close() error
}

// dapProbe implements Probe over a CMSIS-DAP v1 or v2 wireTransport.
type dapProbe struct {
	wire       wireTransport
	packetSize int
	fwVersion  string
}

func newDAPProbe(wire wireTransport) (*dapProbe, error) {
	pktSize := wire.MaxPacketSize()
	if pktSize <= 0 {
		pktSize = 64
	}
	p := &dapProbe{
		wire:       wire,
		packetSize: pktSize,
	}
	// Query actual probe packet size via DAP_Info(0xFF).
	if sz, err := p.queryPacketSize(); err == nil && sz >= 16 && sz <= 4096 {
		p.packetSize = sz
		wire.SetPacketSize(sz)
	}
	if fw, err := p.queryInfoString(infoIDFWVersion); err == nil {
		p.fwVersion = fw
	}
	// Best-effort turn on "Connected" LED status.
	_, _ = p.wire.Exchange([]byte{cmdDAPHostStatus, 0x00, 0x01}, 500*time.Millisecond)
	return p, nil
}

func (p *dapProbe) PacketSize() int { return p.packetSize }

func (p *dapProbe) Label() string {
	if p.fwVersion != "" {
		return fmt.Sprintf("%s (DAP %s)", p.wire.Label(), p.fwVersion)
	}
	return p.wire.Label()
}

func (p *dapProbe) Close() error {
	_, _ = p.wire.Exchange([]byte{cmdDAPHostStatus, 0x00, 0x00}, 250*time.Millisecond)
	_ = p.Disconnect()
	return p.wire.Close()
}

func (p *dapProbe) queryPacketSize() (int, error) {
	resp, err := p.wire.Exchange([]byte{cmdDAPInfo, infoIDPacketSize}, time.Second)
	if err != nil {
		return 0, err
	}
	if len(resp) < 4 || resp[0] != cmdDAPInfo || resp[1] != 2 {
		return 0, errors.New("invalid DAP_Info(PacketSize) response")
	}
	return int(binary.LittleEndian.Uint16(resp[2:4])), nil
}

func (p *dapProbe) queryInfoString(id uint8) (string, error) {
	resp, err := p.wire.Exchange([]byte{cmdDAPInfo, id}, time.Second)
	if err != nil {
		return "", err
	}
	if len(resp) < 2 || resp[0] != cmdDAPInfo {
		return "", errors.New("invalid DAP_Info string response")
	}
	n := int(resp[1])
	if n == 0 || 2+n > len(resp) {
		return "", nil
	}
	return strings.TrimRight(string(resp[2:2+n]), "\x00"), nil
}

func (p *dapProbe) ConnectSWD() error {
	resp, err := p.wire.Exchange([]byte{cmdDAPConnect, dapPortSWD}, time.Second)
	if err != nil {
		return err
	}
	if len(resp) < 2 || resp[0] != cmdDAPConnect || resp[1] != dapPortSWD {
		return fmt.Errorf("CMSIS-DAP failed to connect SWD port (resp=%x)", resp)
	}
	return nil
}

func (p *dapProbe) Disconnect() error {
	resp, err := p.wire.Exchange([]byte{cmdDAPDisconnect}, 500*time.Millisecond)
	if err != nil {
		return err
	}
	if len(resp) < 2 || resp[0] != cmdDAPDisconnect {
		return errors.New("invalid DAP_Disconnect response")
	}
	return nil
}

func (p *dapProbe) SWJClock(clockHz uint32) error {
	var req [5]byte
	req[0] = cmdDAPSWJClock
	binary.LittleEndian.PutUint32(req[1:5], clockHz)
	resp, err := p.wire.Exchange(req[:], time.Second)
	if err != nil {
		return err
	}
	if len(resp) < 2 || resp[0] != cmdDAPSWJClock || resp[1] != dapOK {
		return fmt.Errorf("DAP_SWJ_Clock(%d Hz) failed", clockHz)
	}
	return nil
}

func (p *dapProbe) SWDConfigure(cfg uint8) error {
	resp, err := p.wire.Exchange([]byte{cmdDAPSWDConfigure, cfg}, time.Second)
	if err != nil {
		return err
	}
	if len(resp) < 2 || resp[0] != cmdDAPSWDConfigure || resp[1] != dapOK {
		return errors.New("DAP_SWD_Configure failed")
	}
	return nil
}

func (p *dapProbe) TransferConfigure(idleCycles uint8, waitRetry, matchRetry uint16) error {
	var req [6]byte
	req[0] = cmdDAPTransferConfigure
	req[1] = idleCycles
	binary.LittleEndian.PutUint16(req[2:4], waitRetry)
	binary.LittleEndian.PutUint16(req[4:6], matchRetry)
	resp, err := p.wire.Exchange(req[:], time.Second)
	if err != nil {
		return err
	}
	if len(resp) < 2 || resp[0] != cmdDAPTransferConfigure || resp[1] != dapOK {
		return errors.New("DAP_TransferConfigure failed")
	}
	return nil
}

func (p *dapProbe) SWJSequence(bitCount int, data []byte) error {
	if bitCount <= 0 {
		return nil
	}
	// Chunk into <= 128-bit sequences so every packet fits comfortably even in 64-byte HID v1 reports.
	bitOffset := 0
	for bitOffset < bitCount {
		chunkBits := min(128, bitCount-bitOffset)
		byteLen := (chunkBits + 7) / 8
		req := make([]byte, 2+byteLen)
		req[0] = cmdDAPSWJSequence
		if chunkBits == 256 {
			req[1] = 0
		} else {
			req[1] = uint8(chunkBits)
		}
		for i := 0; i < chunkBits; i++ {
			srcBit := bitOffset + i
			if srcBit/8 < len(data) && ((data[srcBit/8]>>uint(srcBit%8))&1) != 0 {
				req[2+i/8] |= 1 << uint(i%8)
			}
		}
		resp, err := p.wire.Exchange(req, time.Second)
		if err != nil {
			return err
		}
		if len(resp) < 2 || resp[0] != cmdDAPSWJSequence || resp[1] != dapOK {
			return errors.New("DAP_SWJ_Sequence failed")
		}
		bitOffset += chunkBits
	}
	return nil
}

func (p *dapProbe) PulseResetPin() error {
	// Assert nRESET low, hold 20 ms, release nRESET high.
	var req [7]byte
	req[0] = cmdDAPSWJPins
	req[1] = 0x00      // nRESET = 0
	req[2] = pinNRESET // select nRESET
	binary.LittleEndian.PutUint32(req[3:7], 0)
	if _, err := p.wire.Exchange(req[:], time.Second); err == nil {
		time.Sleep(20 * time.Millisecond)
		req[1] = pinNRESET
		_, _ = p.wire.Exchange(req[:], time.Second)
		time.Sleep(20 * time.Millisecond)
	}
	// Also invoke vendor DAP_ResetTarget if implemented.
	_, _ = p.wire.Exchange([]byte{cmdDAPResetTarget}, 500*time.Millisecond)
	return nil
}

func (p *dapProbe) Transfer(ops []TransferOp) ([]uint32, error) {
	if len(ops) == 0 {
		return nil, nil
	}
	var allReads []uint32
	idx := 0
	for idx < len(ops) {
		// Fit request and response within p.packetSize.
		reqLen := 3
		respLen := 3
		batchEnd := idx
		readCount := 0
		for batchEnd < len(ops) && (batchEnd-idx) < 255 {
			op := ops[batchEnd]
			addReq := 1
			addResp := 0
			if (op.Request & TransferRnW) == 0 {
				addReq += 4
			} else {
				addResp += 4
			}
			if reqLen+addReq > p.packetSize || respLen+addResp > p.packetSize {
				break
			}
			reqLen += addReq
			respLen += addResp
			if (op.Request & TransferRnW) != 0 {
				readCount++
			}
			batchEnd++
		}
		if batchEnd == idx {
			return nil, errors.New("CMSIS-DAP packet size too small for single DAP_Transfer")
		}

		count := batchEnd - idx
		req := make([]byte, 3, reqLen)
		req[0] = cmdDAPTransfer
		req[1] = 0 // DAP index 0
		req[2] = uint8(count)
		for _, op := range ops[idx:batchEnd] {
			req = append(req, op.Request)
			if (op.Request & TransferRnW) == 0 {
				var wb [4]byte
				binary.LittleEndian.PutUint32(wb[:], op.Value)
				req = append(req, wb[:]...)
			}
		}

		resp, err := p.wire.Exchange(req, 2*time.Second)
		if err != nil {
			return nil, err
		}
		if len(resp) < 3 || resp[0] != cmdDAPTransfer {
			return nil, fmt.Errorf("invalid DAP_Transfer response (%x)", resp)
		}
		ack := resp[2]
		if (ack&ACKProtoErr) != 0 || (ack&ACKMask) != ACKOK {
			return nil, &ACKError{ACK: ack}
		}
		if int(resp[1]) != count {
			return nil, fmt.Errorf("short DAP_Transfer count (%d of %d)", resp[1], count)
		}
		if len(resp) < 3+readCount*4 {
			return nil, fmt.Errorf("truncated DAP_Transfer read payload (%d bytes, want %d)", len(resp), 3+readCount*4)
		}
		for r := 0; r < readCount; r++ {
			w := binary.LittleEndian.Uint32(resp[3+r*4 : 3+(r+1)*4])
			allReads = append(allReads, w)
		}
		idx = batchEnd
	}
	return allReads, nil
}

func (p *dapProbe) TransferBlockRead(reqByte uint8, totalWords int) ([]uint32, error) {
	if totalWords <= 0 {
		return nil, nil
	}
	reqByte |= TransferRnW
	maxWords := (p.packetSize - 4) / 4
	if maxWords < 1 {
		maxWords = 1
	}

	out := make([]uint32, 0, totalWords)
	for len(out) < totalWords {
		chunk := min(maxWords, totalWords-len(out))
		var req [5]byte
		req[0] = cmdDAPTransferBlock
		req[1] = 0
		binary.LittleEndian.PutUint16(req[2:4], uint16(chunk))
		req[4] = reqByte

		resp, err := p.wire.Exchange(req[:], 2*time.Second)
		if err != nil {
			return nil, err
		}
		if len(resp) < 4 || resp[0] != cmdDAPTransferBlock {
			return nil, fmt.Errorf("invalid DAP_TransferBlock read response (%x)", resp)
		}
		done := int(binary.LittleEndian.Uint16(resp[1:3]))
		ack := resp[3]
		if (ack&ACKProtoErr) != 0 || (ack&ACKMask) != ACKOK {
			return nil, &ACKError{ACK: ack}
		}
		if done != chunk || len(resp) < 4+chunk*4 {
			return nil, fmt.Errorf("short DAP_TransferBlock read (%d of %d words)", done, chunk)
		}
		for i := 0; i < chunk; i++ {
			out = append(out, binary.LittleEndian.Uint32(resp[4+i*4:4+(i+1)*4]))
		}
	}
	return out, nil
}

func (p *dapProbe) TransferBlockWrite(reqByte uint8, words []uint32) error {
	if len(words) == 0 {
		return nil
	}
	reqByte &^= TransferRnW
	maxWords := (p.packetSize - 5) / 4
	if maxWords < 1 {
		maxWords = 1
	}

	off := 0
	for off < len(words) {
		chunk := min(maxWords, len(words)-off)
		req := make([]byte, 5+chunk*4)
		req[0] = cmdDAPTransferBlock
		req[1] = 0
		binary.LittleEndian.PutUint16(req[2:4], uint16(chunk))
		req[4] = reqByte
		for i := 0; i < chunk; i++ {
			binary.LittleEndian.PutUint32(req[5+i*4:5+(i+1)*4], words[off+i])
		}

		resp, err := p.wire.Exchange(req, 2*time.Second)
		if err != nil {
			return err
		}
		if len(resp) < 4 || resp[0] != cmdDAPTransferBlock {
			return fmt.Errorf("invalid DAP_TransferBlock write response (%x)", resp)
		}
		done := int(binary.LittleEndian.Uint16(resp[1:3]))
		ack := resp[3]
		if (ack&ACKProtoErr) != 0 || (ack&ACKMask) != ACKOK {
			return &ACKError{ACK: ack}
		}
		if done != chunk {
			return fmt.Errorf("short DAP_TransferBlock write (%d of %d words)", done, chunk)
		}
		off += chunk
	}
	return nil
}

// bulkV2Transport implements wireTransport over CMSIS-DAP v2 USB Bulk endpoints.
type bulkV2Transport struct {
	h      usbtransport.Handle
	maxPkt int
}

func (t *bulkV2Transport) MaxPacketSize() int { return t.maxPkt }
func (t *bulkV2Transport) SetPacketSize(n int) {
	if n > 0 {
		t.maxPkt = n
	}
}

func (t *bulkV2Transport) Label() string {
	d := t.h.Device()
	prod := firstNonEmpty(d.Product, "CMSIS-DAP v2")
	if d.Serial != "" {
		return fmt.Sprintf("%s %s [SN:%s]", prod, d.VIDPID(), d.Serial)
	}
	return fmt.Sprintf("%s %s (%s)", prod, d.VIDPID(), d.Path)
}

func (t *bulkV2Transport) Close() error {
	return t.h.Close()
}

func (t *bulkV2Transport) Exchange(req []byte, timeout time.Duration) ([]byte, error) {
	if _, err := t.h.BulkWrite(req, timeout); err != nil {
		return nil, err
	}
	bufSz := max(t.maxPkt, 512)
	rx := make([]byte, bufSz)
	deadline := time.Now().Add(timeout)
	for {
		n, err := t.h.BulkRead(rx, 250*time.Millisecond)
		if n > 0 {
			return rx[:n], nil
		}
		if err != nil {
			if usbtransport.IsTimeout(err) && time.Now().Before(deadline) {
				continue
			}
			return nil, err
		}
	}
}

type probeCandidate struct {
	id      string
	serial  string
	vid     uint16
	pid     uint16
	product string
	path    string
	isV2    bool
	v2Dev   usbtransport.DeviceInfo
	v2Ifc   uint8
	hidPath string
}

func (c probeCandidate) vidpid() string {
	return fmt.Sprintf("%04x:%04x", c.vid, c.pid)
}

func (c probeCandidate) matchesSelector(sel string) bool {
	if sel == "" {
		return true
	}
	return strings.EqualFold(c.serial, sel) ||
		strings.EqualFold(c.vidpid(), sel) ||
		strings.EqualFold(c.path, sel) ||
		strings.EqualFold(c.id, sel)
}

func isCMSISDAPString(s string) bool {
	low := strings.ToLower(s)
	return strings.Contains(low, "cmsis-dap") || strings.Contains(low, "cmsis_dap") || strings.Contains(low, "daplink")
}

func isKnownCMSISDAPVIDPID(vid, pid uint16) bool {
	switch {
	case vid == 0x0D28 && pid == 0x0204: // ARM mbed DAPLink
		return true
	case vid == 0x1366 && pid == 0x1080: // SEGGER J-Link in CMSIS-DAP mode
		return true
	case vid == 0x2E8A && (pid == 0x000C || pid == 0x0004): // Raspberry Pi Debug Probe / Picoprobe
		return true
	case vid == 0x1FC9 && pid == 0x0143: // NXP MCU-Link CMSIS-DAP
		return true
	case vid == 0x03EB && (pid == 0x2111 || pid == 0x2141 || pid == 0x2145): // Atmel/Microchip EDBG / mEDBG / nEDBG
		return true
	case vid == 0x1A86 && pid == 0x8012: // WCH-Link DAP mode
		return true
	default:
		return false
	}
}

// DiscoverProbes enumerates attached CMSIS-DAP v2 (Bulk) and v1 (HID) probes,
// preferring v2 Bulk when a composite probe exposes both v2 and v1 interfaces.
func DiscoverProbes(selector string) ([]probeCandidate, error) {
	sel := strings.TrimSpace(selector)
	var cands []probeCandidate
	seenSerialV2 := make(map[string]bool)

	// 1. Enumerate CMSIS-DAP v2 Vendor Bulk interfaces (Class 0xFF, SubClass 0x00, Protocol 0x00).
	v2Filter := usbtransport.Filter{
		InterfaceClass:    usbtransport.Uint8Ptr(0xFF),
		InterfaceSubClass: usbtransport.Uint8Ptr(0x00),
		InterfaceProtocol: usbtransport.Uint8Ptr(0x00),
		RequireBulkPair:   true,
		WinUSBGUIDs:       []string{CMSISDAPv2WinUSBGUID},
	}
	if devs, err := usbtransport.Enumerate(v2Filter); err == nil {
		for _, d := range devs {
			for _, ifc := range d.Interfaces {
				if !v2Filter.MatchInterface(ifc) {
					continue
				}
				if !isCMSISDAPString(ifc.Name) && !isCMSISDAPString(d.Product) && !isKnownCMSISDAPVIDPID(d.VID, d.PID) {
					continue
				}
				id := firstNonEmpty(d.Serial, d.Path)
				cand := probeCandidate{
					id:      id,
					serial:  d.Serial,
					vid:     d.VID,
					pid:     d.PID,
					product: firstNonEmpty(ifc.Name, d.Product, "CMSIS-DAP v2 Probe"),
					path:    d.Path,
					isV2:    true,
					v2Dev:   d,
					v2Ifc:   ifc.Number,
				}
				if cand.matchesSelector(sel) {
					cands = append(cands, cand)
					if d.Serial != "" {
						seenSerialV2[strings.ToLower(d.Serial)] = true
					}
				}
				break
			}
		}
	}

	// 2. Enumerate CMSIS-DAP v1 USB HID interfaces (skipping duplicates already matched via faster v2 Bulk).
	for _, h := range enumerateHIDProbes() {
		if h.serial != "" && seenSerialV2[strings.ToLower(h.serial)] {
			continue
		}
		if h.matchesSelector(sel) {
			cands = append(cands, h)
		}
	}

	return cands, nil
}

// ProbeInfo describes an attached CMSIS-DAP probe for listing.
type ProbeInfo struct {
	// ID is the selector --probe accepts: the serial number, else the USB path.
	ID      string
	Serial  string
	VID     uint16
	PID     uint16
	Product string
	// Version is the CMSIS-DAP protocol version used: 2 (bulk) or 1 (HID).
	Version int
}

// ListProbes lists the attached CMSIS-DAP probes, as DiscoverProbes finds them.
func ListProbes() ([]ProbeInfo, error) {
	cands, err := DiscoverProbes("")
	if err != nil {
		return nil, err
	}
	out := make([]ProbeInfo, 0, len(cands))
	for _, c := range cands {
		v := 1
		if c.isV2 {
			v = 2
		}
		out = append(out, ProbeInfo{ID: c.id, Serial: c.serial, VID: c.vid, PID: c.pid, Product: c.product, Version: v})
	}
	return out, nil
}

// HasConnectedProbe reports whether at least one CMSIS-DAP v1 or v2 probe is attached.
func HasConnectedProbe() bool {
	cands, err := DiscoverProbes("")
	return err == nil && len(cands) > 0
}

// DiscoverAndOpen discovers and opens a CMSIS-DAP v2 or v1 probe.
func DiscoverAndOpen(
	ctx context.Context,
	selector string,
	selectFn programmer.DeviceSelectorFunc,
) (Probe, error) {
	sel := strings.TrimSpace(selector)
	cands, err := DiscoverProbes(sel)
	if err != nil {
		return nil, err
	}
	if len(cands) == 0 {
		if sel != "" {
			return nil, fmt.Errorf("no CMSIS-DAP debug probe matching %q found on USB", sel)
		}
		return nil, errors.New("no CMSIS-DAP v1 (HID) or v2 (Bulk) debug probe found on USB")
	}

	chosen := cands[0]
	if len(cands) > 1 && sel == "" {
		if selectFn == nil {
			var ids []string
			for _, c := range cands {
				ids = append(ids, fmt.Sprintf("%s (%s)", c.id, c.vidpid()))
			}
			return nil, fmt.Errorf("multiple CMSIS-DAP probes connected (%s); pass --device-id to select one", strings.Join(ids, ", "))
		}
		uiCands := make([]programmer.CandidateDevice, len(cands))
		for i, c := range cands {
			uiCands[i] = programmer.CandidateDevice{
				ID:      c.id,
				Port:    c.path,
				VID:     fmt.Sprintf("%04x", c.vid),
				PID:     fmt.Sprintf("%04x", c.pid),
				Serial:  c.serial,
				Product: c.product,
				Kind:    "probe",
			}
		}
		picked, sErr := selectFn(ctx, "cmsis-dap", uiCands)
		if sErr != nil {
			return nil, sErr
		}
		for _, c := range cands {
			if c.id == picked.ID || c.path == picked.Port {
				chosen = c
				break
			}
		}
	}

	var wire wireTransport
	if chosen.isV2 {
		h, openErr := usbtransport.Open(chosen.v2Dev, chosen.v2Ifc)
		if openErr != nil {
			return nil, fmt.Errorf("opening CMSIS-DAP v2 Bulk probe %s: %w", chosen.vidpid(), openErr)
		}
		maxPkt := int(h.Interface().MaxPacketOut)
		if maxPkt <= 0 {
			maxPkt = 512
		}
		wire = &bulkV2Transport{h: h, maxPkt: maxPkt}
	} else {
		w, openErr := openHIDTransport(chosen)
		if openErr != nil {
			return nil, openErr
		}
		wire = w
	}

	probe, err := newDAPProbe(wire)
	if err != nil {
		_ = wire.Close()
		return nil, err
	}
	return probe, nil
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}
