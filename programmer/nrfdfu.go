package programmer

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func init() {
	registerDriver(&nrfDFUDriver{})
}

const (
	nrfDFUPacketTypeInit     uint32 = 1
	nrfDFUPacketTypeStart    uint32 = 3
	nrfDFUPacketTypeData     uint32 = 4
	nrfDFUPacketTypeStopData uint32 = 5

	nrfDFUUpdateModeApp uint32 = 4

	nrfDFUHCIPacketType       byte = 14
	nrfDFUDataIntegrityBit    byte = 1 << 6
	nrfDFUReliablePacketBit   byte = 1 << 7
	nrfDFUMaxChunkSize        int  = 512
	nrfDFUFlashPageSize       int  = 4096
	nrfDFUDefaultBootloaderHi      = 0x000F4000
)

type nrfDFUDriver struct{}

func (d *nrfDFUDriver) Name() string { return "nrfdfu" }

func (d *nrfDFUDriver) Available(_ map[string]string) (string, bool) {
	if !espSerialSupported() {
		return "", false
	}
	return "builtin-nrfdfu", true
}

func isNRF52Target(meta *elfimg.TargetMetadata) bool {
	if meta == nil {
		return false
	}
	cpu := strings.ToLower(meta.CPU)
	series := strings.ToLower(meta.Series)
	return strings.HasPrefix(cpu, "nrf52") || strings.HasPrefix(series, "nrf52") || meta.Flash.UF2FamilyID == 0xADA52840
}

// flattenNRF52AppSegments merges loadable flash segments into a contiguous
// application binary image suitable for Adafruit/Nordic Serial DFU.
func flattenNRF52AppSegments(segments []elfimg.Segment) ([]byte, uint64, error) {
	if len(segments) == 0 {
		return nil, 0, errors.New("nrfdfu requires an image with at least one loadable flash segment")
	}
	sorted := make([]elfimg.Segment, 0, len(segments))
	for _, seg := range segments {
		if len(seg.Data) == 0 {
			continue
		}
		if seg.External || seg.Addr >= nrfDFUDefaultBootloaderHi {
			return nil, 0, fmt.Errorf("segment at 0x%08x overlaps bootloader or external region (>= 0x%08x)", seg.Addr, nrfDFUDefaultBootloaderHi)
		}
		sorted = append(sorted, seg)
	}
	if len(sorted) == 0 {
		return nil, 0, errors.New("all loadable segments are empty")
	}
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Addr < sorted[j].Addr })

	base := sorted[0].Addr
	if base < 0x1000 {
		return nil, 0, fmt.Errorf("image starts at 0x%08x which overlaps the nRF52 MBR/SoftDevice region; import your board package or rebuild with --text-offset", base)
	}
	end := base
	for _, seg := range sorted {
		segEnd := seg.Addr + uint64(len(seg.Data))
		if segEnd > nrfDFUDefaultBootloaderHi {
			return nil, 0, fmt.Errorf("segment ending at 0x%08x overlaps the nRF52 bootloader (>= 0x%08x)", segEnd, nrfDFUDefaultBootloaderHi)
		}
		if segEnd > end {
			end = segEnd
		}
	}

	out := make([]byte, end-base)
	for i := range out {
		out[i] = 0xFF
	}
	for _, seg := range sorted {
		off := seg.Addr - base
		copy(out[off:], seg.Data)
	}
	return out, base, nil
}

func nrfDFUCRC16(data []byte, crc uint16) uint16 {
	for _, b := range data {
		crc = (crc >> 8) | (crc << 8)
		crc ^= uint16(b)
		crc ^= (crc & 0x00FF) >> 4
		crc ^= (crc << 8) << 4
		crc ^= ((crc & 0x00FF) << 4) << 1
	}
	return crc
}

func buildNRFDFUInitPacket(appFirmware []byte) []byte {
	crc := nrfDFUCRC16(appFirmware, 0xFFFF)
	pkt := make([]byte, 14)
	binary.LittleEndian.PutUint16(pkt[0:2], 0xFFFF)     // device_type
	binary.LittleEndian.PutUint16(pkt[2:4], 0xFFFF)     // device_revision
	binary.LittleEndian.PutUint32(pkt[4:8], 0xFFFFFFFF) // app_version
	binary.LittleEndian.PutUint16(pkt[8:10], 1)         // softdevice_req len
	binary.LittleEndian.PutUint16(pkt[10:12], 0xFFFE)   // any / none softdevice
	binary.LittleEndian.PutUint16(pkt[12:14], crc)      // firmware CRC-16
	return pkt
}

func nrfSLIPEncode(raw []byte) []byte {
	out := make([]byte, 0, len(raw)+16)
	out = append(out, 0xC0)
	for _, b := range raw {
		switch b {
		case 0xC0:
			out = append(out, 0xDB, 0xDC)
		case 0xDB:
			out = append(out, 0xDB, 0xDD)
		default:
			out = append(out, b)
		}
	}
	out = append(out, 0xC0)
	return out
}

func nrfSLIPDecode(raw []byte) ([]byte, error) {
	out := make([]byte, 0, len(raw))
	for i := 0; i < len(raw); i++ {
		if raw[i] == 0xDB {
			if i+1 >= len(raw) {
				return nil, errors.New("truncated SLIP escape in nRF DFU ACK")
			}
			i++
			switch raw[i] {
			case 0xDC:
				out = append(out, 0xC0)
			case 0xDD:
				out = append(out, 0xDB)
			default:
				return nil, fmt.Errorf("invalid SLIP escape 0xDB 0x%02x in nRF DFU ACK", raw[i])
			}
		} else {
			out = append(out, raw[i])
		}
	}
	return out, nil
}

func encodeNRFDFUHCIPacket(seq *uint8, payload []byte) []byte {
	*seq = (*seq + 1) & 0x07
	s := *seq
	pktLen := len(payload)
	var hdr [4]byte
	hdr[0] = s | (((s + 1) & 0x07) << 3) | nrfDFUDataIntegrityBit | nrfDFUReliablePacketBit
	hdr[1] = nrfDFUHCIPacketType | (byte(pktLen&0x0F) << 4)
	hdr[2] = byte((pktLen >> 4) & 0xFF)
	sum := int(hdr[0]) + int(hdr[1]) + int(hdr[2])
	hdr[3] = byte((^sum + 1) & 0xFF)

	body := make([]byte, 0, 4+pktLen+2)
	body = append(body, hdr[:]...)
	body = append(body, payload...)
	crc := nrfDFUCRC16(body, 0xFFFF)
	body = append(body, byte(crc), byte(crc>>8))
	return nrfSLIPEncode(body)
}

func (d *nrfDFUDriver) Plan(req *Request) (*Plan, error) {
	appBytes, baseAddr, err := flattenNRF52AppSegments(req.Image.Segments)
	if err != nil {
		return nil, err
	}
	port := strings.TrimSpace(req.Probe)
	if port == "" {
		if dfuPort := findNRFSerialDFUPortForTarget(req.Target); dfuPort != "" {
			port = dfuPort
		} else if ports := listCandidateSerialPortsForTarget(req.Target); len(ports) > 0 {
			port = ports[0]
		}
	}
	if port == "" {
		port = "<auto-serial-port>"
	}
	return &Plan{
		Driver:     d.Name(),
		TargetDesc: port,
		Steps: []CommandStep{{
			Binary: "builtin-nrfdfu",
			Args:   []string{"--port", port, fmt.Sprintf("--addr=0x%08x", baseAddr), fmt.Sprintf("--size=%d", len(appBytes))},
		}},
	}, nil
}

func (d *nrfDFUDriver) Execute(ctx context.Context, req *Request, _ *Plan) error {
	return executeNRFSerialDFU(ctx, req)
}

func executeNRFSerialDFU(ctx context.Context, req *Request) error {
	appBytes, baseAddr, err := flattenNRF52AppSegments(req.Image.Segments)
	if err != nil {
		return err
	}

	portPath := strings.TrimSpace(req.Probe)
	alreadyDFU := false
	if portPath == "" {
		if dfuPort := findNRFSerialDFUPortForTarget(req.Target); dfuPort != "" {
			portPath = dfuPort
			alreadyDFU = true
		} else if ports := listCandidateSerialPortsForTarget(req.Target); len(ports) > 0 {
			portPath = ports[0]
		}
	} else {
		vid, pid := platformUSBPortVIDPID(portPath)
		if isKnownNRFSerialDFUPort(vid, pid) {
			alreadyDFU = true
		}
	}
	if portPath == "" {
		return errors.New("no nRF52 USB CDC serial port found for nrfdfu; double-tap Reset or pass --probe /dev/ttyACMx")
	}

	if !alreadyDFU {
		if req.Stdout != nil {
			fmt.Fprintf(req.Stdout, "Triggering 1200-bps nRF52 DFU bootloader reset on %s...\n", portPath)
		}
		_ = touchSerial1200bps(portPath)
		deadline := time.Now().Add(4500 * time.Millisecond)
		for time.Now().Before(deadline) {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(200 * time.Millisecond):
			}
			if dfuPort := findNRFSerialDFUPortForTarget(req.Target); dfuPort != "" {
				portPath = dfuPort
				alreadyDFU = true
				break
			}
		}
		if !alreadyDFU {
			if ports := listCandidateSerialPortsForTarget(req.Target); len(ports) > 0 {
				portPath = ports[0]
			}
		}
	}

	port, err := openESPPort(portPath, 115200, false)
	if err != nil {
		return fmt.Errorf("nrfdfu open %s: %w", portPath, err)
	}
	defer port.Close()

	_ = port.SetDTRRTS(true, false)
	time.Sleep(80 * time.Millisecond)
	_ = port.FlushInput()

	if req.Stdout != nil {
		fmt.Fprintf(req.Stdout, "Flashing nRF52 application (%d bytes @ 0x%08x) over Serial DFU on %s...\n",
			len(appBytes), baseAddr, portPath)
	}

	var seq uint8
	sendFrame := func(payload []byte, ackTimeout time.Duration) error {
		pkt := encodeNRFDFUHCIPacket(&seq, payload)
		expectedAck := (seq + 1) & 0x07
		for attempt := 0; attempt < 3; attempt++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			if _, wErr := port.Write(pkt); wErr != nil {
				return fmt.Errorf("nrfdfu serial write: %w", wErr)
			}
			ack, rErr := readNRFDFUAck(ctx, port, ackTimeout)
			if rErr == nil && ack == expectedAck {
				return nil
			}
			if attempt == 2 {
				if rErr != nil {
					return rErr
				}
				return fmt.Errorf("nrfdfu ACK sequence mismatch (got %d, want %d)", ack, expectedAck)
			}
			time.Sleep(50 * time.Millisecond)
		}
		return errors.New("nrfdfu packet retries exhausted")
	}

	// 1. DFU_START_PACKET (opcode 3, mode 4 = APPLICATION, sd=0, bl=0, app=len).
	startPayload := make([]byte, 20)
	binary.LittleEndian.PutUint32(startPayload[0:4], nrfDFUPacketTypeStart)
	binary.LittleEndian.PutUint32(startPayload[4:8], nrfDFUUpdateModeApp)
	binary.LittleEndian.PutUint32(startPayload[16:20], uint32(len(appBytes)))
	if err := sendFrame(startPayload, 2*time.Second); err != nil {
		return fmt.Errorf("nrfdfu start packet: %w", err)
	}

	pages := len(appBytes)/nrfDFUFlashPageSize + 1
	eraseWait := time.Duration(pages) * 90 * time.Millisecond
	if eraseWait < 500*time.Millisecond {
		eraseWait = 500 * time.Millisecond
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(eraseWait):
	}

	// 2. DFU_INIT_PACKET (opcode 1 + 14-byte init packet + 2-byte zero pad).
	initPkt := buildNRFDFUInitPacket(appBytes)
	initPayload := make([]byte, 4+len(initPkt)+2)
	binary.LittleEndian.PutUint32(initPayload[0:4], nrfDFUPacketTypeInit)
	copy(initPayload[4:], initPkt)
	if err := sendFrame(initPayload, 2*time.Second); err != nil {
		return fmt.Errorf("nrfdfu init packet: %w", err)
	}

	// 3. DFU_DATA_PACKET chunks (512 bytes each).
	chunkIdx := 0
	for off := 0; off < len(appBytes); off += nrfDFUMaxChunkSize {
		end := off + nrfDFUMaxChunkSize
		if end > len(appBytes) {
			end = len(appBytes)
		}
		chunk := appBytes[off:end]
		dataPayload := make([]byte, 4+len(chunk))
		binary.LittleEndian.PutUint32(dataPayload[0:4], nrfDFUPacketTypeData)
		copy(dataPayload[4:], chunk)
		if err := sendFrame(dataPayload, 3*time.Second); err != nil {
			return fmt.Errorf("nrfdfu data packet @ +%d: %w", off, err)
		}
		if chunkIdx%8 == 0 {
			time.Sleep(105 * time.Millisecond)
		}
		chunkIdx++
	}
	time.Sleep(110 * time.Millisecond)

	// 4. DFU_STOP_DATA_PACKET (opcode 5).
	stopPayload := make([]byte, 4)
	binary.LittleEndian.PutUint32(stopPayload[0:4], nrfDFUPacketTypeStopData)
	if err := sendFrame(stopPayload, 3*time.Second); err != nil {
		return fmt.Errorf("nrfdfu stop packet: %w", err)
	}

	// Allow bootloader to save settings / activate bank before closing port.
	activateWait := eraseWait + time.Duration(pages)*105*time.Millisecond
	if activateWait > 2500*time.Millisecond {
		activateWait = 2500 * time.Millisecond
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(activateWait):
	}
	return nil
}

func readNRFDFUAck(ctx context.Context, port espPort, timeout time.Duration) (uint8, error) {
	deadline := time.Now().Add(timeout)
	var raw []byte
	var tmp [32]byte
	c0Count := 0

	for time.Now().Before(deadline) {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		n, err := port.Read(tmp[:])
		if err != nil {
			return 0, fmt.Errorf("nrfdfu serial read: %w", err)
		}
		for i := 0; i < n; i++ {
			b := tmp[i]
			if b == 0xC0 {
				c0Count++
			}
			if c0Count >= 1 {
				raw = append(raw, b)
			}
			if c0Count >= 2 && len(raw) >= 3 {
				inner, dErr := nrfSLIPDecode(raw[1 : len(raw)-1])
				if dErr != nil {
					return 0, dErr
				}
				if len(inner) == 0 {
					// Back-to-back 0xC0 delimiter; keep reading body until next 0xC0.
					raw = raw[len(raw)-1:]
					c0Count = 1
					continue
				}
				return (inner[0] >> 3) & 0x07, nil
			}
		}
	}
	return 0, errors.New("timed out waiting for nRF52 Serial DFU acknowledgement")
}
