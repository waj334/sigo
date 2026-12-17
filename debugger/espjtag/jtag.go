// Package espjtag implements a native zero-OpenOCD GDB RSP debug server for
// Espressif RISC-V targets (such as ESP32-C3, ESP32-C6, and ESP32-H2) over the
// built-in Espressif USB Serial/JTAG peripheral (303a:1001).
package espjtag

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
	EspressifVID       uint16 = 0x303A
	USBJTAGPID         uint16 = 0x1001
	USBJTAGSubClass    uint8  = 0xFF
	USBJTAGProtocol    uint8  = 0x01
	vendJTAGSetDiv     uint8  = 0x00
	vendJTAGSetIO      uint8  = 0x01
	vendDescrJTAGCap   uint16 = 0x2000

	// 4-bit stream commands (packed high-nibble-first, low-nibble-second):
	// CMD_CLK: bit 3 = 0, bit 2 = cap, bit 1 = tms, bit 0 = tdi
	cmdRstLow  uint8 = 0x08
	cmdRstHigh uint8 = 0x09
	cmdFlush   uint8 = 0x0A

	// Known Espressif JTAG IDCODEs:
	IDCODEESP32C3 uint32 = 0x00005C25
	IDCODEESP32C2 uint32 = 0x0000CC25
	IDCODEESP32C6 uint32 = 0x0000DC25
	IDCODEESP32H2 uint32 = 0x00010C25
	IDCODEESP32P4 uint32 = 0x00012C25
	IDCODEESP32S3 uint32 = 0x120034E5 // Xtensa LX7 (requires OpenOCD)
)

// TAP abstracts a low-level JTAG Test Access Port shift engine so the RISC-V
// Debug Module 0.13 engine can run against real USB-JTAG hardware or a mock TAP.
type TAP interface {
	ResetTAP() error
	SetSRST(asserted bool) error
	ReadIDCODE() (uint32, error)
	ShiftIR(ir uint32, bitLen int) (uint32, error)
	ShiftDR(dr uint64, bitLen int) (uint64, error)
	IdleClocks(n int) error
	Label() string
	Close() error
}

// USBTAP drives an Espressif 303a:1001 USB-Serial-JTAG interface over usbtransport.
type USBTAP struct {
	h          usbtransport.Handle
	curIR      uint32
	hasCurIR   bool
	outNibbles []uint8
	capBits    int
}

// HasConnectedDevice reports whether at least one Espressif 303a:1001 USB-JTAG
// interface is currently attached to the host.
func HasConnectedDevice() bool {
	filter := usbtransport.Filter{
		VID:               EspressifVID,
		PID:               USBJTAGPID,
		InterfaceClass:    usbtransport.Uint8Ptr(0xFF),
		InterfaceSubClass: usbtransport.Uint8Ptr(USBJTAGSubClass),
		InterfaceProtocol: usbtransport.Uint8Ptr(USBJTAGProtocol),
		RequireBulkPair:   true,
	}
	devs, err := usbtransport.Enumerate(filter)
	return err == nil && len(devs) > 0
}

// DiscoverAndOpen locates and opens an attached Espressif 303a:1001 USB-JTAG
// interface, configuring its TCK divider for speedKHz (default 5000 kHz).
func DiscoverAndOpen(
	ctx context.Context,
	selector string,
	speedKHz int,
	selectFn programmer.DeviceSelectorFunc,
) (*USBTAP, error) {
	filter := usbtransport.Filter{
		VID:               EspressifVID,
		PID:               USBJTAGPID,
		InterfaceClass:    usbtransport.Uint8Ptr(0xFF),
		InterfaceSubClass: usbtransport.Uint8Ptr(USBJTAGSubClass),
		InterfaceProtocol: usbtransport.Uint8Ptr(USBJTAGProtocol),
		RequireBulkPair:   true,
	}

	devs, err := usbtransport.Enumerate(filter)
	if err != nil {
		return nil, fmt.Errorf("enumerating Espressif USB-JTAG devices: %w", err)
	}

	sel := strings.TrimSpace(selector)
	var matched []usbtransport.DeviceInfo
	for _, d := range devs {
		if sel != "" {
			if !strings.EqualFold(d.Serial, sel) &&
				!strings.EqualFold(d.VIDPID(), sel) &&
				!strings.EqualFold(d.Path, sel) {
				continue
			}
		}
		matched = append(matched, d)
	}
	if len(matched) == 0 {
		if sel != "" {
			return nil, fmt.Errorf("no Espressif USB-JTAG (303a:1001) device matching %q found", sel)
		}
		return nil, errors.New("no Espressif USB-JTAG (303a:1001) device found on USB")
	}

	chosen := matched[0]
	if len(matched) > 1 && sel == "" {
		if selectFn == nil {
			var ids []string
			for _, d := range matched {
				ids = append(ids, fmt.Sprintf("%s (%s)", firstNonEmpty(d.Serial, d.Path), d.VIDPID()))
			}
			return nil, fmt.Errorf("multiple Espressif USB-JTAG devices connected (%s); pass --device-id to select one", strings.Join(ids, ", "))
		}
		cands := make([]programmer.CandidateDevice, len(matched))
		for i, d := range matched {
			id := d.Serial
			if id == "" {
				id = d.Path
			}
			cands[i] = programmer.CandidateDevice{
				ID:      id,
				Port:    d.Path,
				VID:     fmt.Sprintf("%04x", d.VID),
				PID:     fmt.Sprintf("%04x", d.PID),
				Serial:  d.Serial,
				Product: firstNonEmpty(d.Product, "Espressif USB JTAG/serial debug unit"),
				Kind:    "probe",
			}
		}
		picked, sErr := selectFn(ctx, "esp-usb-jtag", cands)
		if sErr != nil {
			return nil, sErr
		}
		for _, d := range matched {
			if d.Serial == picked.ID || d.Path == picked.ID {
				chosen = d
				break
			}
		}
	}

	ifc, ok := filter.MatchDevice(chosen)
	if !ok {
		return nil, fmt.Errorf("Espressif USB-JTAG device %s has no JTAG Vendor Bulk interface", chosen.VIDPID())
	}

	h, err := usbtransport.Open(chosen, ifc.Number)
	if err != nil {
		return nil, err
	}

	tap := &USBTAP{
		h:          h,
		outNibbles: make([]uint8, 0, 256),
	}
	if err := tap.configureClock(speedKHz); err != nil {
		_ = h.Close()
		return nil, err
	}
	// Release SRST and reset TAP state machine into Run-Test/Idle.
	if err := tap.SetSRST(false); err != nil {
		_ = h.Close()
		return nil, err
	}
	if err := tap.ResetTAP(); err != nil {
		_ = h.Close()
		return nil, err
	}
	return tap, nil
}

func (t *USBTAP) Label() string {
	d := t.h.Device()
	if d.Serial != "" {
		return fmt.Sprintf("Espressif USB-JTAG %s [SN:%s] (%s)", d.VIDPID(), d.Serial, d.Path)
	}
	return fmt.Sprintf("Espressif USB-JTAG %s (%s)", d.VIDPID(), d.Path)
}

func (t *USBTAP) Close() error {
	return t.h.Close()
}

func (t *USBTAP) configureClock(speedKHz int) error {
	if speedKHz <= 0 {
		speedKHz = 5000
	}
	// Default capabilities if 0x2000 descriptor query is unsupported: 40 MHz base, div [1..255].
	baseKHz := 40000
	divMin := 1
	divMax := 255

	var capBuf [32]byte
	if n, err := t.h.ControlIn(0x80, 0x06, vendDescrJTAGCap, 0, capBuf[:], time.Second); err == nil && n >= 10 {
		if capBuf[0] == 1 && capBuf[2] == 1 && capBuf[3] >= 8 {
			apb10kHz := int(binary.LittleEndian.Uint16(capBuf[4:6]))
			if apb10kHz > 0 {
				// TCK max base clock is APB / 2 (e.g. 8000 * 10 kHz / 2 = 40000 kHz).
				baseKHz = (apb10kHz * 10) / 2
			}
			if dMin := int(binary.LittleEndian.Uint16(capBuf[6:8])); dMin > 0 {
				divMin = dMin
			}
			if dMax := int(binary.LittleEndian.Uint16(capBuf[8:10])); dMax >= divMin {
				divMax = dMax
			}
		}
	}

	div := (baseKHz + speedKHz - 1) / speedKHz
	if div < divMin {
		div = divMin
	}
	if div > divMax {
		div = divMax
	}
	return t.h.ControlOut(0x40, vendJTAGSetDiv, uint16(div), 0, nil, time.Second)
}

func (t *USBTAP) pushClk(tms, tdi, capture bool) {
	var nib uint8
	if capture {
		nib |= 1 << 2
		t.capBits++
	}
	if tms {
		nib |= 1 << 1
	}
	if tdi {
		nib |= 1 << 0
	}
	t.outNibbles = append(t.outNibbles, nib)
}

func (t *USBTAP) pushNibble(nib uint8) {
	t.outNibbles = append(t.outNibbles, nib&0x0F)
}

func (t *USBTAP) flush() ([]byte, error) {
	if len(t.outNibbles) == 0 {
		return nil, nil
	}
	wantBytes := (t.capBits + 7) / 8
	t.pushNibble(cmdFlush)
	if len(t.outNibbles)%2 == 1 {
		t.pushNibble(cmdFlush)
	}

	wire := make([]byte, len(t.outNibbles)/2)
	for i := range wire {
		wire[i] = (t.outNibbles[i*2] << 4) | (t.outNibbles[i*2+1] & 0x0F)
	}
	t.outNibbles = t.outNibbles[:0]
	t.capBits = 0

	// Drain any stale TDO bytes if no capture was requested before writing.
	if _, err := t.h.BulkWrite(wire, 2*time.Second); err != nil {
		return nil, err
	}
	if wantBytes == 0 {
		return nil, nil
	}

	out := make([]byte, 0, wantBytes)
	var rx [128]byte
	deadline := time.Now().Add(2 * time.Second)
	for len(out) < wantBytes {
		n, err := t.h.BulkRead(rx[:], 250*time.Millisecond)
		if n > 0 {
			out = append(out, rx[:n]...)
			continue
		}
		if err != nil {
			if usbtransport.IsTimeout(err) && time.Now().Before(deadline) {
				continue
			}
			return nil, err
		}
	}
	return out[:wantBytes], nil
}

func (t *USBTAP) SetSRST(asserted bool) error {
	t.outNibbles = t.outNibbles[:0]
	t.capBits = 0
	if asserted {
		t.pushNibble(cmdRstHigh)
	} else {
		t.pushNibble(cmdRstLow)
	}
	_, err := t.flush()
	if asserted {
		t.hasCurIR = false
	}
	return err
}

func (t *USBTAP) ResetTAP() error {
	t.outNibbles = t.outNibbles[:0]
	t.capBits = 0
	// 6 clocks with TMS=1 enters Test-Logic-Reset from any TAP state; TMS=0 enters Run-Test/Idle.
	for range 6 {
		t.pushClk(true, false, false)
	}
	t.pushClk(false, false, false)
	t.hasCurIR = false
	_, err := t.flush()
	return err
}

func (t *USBTAP) IdleClocks(n int) error {
	if n <= 0 {
		return nil
	}
	for range n {
		t.pushClk(false, false, false)
	}
	_, err := t.flush()
	return err
}

func (t *USBTAP) ReadIDCODE() (uint32, error) {
	if err := t.ResetTAP(); err != nil {
		return 0, err
	}
	// After Test-Logic-Reset, IR defaults to IDCODE; shift 32-bit DR directly.
	v, err := t.ShiftDR(0, 32)
	return uint32(v), err
}

func (t *USBTAP) ShiftIR(ir uint32, bitLen int) (uint32, error) {
	if bitLen <= 0 || bitLen > 32 {
		return 0, fmt.Errorf("invalid JTAG IR bit length %d", bitLen)
	}
	if t.hasCurIR && t.curIR == ir {
		return ir, nil
	}
	// From Run-Test/Idle: Select-DR (1) -> Select-IR (1) -> Capture-IR (0) -> Shift-IR (0).
	t.pushClk(true, false, false)
	t.pushClk(true, false, false)
	t.pushClk(false, false, false)
	t.pushClk(false, false, false)

	for i := 0; i < bitLen; i++ {
		tdi := ((ir >> uint(i)) & 1) != 0
		last := i == bitLen-1
		t.pushClk(last, tdi, true) // last bit transitions to Exit1-IR (TMS=1)
	}
	// Exit1-IR -> Update-IR (1) -> Run-Test/Idle (0).
	t.pushClk(true, false, false)
	t.pushClk(false, false, false)

	raw, err := t.flush()
	if err != nil {
		return 0, err
	}
	t.curIR = ir
	t.hasCurIR = true
	return uint32(unpackLSBBits(raw, bitLen)), nil
}

func (t *USBTAP) ShiftDR(dr uint64, bitLen int) (uint64, error) {
	if bitLen <= 0 || bitLen > 64 {
		return 0, fmt.Errorf("invalid JTAG DR bit length %d", bitLen)
	}
	// From Run-Test/Idle: Select-DR (1) -> Capture-DR (0) -> Shift-DR (0).
	t.pushClk(true, false, false)
	t.pushClk(false, false, false)
	t.pushClk(false, false, false)

	for i := 0; i < bitLen; i++ {
		tdi := ((dr >> uint(i)) & 1) != 0
		last := i == bitLen-1
		t.pushClk(last, tdi, true) // last bit transitions to Exit1-DR (TMS=1)
	}
	// Exit1-DR -> Update-DR (1) -> Run-Test/Idle (0).
	t.pushClk(true, false, false)
	t.pushClk(false, false, false)

	raw, err := t.flush()
	if err != nil {
		return 0, err
	}
	return unpackLSBBits(raw, bitLen), nil
}

func unpackLSBBits(raw []byte, bitLen int) uint64 {
	var out uint64
	for i := 0; i < bitLen; i++ {
		byteIdx := i / 8
		bitIdx := uint(i % 8)
		if byteIdx < len(raw) && ((raw[byteIdx]>>bitIdx)&1) != 0 {
			out |= uint64(1) << uint(i)
		}
	}
	return out
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}
