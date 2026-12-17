package espjtag

import (
	"context"
	"encoding/binary"
	"net"
	"strings"
	"sync"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/debugger/rsp"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// mockRISCVDM013TAP simulates an ESP32-C3 JTAG TAP + RISC-V Debug Module 0.13
// (including DTMCS abits=7, DMI registers, abstract GPR/CSR commands, progbuf
// RV32 execution, 4 hardware triggers, and single-step).
type mockRISCVDM013TAP struct {
	mu      sync.Mutex
	idcode  uint32
	curIR   uint32
	dmiResp uint64

	dmcontrol  uint32
	halted     bool
	haveReset  bool
	data0      uint32
	cmdErr     uint32
	progbuf    [8]uint32
	gprs       [32]uint32
	dcsr       uint32
	dpc        uint32
	tselect    uint32
	tdata1     [4]uint32
	tdata2     [4]uint32
	ram        map[uint32]byte
	rom        map[uint32]byte
}

func newMockESP32C3TAP() *mockRISCVDM013TAP {
	m := &mockRISCVDM013TAP{
		idcode: IDCODEESP32C3,
		dpc:    0x42000100,
		ram:    make(map[uint32]byte),
		rom:    make(map[uint32]byte),
	}
	m.gprs[2] = 0x3FCA4000 // sp
	m.gprs[1] = 0x42000080 // ra
	// Seed ROM at 0x42000100 (addi a0, a0, 1 = 0x00150513) and RAM at 0x3FC80000.
	var romInsn [4]byte
	binary.LittleEndian.PutUint32(romInsn[:], 0x00150513)
	for i, b := range romInsn {
		m.rom[0x42000100+uint32(i)] = b
	}
	// Seed RVC nop (0x0001) in writable IRAM at 0x40380000.
	m.ram[0x40380000] = 0x01
	m.ram[0x40380001] = 0x00
	return m
}

func (m *mockRISCVDM013TAP) Label() string             { return "mock-esp32c3-usb-jtag" }
func (m *mockRISCVDM013TAP) Close() error              { return nil }
func (m *mockRISCVDM013TAP) ResetTAP() error           { m.mu.Lock(); m.curIR = irIDCODE; m.mu.Unlock(); return nil }
func (m *mockRISCVDM013TAP) SetSRST(_ bool) error      { return nil }
func (m *mockRISCVDM013TAP) IdleClocks(_ int) error    { return nil }
func (m *mockRISCVDM013TAP) ReadIDCODE() (uint32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.idcode, nil
}

func (m *mockRISCVDM013TAP) ShiftIR(ir uint32, _ int) (uint32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	prev := m.curIR
	m.curIR = ir
	return prev, nil
}

func (m *mockRISCVDM013TAP) ShiftDR(dr uint64, _ int) (uint64, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	switch m.curIR {
	case irIDCODE:
		return uint64(m.idcode), nil
	case irDTMCS:
		// version=1 (0.13), abits=7
		return uint64((7 << dtmcsAbitsShift) | 1), nil
	case irDMI:
		prev := m.dmiResp
		addr := uint32(dr >> 34)
		data := uint32((dr >> 2) & 0xFFFFFFFF)
		op := dr & 0x3
		switch op {
		case dmiOpNOP:
			m.dmiResp = 0
		case dmiOpRead:
			val := m.readDMILocked(addr)
			m.dmiResp = (uint64(val) << 2) | dmiStatOK
		case dmiOpWrite:
			m.writeDMILocked(addr, data)
			m.dmiResp = dmiStatOK
		}
		return prev, nil
	default:
		return 0, nil
	}
}

func (m *mockRISCVDM013TAP) readDMILocked(addr uint32) uint32 {
	switch {
	case addr == dmData0:
		return m.data0
	case addr == dmControl:
		return m.dmcontrol
	case addr == dmStatus:
		st := uint32(2) // DM 0.13
		if m.halted {
			st |= dmstatAllHalted | dmstatAnyHalted
		} else {
			st |= dmstatAllRunning | dmstatAnyRunning | dmstatAllResumeAck | dmstatAnyResumeAck
		}
		if m.haveReset {
			st |= dmstatAnyHaveReset
		}
		return st
	case addr == dmAbstractCS:
		// progbufsize = 8, datacount = 1
		return (8 << 24) | (m.cmdErr << 8) | 1
	case addr >= dmProgBuf0 && addr < dmProgBuf0+8:
		return m.progbuf[addr-dmProgBuf0]
	default:
		return 0
	}
}

func (m *mockRISCVDM013TAP) writeDMILocked(addr uint32, val uint32) {
	switch {
	case addr == dmData0:
		m.data0 = val
	case addr == dmControl:
		m.dmcontrol = val & dmctrlDMActive
		if (val & dmctrlAckHaveReset) != 0 {
			m.haveReset = false
		}
		if (val & dmctrlNDMReset) != 0 {
			m.haveReset = true
			m.dpc = 0x40000000
		}
		if (val & dmctrlHaltReq) != 0 {
			m.halted = true
		} else if (val & dmctrlResumeReq) != 0 {
			if (m.dcsr & dcsrStep) != 0 {
				m.dpc += 4
				m.halted = true
			} else {
				m.halted = false
			}
		}
	case addr == dmAbstractCS:
		if (val & abscsCmdErrMask) != 0 {
			m.cmdErr = 0
		}
	case addr >= dmProgBuf0 && addr < dmProgBuf0+8:
		m.progbuf[addr-dmProgBuf0] = val
	case addr == dmCommand:
		m.execCommandLocked(val)
	}
}

func (m *mockRISCVDM013TAP) execCommandLocked(cmd uint32) {
	transfer := (cmd & (1 << 17)) != 0
	write := (cmd & (1 << 16)) != 0
	postexec := (cmd & (1 << 18)) != 0
	regno := uint16(cmd & 0xFFFF)

	if transfer {
		switch {
		case regno >= regnoGPRBase && regno < regnoGPRBase+32:
			idx := regno - regnoGPRBase
			if write {
				if idx != 0 {
					m.gprs[idx] = m.data0
				}
			} else {
				m.data0 = m.gprs[idx]
			}
		case regno == csrDCSR:
			if write {
				m.dcsr = m.data0
			} else {
				m.data0 = m.dcsr
			}
		case regno == csrDPC:
			if write {
				m.dpc = m.data0
			} else {
				m.data0 = m.dpc
			}
		case regno == csrTSelect:
			if write {
				if m.data0 < 4 {
					m.tselect = m.data0
				}
			} else {
				m.data0 = m.tselect
			}
		case regno == csrTData1:
			if write {
				m.tdata1[m.tselect] = m.data0
			} else {
				m.data0 = m.tdata1[m.tselect]
			}
		case regno == csrTData2:
			if write {
				m.tdata2[m.tselect] = m.data0
			} else {
				m.data0 = m.tdata2[m.tselect]
			}
		default:
			m.cmdErr = 2
			return
		}
	}

	if postexec {
		for _, insn := range m.progbuf {
			switch insn {
			case insnEBREAK, insnFENCEI:
				if insn == insnEBREAK {
					return
				}
			case insnADDIS0By4:
				m.gprs[8] += 4
			case insnLWS1FromS0:
				b0, ok0 := m.readByteLocked(m.gprs[8])
				b1, ok1 := m.readByteLocked(m.gprs[8] + 1)
				b2, ok2 := m.readByteLocked(m.gprs[8] + 2)
				b3, ok3 := m.readByteLocked(m.gprs[8] + 3)
				if !ok0 || !ok1 || !ok2 || !ok3 {
					m.cmdErr = 3
					return
				}
				m.gprs[9] = uint32(b0) | uint32(b1)<<8 | uint32(b2)<<16 | uint32(b3)<<24
			case insnLHUS1FromS0:
				b0, ok0 := m.readByteLocked(m.gprs[8])
				b1, ok1 := m.readByteLocked(m.gprs[8] + 1)
				if !ok0 || !ok1 {
					m.cmdErr = 3
					return
				}
				m.gprs[9] = uint32(b0) | uint32(b1)<<8
			case insnLBUS1FromS0:
				b0, ok0 := m.readByteLocked(m.gprs[8])
				if !ok0 {
					m.cmdErr = 3
					return
				}
				m.gprs[9] = uint32(b0)
			case insnSWS1ToS0:
				if !m.writeByteLocked(m.gprs[8], byte(m.gprs[9])) ||
					!m.writeByteLocked(m.gprs[8]+1, byte(m.gprs[9]>>8)) ||
					!m.writeByteLocked(m.gprs[8]+2, byte(m.gprs[9]>>16)) ||
					!m.writeByteLocked(m.gprs[8]+3, byte(m.gprs[9]>>24)) {
					m.cmdErr = 3
					return
				}
			case insnSHS1ToS0:
				if !m.writeByteLocked(m.gprs[8], byte(m.gprs[9])) ||
					!m.writeByteLocked(m.gprs[8]+1, byte(m.gprs[9]>>8)) {
					m.cmdErr = 3
					return
				}
			case insnSBS1ToS0:
				if !m.writeByteLocked(m.gprs[8], byte(m.gprs[9])) {
					m.cmdErr = 3
					return
				}
			}
		}
	}
}

func (m *mockRISCVDM013TAP) readByteLocked(addr uint32) (byte, bool) {
	if addr == 0xDEAD0000 {
		return 0, false
	}
	if b, ok := m.ram[addr]; ok {
		return b, true
	}
	if b, ok := m.rom[addr]; ok {
		return b, true
	}
	if addr >= 0x3FC80000 && addr < 0x3FCE0000 || addr >= 0x40380000 && addr < 0x403E0000 {
		return 0, true
	}
	if addr >= 0x42000000 && addr < 0x42800000 {
		return 0xFF, true
	}
	return 0, false
}

func (m *mockRISCVDM013TAP) writeByteLocked(addr uint32, b byte) bool {
	if addr >= 0x42000000 && addr < 0x42800000 {
		// Read-only XIP Flash ignores writes (triggers SW->HW breakpoint promotion!).
		return true
	}
	if addr >= 0x3FC80000 && addr < 0x3FCE0000 || addr >= 0x40380000 && addr < 0x403E0000 {
		m.ram[addr] = b
		return true
	}
	return false
}

func TestESPJTAGRISCVServerEndToEnd(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	tap := newMockESP32C3TAP()
	spawner := New(Config{
		Target: &elfimg.TargetMetadata{
			Arch: "riscv32",
			CPU:  "esp32c3",
			Memories: []elfimg.MemoryRegion{
				{Name: "IROM", Origin: 0x42000000, Size: 0x400000, NonVolatile: true},
				{Name: "SRAM", Origin: 0x3FC80000, Size: 0x60000, NonVolatile: false},
			},
		},
		HaltOnAttach: true,
		OpenTAP: func(_ context.Context) (TAP, error) {
			return tap, nil
		},
	})

	srv, err := forward.Start(ctx, forward.Config{
		ListenAddr: "127.0.0.1:0",
		Spawner:    spawner,
	})
	if err != nil {
		t.Fatalf("forward.Start: %v", err)
	}
	defer srv.Close()
	go func() { _ = srv.Serve(ctx) }()

	rawConn, err := net.DialTimeout("tcp", srv.ClientConnectAddr(), 2*time.Second)
	if err != nil {
		t.Fatalf("net.Dial: %v", err)
	}
	defer rawConn.Close()
	gdb := rsp.NewConn(rawConn)

	// 1. qSupported + QStartNoAckMode + target.xml
	if err := gdb.SendPacketString("qSupported:swbreak+;hwbreak+"); err != nil {
		t.Fatal(err)
	}
	ev, err := gdb.ReadEvent()
	if err != nil || !strings.Contains(string(ev.Payload), "qXfer:features:read+") {
		t.Fatalf("qSupported = (%q, %v)", ev.Payload, err)
	}
	_ = gdb.SendPacketString("QStartNoAckMode")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("QStartNoAckMode = %q", ev.Payload)
	}
	gdb.SetNoAck(true)

	_ = gdb.SendPacketString("qXfer:features:read:target.xml:0,7ff")
	ev, _ = gdb.ReadEvent()
	if !strings.Contains(string(ev.Payload), "riscv:rv32") {
		t.Fatalf("target.xml = %q", ev.Payload)
	}

	// 2. Read PC (reg 32 = 0x20) -> 0x42000100 ("00010042")
	_ = gdb.SendPacketString("p20")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "00010042" {
		t.Fatalf("p20 (pc) = %q, want 00010042", ev.Payload)
	}

	// 3. Memory write/read in SRAM + E14 fault on unmapped address
	_ = gdb.SendPacketString("M3fc80010,8:deadbeefcafebabe")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("M reply = %q", ev.Payload)
	}
	_ = gdb.SendPacketString("m3fc80010,8")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "deadbeefcafebabe" {
		t.Fatalf("m reply = %q", ev.Payload)
	}
	_ = gdb.SendPacketString("mdead0000,4")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "E14" {
		t.Fatalf("mdead0000 = %q, want E14", ev.Payload)
	}

	// 4. IRAM software breakpoint (c.ebreak 0x9002) + m read masking + XIP Flash Z0->trigger promotion
	_ = gdb.SendPacketString("Z0,40380000,2")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("Z0 IRAM = %q", ev.Payload)
	}
	_ = gdb.SendPacketString("m40380000,2")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "0100" {
		t.Fatalf("masked m40380000 = %q, want original 0100", ev.Payload)
	}
	_ = gdb.SendPacketString("Z0,42000100,4") // XIP Flash -> promoted to hardware trigger!
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("Z0 XIP Flash promotion = %q", ev.Payload)
	}

	// 5. Single-step (vCont;s) advances PC by 4 -> 0x42000104
	_ = gdb.SendPacketString("vCont;s")
	ev, _ = gdb.ReadEvent()
	if !strings.HasPrefix(string(ev.Payload), "T05") {
		t.Fatalf("vCont;s = %q", ev.Payload)
	}
	_ = gdb.SendPacketString("p20")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "04010042" {
		t.Fatalf("post-step pc = %q, want 04010042", ev.Payload)
	}

	// 6. Resume (vCont;c) + async Ctrl-C (0x03) -> T02 SIGINT!
	_ = gdb.SendPacketString("vCont;c")
	time.Sleep(30 * time.Millisecond)
	_ = gdb.SendInterrupt()
	ev, err = gdb.ReadEvent()
	if err != nil || !strings.HasPrefix(string(ev.Payload), "T02") {
		t.Fatalf("Ctrl-C stop reply = (%q, %v), want T02...", ev.Payload, err)
	}
}

func TestESPJTAGRejectsXtensaESP32S3Cleanly(t *testing.T) {
	tap := newMockESP32C3TAP()
	tap.idcode = IDCODEESP32S3
	_, err := NewDebugModule(tap)
	if err == nil || !strings.Contains(err.Error(), "ESP32-S3") || !strings.Contains(err.Error(), "openocd") {
		t.Fatalf("expected actionable ESP32-S3 OpenOCD message, got: %v", err)
	}
}

func TestLiveUSBJTAGHardwareIfPresent(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	tap, err := DiscoverAndOpen(ctx, "", 5000, func(_ context.Context, _ string, cands []programmer.CandidateDevice) (programmer.CandidateDevice, error) {
		return cands[0], nil
	})
	if err != nil {
		t.Skipf("no accessible live Espressif 303a:1001 USB-JTAG device (%v)", err)
	}
	defer tap.Close()

	idcode, err := tap.ReadIDCODE()
	if err != nil {
		t.Fatalf("live ReadIDCODE failed: %v", err)
	}
	if idcode == 0 || idcode == 0xFFFFFFFF {
		t.Fatalf("live ReadIDCODE returned invalid IDCODE 0x%08x", idcode)
	}
	t.Logf("live %s -> JTAG IDCODE = 0x%08x", tap.Label(), idcode)

	if idcode == IDCODEESP32S3 {
		if _, err := NewDebugModule(tap); err == nil || !strings.Contains(err.Error(), "ESP32-S3") {
			t.Fatalf("expected clean ESP32-S3 Xtensa diagnostic, got %v", err)
		}
	}
}
