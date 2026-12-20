package cmsisdap

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/debugger/rsp"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

// mockCMSISDAPWire simulates a physical 64-byte CMSIS-DAP v1/v2 firmware at the
// raw USB packet level (Exchange), attached to a simulated ARM Cortex-M7 SoC
// with two APs (AP0 = non-CPU bus, AP1 = Cortex-M7 AHB-AP), FPB v2, DWT, caches,
// FPU, and Thumb `.FLM` algorithm execution in SRAM!
type mockCMSISDAPWire struct {
	mu             sync.Mutex
	pktSize        int
	requireRP2040  bool
	targetSelected bool
	connectedPort  uint8

	dpCtrlStat uint32
	dpSelect   uint32

	// AP1 MEM-AP state:
	csw uint32
	tar uint32

	// Cortex-M7 CoreSight state:
	dhcsr   uint32
	dcrsr   uint32
	dcrdr   uint32
	demcr   uint32
	dfsr    uint32
	fpbCtrl uint32
	fpbComp [8]uint32
	dwtCtrl uint32
	dwtComp [4]uint32
	dwtMask [4]uint32
	dwtFunc [4]uint32

	coreRegs    map[uint16]uint32
	cacheSyncs  int
	sram        map[uint32]byte
	qspiFlash   map[uint32]byte
	flmEntryLog []string
}

func newMockCortexM7Wire(pktSize int) *mockCMSISDAPWire {
	m := &mockCMSISDAPWire{
		pktSize:   pktSize,
		fpbCtrl:   (1 << 28) | (8 << 4), // FPB v2, 8 code comparators
		dwtCtrl:   4 << 28,              // 4 DWT comparators
		coreRegs:  make(map[uint16]uint32),
		sram:      make(map[uint32]byte),
		qspiFlash: make(map[uint32]byte),
	}
	m.coreRegs[13] = 0x20020000 // sp
	m.coreRegs[14] = 0x08000101 // lr
	m.coreRegs[15] = 0x08000200 // pc
	m.coreRegs[16] = 0x01000000 // xpsr
	// Seed Thumb NOP (0xBF00) in SRAM at 0x20010000 and QSPI Flash at 0x90000000..0x90002000 with pre-dirty bytes.
	m.sram[0x20010000] = 0x00
	m.sram[0x20010001] = 0xBF
	for a := uint32(0x90000000); a < 0x90002000; a++ {
		m.qspiFlash[a] = 0xAA
	}
	return m
}

func (m *mockCMSISDAPWire) MaxPacketSize() int { return m.pktSize }
func (m *mockCMSISDAPWire) SetPacketSize(n int) {
	m.mu.Lock()
	m.pktSize = n
	m.mu.Unlock()
}
func (m *mockCMSISDAPWire) Label() string { return "mock-cmsis-dap" }
func (m *mockCMSISDAPWire) Close() error  { return nil }

func (m *mockCMSISDAPWire) Exchange(req []byte, _ time.Duration) ([]byte, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if len(req) == 0 {
		return []byte{dapError}, nil
	}
	switch req[0] {
	case cmdDAPInfo:
		switch req[1] {
		case infoIDPacketSize:
			out := []byte{cmdDAPInfo, 2, 0, 0}
			binary.LittleEndian.PutUint16(out[2:4], uint16(m.pktSize))
			return out, nil
		case infoIDFWVersion:
			s := "2.1.0\x00"
			return append([]byte{cmdDAPInfo, byte(len(s))}, []byte(s)...), nil
		default:
			return []byte{cmdDAPInfo, 0}, nil
		}
	case cmdDAPHostStatus:
		return []byte{cmdDAPHostStatus, dapOK}, nil
	case cmdDAPConnect:
		m.connectedPort = req[1]
		return []byte{cmdDAPConnect, req[1]}, nil
	case cmdDAPDisconnect:
		m.connectedPort = 0
		return []byte{cmdDAPDisconnect, dapOK}, nil
	case cmdDAPSWJClock, cmdDAPSWDConfigure, cmdDAPTransferConfigure, cmdDAPSWJSequence:
		return []byte{req[0], dapOK}, nil
	case cmdDAPSWJPins:
		return []byte{cmdDAPSWJPins, pinNRESET}, nil
	case cmdDAPResetTarget:
		return []byte{cmdDAPResetTarget, dapOK, 1}, nil
	case cmdDAPTransfer:
		count := int(req[2])
		off := 3
		var reads []uint32
		done := 0
		var lastACK uint8 = ACKOK
		for i := 0; i < count && off < len(req); i++ {
			r := req[off]
			off++
			var wval uint32
			if (r & TransferRnW) == 0 {
				wval = binary.LittleEndian.Uint32(req[off : off+4])
				off += 4
			}
			val, ack := m.handleSingleTransferLocked(r, wval)
			lastACK = ack
			if ack != ACKOK {
				break
			}
			done++
			if (r & TransferRnW) != 0 {
				reads = append(reads, val)
			}
		}
		resp := make([]byte, 3+len(reads)*4)
		resp[0] = cmdDAPTransfer
		resp[1] = uint8(done)
		resp[2] = lastACK
		for i, v := range reads {
			binary.LittleEndian.PutUint32(resp[3+i*4:3+(i+1)*4], v)
		}
		return resp, nil

	case cmdDAPTransferBlock:
		count := int(binary.LittleEndian.Uint16(req[2:4]))
		r := req[4]
		if (r & TransferRnW) != 0 {
			reads := make([]uint32, 0, count)
			var lastACK uint8 = ACKOK
			for i := 0; i < count; i++ {
				v, ack := m.handleSingleTransferLocked(r, 0)
				lastACK = ack
				if ack != ACKOK {
					break
				}
				reads = append(reads, v)
			}
			resp := make([]byte, 4+len(reads)*4)
			resp[0] = cmdDAPTransferBlock
			binary.LittleEndian.PutUint16(resp[1:3], uint16(len(reads)))
			resp[3] = lastACK
			for i, v := range reads {
				binary.LittleEndian.PutUint32(resp[4+i*4:4+(i+1)*4], v)
			}
			return resp, nil
		}
		done := 0
		var lastACK uint8 = ACKOK
		for i := 0; i < count; i++ {
			wval := binary.LittleEndian.Uint32(req[5+i*4 : 5+(i+1)*4])
			_, ack := m.handleSingleTransferLocked(r, wval)
			lastACK = ack
			if ack != ACKOK {
				break
			}
			done++
		}
		resp := []byte{cmdDAPTransferBlock, 0, 0, lastACK}
		binary.LittleEndian.PutUint16(resp[1:3], uint16(done))
		return resp, nil
	default:
		return []byte{dapError}, nil
	}
}

func (m *mockCMSISDAPWire) handleSingleTransferLocked(req uint8, wval uint32) (uint32, uint8) {
	isAP := (req & TransferAPnDP) != 0
	isRead := (req & TransferRnW) != 0
	addr := req & 0x0C

	if !isAP && !isRead && addr == (dpTargetSel&0x0C) && wval == rp2040Core0TargetSel {
		m.targetSelected = true
		return 0, ACKNoAck
	}
	if m.requireRP2040 && !m.targetSelected {
		return 0, ACKNoAck
	}

	if !isAP {
		switch addr {
		case 0x00:
			if isRead {
				return 0x6BA02477, ACKOK // Cortex-M7 SW-DP DPIDR
			}
			// ABORT
			m.dpCtrlStat &^= dpCtrlStickyErr
			return 0, ACKOK
		case 0x04:
			if isRead {
				return m.dpCtrlStat, ACKOK
			}
			m.dpCtrlStat = wval
			if (wval & dpCtrlCDBGPWRReq) != 0 {
				m.dpCtrlStat |= dpCtrlCDBGPWRAck
			}
			if (wval & dpCtrlCSYSPWRReq) != 0 {
				m.dpCtrlStat |= dpCtrlCSYSPWRAck
			}
			return 0, ACKOK
		case 0x08:
			if !isRead {
				m.dpSelect = wval
			}
			return 0, ACKOK
		case 0x0C:
			return 0, ACKOK
		}
	}

	// AP access: AP0 is a dummy AP without Cortex-M SCS; AP1 is the Cortex-M7 AHB-AP!
	apSel := uint8((m.dpSelect >> 24) & 0xFF)
	apReg := uint8(m.dpSelect&0xF0) | addr
	if apSel == 0 {
		if isRead && apReg == apIDR {
			return 0x24770011, ACKOK // Class 0x8 MEM-AP, but has no CPUID!
		}
		if isRead && apReg == apCSW {
			return 0x23000002, ACKOK
		}
		if apReg == apDRW {
			return 0, ACKFault
		}
		return 0, ACKOK
	}
	if apSel != 1 {
		return 0, ACKOK
	}

	switch apReg {
	case apIDR:
		return 0x84770001, ACKOK // Class 0x8 AHB-AP
	case apCSW:
		if isRead {
			if m.csw == 0 {
				return 0x23000052, ACKOK
			}
			return m.csw, ACKOK
		}
		m.csw = wval
		return 0, ACKOK
	case apTAR:
		if isRead {
			return m.tar, ACKOK
		}
		m.tar = wval
		return 0, ACKOK
	case apDRW:
		sizeMode := m.csw & 0x07
		autoInc := (m.csw & cswAddrIncSingle) != 0
		curAddr := m.tar

		var val uint32
		var ok bool
		if isRead {
			val, ok = m.busReadLocked(curAddr, sizeMode)
		} else {
			ok = m.busWriteLocked(curAddr, sizeMode, wval)
		}
		if !ok {
			m.dpCtrlStat |= dpCtrlStickyErr
			return 0, ACKFault
		}
		if autoInc {
			step := uint32(1) << sizeMode
			// Enforce real ADIv5 1 KB (0x400) TAR auto-increment wrap!
			m.tar = (m.tar &^ 0x3FF) | ((m.tar + step) & 0x3FF)
		}
		return val, ACKOK
	default:
		return 0, ACKOK
	}
}

func (m *mockCMSISDAPWire) busReadLocked(addr uint32, sizeMode uint32) (uint32, bool) {
	if addr == 0xDEAD0000 {
		return 0, false
	}
	if sizeMode == cswSize32 {
		switch {
		case addr == regCPUID:
			return 0x411FC271, true // ARM Cortex-M7 r1p1
		case addr == regCLIDR:
			return 0x09000003, true // L1 I-Cache + D-Cache present
		case addr == regDHCSR:
			return m.dhcsr | dhcsrSRegRdy, true
		case addr == regDCRDR:
			return m.dcrdr, true
		case addr == regDEMCR:
			return m.demcr, true
		case addr == regDFSR:
			return m.dfsr, true
		case addr == regFPBCtrl:
			return m.fpbCtrl, true
		case addr >= regFPBComp0 && addr < regFPBComp0+32:
			return m.fpbComp[(addr-regFPBComp0)/4], true
		case addr == regDWTCtrl:
			return m.dwtCtrl, true
		case addr >= regDWTComp && addr < regDWTComp+64:
			slot := (addr - regDWTComp) / 16
			switch (addr - regDWTComp) % 16 {
			case 0:
				return m.dwtComp[slot], true
			case 4:
				return m.dwtMask[slot], true
			case 8:
				fn := m.dwtFunc[slot]
				m.dwtFunc[slot] &^= dwtFuncMatched
				return fn, true
			}
		case addr == regFPBLSR || addr == regDWTLSR:
			return 0x03, true
		}
	}

	nBytes := 1 << sizeMode
	var raw [4]byte
	for i := 0; i < nBytes; i++ {
		b, ok := m.memByteReadLocked(addr + uint32(i))
		if !ok {
			return 0, false
		}
		raw[(int(addr)+i)&3] = b
	}
	return binary.LittleEndian.Uint32(raw[:]), true
}

func (m *mockCMSISDAPWire) busWriteLocked(addr uint32, sizeMode uint32, drw uint32) bool {
	if addr == 0xDEAD0000 {
		return false
	}
	if sizeMode == cswSize32 {
		switch {
		case addr == regDHCSR:
			if (drw & 0xFFFF0000) == dhcsrDbgKey {
				m.dhcsr = drw & 0x0000FFFF
				if (drw & dhcsrHalt) != 0 {
					m.dhcsr |= dhcsrSHalt
				} else if (drw & dhcsrStep) != 0 {
					m.coreRegs[15] += 2
					m.dhcsr |= dhcsrSHalt
				} else {
					m.dhcsr &^= dhcsrSHalt
					m.maybeRunFLMAlgorithmLocked()
				}
			}
			return true
		case addr == regDCRDR:
			m.dcrdr = drw
			return true
		case addr == regDCRSR:
			sel := uint16(drw & 0x7F)
			if (drw & dcrsrWrite) != 0 {
				m.coreRegs[sel] = m.dcrdr
			} else {
				m.dcrdr = m.coreRegs[sel]
			}
			return true
		case addr == regDEMCR:
			m.demcr = drw
			return true
		case addr == regDFSR:
			m.dfsr &^= drw
			return true
		case addr == regAIRCR:
			if (drw&0xFFFF0000) == aircrVectKey && (drw&aircrSysResetReq) != 0 {
				m.coreRegs[15] = 0x08000000
				if (m.demcr & demcrVCCoreReset) != 0 {
					m.dhcsr |= dhcsrSHalt
				}
			}
			return true
		case addr == regDCCMVAU || addr == regICIMVAU || addr == regDCCIMVAC || addr == regICIALLU:
			m.cacheSyncs++
			return true
		case addr == regFPBLAR || addr == regDWTLAR:
			return true
		case addr == regFPBCtrl:
			m.fpbCtrl = (m.fpbCtrl & 0xFFFFFFF0) | (drw & 0x1)
			return true
		case addr >= regFPBComp0 && addr < regFPBComp0+32:
			m.fpbComp[(addr-regFPBComp0)/4] = drw
			return true
		case addr >= regDWTComp && addr < regDWTComp+64:
			slot := (addr - regDWTComp) / 16
			switch (addr - regDWTComp) % 16 {
			case 0:
				m.dwtComp[slot] = drw
			case 4:
				m.dwtMask[slot] = drw
			case 8:
				m.dwtFunc[slot] = drw
			}
			return true
		}
	}

	var raw [4]byte
	binary.LittleEndian.PutUint32(raw[:], drw)
	nBytes := 1 << sizeMode
	for i := 0; i < nBytes; i++ {
		a := addr + uint32(i)
		b := raw[(int(addr)+i)&3]
		if !m.memByteWriteLocked(a, b) {
			return false
		}
	}
	return true
}

func (m *mockCMSISDAPWire) memByteReadLocked(addr uint32) (byte, bool) {
	if addr >= 0x20000000 && addr < 0x20040000 {
		return m.sram[addr], true
	}
	if addr >= 0x90000000 && addr < 0x90800000 {
		if b, ok := m.qspiFlash[addr]; ok {
			return b, true
		}
		return 0xFF, true
	}
	if addr >= 0x08000000 && addr < 0x08100000 {
		return 0x00, true
	}
	return 0, false
}

func (m *mockCMSISDAPWire) memByteWriteLocked(addr uint32, b byte) bool {
	if addr >= 0x90000000 && addr < 0x90800000 || addr >= 0x08000000 && addr < 0x08100000 {
		// Read-only XIP/internal Flash ignores direct bus writes (must use .FLM or FPB!).
		return true
	}
	if addr >= 0x20000000 && addr < 0x20040000 {
		m.sram[addr] = b
		return true
	}
	return false
}

// maybeRunFLMAlgorithmLocked simulates Thumb execution of our test .FLM entry
// points staged in SRAM at 0x20000000 (`Init`=+0x00, `UnInit`=+0x10,
// `EraseSector`=+0x20, `ProgramPage`=+0x30) and halts at the `BKPT #0` trampoline in `lr`!
func (m *mockCMSISDAPWire) maybeRunFLMAlgorithmLocked() {
	pc := m.coreRegs[15] &^ 1
	lr := m.coreRegs[14] &^ 1
	if pc < 0x20000000 || pc >= 0x20001000 {
		return
	}
	// Verify BKPT #0 trampoline was placed at lr and PRIMASK == 1!
	if m.sram[lr] != 0x00 || m.sram[lr+1] != 0xBE || (m.coreRegs[dcrsrRegSpecial]&1) == 0 {
		m.coreRegs[0] = 1
		m.dhcsr |= dhcsrSHalt
		return
	}
	// Each synthetic entry point starts with magic byte 0xF1..0xF4 at offset +0x00/+0x10/+0x20/+0x30.
	switch m.sram[pc] {
	case 0xF1: // Init(adr, clk, fnc)
		m.flmEntryLog = append(m.flmEntryLog, "Init")
		m.coreRegs[0] = 0
	case 0xF2: // UnInit(fnc)
		m.flmEntryLog = append(m.flmEntryLog, "UnInit")
		m.coreRegs[0] = 0
	case 0xF3: // EraseSector(adr)
		secAddr := m.coreRegs[0]
		m.flmEntryLog = append(m.flmEntryLog, "EraseSector")
		for a := secAddr; a < secAddr+0x1000; a++ {
			m.qspiFlash[a] = 0xFF
		}
		m.coreRegs[0] = 0
	case 0xF4: // ProgramPage(adr, sz, buf)
		dstAddr := m.coreRegs[0]
		sz := m.coreRegs[1]
		bufAddr := m.coreRegs[2]
		m.flmEntryLog = append(m.flmEntryLog, "ProgramPage")
		for i := uint32(0); i < sz; i++ {
			m.qspiFlash[dstAddr+i] &= m.sram[bufAddr+i] // NOR flash AND semantics (requires EraseSector first!)
		}
		m.coreRegs[0] = 0
	default:
		return
	}
	m.coreRegs[15] = lr
	m.dhcsr |= dhcsrSHalt
}

func buildTestFLMFile(t *testing.T) flm.Loader {
	t.Helper()
	code := make([]byte, 0x40)
	code[0x00] = 0xF1 // Init
	code[0x10] = 0xF2 // UnInit
	code[0x20] = 0xF3 // EraseSector
	code[0x30] = 0xF4 // ProgramPage

	const hdrSz = 160
	desc := make([]byte, hdrSz+16)
	binary.LittleEndian.PutUint16(desc[0:2], 0x0101)
	copy(desc[2:130], "Mock H750 QSPI Loader")
	binary.LittleEndian.PutUint32(desc[132:136], 0x90000000) // BaseAddr
	binary.LittleEndian.PutUint32(desc[136:140], 0x00800000) // Size = 8 MB
	binary.LittleEndian.PutUint32(desc[140:144], 256)        // PageSize = 256
	desc[148] = 0xFF                                         // EmptyValue = 0xFF
	binary.LittleEndian.PutUint32(desc[hdrSz:], 0x1000)      // 4 KB sectors
	binary.LittleEndian.PutUint32(desc[hdrSz+8:], 0xFFFFFFFF)
	binary.LittleEndian.PutUint32(desc[hdrSz+12:], 0xFFFFFFFF)

	syms := map[string]uint32{
		"Init":        0x01,
		"UnInit":      0x11,
		"EraseSector": 0x21,
		"ProgramPage": 0x31,
	}

	var shstr bytes.Buffer
	shstr.WriteByte(0)
	shName := func(s string) uint32 {
		off := uint32(shstr.Len())
		shstr.WriteString(s)
		shstr.WriteByte(0)
		return off
	}
	nCode, nDesc := shName("PrgCode"), shName("DevDscr")
	nSym, nStr, nShstr := shName(".symtab"), shName(".strtab"), shName(".shstrtab")

	var strtab, symtab bytes.Buffer
	strtab.WriteByte(0)
	symtab.Write(make([]byte, 16))
	for name, val := range syms {
		var sym [16]byte
		binary.LittleEndian.PutUint32(sym[0:], uint32(strtab.Len()))
		binary.LittleEndian.PutUint32(sym[4:], val)
		sym[12] = byte(elf.STB_GLOBAL)<<4 | byte(elf.STT_FUNC)
		binary.LittleEndian.PutUint16(sym[14:], 1)
		symtab.Write(sym[:])
		strtab.WriteString(name)
		strtab.WriteByte(0)
	}

	const ehdrSize, shdrSize = 52, 40
	contents := [][]byte{code, desc, symtab.Bytes(), strtab.Bytes(), shstr.Bytes()}
	offsets := make([]uint32, len(contents))
	off := uint32(ehdrSize)
	for i, c := range contents {
		offsets[i] = off
		off += uint32(len(c))
	}
	shoff := (off + 3) &^ 3

	var out bytes.Buffer
	var ehdr [ehdrSize]byte
	copy(ehdr[:], elf.ELFMAG)
	ehdr[4], ehdr[5], ehdr[6] = byte(elf.ELFCLASS32), byte(elf.ELFDATA2LSB), byte(elf.EV_CURRENT)
	binary.LittleEndian.PutUint16(ehdr[16:], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(ehdr[18:], uint16(elf.EM_ARM))
	binary.LittleEndian.PutUint32(ehdr[20:], uint32(elf.EV_CURRENT))
	binary.LittleEndian.PutUint32(ehdr[32:], shoff)
	binary.LittleEndian.PutUint16(ehdr[40:], ehdrSize)
	binary.LittleEndian.PutUint16(ehdr[46:], shdrSize)
	binary.LittleEndian.PutUint16(ehdr[48:], 6)
	binary.LittleEndian.PutUint16(ehdr[50:], 5)
	out.Write(ehdr[:])
	for _, c := range contents {
		out.Write(c)
	}
	out.Write(make([]byte, shoff-off))

	type shdr struct {
		name, typ, flags, addr, link, info, align, entsize uint32
	}
	headers := []shdr{
		{},
		{nCode, uint32(elf.SHT_PROGBITS), uint32(elf.SHF_ALLOC | elf.SHF_EXECINSTR), 0, 0, 0, 4, 0},
		{nDesc, uint32(elf.SHT_PROGBITS), uint32(elf.SHF_ALLOC | elf.SHF_WRITE), 0x1000, 0, 0, 4, 0},
		{nSym, uint32(elf.SHT_SYMTAB), 0, 0, 4, 1, 4, 16},
		{nStr, uint32(elf.SHT_STRTAB), 0, 0, 0, 0, 1, 0},
		{nShstr, uint32(elf.SHT_STRTAB), 0, 0, 0, 0, 1, 0},
	}
	for i, h := range headers {
		var b [shdrSize]byte
		binary.LittleEndian.PutUint32(b[0:], h.name)
		binary.LittleEndian.PutUint32(b[4:], h.typ)
		binary.LittleEndian.PutUint32(b[8:], h.flags)
		binary.LittleEndian.PutUint32(b[12:], h.addr)
		if i > 0 {
			binary.LittleEndian.PutUint32(b[16:], offsets[i-1])
			binary.LittleEndian.PutUint32(b[20:], uint32(len(contents[i-1])))
		}
		binary.LittleEndian.PutUint32(b[24:], h.link)
		binary.LittleEndian.PutUint32(b[28:], h.info)
		binary.LittleEndian.PutUint32(b[32:], h.align)
		binary.LittleEndian.PutUint32(b[36:], h.entsize)
		out.Write(b[:])
	}

	flmPath := filepath.Join(t.TempDir(), "H750_QSPI.FLM")
	if err := os.WriteFile(flmPath, out.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	ldr, err := flm.ParseFile(flmPath)
	if err != nil {
		t.Fatalf("flm.ParseFile: %v", err)
	}
	return ldr
}

func TestCMSISDAPCoreSightAndFLMEndToEnd(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// Use 64-byte CMSIS-DAP v1 packet size to exercise multi-packet chunking & RP2040 multi-drop wake!
	wire := newMockCortexM7Wire(64)
	wire.requireRP2040 = true
	probe, err := newDAPProbe(wire)
	if err != nil {
		t.Fatalf("newDAPProbe: %v", err)
	}

	ldr := buildTestFLMFile(t)

	// Seed pre-existing application state in SRAM at 0x20000010 to verify .FLM restores workspace RAM!
	wire.sram[0x20000010] = 0x5A
	wire.sram[0x20000011] = 0xA5

	spawner := New(Config{
		Target: &elfimg.TargetMetadata{
			Arch:  "thumb2",
			CPU:   "cortex-m7",
			Float: "hardfp",
			Memories: []elfimg.MemoryRegion{
				{Name: "FLASH", Origin: 0x08000000, Size: 0x20000, NonVolatile: true},
				{Name: "SRAM", Origin: 0x20000000, Size: 0x40000, NonVolatile: false},
			},
		},
		Loaders:      []flm.Loader{ldr},
		HaltOnAttach: true,
		OpenProbe: func(_ context.Context) (Probe, error) {
			return probe, nil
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

	rawConn, err := net.DialTimeout("tcp", srv.ClientConnectAddr(), 6*time.Second)
	if err != nil {
		t.Fatalf("net.Dial: %v", err)
	}
	defer rawConn.Close()
	gdb := rsp.NewConn(rawConn)

	// 1. qSupported + QStartNoAckMode + target.xml (m-profile-vfp) + memory-map (includes 0x90000000 .FLM flash!)
	_ = gdb.SendPacketString("qSupported:swbreak+;hwbreak+")
	ev, err := gdb.ReadEvent()
	if err != nil || !strings.Contains(string(ev.Payload), "qXfer:memory-map:read+") {
		t.Fatalf("qSupported = (%q, %v)", ev.Payload, err)
	}
	_ = gdb.SendPacketString("QStartNoAckMode")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("QStartNoAckMode = %q", ev.Payload)
	}
	gdb.SetNoAck(true)

	_ = gdb.SendPacketString("qXfer:features:read:target.xml:0,fff")
	ev, _ = gdb.ReadEvent()
	if !strings.Contains(string(ev.Payload), "org.gnu.gdb.arm.m-profile-vfp") {
		t.Fatalf("target.xml missing m-profile-vfp: %q", ev.Payload)
	}

	_ = gdb.SendPacketString("qXfer:memory-map:read::0,fff")
	ev, _ = gdb.ReadEvent()
	if !strings.Contains(string(ev.Payload), `start="0x90000000"`) {
		t.Fatalf("memory-map missing .FLM external flash region: %q", ev.Payload)
	}

	// 2. GPR + FPU s0/fpscr register read/write
	_ = gdb.SendPacketString("pf") // pc = 0x08000200 -> 00020008
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "00020008" {
		t.Fatalf("pc = %q, want 00020008", ev.Payload)
	}
	_ = gdb.SendPacketString("P11=0000803f") // s0 (reg 17 = 0x11) = 1.0f (0x3f800000)
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("P11 = %q", ev.Payload)
	}
	_ = gdb.SendPacketString("p11")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "0000803f" {
		t.Fatalf("p11 (s0) = %q, want 0000803f", ev.Payload)
	}

	// 3. Memory R/W crossing ADIv5 1 KB (0x400) TAR auto-increment boundary + unaligned byte lanes + E14 fault!
	crossBuf := make([]byte, 65) // 0x200003DF .. 0x20000420 (unaligned start, crosses 0x20000400, unaligned end!)
	for i := range crossBuf {
		crossBuf[i] = byte(0x30 + i)
	}
	_ = gdb.SendPacketString("M200003df,41:" + hex.EncodeToString(crossBuf))
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("M across 1KB TAR boundary = %q", ev.Payload)
	}
	_ = gdb.SendPacketString("m200003df,41")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != hex.EncodeToString(crossBuf) {
		t.Fatalf("m across 1KB TAR boundary mismatch:\ngot  %s\nwant %s", ev.Payload, hex.EncodeToString(crossBuf))
	}

	_ = gdb.SendPacketString("mdead0000,4")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "E14" {
		t.Fatalf("mdead0000 = %q, want E14", ev.Payload)
	}

	// 4. RAM 0xBE00 software breakpoint + Cortex-M7 cache sync + m masking + QSPI FPB v2 promotion + DWT watchpoint
	_ = gdb.SendPacketString("Z0,20010000,2")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("Z0 RAM = %q", ev.Payload)
	}
	_ = gdb.SendPacketString("m20010000,2")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "00bf" {
		t.Fatalf("masked m20010000 = %q, want 00bf", ev.Payload)
	}
	_ = gdb.SendPacketString("Z0,90000100,2") // QSPI XIP -> promoted to FPB v2!
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("Z0 QSPI FPB v2 promotion = %q", ev.Payload)
	}
	_ = gdb.SendPacketString("Z2,20018000,4") // DWT write watchpoint
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("Z2 DWT = %q", ev.Payload)
	}

	// 5. Single-step (vCont;s) advances PC by 2 -> 0x08000202
	_ = gdb.SendPacketString("vCont;s")
	ev, _ = gdb.ReadEvent()
	if !strings.HasPrefix(string(ev.Payload), "T05") {
		t.Fatalf("vCont;s = %q", ev.Payload)
	}
	_ = gdb.SendPacketString("pf")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "02020008" {
		t.Fatalf("post-step pc = %q, want 02020008", ev.Payload)
	}

	// 6. GDB `load` sequence: vFlashErase + vFlashWrite (with binary escaping '#', '$', '}', '*') + vFlashDone!
	payload := []byte("SiGo-FLM-Flash! #$*}*\x00\x7d\x23\x24\x2a-END")
	_ = gdb.SendPacketString("vFlashErase:90000000,1000")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("vFlashErase = %q", ev.Payload)
	}

	escaped := rsp.EscapeBinary(payload)
	vfwPkt := append([]byte("vFlashWrite:90000020:"), escaped...)
	_ = gdb.SendPacket(vfwPkt)
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("vFlashWrite = %q", ev.Payload)
	}

	_ = gdb.SendPacketString("vFlashDone")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("vFlashDone = %q", ev.Payload)
	}

	// Read back flashed QSPI memory at 0x90000020 via GDB `m`!
	_ = gdb.SendPacketString("m90000020," + strings.ToLower(hexByteLen(len(payload))))
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != hex.EncodeToString(payload) {
		t.Fatalf("flashed QSPI readback = %q, want %q", ev.Payload, hex.EncodeToString(payload))
	}
	// Verify surrounding sector bytes were erased to 0xFF (from initial 0xAA) and SRAM backup at 0x20000010 was restored!
	_ = gdb.SendPacketString("m90000000,4")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "ffffffff" {
		t.Fatalf("erased QSPI prefix = %q, want ffffffff", ev.Payload)
	}
	_ = gdb.SendPacketString("m20000010,2")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "5aa5" {
		t.Fatalf("restored SRAM workspace = %q, want 5aa5", ev.Payload)
	}

	// 7. Resume (vCont;c) + async Ctrl-C (0x03) -> T02 SIGINT!
	_ = gdb.SendPacketString("vCont;c")
	time.Sleep(30 * time.Millisecond)
	_ = gdb.SendInterrupt()
	ev, err = gdb.ReadEvent()
	if err != nil || !strings.HasPrefix(string(ev.Payload), "T02") {
		t.Fatalf("Ctrl-C stop reply = (%q, %v), want T02...", ev.Payload, err)
	}

	wire.mu.Lock()
	syncs := wire.cacheSyncs
	logCopy := append([]string(nil), wire.flmEntryLog...)
	wire.mu.Unlock()
	if syncs == 0 {
		t.Fatal("expected Cortex-M7 DCCMVAU/ICIMVAU cache maintenance writes")
	}
	wantLog := "Init,EraseSector,UnInit,Init,ProgramPage,UnInit"
	if strings.Join(logCopy, ",") != wantLog {
		t.Fatalf("FLM call sequence = %q, want %q", strings.Join(logCopy, ","), wantLog)
	}
}

func hexByteLen(n int) string {
	var b [2]byte
	binary.BigEndian.PutUint16(b[:], uint16(n))
	return strings.TrimLeft(hex.EncodeToString(b[:]), "0")
}

func TestCMSISDAPFPBv1AndWatchpointHitStopReply(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	wire := newMockCortexM7Wire(64)
	// Configure FPB v1 (rev 0, 4 comparators) like Cortex-M0+ BPU / Cortex-M4 FPB v1.
	wire.fpbCtrl = 4 << 4
	probe, err := newDAPProbe(wire)
	if err != nil {
		t.Fatalf("newDAPProbe: %v", err)
	}

	spawner := New(Config{
		Target:       &elfimg.TargetMetadata{Arch: "thumb", CPU: "cortex-m0plus"},
		HaltOnAttach: true,
		OpenProbe:    func(_ context.Context) (Probe, error) { return probe, nil },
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

	rawConn, err := net.DialTimeout("tcp", srv.ClientConnectAddr(), 6*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer rawConn.Close()
	gdb := rsp.NewConn(rawConn)

	// Upper halfword FPB v1 breakpoint at 0x08000102 -> REPLACE=0b10 (bit 31), COMP=0x08000100 | 1.
	_ = gdb.SendPacketString("Z1,08000102,2")
	ev, _ := gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("Z1 FPB v1 = %q", ev.Payload)
	}
	wire.mu.Lock()
	comp0 := wire.fpbComp[0]
	wire.mu.Unlock()
	wantComp := (uint32(2) << 30) | 0x08000100 | 1
	if comp0 != wantComp {
		t.Fatalf("FPB v1 comp0 = 0x%08x, want 0x%08x", comp0, wantComp)
	}

	// Hardware breakpoint >= 0x20000000 must fail on FPB v1 so GDB falls back to Z0 software BKPT!
	_ = gdb.SendPacketString("Z1,20010000,2")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "E01" {
		t.Fatalf("Z1 >= 0x20000000 on FPB v1 = %q, want E01", ev.Payload)
	}

	// Program DWT write watchpoint at 0x20018000, resume, and simulate DWT hit!
	_ = gdb.SendPacketString("Z2,20018000,4")
	ev, _ = gdb.ReadEvent()
	if string(ev.Payload) != "OK" {
		t.Fatalf("Z2 = %q", ev.Payload)
	}

	_ = gdb.SendPacketString("vCont;c")
	time.Sleep(10 * time.Millisecond)
	wire.mu.Lock()
	wire.dfsr = dfsrDwtTrap
	wire.dwtFunc[0] |= dwtFuncMatched
	wire.dhcsr |= dhcsrSHalt
	wire.mu.Unlock()

	ev, err = gdb.ReadEvent()
	if err != nil || !strings.Contains(string(ev.Payload), "watch:20018000;") {
		t.Fatalf("watchpoint stop reply = (%q, %v), want T05...watch:20018000;", ev.Payload, err)
	}
}

func TestLiveCMSISDAPHardwareIfPresent(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	probe, err := DiscoverAndOpen(ctx, "", func(_ context.Context, _ string, cands []programmer.CandidateDevice) (programmer.CandidateDevice, error) {
		return cands[0], nil
	})
	if err != nil {
		t.Skipf("no accessible live CMSIS-DAP probe (%v)", err)
	}
	defer probe.Close()

	tgt, err := ConnectTarget(probe, 4000)
	if err != nil {
		t.Fatalf("live ConnectTarget on %s failed: %v", probe.Label(), err)
	}
	t.Logf("live %s -> DPIDR=0x%08x CPUID=0x%08x", probe.Label(), tgt.DPIDR(), tgt.CPUID())
}
