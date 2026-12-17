package espjtag

import (
	"encoding/binary"
	"errors"
	"fmt"
	"time"
)

// ErrMemoryFault indicates a target bus or exception error during memory access (maps to RSP E14).
var ErrMemoryFault = errors.New("riscv memory access fault")

const (
	// RISC-V JTAG DTM 5-bit IR instructions:
	irLenRISCV    = 5
	irIDCODE      = 0x01
	irDTMCS       = 0x10
	irDMI         = 0x11

	// DTMCS bitfields:
	dtmcsVersionMask  uint32 = 0x0F
	dtmcsAbitsShift          = 4
	dtmcsAbitsMask    uint32 = 0x3F << dtmcsAbitsShift
	dtmcsIdleShift           = 12
	dtmcsIdleMask     uint32 = 0x07 << dtmcsIdleShift
	dtmcsDMIReset     uint32 = 1 << 16
	dtmcsDMIHardReset uint32 = 1 << 17

	// DMI op codes (bits [1:0]):
	dmiOpNOP     uint64 = 0
	dmiOpRead    uint64 = 1
	dmiOpWrite   uint64 = 2
	dmiStatOK    uint64 = 0
	dmiStatFail  uint64 = 2
	dmiStatBusy  uint64 = 3

	// RISC-V Debug Module 0.13 DMI register addresses:
	dmData0      uint32 = 0x04
	dmControl    uint32 = 0x10
	dmStatus     uint32 = 0x11
	dmHartinfo   uint32 = 0x12
	dmAbstractCS uint32 = 0x16
	dmCommand    uint32 = 0x17
	dmProgBuf0   uint32 = 0x20
	dmSBCS       uint32 = 0x38
	dmSBAddress0 uint32 = 0x39
	dmSBData0    uint32 = 0x3C

	// dmcontrol bitfields:
	dmctrlDMActive     uint32 = 1 << 0
	dmctrlNDMReset     uint32 = 1 << 1
	dmctrlAckHaveReset uint32 = 1 << 28
	dmctrlHartReset    uint32 = 1 << 29
	dmctrlResumeReq    uint32 = 1 << 30
	dmctrlHaltReq      uint32 = 1 << 31

	// dmstatus bitfields:
	dmstatVersionMask  uint32 = 0x0F
	dmstatAnyHalted    uint32 = 1 << 8
	dmstatAllHalted    uint32 = 1 << 9
	dmstatAnyRunning   uint32 = 1 << 10
	dmstatAllRunning   uint32 = 1 << 11
	dmstatAnyResumeAck uint32 = 1 << 16
	dmstatAllResumeAck uint32 = 1 << 17
	dmstatAnyHaveReset uint32 = 1 << 18

	// abstractcs bitfields:
	abscsBusy       uint32 = 1 << 12
	abscsCmdErrShft        = 8
	abscsCmdErrMask uint32 = 0x07 << abscsCmdErrShft

	// sbcs bitfields:
	sbcsErrorMask     uint32 = 0x07 << 12
	sbcsAutoIncrement uint32 = 1 << 16
	sbcsAccess32      uint32 = 1 << 19
	sbcsReadOnAddr    uint32 = 1 << 20
	sbcsBusy          uint32 = 1 << 21
	sbcsBusyError     uint32 = 1 << 22

	// RISC-V Debug & Trigger CSR numbers:
	csrTSelect uint16 = 0x07A0
	csrTData1  uint16 = 0x07A1
	csrTData2  uint16 = 0x07A2
	csrDCSR    uint16 = 0x07B0
	csrDPC     uint16 = 0x07B1

	// dcsr bitfields:
	dcsrStep    uint32 = 1 << 2
	dcsrCauseSh        = 6
	dcsrStepIE  uint32 = 1 << 11
	dcsrEbreakU uint32 = 1 << 12
	dcsrEbreakS uint32 = 1 << 13
	dcsrEbreakM uint32 = 1 << 15

	// RV32 GPR abstract regno base:
	regnoGPRBase uint16 = 0x1000

	// RV32 instructions for progbuf memory access:
	insnEBREAK      uint32 = 0x00100073
	insnCEBREAK     uint16 = 0x9002
	insnLWS1FromS0  uint32 = 0x00042483 // lw   s1, 0(s0)
	insnLHUS1FromS0 uint32 = 0x00045483 // lhu  s1, 0(s0)
	insnLBUS1FromS0 uint32 = 0x00044483 // lbu  s1, 0(s0)
	insnSWS1ToS0    uint32 = 0x00942023 // sw   s1, 0(s0)
	insnSHS1ToS0    uint32 = 0x00941023 // sh   s1, 0(s0)
	insnSBS1ToS0    uint32 = 0x00940023 // sb   s1, 0(s0)
	insnADDIS0By4   uint32 = 0x00440413 // addi s0, s0, 4
	insnFENCEI      uint32 = 0x0000100F // fence.i
)

type TriggerKind uint8

const (
	TriggerExec   TriggerKind = 1 // Z1
	TriggerWrite  TriggerKind = 2 // Z2
	TriggerRead   TriggerKind = 3 // Z3
	TriggerAccess TriggerKind = 4 // Z4
)

type swBP struct {
	addr       uint32
	is16Bit    bool
	orig16     uint16
	orig32     uint32
}

type hwTrigger struct {
	active bool
	addr   uint32
	kind   TriggerKind
}

// DebugModule drives a RISC-V 0.13 Debug Module over a JTAG TAP.
type DebugModule struct {
	tap         TAP
	idcode      uint32
	abits       int
	idleCycles  int
	progBufSize int
	hasSysBus32 bool
	numTriggers int

	swBPs    map[uint32]swBP
	triggers []hwTrigger
}

// NewDebugModule probes the JTAG TAP IDCODE, DTMCS, and RISC-V Debug Module 0.13
// capabilities, rejecting Xtensa targets cleanly with an actionable message.
func NewDebugModule(tap TAP) (*DebugModule, error) {
	idcode, err := tap.ReadIDCODE()
	if err != nil {
		return nil, fmt.Errorf("reading JTAG IDCODE: %w", err)
	}
	if idcode == 0 || idcode == 0xFFFFFFFF {
		return nil, fmt.Errorf("invalid JTAG IDCODE 0x%08x (check USB-JTAG connection or strapping pins)", idcode)
	}
	if idcode == IDCODEESP32S3 {
		return nil, fmt.Errorf(
			"connected Espressif USB-JTAG target is an Xtensa ESP32-S3 (IDCODE 0x%08x); esp-usb-jtag supports RISC-V Debug Module 0.13 targets (ESP32-C3/C6/H2) — use `-p openocd` for ESP32-S3",
			idcode,
		)
	}

	if _, err := tap.ShiftIR(irDTMCS, irLenRISCV); err != nil {
		return nil, err
	}
	dtmcs64, err := tap.ShiftDR(0, 32)
	if err != nil {
		return nil, err
	}
	dtmcs := uint32(dtmcs64)
	ver := dtmcs & dtmcsVersionMask
	if ver != 1 {
		return nil, fmt.Errorf("unsupported RISC-V JTAG DTM version %d in DTMCS=0x%08x (IDCODE=0x%08x); expected 1 (DM 0.13)", ver, dtmcs, idcode)
	}
	abits := int((dtmcs & dtmcsAbitsMask) >> dtmcsAbitsShift)
	if abits < 5 || abits > 16 {
		return nil, fmt.Errorf("invalid RISC-V DMI abits=%d in DTMCS=0x%08x", abits, dtmcs)
	}
	idle := int((dtmcs & dtmcsIdleMask) >> dtmcsIdleShift)

	dm := &DebugModule{
		tap:        tap,
		idcode:     idcode,
		abits:      abits,
		idleCycles: idle,
		swBPs:      make(map[uint32]swBP),
	}

	// Reset DMI sticky state and activate Debug Module (dmcontrol.dmactive = 1).
	_ = dm.resetDMI()
	if err := dm.WriteDMI(dmControl, dmctrlDMActive); err != nil {
		return nil, fmt.Errorf("activating RISC-V Debug Module: %w", err)
	}
	ctrl, err := dm.ReadDMI(dmControl)
	if err != nil || (ctrl&dmctrlDMActive) == 0 {
		return nil, fmt.Errorf("RISC-V Debug Module failed to activate (dmcontrol=0x%08x, err=%v)", ctrl, err)
	}

	status, err := dm.ReadDMI(dmStatus)
	if err != nil {
		return nil, err
	}
	if dmVer := status & dmstatVersionMask; dmVer != 2 && dmVer != 3 {
		return nil, fmt.Errorf("unsupported RISC-V Debug Module version %d (dmstatus=0x%08x)", dmVer, status)
	}
	if (status & dmstatAnyHaveReset) != 0 {
		_ = dm.WriteDMI(dmControl, dmctrlDMActive|dmctrlAckHaveReset)
	}

	abscs, err := dm.ReadDMI(dmAbstractCS)
	if err != nil {
		return nil, err
	}
	dm.progBufSize = int((abscs >> 24) & 0x1F)
	if (abscs & abscsCmdErrMask) != 0 {
		_ = dm.WriteDMI(dmAbstractCS, abscsCmdErrMask)
	}

	if sbcs, err := dm.ReadDMI(dmSBCS); err == nil && (sbcs>>29) != 0 && (sbcs&sbcsAccess32) != 0 {
		dm.hasSysBus32 = true
		if (sbcs & (sbcsErrorMask | sbcsBusyError)) != 0 {
			_ = dm.WriteDMI(dmSBCS, sbcsErrorMask|sbcsBusyError)
		}
	}

	return dm, nil
}

func (dm *DebugModule) IDCODE() uint32 { return dm.idcode }

func (dm *DebugModule) resetDMI() error {
	if _, err := dm.tap.ShiftIR(irDTMCS, irLenRISCV); err != nil {
		return err
	}
	_, err := dm.tap.ShiftDR(uint64(dtmcsDMIReset), 32)
	return err
}

func (dm *DebugModule) dmiOp(addr uint32, data uint32, op uint64) (uint32, error) {
	if _, err := dm.tap.ShiftIR(irDMI, irLenRISCV); err != nil {
		return 0, err
	}
	bitLen := dm.abits + 34
	req := (uint64(addr) << 34) | (uint64(data) << 2) | (op & 0x3)

	for attempt := 0; attempt < 32; attempt++ {
		if _, err := dm.tap.ShiftDR(req, bitLen); err != nil {
			return 0, err
		}
		if dm.idleCycles > 0 {
			if err := dm.tap.IdleClocks(dm.idleCycles); err != nil {
				return 0, err
			}
		}
		resp, err := dm.tap.ShiftDR(dmiOpNOP, bitLen)
		if err != nil {
			return 0, err
		}
		stat := resp & 0x3
		switch stat {
		case dmiStatOK:
			return uint32((resp >> 2) & 0xFFFFFFFF), nil
		case dmiStatBusy:
			_ = dm.resetDMI()
			if _, err := dm.tap.ShiftIR(irDMI, irLenRISCV); err != nil {
				return 0, err
			}
			_ = dm.tap.IdleClocks(8)
			continue
		default:
			_ = dm.resetDMI()
			return 0, fmt.Errorf("RISC-V DMI transaction failed (addr=0x%02x, op=%d, stat=%d)", addr, op, stat)
		}
	}
	return 0, fmt.Errorf("RISC-V DMI transaction timed out busy (addr=0x%02x)", addr)
}

func (dm *DebugModule) ReadDMI(addr uint32) (uint32, error) {
	return dm.dmiOp(addr, 0, dmiOpRead)
}

func (dm *DebugModule) WriteDMI(addr uint32, val uint32) error {
	_, err := dm.dmiOp(addr, val, dmiOpWrite)
	return err
}

func (dm *DebugModule) IsHalted() (bool, error) {
	st, err := dm.ReadDMI(dmStatus)
	if err != nil {
		return false, err
	}
	if (st & dmstatAnyHaveReset) != 0 {
		_ = dm.WriteDMI(dmControl, dmctrlDMActive|dmctrlAckHaveReset)
	}
	return (st & dmstatAllHalted) != 0, nil
}

func (dm *DebugModule) Halt() error {
	if err := dm.WriteDMI(dmControl, dmctrlDMActive|dmctrlHaltReq); err != nil {
		return err
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		st, err := dm.ReadDMI(dmStatus)
		if err != nil {
			return err
		}
		if (st & dmstatAllHalted) != 0 {
			break
		}
		if time.Now().After(deadline) {
			_ = dm.WriteDMI(dmControl, dmctrlDMActive)
			return errors.New("timed out waiting for RISC-V hart to halt")
		}
		time.Sleep(2 * time.Millisecond)
	}
	if err := dm.WriteDMI(dmControl, dmctrlDMActive); err != nil {
		return err
	}
	return dm.onHaltedSetup()
}

func (dm *DebugModule) onHaltedSetup() error {
	// Ensure ebreak enters Debug Mode rather than M-mode trap handler.
	dcsr, err := dm.ReadCSR(csrDCSR)
	if err == nil {
		want := (dcsr | dcsrEbreakM | dcsrEbreakU) &^ dcsrStep
		if want != dcsr {
			_ = dm.WriteCSR(csrDCSR, want)
		}
	}
	if dm.numTriggers == 0 {
		dm.probeTriggers()
	}
	return nil
}

func (dm *DebugModule) Resume() error {
	dcsr, err := dm.ReadCSR(csrDCSR)
	if err == nil && (dcsr&dcsrStep) != 0 {
		_ = dm.WriteCSR(csrDCSR, dcsr&^dcsrStep)
	}
	if err := dm.WriteDMI(dmControl, dmctrlDMActive|dmctrlResumeReq); err != nil {
		return err
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		st, err := dm.ReadDMI(dmStatus)
		if err != nil {
			return err
		}
		if (st & dmstatAllResumeAck) != 0 {
			break
		}
		if time.Now().After(deadline) {
			return errors.New("timed out waiting for RISC-V hart resumeack")
		}
		time.Sleep(2 * time.Millisecond)
	}
	return dm.WriteDMI(dmControl, dmctrlDMActive)
}

func (dm *DebugModule) Step() error {
	pc, err := dm.ReadPC()
	if err != nil {
		return err
	}

	// Temporarily bypass an active software or hardware breakpoint at current PC.
	var bypassedSW *swBP
	if bp, ok := dm.swBPs[pc]; ok {
		cp := bp
		bypassedSW = &cp
		_ = dm.restoreSWBPBytes(cp)
	}
	bypassedTrigSlot := -1
	for i, tr := range dm.triggers {
		if tr.active && tr.kind == TriggerExec && tr.addr == pc {
			bypassedTrigSlot = i
			_ = dm.programTriggerSlot(i, hwTrigger{})
			break
		}
	}
	defer func() {
		if bypassedSW != nil {
			_ = dm.patchSWBPBytes(*bypassedSW)
		}
		if bypassedTrigSlot >= 0 {
			_ = dm.programTriggerSlot(bypassedTrigSlot, dm.triggers[bypassedTrigSlot])
		}
	}()

	dcsr, err := dm.ReadCSR(csrDCSR)
	if err != nil {
		return err
	}
	// Set dcsr.step = 1 and clear stepie so interrupts do not hijack single-stepping.
	stepDCSR := (dcsr | dcsrEbreakM | dcsrEbreakU | dcsrStep) &^ dcsrStepIE
	if err := dm.WriteCSR(csrDCSR, stepDCSR); err != nil {
		return err
	}

	if err := dm.WriteDMI(dmControl, dmctrlDMActive|dmctrlResumeReq); err != nil {
		return err
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		st, err := dm.ReadDMI(dmStatus)
		if err != nil {
			return err
		}
		if (st & dmstatAllHalted) != 0 {
			break
		}
		if time.Now().After(deadline) {
			return errors.New("timed out waiting for RISC-V single-step completion")
		}
		time.Sleep(time.Millisecond)
	}
	_ = dm.WriteDMI(dmControl, dmctrlDMActive)
	_ = dm.WriteCSR(csrDCSR, (dcsr|dcsrEbreakM|dcsrEbreakU)&^dcsrStep)
	return nil
}

func (dm *DebugModule) ResetAndHalt() error {
	// Assert ndmreset + haltreq so hart halts at reset vector upon release.
	if err := dm.WriteDMI(dmControl, dmctrlDMActive|dmctrlNDMReset|dmctrlHaltReq); err != nil {
		return err
	}
	time.Sleep(20 * time.Millisecond)
	if err := dm.WriteDMI(dmControl, dmctrlDMActive|dmctrlHaltReq|dmctrlAckHaveReset); err != nil {
		return err
	}
	return dm.Halt()
}

func (dm *DebugModule) execAbstractCmd(cmd uint32) error {
	if err := dm.WriteDMI(dmCommand, cmd); err != nil {
		return err
	}
	for range 64 {
		abscs, err := dm.ReadDMI(dmAbstractCS)
		if err != nil {
			return err
		}
		if (abscs & abscsBusy) != 0 {
			continue
		}
		cmdErr := (abscs & abscsCmdErrMask) >> abscsCmdErrShft
		if cmdErr != 0 {
			_ = dm.WriteDMI(dmAbstractCS, abscsCmdErrMask)
			if cmdErr == 3 || cmdErr == 5 {
				return ErrMemoryFault
			}
			return fmt.Errorf("RISC-V abstract command 0x%08x failed (cmderr=%d)", cmd, cmdErr)
		}
		return nil
	}
	return errors.New("RISC-V abstract command timed out busy")
}

func (dm *DebugModule) ReadRegNo(regno uint16) (uint32, error) {
	// Access Register: aarsize=2 (32-bit), transfer=1, write=0
	cmd := (uint32(2) << 20) | (1 << 17) | uint32(regno)
	if err := dm.execAbstractCmd(cmd); err != nil {
		return 0, err
	}
	return dm.ReadDMI(dmData0)
}

func (dm *DebugModule) WriteRegNo(regno uint16, val uint32) error {
	if err := dm.WriteDMI(dmData0, val); err != nil {
		return err
	}
	// Access Register: aarsize=2 (32-bit), transfer=1, write=1
	cmd := (uint32(2) << 20) | (1 << 17) | (1 << 16) | uint32(regno)
	return dm.execAbstractCmd(cmd)
}

func (dm *DebugModule) ReadGPR(idx int) (uint32, error) {
	if idx == 0 {
		return 0, nil
	}
	if idx < 0 || idx > 31 {
		return 0, fmt.Errorf("invalid RV32 GPR x%d", idx)
	}
	return dm.ReadRegNo(regnoGPRBase + uint16(idx))
}

func (dm *DebugModule) WriteGPR(idx int, val uint32) error {
	if idx == 0 {
		return nil
	}
	if idx < 0 || idx > 31 {
		return fmt.Errorf("invalid RV32 GPR x%d", idx)
	}
	return dm.WriteRegNo(regnoGPRBase+uint16(idx), val)
}

func (dm *DebugModule) ReadCSR(csr uint16) (uint32, error) {
	return dm.ReadRegNo(csr)
}

func (dm *DebugModule) WriteCSR(csr uint16, val uint32) error {
	return dm.WriteRegNo(csr, val)
}

func (dm *DebugModule) ReadPC() (uint32, error) {
	return dm.ReadCSR(csrDPC)
}

func (dm *DebugModule) WritePC(pc uint32) error {
	return dm.WriteCSR(csrDPC, pc)
}

func (dm *DebugModule) execFenceI() {
	if dm.progBufSize >= 2 {
		_ = dm.WriteDMI(dmProgBuf0, insnFENCEI)
		_ = dm.WriteDMI(dmProgBuf0+1, insnEBREAK)
		_ = dm.execAbstractCmd(1 << 18) // postexec only
	}
}

func (dm *DebugModule) readMemoryRaw(addr uint32, dst []byte) error {
	if len(dst) == 0 {
		return nil
	}
	// Fast path: 32-bit aligned bulk System Bus reads if supported by silicon.
	if dm.hasSysBus32 && (addr&3) == 0 && (len(dst)&3) == 0 {
		if err := dm.readSysBusWords(addr, dst); err == nil {
			return nil
		}
	}
	return dm.readProgBuf(addr, dst)
}

func (dm *DebugModule) writeMemoryRaw(addr uint32, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	if dm.hasSysBus32 && (addr&3) == 0 && (len(src)&3) == 0 {
		if err := dm.writeSysBusWords(addr, src); err == nil {
			return nil
		}
	}
	return dm.writeProgBuf(addr, src)
}

func (dm *DebugModule) waitSysBusIdle() error {
	for range 64 {
		sbcs, err := dm.ReadDMI(dmSBCS)
		if err != nil {
			return err
		}
		if (sbcs & sbcsBusy) != 0 {
			continue
		}
		if (sbcs & (sbcsErrorMask | sbcsBusyError)) != 0 {
			_ = dm.WriteDMI(dmSBCS, sbcsErrorMask|sbcsBusyError)
			return ErrMemoryFault
		}
		return nil
	}
	return errors.New("RISC-V system bus timed out busy")
}

func (dm *DebugModule) readSysBusWords(addr uint32, dst []byte) error {
	cfg := (uint32(2) << 17) | sbcsReadOnAddr | sbcsAutoIncrement // sbaccess=2 (32-bit)
	if len(dst) == 4 {
		cfg = (uint32(2) << 17) | sbcsReadOnAddr
	} else {
		// Also enable sbreadondata (bit 15) for streaming multi-word reads.
		cfg |= 1 << 15
	}
	if err := dm.WriteDMI(dmSBCS, cfg|sbcsErrorMask|sbcsBusyError); err != nil {
		return err
	}
	if err := dm.WriteDMI(dmSBAddress0, addr); err != nil {
		return err
	}
	words := len(dst) / 4
	for i := 0; i < words; i++ {
		if i == words-1 && words > 1 {
			// Clear sbreadondata before reading the final word so it doesn't prefetch past end.
			_ = dm.WriteDMI(dmSBCS, (uint32(2)<<17))
		}
		if err := dm.waitSysBusIdle(); err != nil {
			return err
		}
		w, err := dm.ReadDMI(dmSBData0)
		if err != nil {
			return err
		}
		binary.LittleEndian.PutUint32(dst[i*4:(i+1)*4], w)
	}
	return dm.waitSysBusIdle()
}

func (dm *DebugModule) writeSysBusWords(addr uint32, src []byte) error {
	cfg := (uint32(2) << 17) | sbcsAutoIncrement
	if err := dm.WriteDMI(dmSBCS, cfg|sbcsErrorMask|sbcsBusyError); err != nil {
		return err
	}
	if err := dm.WriteDMI(dmSBAddress0, addr); err != nil {
		return err
	}
	for off := 0; off < len(src); off += 4 {
		w := binary.LittleEndian.Uint32(src[off : off+4])
		if err := dm.WriteDMI(dmSBData0, w); err != nil {
			return err
		}
		if err := dm.waitSysBusIdle(); err != nil {
			return err
		}
	}
	return nil
}

func (dm *DebugModule) readProgBuf(addr uint32, dst []byte) error {
	if dm.progBufSize < 2 {
		return errors.New("RISC-V Debug Module has insufficient progbufsize for memory access")
	}
	savedS0, err := dm.ReadGPR(8)
	if err != nil {
		return err
	}
	savedS1, err := dm.ReadGPR(9)
	if err != nil {
		return err
	}
	defer func() {
		_ = dm.WriteGPR(8, savedS0)
		_ = dm.WriteGPR(9, savedS1)
	}()

	off := 0
	// Fast streaming 32-bit loop when progbufSize >= 3 and aligned.
	if dm.progBufSize >= 3 && (addr&3) == 0 && len(dst) >= 4 {
		_ = dm.WriteDMI(dmProgBuf0, insnLWS1FromS0)
		_ = dm.WriteDMI(dmProgBuf0+1, insnADDIS0By4)
		_ = dm.WriteDMI(dmProgBuf0+2, insnEBREAK)
		if err := dm.WriteGPR(8, addr); err != nil {
			return err
		}
		// Prime first word into s1.
		if err := dm.execAbstractCmd(1 << 18); err != nil {
			return err
		}
		words := len(dst) / 4
		for i := 0; i < words; i++ {
			if i < words-1 {
				// Read s1 into data0 AND post-execute progbuf for next word in one DMI command!
				cmd := (uint32(2) << 20) | (1 << 18) | (1 << 17) | uint32(regnoGPRBase+9)
				if err := dm.execAbstractCmd(cmd); err != nil {
					return err
				}
				w, err := dm.ReadDMI(dmData0)
				if err != nil {
					return err
				}
				binary.LittleEndian.PutUint32(dst[off:off+4], w)
			} else {
				w, err := dm.ReadGPR(9)
				if err != nil {
					return err
				}
				binary.LittleEndian.PutUint32(dst[off:off+4], w)
			}
			off += 4
		}
	}

	// Remaining unaligned / tail bytes.
	if off < len(dst) {
		_ = dm.WriteDMI(dmProgBuf0+1, insnEBREAK)
		for off < len(dst) {
			cur := addr + uint32(off)
			rem := len(dst) - off
			if (cur&3) == 0 && rem >= 4 {
				_ = dm.WriteDMI(dmProgBuf0, insnLWS1FromS0)
				if err := dm.WriteGPR(8, cur); err != nil {
					return err
				}
				if err := dm.execAbstractCmd(1 << 18); err != nil {
					return err
				}
				w, err := dm.ReadGPR(9)
				if err != nil {
					return err
				}
				binary.LittleEndian.PutUint32(dst[off:off+4], w)
				off += 4
			} else if (cur&1) == 0 && rem >= 2 {
				_ = dm.WriteDMI(dmProgBuf0, insnLHUS1FromS0)
				if err := dm.WriteGPR(8, cur); err != nil {
					return err
				}
				if err := dm.execAbstractCmd(1 << 18); err != nil {
					return err
				}
				w, err := dm.ReadGPR(9)
				if err != nil {
					return err
				}
				binary.LittleEndian.PutUint16(dst[off:off+2], uint16(w))
				off += 2
			} else {
				_ = dm.WriteDMI(dmProgBuf0, insnLBUS1FromS0)
				if err := dm.WriteGPR(8, cur); err != nil {
					return err
				}
				if err := dm.execAbstractCmd(1 << 18); err != nil {
					return err
				}
				w, err := dm.ReadGPR(9)
				if err != nil {
					return err
				}
				dst[off] = byte(w)
				off++
			}
		}
	}
	return nil
}

func (dm *DebugModule) writeProgBuf(addr uint32, src []byte) error {
	if dm.progBufSize < 2 {
		return errors.New("RISC-V Debug Module has insufficient progbufsize for memory access")
	}
	savedS0, err := dm.ReadGPR(8)
	if err != nil {
		return err
	}
	savedS1, err := dm.ReadGPR(9)
	if err != nil {
		return err
	}
	defer func() {
		_ = dm.WriteGPR(8, savedS0)
		_ = dm.WriteGPR(9, savedS1)
	}()

	off := 0
	if dm.progBufSize >= 3 && (addr&3) == 0 && len(src) >= 4 {
		_ = dm.WriteDMI(dmProgBuf0, insnSWS1ToS0)
		_ = dm.WriteDMI(dmProgBuf0+1, insnADDIS0By4)
		_ = dm.WriteDMI(dmProgBuf0+2, insnEBREAK)
		if err := dm.WriteGPR(8, addr); err != nil {
			return err
		}
		for off+4 <= len(src) {
			w := binary.LittleEndian.Uint32(src[off : off+4])
			if err := dm.WriteDMI(dmData0, w); err != nil {
				return err
			}
			// Write data0 -> s1 AND postexec progbuf in one DMI command.
			cmd := (uint32(2) << 20) | (1 << 18) | (1 << 17) | (1 << 16) | uint32(regnoGPRBase+9)
			if err := dm.execAbstractCmd(cmd); err != nil {
				return err
			}
			off += 4
		}
	}

	if off < len(src) {
		_ = dm.WriteDMI(dmProgBuf0+1, insnEBREAK)
		for off < len(src) {
			cur := addr + uint32(off)
			rem := len(src) - off
			if (cur&3) == 0 && rem >= 4 {
				_ = dm.WriteDMI(dmProgBuf0, insnSWS1ToS0)
				if err := dm.WriteGPR(8, cur); err != nil {
					return err
				}
				if err := dm.WriteGPR(9, binary.LittleEndian.Uint32(src[off:off+4])); err != nil {
					return err
				}
				if err := dm.execAbstractCmd(1 << 18); err != nil {
					return err
				}
				off += 4
			} else if (cur&1) == 0 && rem >= 2 {
				_ = dm.WriteDMI(dmProgBuf0, insnSHS1ToS0)
				if err := dm.WriteGPR(8, cur); err != nil {
					return err
				}
				if err := dm.WriteGPR(9, uint32(binary.LittleEndian.Uint16(src[off:off+2]))); err != nil {
					return err
				}
				if err := dm.execAbstractCmd(1 << 18); err != nil {
					return err
				}
				off += 2
			} else {
				_ = dm.WriteDMI(dmProgBuf0, insnSBS1ToS0)
				if err := dm.WriteGPR(8, cur); err != nil {
					return err
				}
				if err := dm.WriteGPR(9, uint32(src[off])); err != nil {
					return err
				}
				if err := dm.execAbstractCmd(1 << 18); err != nil {
					return err
				}
				off++
			}
		}
	}
	return nil
}

// ReadMemory reads target bytes and masks any active software breakpoints.
func (dm *DebugModule) ReadMemory(addr uint32, dst []byte) error {
	if err := dm.readMemoryRaw(addr, dst); err != nil {
		return err
	}
	end := addr + uint32(len(dst))
	for bpAddr, bp := range dm.swBPs {
		var orig [4]byte
		bpLen := uint32(4)
		if bp.is16Bit {
			bpLen = 2
			binary.LittleEndian.PutUint16(orig[:2], bp.orig16)
		} else {
			binary.LittleEndian.PutUint32(orig[:4], bp.orig32)
		}
		for i := uint32(0); i < bpLen; i++ {
			a := bpAddr + i
			if a >= addr && a < end {
				dst[a-addr] = orig[i]
			}
		}
	}
	return nil
}

// WriteMemory writes target bytes while keeping active software breakpoints intact.
func (dm *DebugModule) WriteMemory(addr uint32, src []byte) error {
	if err := dm.writeMemoryRaw(addr, src); err != nil {
		return err
	}
	end := addr + uint32(len(src))
	repatched := false
	for bpAddr, bp := range dm.swBPs {
		bpLen := uint32(4)
		if bp.is16Bit {
			bpLen = 2
		}
		if bpAddr+bpLen <= addr || bpAddr >= end {
			continue
		}
		var orig [4]byte
		if bp.is16Bit {
			binary.LittleEndian.PutUint16(orig[:2], bp.orig16)
		} else {
			binary.LittleEndian.PutUint32(orig[:4], bp.orig32)
		}
		for i := uint32(0); i < bpLen; i++ {
			a := bpAddr + i
			if a >= addr && a < end {
				orig[i] = src[a-addr]
			}
		}
		if bp.is16Bit {
			bp.orig16 = binary.LittleEndian.Uint16(orig[:2])
		} else {
			bp.orig32 = binary.LittleEndian.Uint32(orig[:4])
		}
		dm.swBPs[bpAddr] = bp
		_ = dm.patchSWBPBytes(bp)
		repatched = true
	}
	if repatched {
		dm.execFenceI()
	}
	return nil
}

func (dm *DebugModule) patchSWBPBytes(bp swBP) error {
	var raw [4]byte
	if bp.is16Bit {
		binary.LittleEndian.PutUint16(raw[:2], insnCEBREAK)
		if err := dm.writeMemoryRaw(bp.addr, raw[:2]); err != nil {
			return err
		}
	} else {
		binary.LittleEndian.PutUint32(raw[:4], insnEBREAK)
		if err := dm.writeMemoryRaw(bp.addr, raw[:4]); err != nil {
			return err
		}
	}
	dm.execFenceI()
	return nil
}

func (dm *DebugModule) restoreSWBPBytes(bp swBP) error {
	var raw [4]byte
	if bp.is16Bit {
		binary.LittleEndian.PutUint16(raw[:2], bp.orig16)
		if err := dm.writeMemoryRaw(bp.addr, raw[:2]); err != nil {
			return err
		}
	} else {
		binary.LittleEndian.PutUint32(raw[:4], bp.orig32)
		if err := dm.writeMemoryRaw(bp.addr, raw[:4]); err != nil {
			return err
		}
	}
	dm.execFenceI()
	return nil
}

func (dm *DebugModule) InsertSWBreakpoint(addr uint32, kind uint32) error {
	if _, exists := dm.swBPs[addr]; exists {
		return nil
	}
	is16 := kind == 2
	var buf [4]byte
	readLen := 4
	if is16 {
		readLen = 2
	}
	if err := dm.readMemoryRaw(addr, buf[:readLen]); err != nil {
		// Fall back to hardware trigger if address is non-readable/XIP.
		return dm.InsertHWTrigger(addr, TriggerExec)
	}
	// Auto-detect RVC 16-bit compressed instruction (bits [1:0] != 0b11).
	if (buf[0] & 0x3) != 0x3 {
		is16 = true
	}
	bp := swBP{
		addr:    addr,
		is16Bit: is16,
		orig16:  binary.LittleEndian.Uint16(buf[:2]),
	}
	if !is16 {
		bp.orig32 = binary.LittleEndian.Uint32(buf[:4])
	}

	if err := dm.patchSWBPBytes(bp); err != nil {
		return dm.InsertHWTrigger(addr, TriggerExec)
	}
	// Verify readback to detect read-only XIP Flash and promote to hardware trigger.
	var verify [4]byte
	if is16 {
		if err := dm.readMemoryRaw(addr, verify[:2]); err != nil || binary.LittleEndian.Uint16(verify[:2]) != insnCEBREAK {
			return dm.InsertHWTrigger(addr, TriggerExec)
		}
	} else {
		if err := dm.readMemoryRaw(addr, verify[:4]); err != nil || binary.LittleEndian.Uint32(verify[:4]) != insnEBREAK {
			return dm.InsertHWTrigger(addr, TriggerExec)
		}
	}
	dm.swBPs[addr] = bp
	return nil
}

func (dm *DebugModule) RemoveSWBreakpoint(addr uint32) error {
	if bp, ok := dm.swBPs[addr]; ok {
		delete(dm.swBPs, addr)
		return dm.restoreSWBPBytes(bp)
	}
	return dm.RemoveHWTrigger(addr, TriggerExec)
}

func (dm *DebugModule) probeTriggers() {
	var count int
	for i := 0; i < 16; i++ {
		if err := dm.WriteCSR(csrTSelect, uint32(i)); err != nil {
			break
		}
		got, err := dm.ReadCSR(csrTSelect)
		if err != nil || int(got) != i {
			break
		}
		_ = dm.WriteCSR(csrTData1, 0)
		count++
	}
	dm.numTriggers = count
	dm.triggers = make([]hwTrigger, count)
}

func encodeMControl(kind TriggerKind) uint32 {
	// RV32 mcontrol (type=2 at bits [31:28], dmode=1 at bit 27, action=1 [enter Debug Mode] at bit 12, m=1 bit 6, u=1 bit 3):
	base := (uint32(2) << 28) | (1 << 27) | (1 << 12) | (1 << 6) | (1 << 3)
	switch kind {
	case TriggerExec:
		return base | (1 << 2)
	case TriggerWrite:
		return base | (1 << 1)
	case TriggerRead:
		return base | (1 << 0)
	case TriggerAccess:
		return base | (1 << 1) | (1 << 0)
	default:
		return 0
	}
}

func (dm *DebugModule) programTriggerSlot(slot int, tr hwTrigger) error {
	if err := dm.WriteCSR(csrTSelect, uint32(slot)); err != nil {
		return err
	}
	if !tr.active {
		return dm.WriteCSR(csrTData1, 0)
	}
	if err := dm.WriteCSR(csrTData2, tr.addr); err != nil {
		return err
	}
	return dm.WriteCSR(csrTData1, encodeMControl(tr.kind))
}

func (dm *DebugModule) InsertHWTrigger(addr uint32, kind TriggerKind) error {
	if dm.numTriggers == 0 {
		dm.probeTriggers()
	}
	for _, tr := range dm.triggers {
		if tr.active && tr.addr == addr && tr.kind == kind {
			return nil
		}
	}
	for i := range dm.triggers {
		if !dm.triggers[i].active {
			tr := hwTrigger{active: true, addr: addr, kind: kind}
			if err := dm.programTriggerSlot(i, tr); err != nil {
				return err
			}
			dm.triggers[i] = tr
			return nil
		}
	}
	return errors.New("out of RISC-V hardware trigger comparators")
}

func (dm *DebugModule) RemoveHWTrigger(addr uint32, kind TriggerKind) error {
	for i, tr := range dm.triggers {
		if tr.active && tr.addr == addr && tr.kind == kind {
			dm.triggers[i] = hwTrigger{}
			return dm.programTriggerSlot(i, hwTrigger{})
		}
	}
	return nil
}

func (dm *DebugModule) ClearAllBreakpoints() {
	for addr, bp := range dm.swBPs {
		_ = dm.restoreSWBPBytes(bp)
		delete(dm.swBPs, addr)
	}
	for i := range dm.triggers {
		if dm.triggers[i].active {
			dm.triggers[i] = hwTrigger{}
			_ = dm.programTriggerSlot(i, hwTrigger{})
		}
	}
}
