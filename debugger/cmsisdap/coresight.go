package cmsisdap

import (
	"encoding/binary"
	"errors"
	"fmt"
	"time"
)

// ErrMemoryFault indicates an SWD/AHB bus fault on a target memory access (maps to RSP E14).
var ErrMemoryFault = errors.New("arm memory access fault")

const (
	// ADIv5 Debug Port (DP) registers:
	dpIDCODE    uint8 = 0x00 // Read
	dpABORT     uint8 = 0x00 // Write
	dpCtrlStat  uint8 = 0x04 // Read/Write (DPBANKSEL=0)
	dpSelect    uint8 = 0x08 // Write
	dpRDBUFF    uint8 = 0x0C // Read
	dpTargetSel uint8 = 0x0C // Write (SWDv2 unacknowledged)

	// DP ABORT bits:
	abortClearAll uint32 = 0x1E // ORUNERRCLR | WDERRCLR | STKERRCLR | STKCMPCLR

	// DP CTRL/STAT bits:
	dpCtrlStickyErr  uint32 = 1 << 5
	dpCtrlCDBGPWRReq uint32 = 1 << 28
	dpCtrlCDBGPWRAck uint32 = 1 << 29
	dpCtrlCSYSPWRReq uint32 = 1 << 30
	dpCtrlCSYSPWRAck uint32 = 1 << 31

	// ADIv5 MEM-AP registers:
	apCSW uint8 = 0x00
	apTAR uint8 = 0x04
	apDRW uint8 = 0x0C
	apIDR uint8 = 0xFC

	// MEM-AP CSW bitfields:
	cswSize8         uint32 = 0x00
	cswSize16        uint32 = 0x01
	cswSize32        uint32 = 0x02
	cswAddrIncOff    uint32 = 0x00
	cswAddrIncSingle uint32 = 0x10
	cswModeMask      uint32 = 0x3F
	cswDefaultProt   uint32 = 0x23000000

	// RP2040 SWDv2 multi-drop TARGETSEL for Core 0:
	rp2040Core0TargetSel uint32 = 0x01002927

	// ARM Cortex-M System Control & CoreSight Debug MMIO addresses:
	regDWTCtrl uint32 = 0xE0001000
	regDWTComp uint32 = 0xE0001020
	regDWTMask uint32 = 0xE0001024
	regDWTFunc uint32 = 0xE0001028
	regDWTLAR  uint32 = 0xE0001FB0
	regDWTLSR  uint32 = 0xE0001FB4

	regFPBCtrl  uint32 = 0xE0002000
	regFPBComp0 uint32 = 0xE0002008
	regFPBLAR   uint32 = 0xE0002FB0
	regFPBLSR   uint32 = 0xE0002FB4

	regCPUID    uint32 = 0xE000ED00
	regAIRCR    uint32 = 0xE000ED0C
	regCCR      uint32 = 0xE000ED14
	regDFSR     uint32 = 0xE000ED30
	regCLIDR    uint32 = 0xE000ED78
	regDHCSR    uint32 = 0xE000EDF0
	regDCRSR    uint32 = 0xE000EDF4
	regDCRDR    uint32 = 0xE000EDF8
	regDEMCR    uint32 = 0xE000EDFC
	regICIALLU  uint32 = 0xE000EF50
	regICIMVAU  uint32 = 0xE000EF58
	regDCCMVAU  uint32 = 0xE000EF64
	regDCCIMVAC uint32 = 0xE000EF70

	ccrDC uint32 = 1 << 16
	ccrIC uint32 = 1 << 17

	coreSightUnlockKey uint32 = 0xC5ACCE55

	// DHCSR bits:
	dhcsrDbgKey   uint32 = 0xA05F0000
	dhcsrDebugEn  uint32 = 1 << 0
	dhcsrHalt     uint32 = 1 << 1
	dhcsrStep     uint32 = 1 << 2
	dhcsrMaskInts uint32 = 1 << 3
	dhcsrSRegRdy  uint32 = 1 << 16
	dhcsrSHalt    uint32 = 1 << 17
	dhcsrSResetSt uint32 = 1 << 25

	// DCRSR bits:
	dcrsrWrite       uint32 = 1 << 16
	dcrsrRegSpecial  uint16 = 20 // [CONTROL, FAULTMASK, BASEPRI, PRIMASK]
	dcrsrRegFPSCR    uint16 = 33
	dcrsrRegFPBaseS0 uint16 = 64

	// DEMCR bits:
	demcrVCCoreReset uint32 = 1 << 0
	demcrTrcEna      uint32 = 1 << 24

	// AIRCR bits:
	aircrVectKey     uint32 = 0x05FA0000
	aircrSysResetReq uint32 = 1 << 2

	// DFSR bits:
	dfsrDwtTrap    uint32 = 1 << 2
	dfsrAllMask    uint32 = 0x1F
	dwtFuncMatched uint32 = 1 << 24
	thumbBKPT0Insn uint16 = 0xBE00
)

type WatchKind uint8

const (
	WatchWrite  WatchKind = 2 // Z2
	WatchRead   WatchKind = 3 // Z3
	WatchAccess WatchKind = 4 // Z4
)

type swBP struct {
	addr   uint32
	orig16 uint16
}

type hwBP struct {
	active bool
	addr   uint32
}

type hwWatch struct {
	active bool
	addr   uint32
	length uint32
	kind   WatchKind
}

// Target drives an ARM Cortex-M CoreSight Debug Access Port and MEM-AP over a CMSIS-DAP Probe.
type Target struct {
	probe    Probe
	speedKHz int
	dpidr    uint32
	cpuid    uint32
	apSel    uint8

	curSelect uint32
	hasSelect bool
	cswBase   uint32
	curCSW    uint32
	hasCSW    bool

	hasCaches   bool
	isARMv8MDWT bool
	fpbRev      uint8
	swBPs       map[uint32]swBP
	hwBPs       []hwBP
	watches     []hwWatch
	hwProbed    bool
}

// ConnectTarget initializes the SWD link, powers up the ADIv5 Debug Port, and
// selects the Cortex-M MEM-AP (scanning AP 0..7 for ARM CPUID 0x41......).
func ConnectTarget(probe Probe, speedKHz int) (*Target, error) {
	if speedKHz <= 0 {
		speedKHz = 4000
	}
	t := &Target{
		probe:    probe,
		speedKHz: speedKHz,
		cswBase:  cswDefaultProt,
		swBPs:    make(map[uint32]swBP),
	}
	if err := t.connectAndInitDAP(); err != nil {
		return nil, err
	}
	return t, nil
}

func (t *Target) DPIDR() uint32 { return t.dpidr }
func (t *Target) CPUID() uint32 { return t.cpuid }

func (t *Target) connectAndInitDAP() error {
	if err := t.probe.ConnectSWD(); err != nil {
		return err
	}
	_ = t.probe.SWJClock(uint32(t.speedKHz) * 1000)
	_ = t.probe.TransferConfigure(0, 128, 0)
	_ = t.probe.SWDConfigure(0x00)

	t.hasSelect = false
	t.hasCSW = false

	dpidr, err := t.swdAttachLineReset()
	if err != nil {
		return err
	}
	t.dpidr = dpidr

	// Clear any sticky errors and power up debug + system domains.
	_ = t.writeDP(dpABORT, abortClearAll)
	if err := t.selectBank(t.apSel, 0); err != nil {
		return err
	}
	pwrReq := dpCtrlCDBGPWRReq | dpCtrlCSYSPWRReq
	if err := t.writeDP(dpCtrlStat, pwrReq); err != nil {
		return fmt.Errorf("powering up ADIv5 DP CTRL/STAT: %w", err)
	}
	pwrAck := dpCtrlCDBGPWRAck | dpCtrlCSYSPWRAck
	for range 50 {
		stat, sErr := t.readDP(dpCtrlStat)
		if sErr == nil && (stat&pwrAck) == pwrAck {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}

	// Scan AP 0..7 for a Class 0x8 MEM-AP hosting an ARM Cortex-M SCS (CPUID implementer 0x41).
	foundAP := false
	fallbackAP := -1
	var fallbackCSW uint32

	for ap := uint8(0); ap < 8; ap++ {
		idr, rErr := t.readAPAt(ap, apIDR)
		if rErr != nil || idr == 0 || idr == 0xFFFFFFFF {
			_ = t.writeDP(dpABORT, abortClearAll)
			continue
		}
		// Class bits [16:13] == 0x8 denotes a MEM-AP.
		if ((idr >> 13) & 0xF) != 0x8 {
			continue
		}
		origCSW, cErr := t.readAPAt(ap, apCSW)
		if cErr != nil {
			_ = t.writeDP(dpABORT, abortClearAll)
			continue
		}
		base := origCSW &^ cswModeMask
		if (base & 0xFF000000) == 0 {
			base |= cswDefaultProt
		}
		if fallbackAP < 0 {
			fallbackAP = int(ap)
			fallbackCSW = base
		}

		t.apSel = ap
		t.cswBase = base
		t.hasCSW = false
		cpuid, mErr := t.ReadWord32(regCPUID)
		if mErr == nil && ((cpuid>>24)&0xFF) == 0x41 {
			t.cpuid = cpuid
			foundAP = true
			break
		}
		_ = t.writeDP(dpABORT, abortClearAll)
	}

	if !foundAP {
		if fallbackAP < 0 {
			return fmt.Errorf("no ADIv5 MEM-AP discovered on target (DPIDR=0x%08x)", t.dpidr)
		}
		t.apSel = uint8(fallbackAP)
		t.cswBase = fallbackCSW
		t.hasCSW = false
		if cpuid, err := t.ReadWord32(regCPUID); err == nil {
			t.cpuid = cpuid
		}
	}

	partNo := (t.cpuid >> 4) & 0xFFF
	t.isARMv8MDWT = (partNo & 0xF00) == 0xD00
	if clidr, err := t.ReadWord32(regCLIDR); err == nil && (clidr&0x7) != 0 {
		t.hasCaches = true
	}
	return nil
}

func (t *Target) swdAttachLineReset() (uint32, error) {
	// 1. Standard JTAG-to-SWD switch sequence: 56 ones, 0xE79E, 56 ones, 8 zeros.
	_ = t.probe.SWJSequence(56, []byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF})
	_ = t.probe.SWJSequence(16, []byte{0x9E, 0xE7})
	_ = t.probe.SWJSequence(56, []byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF})
	_ = t.probe.SWJSequence(8, []byte{0x00})
	if dpidr, err := t.readDP(dpIDCODE); err == nil && dpidr != 0 {
		return dpidr, nil
	}

	// 2. ADIv5.2 Dormant-to-SWD wake sequence (RP2350 / Cortex-M33 / multi-drop).
	_ = t.swdDormantWakeSequence()
	_ = t.probe.SWJSequence(56, []byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF})
	_ = t.probe.SWJSequence(8, []byte{0x00})
	if dpidr, err := t.readDP(dpIDCODE); err == nil && dpidr != 0 {
		return dpidr, nil
	}

	// 3. RP2040 SWDv2 multi-drop TARGETSEL fallback (Core 0 = 0x01002927).
	_ = t.swdDormantWakeSequence()
	_ = t.probe.SWJSequence(56, []byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF})
	_ = t.probe.SWJSequence(8, []byte{0x00})
	// Note: SWDv2 TARGETSEL write is unacknowledged on wire (returns NO_ACK), so ignore write error.
	_, _ = t.probe.Transfer([]TransferOp{{Request: dpTargetSel & 0x0C, Value: rp2040Core0TargetSel}})
	dpidr, err := t.readDP(dpIDCODE)
	if err != nil {
		return 0, fmt.Errorf("reading SWD DPIDR after JTAG-to-SWD and Dormant wake: %w", err)
	}
	return dpidr, nil
}

func (t *Target) swdDormantWakeSequence() error {
	// 8 ones -> 128-bit Selection Alert -> 4 zeros + 8-bit SWD Activation Code (0x1A).
	_ = t.probe.SWJSequence(8, []byte{0xFF})
	alert128 := []byte{
		0x92, 0xF3, 0x09, 0x62,
		0x95, 0x2D, 0x85, 0x86,
		0xE9, 0xAF, 0xDD, 0xE3,
		0xA2, 0x0E, 0xBC, 0x19,
	}
	_ = t.probe.SWJSequence(128, alert128)
	return t.probe.SWJSequence(12, []byte{0xA0, 0x01}) // 4 zero bits + 0x1A << 4
}

func (t *Target) readDP(reg uint8) (uint32, error) {
	vals, err := t.probe.Transfer([]TransferOp{{
		Request: TransferRnW | (reg & 0x0C),
	}})
	if err != nil {
		return 0, err
	}
	return vals[0], nil
}

func (t *Target) writeDP(reg uint8, val uint32) error {
	_, err := t.probe.Transfer([]TransferOp{{
		Request: reg & 0x0C,
		Value:   val,
	}})
	return err
}

func (t *Target) selectBank(ap uint8, apBank uint8) error {
	sel := (uint32(ap) << 24) | uint32(apBank&0xF0)
	if t.hasSelect && t.curSelect == sel {
		return nil
	}
	if err := t.writeDP(dpSelect, sel); err != nil {
		return err
	}
	t.curSelect = sel
	t.hasSelect = true
	return nil
}

func (t *Target) readAPAt(ap uint8, reg uint8) (uint32, error) {
	if err := t.selectBank(ap, reg&0xF0); err != nil {
		return 0, err
	}
	vals, err := t.probe.Transfer([]TransferOp{{
		Request: TransferAPnDP | TransferRnW | (reg & 0x0C),
	}})
	if err != nil {
		return 0, err
	}
	return vals[0], nil
}

func (t *Target) setCSW(mode uint32) error {
	want := t.cswBase | mode
	if err := t.selectBank(t.apSel, 0x00); err != nil {
		return err
	}
	if t.hasCSW && t.curCSW == want {
		return nil
	}
	_, err := t.probe.Transfer([]TransferOp{{
		Request: TransferAPnDP | (apCSW & 0x0C),
		Value:   want,
	}})
	if err != nil {
		t.hasCSW = false
		return t.mapTransferErr(err)
	}
	t.curCSW = want
	t.hasCSW = true
	return nil
}

func (t *Target) mapTransferErr(err error) error {
	if err == nil {
		return nil
	}
	if IsFaultACK(err) {
		_ = t.writeDP(dpABORT, abortClearAll)
		t.hasCSW = false
		return ErrMemoryFault
	}
	return err
}

// ReadWord32 reads a single 32-bit aligned word from target memory/MMIO.
func (t *Target) ReadWord32(addr uint32) (uint32, error) {
	if err := t.setCSW(cswSize32 | cswAddrIncOff); err != nil {
		return 0, err
	}
	vals, err := t.probe.Transfer([]TransferOp{
		{Request: TransferAPnDP | (apTAR & 0x0C), Value: addr},
		{Request: TransferAPnDP | TransferRnW | (apDRW & 0x0C)},
	})
	if err != nil {
		return 0, t.mapTransferErr(err)
	}
	return vals[0], nil
}

// WriteWord32 writes a single 32-bit aligned word to target memory/MMIO.
func (t *Target) WriteWord32(addr uint32, val uint32) error {
	if err := t.setCSW(cswSize32 | cswAddrIncOff); err != nil {
		return err
	}
	_, err := t.probe.Transfer([]TransferOp{
		{Request: TransferAPnDP | (apTAR & 0x0C), Value: addr},
		{Request: TransferAPnDP | (apDRW & 0x0C), Value: val},
	})
	return t.mapTransferErr(err)
}

func (t *Target) readHalf16(addr uint32) (uint16, error) {
	if err := t.setCSW(cswSize16 | cswAddrIncOff); err != nil {
		return 0, err
	}
	vals, err := t.probe.Transfer([]TransferOp{
		{Request: TransferAPnDP | (apTAR & 0x0C), Value: addr},
		{Request: TransferAPnDP | TransferRnW | (apDRW & 0x0C)},
	})
	if err != nil {
		return 0, t.mapTransferErr(err)
	}
	shift := (addr & 2) * 8
	return uint16(vals[0] >> shift), nil
}

func (t *Target) writeHalf16(addr uint32, val uint16) error {
	if err := t.setCSW(cswSize16 | cswAddrIncOff); err != nil {
		return err
	}
	shift := (addr & 2) * 8
	_, err := t.probe.Transfer([]TransferOp{
		{Request: TransferAPnDP | (apTAR & 0x0C), Value: addr},
		{Request: TransferAPnDP | (apDRW & 0x0C), Value: uint32(val) << shift},
	})
	return t.mapTransferErr(err)
}

func (t *Target) readByte8(addr uint32) (byte, error) {
	if err := t.setCSW(cswSize8 | cswAddrIncOff); err != nil {
		return 0, err
	}
	vals, err := t.probe.Transfer([]TransferOp{
		{Request: TransferAPnDP | (apTAR & 0x0C), Value: addr},
		{Request: TransferAPnDP | TransferRnW | (apDRW & 0x0C)},
	})
	if err != nil {
		return 0, t.mapTransferErr(err)
	}
	shift := (addr & 3) * 8
	return byte(vals[0] >> shift), nil
}

func (t *Target) writeByte8(addr uint32, val byte) error {
	if err := t.setCSW(cswSize8 | cswAddrIncOff); err != nil {
		return err
	}
	shift := (addr & 3) * 8
	_, err := t.probe.Transfer([]TransferOp{
		{Request: TransferAPnDP | (apTAR & 0x0C), Value: addr},
		{Request: TransferAPnDP | (apDRW & 0x0C), Value: uint32(val) << shift},
	})
	return t.mapTransferErr(err)
}

// ReadMemoryRaw reads arbitrary byte spans using 32-bit TransferBlock chunks
// constrained to ADIv5's 1 KB (0x400) TAR auto-increment boundary.
func (t *Target) ReadMemoryRaw(addr uint32, dst []byte) error {
	off := 0
	for off < len(dst) {
		cur := addr + uint32(off)
		rem := len(dst) - off
		if (cur&3) == 0 && rem >= 4 {
			if err := t.setCSW(cswSize32 | cswAddrIncSingle); err != nil {
				return err
			}
			roomIn1KB := int(0x400 - (cur & 0x3FF))
			words := min(rem/4, roomIn1KB/4)
			if _, err := t.probe.Transfer([]TransferOp{
				{Request: TransferAPnDP | (apTAR & 0x0C), Value: cur},
			}); err != nil {
				return t.mapTransferErr(err)
			}
			wSlice, err := t.probe.TransferBlockRead(TransferAPnDP|(apDRW&0x0C), words)
			if err != nil {
				return t.mapTransferErr(err)
			}
			for i, w := range wSlice {
				binary.LittleEndian.PutUint32(dst[off+i*4:off+(i+1)*4], w)
			}
			off += words * 4
		} else if (cur&1) == 0 && rem >= 2 {
			h, err := t.readHalf16(cur)
			if err != nil {
				return err
			}
			binary.LittleEndian.PutUint16(dst[off:off+2], h)
			off += 2
		} else {
			b, err := t.readByte8(cur)
			if err != nil {
				return err
			}
			dst[off] = b
			off++
		}
	}
	return nil
}

// WriteMemoryRaw writes arbitrary byte spans using 32-bit TransferBlock chunks
// constrained to ADIv5's 1 KB (0x400) TAR auto-increment boundary.
func (t *Target) WriteMemoryRaw(addr uint32, src []byte) error {
	off := 0
	for off < len(src) {
		cur := addr + uint32(off)
		rem := len(src) - off
		if (cur&3) == 0 && rem >= 4 {
			if err := t.setCSW(cswSize32 | cswAddrIncSingle); err != nil {
				return err
			}
			roomIn1KB := int(0x400 - (cur & 0x3FF))
			words := min(rem/4, roomIn1KB/4)
			wSlice := make([]uint32, words)
			for i := 0; i < words; i++ {
				wSlice[i] = binary.LittleEndian.Uint32(src[off+i*4 : off+(i+1)*4])
			}
			if _, err := t.probe.Transfer([]TransferOp{
				{Request: TransferAPnDP | (apTAR & 0x0C), Value: cur},
			}); err != nil {
				return t.mapTransferErr(err)
			}
			if err := t.probe.TransferBlockWrite(TransferAPnDP|(apDRW&0x0C), wSlice); err != nil {
				return t.mapTransferErr(err)
			}
			off += words * 4
		} else if (cur&1) == 0 && rem >= 2 {
			if err := t.writeHalf16(cur, binary.LittleEndian.Uint16(src[off:off+2])); err != nil {
				return err
			}
			off += 2
		} else {
			if err := t.writeByte8(cur, src[off]); err != nil {
				return err
			}
			off++
		}
	}
	return nil
}

// ReadMemory reads target memory while masking active RAM software breakpoints.
func (t *Target) ReadMemory(addr uint32, dst []byte) error {
	if err := t.ReadMemoryRaw(addr, dst); err != nil {
		return err
	}
	end := addr + uint32(len(dst))
	for bpAddr, bp := range t.swBPs {
		var orig [2]byte
		binary.LittleEndian.PutUint16(orig[:], bp.orig16)
		for i := uint32(0); i < 2; i++ {
			a := bpAddr + i
			if a >= addr && a < end {
				dst[a-addr] = orig[i]
			}
		}
	}
	return nil
}

// WriteMemory writes target memory while keeping active RAM software breakpoints intact.
func (t *Target) WriteMemory(addr uint32, src []byte) error {
	if err := t.WriteMemoryRaw(addr, src); err != nil {
		return err
	}
	end := addr + uint32(len(src))
	for bpAddr, bp := range t.swBPs {
		if bpAddr+2 <= addr || bpAddr >= end {
			continue
		}
		var orig [2]byte
		binary.LittleEndian.PutUint16(orig[:], bp.orig16)
		for i := uint32(0); i < 2; i++ {
			a := bpAddr + i
			if a >= addr && a < end {
				orig[i] = src[a-addr]
			}
		}
		bp.orig16 = binary.LittleEndian.Uint16(orig[:])
		t.swBPs[bpAddr] = bp
		_ = t.writeHalf16(bpAddr, thumbBKPT0Insn)
		t.SyncICacheAddr(bpAddr)
	}
	return nil
}

// FlushDCacheLine cleans and invalidates a 32-byte D-Cache line to PoC prior to
// an external AHB-AP physical SRAM access on Cortex-M7/M55/M85.
func (t *Target) FlushDCacheLine(addr uint32) {
	if !t.hasCaches {
		return
	}
	_ = t.WriteWord32(regDCCIMVAC, addr&^31)
}

// SyncICacheAddr invalidates I-Cache after an AHB-AP code modification in physical RAM.
func (t *Target) SyncICacheAddr(addr uint32) {
	if !t.hasCaches {
		return
	}
	line := addr &^ 31
	_ = t.WriteWord32(regDCCIMVAC, line)
	_ = t.WriteWord32(regICIMVAU, line)
	_ = t.WriteWord32(regICIALLU, 0)
}

func (t *Target) IsHalted() (bool, error) {
	dhcsr, err := t.ReadWord32(regDHCSR)
	if err != nil {
		return false, err
	}
	return (dhcsr & dhcsrSHalt) != 0, nil
}

func (t *Target) Halt() error {
	if err := t.WriteWord32(regDHCSR, dhcsrDbgKey|dhcsrDebugEn|dhcsrHalt); err != nil {
		return err
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		dhcsr, err := t.ReadWord32(regDHCSR)
		if err != nil {
			return err
		}
		if (dhcsr & dhcsrSHalt) != 0 {
			break
		}
		if time.Now().After(deadline) {
			return errors.New("timed out waiting for Cortex-M core to halt")
		}
		time.Sleep(time.Millisecond)
	}
	t.ensureDebugUnitsProbed()
	return nil
}

func (t *Target) Resume() error {
	return t.WriteWord32(regDHCSR, dhcsrDbgKey|dhcsrDebugEn)
}

func (t *Target) Step() error {
	pc, err := t.ReadCoreReg(15)
	if err != nil {
		return err
	}
	alignedPC := pc &^ 1

	var bypassedSW *swBP
	if bp, ok := t.swBPs[alignedPC]; ok {
		cp := bp
		bypassedSW = &cp
		_ = t.writeHalf16(alignedPC, cp.orig16)
		t.SyncICacheAddr(alignedPC)
	}
	bypassedHWSlot := -1
	for i, bp := range t.hwBPs {
		if bp.active && bp.addr == alignedPC {
			bypassedHWSlot = i
			_ = t.WriteWord32(regFPBComp0+uint32(i)*4, 0)
			break
		}
	}
	defer func() {
		if bypassedSW != nil {
			_ = t.writeHalf16(alignedPC, thumbBKPT0Insn)
			t.SyncICacheAddr(alignedPC)
		}
		if bypassedHWSlot >= 0 {
			_ = t.programFPBSlot(bypassedHWSlot, t.hwBPs[bypassedHWSlot].addr)
		}
	}()

	// Mask interrupts while halted, then trigger a single instruction step.
	if err := t.WriteWord32(regDHCSR, dhcsrDbgKey|dhcsrDebugEn|dhcsrHalt|dhcsrMaskInts); err != nil {
		return err
	}
	if err := t.WriteWord32(regDHCSR, dhcsrDbgKey|dhcsrDebugEn|dhcsrStep|dhcsrMaskInts); err != nil {
		return err
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		dhcsr, err := t.ReadWord32(regDHCSR)
		if err != nil {
			return err
		}
		if (dhcsr & dhcsrSHalt) != 0 {
			break
		}
		if time.Now().After(deadline) {
			return errors.New("timed out waiting for Cortex-M single-step")
		}
		time.Sleep(time.Millisecond)
	}
	return t.WriteWord32(regDHCSR, dhcsrDbgKey|dhcsrDebugEn|dhcsrHalt)
}

func (t *Target) ResetAndHalt() error {
	_ = t.Halt()
	demcr, _ := t.ReadWord32(regDEMCR)
	_ = t.WriteWord32(regDEMCR, demcr|demcrTrcEna|demcrVCCoreReset)
	_ = t.WriteWord32(regAIRCR, aircrVectKey|aircrSysResetReq)

	time.Sleep(25 * time.Millisecond)
	deadline := time.Now().Add(2 * time.Second)
	for {
		dhcsr, err := t.ReadWord32(regDHCSR)
		if err != nil {
			// Some SoCs reset their SWD DP on SYSRESETREQ; re-establish SWD and retry.
			_ = t.connectAndInitDAP()
			time.Sleep(10 * time.Millisecond)
			if time.Now().After(deadline) {
				return err
			}
			continue
		}
		if (dhcsr & dhcsrSHalt) != 0 {
			break
		}
		if (dhcsr & dhcsrSResetSt) == 0 {
			_ = t.WriteWord32(regDHCSR, dhcsrDbgKey|dhcsrDebugEn|dhcsrHalt)
		}
		if time.Now().After(deadline) {
			return errors.New("timed out waiting for Cortex-M reset-halt")
		}
		time.Sleep(5 * time.Millisecond)
	}
	_ = t.WriteWord32(regDEMCR, (demcr|demcrTrcEna)&^demcrVCCoreReset)
	t.hwProbed = false
	t.ensureDebugUnitsProbed()
	return nil
}

// ReadCoreReg reads a CoreSight DCRSR register selector (0..16, 20, 33, 64..95).
func (t *Target) ReadCoreReg(sel uint16) (uint32, error) {
	if err := t.WriteWord32(regDCRSR, uint32(sel)&0x7F); err != nil {
		return 0, err
	}
	for range 32 {
		dhcsr, err := t.ReadWord32(regDHCSR)
		if err != nil {
			return 0, err
		}
		if (dhcsr & dhcsrSRegRdy) != 0 {
			return t.ReadWord32(regDCRDR)
		}
	}
	return 0, fmt.Errorf("timed out waiting for DCRSR S_REGRDY (reg %d)", sel)
}

// WriteCoreReg writes a CoreSight DCRSR register selector (0..16, 20, 33, 64..95).
func (t *Target) WriteCoreReg(sel uint16, val uint32) error {
	if err := t.WriteWord32(regDCRDR, val); err != nil {
		return err
	}
	if err := t.WriteWord32(regDCRSR, dcrsrWrite|(uint32(sel)&0x7F)); err != nil {
		return err
	}
	for range 32 {
		dhcsr, err := t.ReadWord32(regDHCSR)
		if err != nil {
			return err
		}
		if (dhcsr & dhcsrSRegRdy) != 0 {
			return nil
		}
	}
	return fmt.Errorf("timed out waiting for DCRSR S_REGRDY write (reg %d)", sel)
}

func (t *Target) ensureDebugUnitsProbed() {
	if t.hwProbed {
		return
	}
	t.hwProbed = true

	demcr, err := t.ReadWord32(regDEMCR)
	if err == nil {
		_ = t.WriteWord32(regDEMCR, demcr|demcrTrcEna)
	}
	// Best-effort CoreSight LAR unlock on Cortex-M7.
	if lsr, lErr := t.ReadWord32(regFPBLSR); lErr == nil && (lsr&1) != 0 {
		_ = t.WriteWord32(regFPBLAR, coreSightUnlockKey)
	}
	if lsr, lErr := t.ReadWord32(regDWTLSR); lErr == nil && (lsr&1) != 0 {
		_ = t.WriteWord32(regDWTLAR, coreSightUnlockKey)
	}

	if fpCtrl, fErr := t.ReadWord32(regFPBCtrl); fErr == nil {
		t.fpbRev = uint8((fpCtrl >> 28) & 0xF)
		numCode := int(((fpCtrl >> 4) & 0xF) | (((fpCtrl >> 12) & 0x7) << 4))
		if numCode > 16 {
			numCode = 16
		}
		t.hwBPs = make([]hwBP, numCode)
		for i := 0; i < numCode; i++ {
			_ = t.WriteWord32(regFPBComp0+uint32(i)*4, 0)
		}
		if numCode > 0 {
			_ = t.WriteWord32(regFPBCtrl, 0x3) // KEY | ENABLE
		}
	}

	if dwtCtrl, dErr := t.ReadWord32(regDWTCtrl); dErr == nil {
		numComp := int((dwtCtrl >> 28) & 0xF)
		if numComp > 16 {
			numComp = 16
		}
		t.watches = make([]hwWatch, numComp)
		for i := 0; i < numComp; i++ {
			_ = t.WriteWord32(regDWTFunc+uint32(i)*16, 0)
		}
	}
}

func (t *Target) encodeFPBComp(addr uint32) (uint32, bool) {
	addr &^= 1
	if t.fpbRev >= 1 {
		return addr | 1, true
	}
	// ARMv6-M BPU / ARMv7-M FPB v1 only match code space < 0x20000000.
	if addr >= 0x20000000 {
		return 0, false
	}
	replace := uint32(1) << 30
	if (addr & 2) != 0 {
		replace = uint32(2) << 30
	}
	return replace | (addr & 0x1FFFFFFC) | 1, true
}

func (t *Target) programFPBSlot(slot int, addr uint32) error {
	comp, ok := t.encodeFPBComp(addr)
	if !ok {
		return fmt.Errorf("address 0x%08x outside FPB v1 hardware breakpoint range (< 0x20000000)", addr)
	}
	if err := t.WriteWord32(regFPBCtrl, 0x3); err != nil {
		return err
	}
	return t.WriteWord32(regFPBComp0+uint32(slot)*4, comp)
}

func (t *Target) InsertHWBreakpoint(addr uint32) error {
	t.ensureDebugUnitsProbed()
	addr &^= 1
	for _, bp := range t.hwBPs {
		if bp.active && bp.addr == addr {
			return nil
		}
	}
	if _, ok := t.encodeFPBComp(addr); !ok {
		return fmt.Errorf("FPB v1 cannot place hardware breakpoint at 0x%08x", addr)
	}
	for i := range t.hwBPs {
		if !t.hwBPs[i].active {
			if err := t.programFPBSlot(i, addr); err != nil {
				return err
			}
			t.hwBPs[i] = hwBP{active: true, addr: addr}
			return nil
		}
	}
	return errors.New("out of FPB/BPU hardware breakpoint comparators")
}

func (t *Target) RemoveHWBreakpoint(addr uint32) error {
	addr &^= 1
	for i, bp := range t.hwBPs {
		if bp.active && bp.addr == addr {
			t.hwBPs[i] = hwBP{}
			return t.WriteWord32(regFPBComp0+uint32(i)*4, 0)
		}
	}
	return nil
}

func (t *Target) InsertSWBreakpoint(addr uint32) error {
	t.ensureDebugUnitsProbed()
	addr &^= 1
	if _, ok := t.swBPs[addr]; ok {
		return nil
	}
	// Prefer FPB directly for code addresses < 0x20000000 (internal Flash on most Cortex-M MCUs).
	if addr < 0x20000000 {
		if err := t.InsertHWBreakpoint(addr); err == nil {
			return nil
		}
	}
	t.FlushDCacheLine(addr)
	orig, err := t.readHalf16(addr)
	if err != nil {
		return t.InsertHWBreakpoint(addr)
	}
	if err := t.writeHalf16(addr, thumbBKPT0Insn); err != nil {
		return t.InsertHWBreakpoint(addr)
	}
	t.SyncICacheAddr(addr)
	verify, err := t.readHalf16(addr)
	if err != nil || verify != thumbBKPT0Insn {
		// Read-only XIP Flash (e.g. STM32H7 QSPI 0x90000000 or i.MX RT FlexSPI 0x60000000): promote to FPB v2!
		return t.InsertHWBreakpoint(addr)
	}
	t.swBPs[addr] = swBP{addr: addr, orig16: orig}
	return nil
}

func (t *Target) RemoveSWBreakpoint(addr uint32) error {
	addr &^= 1
	if bp, ok := t.swBPs[addr]; ok {
		delete(t.swBPs, addr)
		err := t.writeHalf16(addr, bp.orig16)
		t.SyncICacheAddr(addr)
		return err
	}
	return t.RemoveHWBreakpoint(addr)
}

func (t *Target) encodeWatchpoint(addr, length uint32, kind WatchKind) (comp, mask, fn uint32, ok bool) {
	if length == 0 {
		length = 1
	}
	if t.isARMv8MDWT {
		var sz uint32
		switch {
		case length <= 1:
			sz = 0
		case length == 2 && (addr&1) == 0:
			sz = 1
		case length <= 4 && (addr&3) == 0:
			sz = 2
		default:
			return 0, 0, 0, false
		}
		var match uint32
		switch kind {
		case WatchAccess:
			match = 4
		case WatchWrite:
			match = 5
		case WatchRead:
			match = 6
		default:
			return 0, 0, 0, false
		}
		const actionDebugEvent = 1 << 4
		return addr, 0, (sz << 10) | actionDebugEvent | match, true
	}

	var maskBits uint32
	span := uint32(1)
	for span < length && maskBits < 15 {
		span <<= 1
		maskBits++
	}
	var funcCode uint32
	switch kind {
	case WatchRead:
		funcCode = 5
	case WatchWrite:
		funcCode = 6
	case WatchAccess:
		funcCode = 7
	default:
		return 0, 0, 0, false
	}
	return addr &^ (span - 1), maskBits, funcCode, true
}

func (t *Target) InsertWatchpoint(addr, length uint32, kind WatchKind) error {
	t.ensureDebugUnitsProbed()
	for _, w := range t.watches {
		if w.active && w.addr == addr && w.length == length && w.kind == kind {
			return nil
		}
	}
	comp, mask, fn, ok := t.encodeWatchpoint(addr, length, kind)
	if !ok {
		return fmt.Errorf("unsupported DWT watchpoint alignment/size (addr=0x%08x, len=%d)", addr, length)
	}
	for i := range t.watches {
		if !t.watches[i].active {
			base := uint32(i) * 16
			_ = t.WriteWord32(regDWTFunc+base, 0)
			if err := t.WriteWord32(regDWTComp+base, comp); err != nil {
				return err
			}
			if !t.isARMv8MDWT {
				if err := t.WriteWord32(regDWTMask+base, mask); err != nil {
					return err
				}
			}
			if err := t.WriteWord32(regDWTFunc+base, fn); err != nil {
				return err
			}
			t.watches[i] = hwWatch{active: true, addr: addr, length: length, kind: kind}
			return nil
		}
	}
	return errors.New("out of DWT hardware watchpoint comparators")
}

func (t *Target) RemoveWatchpoint(addr, length uint32, kind WatchKind) error {
	for i, w := range t.watches {
		if w.active && w.addr == addr && w.length == length && w.kind == kind {
			t.watches[i] = hwWatch{}
			return t.WriteWord32(regDWTFunc+uint32(i)*16, 0)
		}
	}
	return nil
}

func (t *Target) ClearAllBreakpoints() {
	for addr, bp := range t.swBPs {
		_ = t.writeHalf16(addr, bp.orig16)
		t.SyncICacheAddr(addr)
		delete(t.swBPs, addr)
	}
	for i := range t.hwBPs {
		if t.hwBPs[i].active {
			t.hwBPs[i] = hwBP{}
			_ = t.WriteWord32(regFPBComp0+uint32(i)*4, 0)
		}
	}
	for i := range t.watches {
		if t.watches[i].active {
			t.watches[i] = hwWatch{}
			_ = t.WriteWord32(regDWTFunc+uint32(i)*16, 0)
		}
	}
}

// CheckWatchpointHit inspects and clears DFSR / DWT_FUNCn.MATCHED after a halt.
func (t *Target) CheckWatchpointHit() (WatchKind, uint32, bool) {
	dfsr, err := t.ReadWord32(regDFSR)
	if err != nil {
		return 0, 0, false
	}
	if dfsr != 0 {
		_ = t.WriteWord32(regDFSR, dfsr&dfsrAllMask)
	}
	if (dfsr & dfsrDwtTrap) == 0 {
		return 0, 0, false
	}
	for i, w := range t.watches {
		if !w.active {
			continue
		}
		fn, fErr := t.ReadWord32(regDWTFunc + uint32(i)*16)
		if fErr == nil && (fn&dwtFuncMatched) != 0 {
			return w.kind, w.addr, true
		}
	}
	for _, w := range t.watches {
		if w.active {
			return w.kind, w.addr, true
		}
	}
	return 0, 0, false
}
