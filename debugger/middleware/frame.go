package middleware

import (
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// MemoryReader reads size bytes from target address addr.
type MemoryReader func(addr uint64, size int) ([]byte, error)

// MemoryWriter writes data to target address addr.
type MemoryWriter func(addr uint64, data []byte) error

// SavedRegValue holds a single reconstructed register value and its backing
// target RAM address (0 when computed rather than stored directly in memory).
type SavedRegValue struct {
	Val       uint64
	ByteSize  int
	StackAddr uint64
}

// SavedFrame holds the reconstructed CPU register state of a suspended SiGo
// goroutine.
type SavedFrame struct {
	Regs     map[string]SavedRegValue
	PC       uint64
	SP       uint64
	FPActive bool
}

// Lookup finds a register in SavedFrame by name (handling standard ARM and
// RISC-V register aliases).
func (f *SavedFrame) Lookup(name string) (SavedRegValue, bool) {
	if f == nil {
		return SavedRegValue{}, false
	}
	key := strings.ToLower(strings.TrimSpace(name))
	if v, ok := f.Regs[key]; ok {
		return v, true
	}
	for _, alias := range regAliases(key) {
		if v, ok := f.Regs[alias]; ok {
			return v, true
		}
	}
	return SavedRegValue{}, false
}

func regAliases(name string) []string {
	switch name {
	// ARM aliases
	case "cpsr", "psr":
		return []string{"xpsr"}
	case "xpsr":
		return []string{"cpsr"}
	case "sb":
		return []string{"r9"}
	case "sl":
		return []string{"r10"}
	case "fp":
		return []string{"r11", "s0", "x8"}
	case "ip":
		return []string{"r12"}
	// RISC-V ABI <-> architectural register names
	case "zero":
		return []string{"x0"}
	case "ra":
		return []string{"x1"}
	case "gp":
		return []string{"x3"}
	case "tp":
		return []string{"x4"}
	case "t0":
		return []string{"x5"}
	case "t1":
		return []string{"x6"}
	case "t2":
		return []string{"x7"}
	case "s0":
		// Note: on ARM with FPU, "s0" is directly in f.Regs["s0"] (4 bytes), so
		// Lookup hits f.Regs["s0"] before consulting aliases.
		return []string{"x8"}
	case "s1":
		return []string{"x9"}
	case "a0":
		return []string{"x10"}
	case "a1":
		return []string{"x11"}
	case "a2":
		return []string{"x12"}
	case "a3":
		return []string{"x13"}
	case "a4":
		return []string{"x14"}
	case "a5":
		return []string{"x15"}
	case "a6":
		return []string{"x16"}
	case "a7":
		return []string{"x17"}
	case "s2":
		return []string{"x18"}
	case "s3":
		return []string{"x19"}
	case "s4":
		return []string{"x20"}
	case "s5":
		return []string{"x21"}
	case "s6":
		return []string{"x22"}
	case "s7":
		return []string{"x23"}
	case "s8":
		return []string{"x24"}
	case "s9":
		return []string{"x25"}
	case "s10":
		return []string{"x26"}
	case "s11":
		return []string{"x27"}
	case "t3":
		return []string{"x28"}
	case "t4":
		return []string{"x29"}
	case "t5":
		return []string{"x30"}
	case "t6":
		return []string{"x31"}
	default:
		return nil
	}
}

// DecodeSavedFrame reconstructs the saved register context from g.stackTop for
// the target ELF architecture.
func DecodeSavedFrame(machine elf.Machine, sp uint64, memRead MemoryReader) (*SavedFrame, error) {
	switch machine {
	case elf.EM_RISCV:
		return DecodeRV32SavedFrame(uint32(sp), memRead)
	case elf.EM_XTENSA:
		return DecodeXtensaSavedFrame(uint32(sp), memRead)
	default:
		return DecodeCortexMSavedFrame(uint32(sp), memRead)
	}
}

// DecodeXtensaSavedFrame decodes a suspended Xtensa goroutine's context: the
// trapFrame at its stack top, as chip/xtensa/lx/vectors.S saves it (keep in
// sync with its FRAME_* offsets and goroutine.go's trapFrame):
//
//	+0 pc, +4 ps, +8 a0..a15, +72 sar, +76 exccause, +80 excvaddr,
//	+84 lbeg, +88 lend, +92 lcount, +96 scompare1, +100 br, +104 acclo,
//	+108 acchi, +112 fcr, +116 fsr, +120 f0..f15 (240 bytes in all)
//
// The trap spilled every other register window to the stack, so the frame
// holds the only live window: it is presented as window 0 (windowbase 0,
// windowstart 1), and GDB finds the callers' registers in their spill
// areas, as it does for any window not marked live.
// xtensaPSEXCM is PS.EXCM, set while an exception is handled.
const xtensaPSEXCM = 0x10

func DecodeXtensaSavedFrame(sp uint32, memRead MemoryReader) (*SavedFrame, error) {
	const (
		word      = 4
		frameSize = 240
	)
	buf, err := memRead(uint64(sp), frameSize)
	if err != nil {
		return nil, err
	}
	if len(buf) < frameSize {
		return nil, fmt.Errorf("short Xtensa trapFrame read at 0x%08x (%d/%d bytes)", sp, len(buf), frameSize)
	}
	regs := make(map[string]SavedRegValue, 64)
	set := func(off int, names ...string) uint32 {
		v := binary.LittleEndian.Uint32(buf[off : off+word])
		for _, n := range names {
			regs[n] = SavedRegValue{Val: uint64(v), ByteSize: word, StackAddr: uint64(sp) + uint64(off)}
		}
		return v
	}
	pc := set(0, "pc")
	// The trap stores PS as the handler read it, with EXCM set; the context
	// itself runs without it (rfe clears it), and GDB unwinds a frame whose
	// PS has EXCM as an exception handler's.
	ps := set(4, "ps")
	regs["ps"] = SavedRegValue{Val: uint64(ps &^ xtensaPSEXCM), ByteSize: word}
	var a1 uint32
	for i := 0; i < 16; i++ {
		v := set(8+i*word, fmt.Sprintf("a%d", i), fmt.Sprintf("ar%d", i))
		if i == 1 {
			a1 = v
		}
	}
	regs["sp"] = regs["a1"]
	set(72, "sar")
	set(84, "lbeg")
	set(88, "lend")
	set(92, "lcount")
	set(96, "scompare1")
	set(100, "br")
	set(104, "acclo")
	set(108, "acchi")
	set(112, "fcr")
	set(116, "fsr")
	for i := 0; i < 16; i++ {
		set(120+i*word, fmt.Sprintf("f%d", i))
	}
	regs["windowbase"] = SavedRegValue{Val: 0, ByteSize: word}
	regs["windowstart"] = SavedRegValue{Val: 1, ByteSize: word}
	return &SavedFrame{Regs: regs, PC: uint64(pc), SP: uint64(a1)}, nil
}

// DecodeCortexMSavedFrame decodes a suspended Cortex-M goroutine stack frame
// saved by `PendSvHandler` (matching `chip/arm/cortexm/goroutine.S` and
// `rtos.js`):
//
//	saved_SP + 0:   r4..r11 (8 words) + EXC_RETURN (1 word) = 36 bytes
//	saved_SP + 36:  [if EXC_RETURN bit 4 == 0: s16..s31 (16 words = 64 bytes)]
//	+HW frame:      r0, r1, r2, r3, r12, lr, pc, xPSR (8 words = 32 bytes)
//	+HW FP frame:   [if EXC_RETURN bit 4 == 0: s0..s15, FPSCR, reserved (18 words = 72 bytes)]
//	+align pad:     [if stacked xPSR bit 9 == 1: 4 bytes (CCR.STKALIGN)]
//	-> final_SP
func DecodeCortexMSavedFrame(sp uint32, memRead MemoryReader) (*SavedFrame, error) {
	const (
		word                = 4
		swCoreBytes         = 9 * word  // 36
		swFPBytes           = 16 * word // 64
		hwBasicBytes        = 8 * word  // 32
		hwFPBytes           = 18 * word // 72
		basicTotalReadBytes = swCoreBytes + hwBasicBytes
		fpTotalReadBytes    = swCoreBytes + swFPBytes + hwBasicBytes + hwFPBytes // 204
	)

	// Read 68 bytes first: covers the complete basic frame in a single read!
	first, err := memRead(uint64(sp), basicTotalReadBytes)
	if err != nil {
		return nil, err
	}
	if len(first) < basicTotalReadBytes {
		return nil, fmt.Errorf("short Cortex-M frame read at 0x%08x (%d/%d bytes)", sp, len(first), basicTotalReadBytes)
	}

	excReturn := binary.LittleEndian.Uint32(first[8*word : 9*word])
	fpActive := (excReturn&0xFFFFFF00 == 0xFFFFFF00) && ((excReturn & 0x10) == 0)

	buf := first
	if fpActive {
		rest, rErr := memRead(uint64(sp)+basicTotalReadBytes, fpTotalReadBytes-basicTotalReadBytes)
		if rErr != nil {
			return nil, rErr
		}
		if len(rest) < fpTotalReadBytes-basicTotalReadBytes {
			return nil, fmt.Errorf("short Cortex-M FPU frame read at 0x%08x", sp)
		}
		buf = make([]byte, fpTotalReadBytes)
		copy(buf, first)
		copy(buf[basicTotalReadBytes:], rest)
	}

	regs := make(map[string]SavedRegValue, 56)
	wordAt := func(byteOff int) uint32 {
		return binary.LittleEndian.Uint32(buf[byteOff : byteOff+word])
	}
	setReg32 := func(name string, byteOff int) uint32 {
		v := wordAt(byteOff)
		regs[name] = SavedRegValue{
			Val:       uint64(v),
			ByteSize:  4,
			StackAddr: uint64(sp) + uint64(byteOff),
		}
		return v
	}

	// SW core block: r4..r11 at sp + 0..28
	for i := 0; i < 8; i++ {
		setReg32(fmt.Sprintf("r%d", 4+i), i*word)
	}

	p := swCoreBytes // 36
	var sVals [32]uint32

	if fpActive {
		// SW FP block: s16..s31 at sp + 36..96
		for i := 0; i < 16; i++ {
			regIdx := 16 + i
			sVals[regIdx] = setReg32(fmt.Sprintf("s%d", regIdx), p+i*word)
		}
		p += swFPBytes // 100
	}

	// HW basic exception frame: r0, r1, r2, r3, r12, lr, pc, xPSR
	setReg32("r0", p+0*word)
	setReg32("r1", p+1*word)
	setReg32("r2", p+2*word)
	setReg32("r3", p+3*word)
	setReg32("r12", p+4*word)
	setReg32("lr", p+5*word)
	rawPC := wordAt(p + 6*word)
	cleanPC := rawPC &^ 1 // GDB expects ARM Thumb PC with bit 0 cleared
	regs["pc"] = SavedRegValue{
		Val:       uint64(cleanPC),
		ByteSize:  4,
		StackAddr: uint64(sp) + uint64(p+6*word),
	}
	xpsr := setReg32("xpsr", p+7*word)
	p += hwBasicBytes

	if fpActive {
		// HW FP frame: s0..s15, FPSCR, reserved
		for i := 0; i < 16; i++ {
			sVals[i] = setReg32(fmt.Sprintf("s%d", i), p+i*word)
		}
		setReg32("fpscr", p+16*word)
		p += hwFPBytes

		// Synthesize 64-bit VFP double aliases d0..d15 from (s[2*k], s[2*k+1])
		// in case upstream target.xml exposes d0..d15 instead of s0..s31.
		for k := 0; k < 16; k++ {
			dVal := uint64(sVals[2*k]) | (uint64(sVals[2*k+1]) << 32)
			stackAddr := regs[fmt.Sprintf("s%d", 2*k)].StackAddr
			// Note: s0..s15 and s16..s31 are contiguous within their respective blocks!
			regs[fmt.Sprintf("d%d", k)] = SavedRegValue{
				Val:       dVal,
				ByteSize:  8,
				StackAddr: stackAddr,
			}
		}
	}

	// Account for 8-byte stack alignment padding (CCR.STKALIGN, xPSR bit 9).
	if (xpsr & (1 << 9)) != 0 {
		p += word
	}

	finalSP := sp + uint32(p)
	regs["sp"] = SavedRegValue{Val: uint64(finalSP), ByteSize: 4}
	regs["psp"] = SavedRegValue{Val: uint64(finalSP), ByteSize: 4}

	return &SavedFrame{
		Regs:     regs,
		PC:       uint64(cleanPC),
		SP:       uint64(finalSP),
		FPActive: fpActive,
	}, nil
}

// DecodeRV32SavedFrame decodes a suspended RISC-V RV32 goroutine trapFrame saved
// by `trap.S` (matching `chip/riscv/rv32/goroutine.go`).
func DecodeRV32SavedFrame(sp uint32, memRead MemoryReader) (*SavedFrame, error) {
	const (
		word          = 4
		trapFrameSize = 32 * word // 128 bytes
	)
	buf, err := memRead(uint64(sp), trapFrameSize)
	if err != nil {
		return nil, err
	}
	if len(buf) < trapFrameSize {
		return nil, fmt.Errorf("short RV32 trapFrame read at 0x%08x (%d/%d bytes)", sp, len(buf), trapFrameSize)
	}

	regs := make(map[string]SavedRegValue, 36)
	setX := func(xNum int, slotIdx int) uint32 {
		byteOff := slotIdx * word
		v := binary.LittleEndian.Uint32(buf[byteOff : byteOff+word])
		regs[fmt.Sprintf("x%d", xNum)] = SavedRegValue{
			Val:       uint64(v),
			ByteSize:  4,
			StackAddr: uint64(sp) + uint64(byteOff),
		}
		return v
	}

	regs["x0"] = SavedRegValue{Val: 0, ByteSize: 4}
	setX(1, 0)  // RA
	setX(5, 1)  // T0
	setX(6, 2)  // T1
	setX(7, 3)  // T2
	setX(8, 4)  // S0
	setX(9, 5)  // S1
	setX(10, 6) // A0..A7
	setX(11, 7)
	setX(12, 8)
	setX(13, 9)
	setX(14, 10)
	setX(15, 11)
	setX(16, 12)
	setX(17, 13)
	for i := 0; i < 10; i++ {
		setX(18+i, 14+i) // S2..S11 (x18..x27)
	}
	for i := 0; i < 4; i++ {
		setX(28+i, 24+i) // T3..T6 (x28..x31)
	}
	mepc := binary.LittleEndian.Uint32(buf[28*word : 29*word])
	mstatus := binary.LittleEndian.Uint32(buf[29*word : 30*word])

	finalSP := sp + trapFrameSize
	regs["x2"] = SavedRegValue{Val: uint64(finalSP), ByteSize: 4}
	regs["sp"] = SavedRegValue{Val: uint64(finalSP), ByteSize: 4}
	regs["pc"] = SavedRegValue{Val: uint64(mepc), ByteSize: 4, StackAddr: uint64(sp) + 28*word}
	regs["mepc"] = SavedRegValue{Val: uint64(mepc), ByteSize: 4, StackAddr: uint64(sp) + 28*word}
	regs["mstatus"] = SavedRegValue{Val: uint64(mstatus), ByteSize: 4, StackAddr: uint64(sp) + 29*word}

	return &SavedFrame{
		Regs: regs,
		PC:   uint64(mepc),
		SP:   uint64(finalSP),
	}, nil
}

// RegDesc describes a single register in the target's RSP register layout.
type RegDesc struct {
	Name     string
	RegNum   int
	ByteSize int
	GOffset  int // Byte offset within the 'g' packet (-1 if not in 'g')
}

// RegMap maps GDB register numbers and 'g' packet byte offsets for a target.
type RegMap struct {
	byNum      map[int]RegDesc
	ordered    []RegDesc
	totalGSize int
}

// DefaultRegMap builds a fallback register map when upstream does not serve
// `qXfer:features:read:target.xml`. liveGByteLen is the decoded byte length of
// upstream's live `g` packet (0 if unknown).
func DefaultRegMap(machine elf.Machine, liveGByteLen int) *RegMap {
	var regs []RegDesc
	switch machine {
	case elf.EM_RISCV:
		for i := 0; i < 32; i++ {
			regs = append(regs, RegDesc{
				Name:     fmt.Sprintf("x%d", i),
				RegNum:   i,
				ByteSize: 4,
				GOffset:  i * 4,
			})
		}
		regs = append(regs, RegDesc{
			Name:     "pc",
			RegNum:   32,
			ByteSize: 4,
			GOffset:  32 * 4,
		})
	default:
		// ARM Cortex-M: r0..r12 (0..12), sp (13), lr (14), pc (15)
		names := []string{
			"r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7",
			"r8", "r9", "r10", "r11", "r12", "sp", "lr", "pc",
		}
		for i, n := range names {
			regs = append(regs, RegDesc{
				Name:     n,
				RegNum:   i,
				ByteSize: 4,
				GOffset:  i * 4,
			})
		}
		// Legacy ARM GDB without XML uses 8x12-byte FPA regs (16..23) + 4-byte
		// fps (24) + 4-byte cpsr (25) = 168 bytes total. Modern M-profile GDB
		// servers pack xpsr right after pc at reg 16 (offset 64, 68+ bytes).
		if liveGByteLen == 168 {
			for i := 0; i < 8; i++ {
				regs = append(regs, RegDesc{
					Name:     fmt.Sprintf("f%d", i),
					RegNum:   16 + i,
					ByteSize: 12,
					GOffset:  64 + i*12,
				})
			}
			regs = append(regs,
				RegDesc{Name: "fps", RegNum: 24, ByteSize: 4, GOffset: 160},
				RegDesc{Name: "cpsr", RegNum: 25, ByteSize: 4, GOffset: 164},
			)
		} else {
			regs = append(regs, RegDesc{
				Name:     "xpsr",
				RegNum:   16,
				ByteSize: 4,
				GOffset:  16 * 4,
			})
		}
	}
	return newRegMapFromList(regs)
}

// xtensaRegsAfterAR are each ESP32 core's GDB registers after pc and
// ar0..ar63 (numbers 0..64, the same on every core), in register number
// order, as far as the registers a saved goroutine context holds. From
// 'maint print remote-registers' of Espressif's GDB for each chip: OpenOCD
// serves no target description for Xtensa, so GDB uses these built-in
// layouts.
var xtensaRegsAfterAR = map[string][]string{
	"esp32": {
		"lbeg", "lend", "lcount", "sar", "windowbase", "windowstart", "configid0", "configid1",
		"ps", "threadptr", "br", "scompare1", "acclo", "acchi", "m0", "m1",
		"m2", "m3", "expstate", "f64r_lo", "f64r_hi", "f64s", "f0", "f1",
		"f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9",
		"f10", "f11", "f12", "f13", "f14", "f15", "fcr", "fsr",
	},
	"esp32s2": {
		"sar", "windowbase", "windowstart", "configid0", "configid1", "ps",
	},
	"esp32s3": {
		"lbeg", "lend", "lcount", "sar", "windowbase", "windowstart", "configid0", "configid1",
		"ps", "threadptr", "br", "scompare1", "acclo", "acchi", "m0", "m1",
		"m2", "m3", "gpio_out", "f0", "f1", "f2", "f3", "f4",
		"f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
		"f13", "f14", "f15", "fcr", "fsr",
	},
}

// XtensaRegMap returns the register map of the ESP32 core chip (esp32,
// esp32s2, esp32s3), or nil for another chip.
func XtensaRegMap(chip string) *RegMap {
	after, ok := xtensaRegsAfterAR[strings.ToLower(chip)]
	if !ok {
		return nil
	}
	regs := []RegDesc{{Name: "pc", RegNum: 0, ByteSize: 4, GOffset: 0}}
	for i := 0; i < 64; i++ {
		regs = append(regs, RegDesc{Name: fmt.Sprintf("ar%d", i), RegNum: 1 + i, ByteSize: 4, GOffset: (1 + i) * 4})
	}
	for i, name := range after {
		regs = append(regs, RegDesc{Name: name, RegNum: 65 + i, ByteSize: 4, GOffset: (65 + i) * 4})
	}
	return newRegMapFromList(regs)
}

func newRegMapFromList(list []RegDesc) *RegMap {
	sorted := append([]RegDesc(nil), list...)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].RegNum < sorted[j].RegNum
	})
	byNum := make(map[int]RegDesc, len(sorted))
	off := 0
	for i := range sorted {
		sorted[i].GOffset = off
		off += sorted[i].ByteSize
		byNum[sorted[i].RegNum] = sorted[i]
	}
	return &RegMap{
		byNum:      byNum,
		ordered:    sorted,
		totalGSize: off,
	}
}

// RegByNum looks up register metadata by GDB register number.
func (m *RegMap) RegByNum(regNum int) (RegDesc, bool) {
	if m == nil {
		return RegDesc{}, false
	}
	r, ok := m.byNum[regNum]
	return r, ok
}

// FormatGPacket formats an RSP `g` reply for a suspended goroutine frame,
// matching liveTemplate's exact byte length when non-empty.
func (m *RegMap) FormatGPacket(frame *SavedFrame, liveTemplate []byte) string {
	total := m.totalGSize
	if len(liveTemplate) > 0 {
		total = len(liveTemplate)
	}
	buf := make([]byte, total)
	if len(liveTemplate) == total {
		// Preserve read-only/system registers (e.g. control, primask, msp) from
		// liveTemplate while zeroing general/FPU slots not present in frame.
		copy(buf, liveTemplate)
	}

	for _, r := range m.ordered {
		if r.GOffset < 0 || r.GOffset+r.ByteSize > len(buf) {
			continue
		}
		if sv, ok := frame.Lookup(r.Name); ok {
			putLittleEndianUint(buf[r.GOffset:r.GOffset+r.ByteSize], sv.Val)
		} else if isVolatilePerGoroutineReg(r.Name) {
			clear(buf[r.GOffset : r.GOffset+r.ByteSize])
		}
	}
	return hex.EncodeToString(buf)
}

// FormatPPacket formats an RSP `p<regno>` reply for a single register on a
// suspended goroutine. Returns ("", false) if regNum is unknown and caller
// should fall back.
func (m *RegMap) FormatPPacket(regNum int, frame *SavedFrame) (string, bool) {
	r, ok := m.RegByNum(regNum)
	if !ok || r.ByteSize <= 0 {
		return "", false
	}
	buf := make([]byte, r.ByteSize)
	if sv, found := frame.Lookup(r.Name); found {
		putLittleEndianUint(buf, sv.Val)
		return hex.EncodeToString(buf), true
	}
	if isVolatilePerGoroutineReg(r.Name) {
		return hex.EncodeToString(buf), true
	}
	return "", false
}

// WriteSavedReg writes rawValBytes into the saved stack slot of regNum on a
// suspended goroutine when backed by target RAM.
func (m *RegMap) WriteSavedReg(regNum int, rawValBytes []byte, frame *SavedFrame, memWrite MemoryWriter) error {
	r, ok := m.RegByNum(regNum)
	if !ok {
		return fmt.Errorf("unknown register %d", regNum)
	}
	sv, found := frame.Lookup(r.Name)
	if !found || sv.StackAddr == 0 || len(rawValBytes) != sv.ByteSize {
		return fmt.Errorf("register %s is not writable on suspended stack frame", r.Name)
	}
	// Preserve Thumb bit 0 if writing ARM PC into HW exception frame.
	if strings.EqualFold(r.Name, "pc") && len(rawValBytes) == 4 {
		val := binary.LittleEndian.Uint32(rawValBytes) | 1
		var tmp [4]byte
		binary.LittleEndian.PutUint32(tmp[:], val)
		return memWrite(sv.StackAddr, tmp[:])
	}
	return memWrite(sv.StackAddr, rawValBytes)
}

func isVolatilePerGoroutineReg(name string) bool {
	low := strings.ToLower(name)
	if low == "fpscr" {
		return true
	}
	if len(low) >= 2 && (low[0] == 's' || low[0] == 'd' || low[0] == 'f') {
		_, err := strconv.Atoi(low[1:])
		return err == nil
	}
	return false
}

func putLittleEndianUint(dst []byte, val uint64) {
	for i := range dst {
		dst[i] = byte(val >> (8 * i))
	}
}

var (
	xmlTagRe     = regexp.MustCompile(`(?s)<(xi:include|reg)\b([^>]*?)/?>`)
	xmlAttrRe    = regexp.MustCompile(`([A-Za-z0-9_:-]+)\s*=\s*"([^"]*)"`)
	xmlCommentRe = regexp.MustCompile(`(?s)<!--.*?-->`)
)

// ParseTargetXMLAnnexes parses `target.xml` and any `<xi:include href="..."/>`
// feature annexes collected from `qXfer:features:read:` into a RegMap.
// Returns nil if no `<reg>` definitions have been parsed yet.
func ParseTargetXMLAnnexes(annexes map[string]string) *RegMap {
	root, ok := annexes["target.xml"]
	if !ok || root == "" {
		return nil
	}
	var regs []RegDesc
	nextNum := 0
	visited := map[string]bool{}

	var walk func(name, content string)
	walk = func(name, content string) {
		if visited[name] {
			return
		}
		visited[name] = true
		clean := xmlCommentRe.ReplaceAllString(content, "")
		for _, m := range xmlTagRe.FindAllStringSubmatch(clean, -1) {
			tag := m[1]
			attrs := parseXMLAttrs(m[2])
			switch tag {
			case "xi:include":
				href := strings.TrimSpace(attrs["href"])
				if href != "" {
					if sub, exists := annexes[href]; exists {
						walk(href, sub)
					}
				}
			case "reg":
				rName := strings.ToLower(strings.TrimSpace(attrs["name"]))
				bitSize, err := strconv.Atoi(strings.TrimSpace(attrs["bitsize"]))
				if err != nil || bitSize <= 0 || rName == "" {
					continue
				}
				regNum := nextNum
				if rnStr, hasRN := attrs["regnum"]; hasRN {
					if parsed, pErr := parseAutoInt(strings.TrimSpace(rnStr)); pErr == nil {
						regNum = parsed
					}
				}
				nextNum = regNum + 1
				regs = append(regs, RegDesc{
					Name:     rName,
					RegNum:   regNum,
					ByteSize: (bitSize + 7) / 8,
				})
			}
		}
	}

	walk("target.xml", root)
	if len(regs) == 0 {
		return nil
	}
	return newRegMapFromList(regs)
}

func parseXMLAttrs(raw string) map[string]string {
	out := map[string]string{}
	for _, m := range xmlAttrRe.FindAllStringSubmatch(raw, -1) {
		out[strings.ToLower(m[1])] = m[2]
	}
	return out
}

func parseAutoInt(s string) (int, error) {
	v, err := strconv.ParseInt(s, 0, 32)
	return int(v), err
}
