package dap

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Exception stops, explained: what a hard fault or panic the target stopped
// on was, for the IDE's exception view (exceptionInfo) and agents
// (sigo/fault).
//
//   - sigo/fault {}: the exception the target is stopped on, decoded: a
//     Fault. It fails unless the last stop was at an exception breakpoint.
//   - exceptionInfo: answered by the proxy at an exception stop, with the
//     Fault's summary and causes.
//
// A hard fault stop is in the architecture's fault function, which the
// chip package hands the exception frame:
//
//   - Cortex-M: runtime.hardfault(estack *exceptionFrame), the frame the
//     core stacked (r0-r3, r12, lr, pc, xpsr). The cause is in the SCB's
//     fault status registers (CFSR, HFSR) and address registers (MMFAR,
//     BFAR); ARMv6-M has none of them.
//   - RISC-V: rv32.fault(cause uint32, frame *trapFrame): mcause, and the
//     trap frame with mepc and ra; mtval as GDB reads it, if it can.
//   - Xtensa: lx.fault(cause uint32, frame *trapFrame): EXCCAUSE, and the
//     trap frame with pc, a0 and EXCVADDR.
//
// A stop in a vendor handler (HardFault_Handler) has no frame: only the
// fault registers are decoded.

// Fault is a decoded exception.
type Fault struct {
	// Kind is panic, or the fault: hardfault, memmanage, busfault,
	// usagefault (Cortex-M), or the architecture's cause name.
	Kind string `json:"kind"`
	Arch string `json:"arch,omitempty"`
	// Summary is one line: "precise data bus error at 0xf0000000".
	Summary string `json:"summary"`
	// Causes are every cause the status registers report.
	Causes []string `json:"causes,omitempty"`
	// Address is the faulting data or instruction address, when the
	// hardware recorded one.
	Address string `json:"address,omitempty"`
	// PC is where the fault happened; Location its source, and Caller
	// where that function was called from (the stacked lr or ra).
	PC       string         `json:"pc,omitempty"`
	Location *FaultLocation `json:"location,omitempty"`
	Caller   *FaultLocation `json:"caller,omitempty"`
	// Value is a panic's value, as the debugger shows Go values.
	Value string `json:"value,omitempty"`
	// Registers are the fault status registers and the exception frame,
	// by name, in hex.
	Registers map[string]string `json:"registers,omitempty"`
	// Note says what couldn't be read.
	Note string `json:"note,omitempty"`
}

// FaultLocation is a code address's function and source line.
type FaultLocation struct {
	Function string `json:"function,omitempty"`
	File     string `json:"file,omitempty"`
	Line     int    `json:"line,omitempty"`
}

// exceptionStop is the exception the target last stopped at.
type exceptionStop struct {
	filter string
	thread int
}

// --- Cortex-M ---

// Cortex-M SCB fault registers.
const (
	scbCFSR  = 0xE000ED28
	scbHFSR  = 0xE000ED2C
	scbMMFAR = 0xE000ED34
	scbBFAR  = 0xE000ED38
)

var cfsrBits = []struct {
	bit   uint
	kind  string
	cause string
}{
	{0, "memmanage", "instruction access violation: executing from a no-execute region"},
	{1, "memmanage", "data access violation"},
	{3, "memmanage", "MemManage fault unstacking on exception return"},
	{4, "memmanage", "MemManage fault stacking on exception entry (stack overflow?)"},
	{5, "memmanage", "MemManage fault in lazy floating-point state preservation"},
	{8, "busfault", "instruction bus error"},
	{9, "busfault", "precise data bus error"},
	{10, "busfault", "imprecise data bus error: the faulting access is before the stacked PC"},
	{11, "busfault", "bus fault unstacking on exception return"},
	{12, "busfault", "bus fault stacking on exception entry (stack overflow?)"},
	{13, "busfault", "bus fault in lazy floating-point state preservation"},
	{16, "usagefault", "undefined instruction"},
	{17, "usagefault", "invalid state: a branch to an address without the Thumb bit (a bad function pointer?)"},
	{18, "usagefault", "invalid PC loaded on exception return"},
	{19, "usagefault", "coprocessor access while it is disabled (the FPU?)"},
	{20, "usagefault", "stack overflow: the stack limit register was crossed"},
	{24, "usagefault", "unaligned access"},
	{25, "usagefault", "integer division by zero"},
}

const (
	cfsrMMARVALID = 1 << 7
	cfsrBFARVALID = 1 << 15
	hfsrVECTTBL   = 1 << 1
	hfsrFORCED    = 1 << 30
	hfsrDEBUGEVT  = 1 << 31
)

// decodeCortexM fills f's kind, summary, causes and address from the fault
// registers.
func decodeCortexM(f *Fault, cfsr, hfsr, mmfar, bfar uint32) {
	f.Kind = "hardfault"
	var primary string
	for _, b := range cfsrBits {
		if cfsr&(1<<b.bit) == 0 {
			continue
		}
		cause := b.cause
		switch {
		case b.kind == "memmanage" && b.bit <= 1 && cfsr&cfsrMMARVALID != 0:
			cause += fmt.Sprintf(" at %#x", mmfar)
			f.Address = fmt.Sprintf("%#x", mmfar)
		case b.kind == "busfault" && b.bit == 9 && cfsr&cfsrBFARVALID != 0:
			cause += fmt.Sprintf(" at %#x", bfar)
			f.Address = fmt.Sprintf("%#x", bfar)
		}
		if primary == "" {
			primary, f.Kind = cause, b.kind
		}
		f.Causes = append(f.Causes, cause)
	}
	if hfsr&hfsrVECTTBL != 0 {
		f.Causes = append(f.Causes, "vector table read fault on exception processing")
		if primary == "" {
			primary = "vector table read fault"
		}
	}
	if hfsr&hfsrFORCED != 0 {
		f.Causes = append(f.Causes, "escalated to a hard fault: its own fault handler is disabled or couldn't run")
	}
	if hfsr&hfsrDEBUGEVT != 0 {
		f.Causes = append(f.Causes, "debug event (a breakpoint instruction with no debugger attached?)")
		if primary == "" {
			primary = "debug event"
		}
	}
	if primary == "" {
		primary = "hard fault with no cause recorded (ARMv6-M has no fault status registers)"
	}
	f.Summary = primary
}

// --- RISC-V ---

var riscvCauses = map[uint32]string{
	0: "instruction address misaligned", 1: "instruction access fault", 2: "illegal instruction",
	3: "breakpoint", 4: "load address misaligned", 5: "load access fault",
	6: "store address misaligned", 7: "store access fault", 8: "environment call from U-mode",
	9: "environment call from S-mode", 11: "environment call from M-mode",
	12: "instruction page fault", 13: "load page fault", 15: "store page fault",
}

// riscvAddressCauses record the faulting address in mtval.
var riscvAddressCauses = map[uint32]bool{0: true, 1: true, 4: true, 5: true, 6: true, 7: true, 12: true, 13: true, 15: true}

func decodeRISCV(f *Fault, mcause uint32, mtval *uint64) {
	f.Kind = "fault"
	if mcause&(1<<31) != 0 {
		f.Summary = fmt.Sprintf("unexpected interrupt %d", mcause&^(1<<31))
		return
	}
	name, ok := riscvCauses[mcause]
	if !ok {
		name = fmt.Sprintf("exception %d", mcause)
	}
	f.Kind = strings.ReplaceAll(name, " ", "_")
	f.Summary = name
	if mtval != nil {
		switch {
		case riscvAddressCauses[mcause]:
			f.Address = fmt.Sprintf("%#x", *mtval)
			f.Summary += " at " + f.Address
		case mcause == 2 && *mtval != 0:
			f.Summary += fmt.Sprintf(" (instruction bits %#x)", *mtval)
		}
	}
	f.Causes = []string{f.Summary}
}

// --- Xtensa ---

var xtensaCauses = map[uint32]string{
	0: "illegal instruction", 1: "syscall", 2: "instruction fetch error", 3: "load/store error",
	4: "level-1 interrupt", 5: "alloca (MOVSP)", 6: "integer divide by zero", 8: "privileged instruction",
	9: "unaligned load/store", 12: "instruction fetch PIF data error", 13: "load/store PIF data error",
	14: "instruction fetch PIF address error", 15: "load/store PIF address error",
	16: "instruction TLB miss", 17: "instruction TLB multi-hit", 18: "instruction fetch privilege violation",
	20: "instruction fetch from a prohibited region", 24: "load/store TLB miss", 25: "load/store TLB multi-hit",
	26: "load/store privilege violation", 28: "load from a prohibited region (a nil or wild pointer?)",
	29: "store to a prohibited region (a nil or wild pointer?)",
}

func xtensaHasAddress(cause uint32) bool {
	return cause == 2 || cause == 3 || cause == 9 || (cause >= 12 && cause <= 29)
}

func decodeXtensa(f *Fault, cause uint32, excvaddr uint32) {
	name, ok := xtensaCauses[cause]
	if !ok && cause >= 32 && cause <= 39 {
		name, ok = fmt.Sprintf("coprocessor %d disabled", cause-32), true
	}
	if !ok {
		name = fmt.Sprintf("exception cause %d", cause)
	}
	// The kind is the cause's name: load_store_pif_address_error.
	kind, _, _ := strings.Cut(name, " (")
	f.Kind = strings.ToLower(strings.NewReplacer(" ", "_", "/", "_", "-", "_").Replace(kind))
	f.Summary = name
	if xtensaHasAddress(cause) {
		f.Address = fmt.Sprintf("%#x", excvaddr)
		f.Summary += " at " + f.Address
	}
	f.Causes = []string{f.Summary}
}

// --- the proxy's side ---

// handleFaultRequest serves sigo/fault and, at an exception stop,
// exceptionInfo; it reports whether m was one of them.
func (p *Proxy) handleFaultRequest(m *Message) bool {
	switch m.Command {
	case "sigo/fault", "exceptionInfo":
	default:
		return false
	}
	p.mu.Lock()
	stop := p.exception
	p.mu.Unlock()
	if stop == nil {
		if m.Command == "exceptionInfo" {
			p.respond(m, false, "the target isn't stopped at an exception", nil)
		} else {
			p.respond(m, false, "the target isn't stopped at an exception (a panic or a hard fault)", nil)
		}
		return true
	}
	go func() {
		f, err := p.fault(*stop)
		if err != nil {
			p.respond(m, false, err.Error(), nil)
			return
		}
		if m.Command == "sigo/fault" {
			p.respond(m, true, "", f)
			return
		}
		message := f.Summary
		for _, c := range f.Causes {
			if c != f.Summary {
				message += "\n" + c
			}
		}
		if f.Location != nil && f.Location.File != "" {
			message += fmt.Sprintf("\nat %s (%s:%d)", f.Location.Function, f.Location.File, f.Location.Line)
		}
		p.respond(m, true, "", map[string]any{
			"exceptionId": stop.filter,
			"description": f.Summary,
			"breakMode":   "always",
			"details":     map[string]any{"message": message, "typeName": f.Kind},
		})
	}()
	return true
}

// faultFrame is a frame of the stopped thread, as GDB gives it.
type faultFrame struct {
	ID   int    `json:"id"`
	Name string `json:"name"`
	Line int    `json:"line"`
	Src  *struct {
		Path string `json:"path"`
	} `json:"source"`
}

// fault decodes the exception the target is stopped at.
func (p *Proxy) fault(stop exceptionStop) (*Fault, error) {
	args, _ := json.Marshal(map[string]any{"threadId": stop.thread, "levels": 20})
	r := p.call("stackTrace", args, 10*time.Second)
	if r == nil || r.Success == nil || !*r.Success {
		return nil, fmt.Errorf("reading the stack: %s", messageOf(r))
	}
	var body struct {
		StackFrames []faultFrame `json:"stackFrames"`
	}
	_ = json.Unmarshal(r.Body, &body)
	if len(body.StackFrames) == 0 {
		return nil, errors.New("the stopped thread has no frames")
	}
	top := body.StackFrames[0]
	if stop.filter == "panic" {
		return p.panicFault(top, body.StackFrames)
	}
	f := &Fault{Registers: map[string]string{}}
	switch name := top.Name; {
	case name == "runtime.hardfault" || name == "HardfaultHandler" || name == "HardFault_Handler" || strings.HasSuffix(name, "cortexm.hardfault"):
		f.Arch = "cortex-m"
		p.cortexMFault(f, top, name != "HardfaultHandler" && name != "HardFault_Handler")
	case strings.HasSuffix(name, "rv32.fault"):
		f.Arch = "riscv"
		p.riscvFault(f, top)
	case strings.HasSuffix(name, "lx.fault"):
		f.Arch = "xtensa"
		p.xtensaFault(f, top)
	default:
		f.Kind = "hardfault"
		f.Summary = "stopped in the fault handler " + name
		f.Note = "no decoder for this fault handler"
	}
	if len(f.Registers) == 0 {
		f.Registers = nil
	}
	return f, nil
}

// panicFault describes a stop in runtime._panic: its value, and where the
// panic came from (the first frame outside the runtime).
func (p *Proxy) panicFault(top faultFrame, frames []faultFrame) (*Fault, error) {
	f := &Fault{Kind: "panic", Summary: "panic"}
	if v, err := p.values.evaluateRendered("arg", top.ID); err == nil {
		f.Value = v
		f.Summary = "panic: " + panicText(v)
	} else {
		f.Note = "the panic value couldn't be read: " + err.Error()
	}
	for _, fr := range frames[1:] {
		if strings.HasPrefix(fr.Name, "runtime.") || strings.HasPrefix(fr.Name, "runtime[") {
			continue
		}
		f.Location = &FaultLocation{Function: fr.Name, Line: fr.Line}
		if fr.Src != nil {
			f.Location.File = fr.Src.Path
		}
		break
	}
	return f, nil
}

// panicText is a panic value as Go prints it: a string's text without
// quotes (the debugger shows an interface as string("...")).
func panicText(v string) string {
	if m := stringValue.FindStringSubmatch(v); m != nil {
		if text, err := strconv.Unquote(m[1]); err == nil {
			return text
		}
	}
	return v
}

var stringValue = regexp.MustCompile(`^string\(("(?:[^"\\]|\\.)*")\)$`)

func (p *Proxy) cortexMFault(f *Fault, top faultFrame, hasFrame bool) {
	read := func(name string, addr uint64) uint32 {
		v, err := p.readRegister(registerRef{Address: addr, Size: 32})
		if err != nil {
			f.Note = strings.TrimSpace(f.Note + " " + name + " unreadable: " + err.Error() + ".")
			return 0
		}
		f.Registers[name] = fmt.Sprintf("%#08x", v)
		return uint32(v)
	}
	cfsr, hfsr := read("CFSR", scbCFSR), read("HFSR", scbHFSR)
	mmfar, bfar := read("MMFAR", scbMMFAR), read("BFAR", scbBFAR)
	decodeCortexM(f, cfsr, hfsr, mmfar, bfar)
	if !hasFrame {
		f.Note = strings.TrimSpace(f.Note + " Stopped at the handler's entry: the exception frame isn't known yet.")
		return
	}
	addr, err := p.evalNumber("(unsigned long)estack", top.ID)
	if err != nil {
		f.Note = strings.TrimSpace(f.Note + " The exception frame couldn't be found: " + err.Error())
		return
	}
	words, err := p.readWords(addr, 8)
	if err != nil {
		f.Note = strings.TrimSpace(f.Note + " The exception frame couldn't be read: " + err.Error())
		return
	}
	for i, name := range []string{"r0", "r1", "r2", "r3", "r12", "lr", "pc", "xpsr"} {
		f.Registers[name] = fmt.Sprintf("%#08x", words[i])
	}
	f.Registers["sp"] = fmt.Sprintf("%#08x", addr)
	p.locate(f, uint64(words[6]), uint64(words[5]&^1))
}

func (p *Proxy) riscvFault(f *Fault, top faultFrame) {
	cause, err := p.evalNumber("cause", top.ID)
	if err != nil {
		f.Kind, f.Summary, f.Note = "fault", "fault", "mcause couldn't be read: "+err.Error()
		return
	}
	var mtval *uint64
	if v, err := p.evalNumber("$mtval", top.ID); err == nil {
		mtval = &v
		f.Registers["mtval"] = fmt.Sprintf("%#08x", v)
	}
	f.Registers["mcause"] = fmt.Sprintf("%#08x", cause)
	decodeRISCV(f, uint32(cause), mtval)
	addr, err := p.evalNumber("(unsigned long)frame", top.ID)
	if err != nil {
		return
	}
	// trapFrame: ra, t0-t2, s0-s1, a0-a7, s2-s11, t3-t6, mepc, mstatus.
	words, err := p.readWords(addr, 30)
	if err != nil {
		f.Note = "the trap frame couldn't be read: " + err.Error()
		return
	}
	f.Registers["ra"] = fmt.Sprintf("%#08x", words[0])
	f.Registers["mepc"] = fmt.Sprintf("%#08x", words[28])
	f.Registers["mstatus"] = fmt.Sprintf("%#08x", words[29])
	f.Registers["sp"] = fmt.Sprintf("%#08x", addr)
	p.locate(f, uint64(words[28]), uint64(words[0]))
}

func (p *Proxy) xtensaFault(f *Fault, top faultFrame) {
	addr, err := p.evalNumber("(unsigned long)frame", top.ID)
	if err != nil {
		f.Kind, f.Summary, f.Note = "fault", "fault", "the trap frame couldn't be found: "+err.Error()
		return
	}
	// trapFrame: pc, ps, a0-a15, sar, exccause, excvaddr, ...
	words, err := p.readWords(addr, 21)
	if err != nil {
		f.Kind, f.Summary, f.Note = "fault", "fault", "the trap frame couldn't be read: "+err.Error()
		return
	}
	pc, a0 := words[0], words[2]
	f.Registers["pc"] = fmt.Sprintf("%#08x", pc)
	f.Registers["ps"] = fmt.Sprintf("%#08x", words[1])
	f.Registers["a0"] = fmt.Sprintf("%#08x", a0)
	f.Registers["a1"] = fmt.Sprintf("%#08x", words[3])
	f.Registers["exccause"] = fmt.Sprintf("%#08x", words[19])
	f.Registers["excvaddr"] = fmt.Sprintf("%#08x", words[20])
	decodeXtensa(f, words[19], words[20])
	// a0 is a windowed return address: its top two bits are the window
	// increment, the rest come from the caller's region.
	ret := a0&0x3fffffff | pc&0xc0000000
	p.locate(f, uint64(pc), uint64(ret))
}

// locate fills in the fault's PC and the source of it and the caller.
func (p *Proxy) locate(f *Fault, pc, caller uint64) {
	f.PC = fmt.Sprintf("%#x", pc)
	info, err := p.elfInfo()
	if err != nil {
		return
	}
	f.Location = locationOf(info, pc)
	if caller != 0 {
		// The return address is after the call: look up the call itself.
		f.Caller = locationOf(info, caller-1)
	}
}

func locationOf(info *elfInfo, addr uint64) *FaultLocation {
	l := &FaultLocation{}
	if s, ok := info.function(addr); ok {
		l.Function = s.Name
	}
	l.File, l.Line = info.lineFor(addr)
	if l.Function == "" && l.File == "" {
		return nil
	}
	return l
}

// numberText finds the number in a GDB evaluate result: "536870912",
// "-268435456" (a register GDB types as signed), "0x20000000", or
// "(T *) 0x20000000".
var numberText = regexp.MustCompile(`(0x[0-9a-fA-F]+|-?\d+)\s*$`)

// parseNumber parses numberText's match. A negative number is a signed
// 32-bit register's value: its bits are returned.
func parseNumber(text string) (uint64, error) {
	if strings.HasPrefix(text, "-") {
		n, err := strconv.ParseInt(text, 10, 64)
		if err != nil {
			return 0, err
		}
		if n >= math.MinInt32 {
			return uint64(uint32(int32(n))), nil
		}
		return uint64(n), nil
	}
	return strconv.ParseUint(text, 0, 64)
}

// evalNumber evaluates a C expression in a frame as an unsigned number.
func (p *Proxy) evalNumber(expr string, frameID int) (uint64, error) {
	args, _ := json.Marshal(map[string]any{"expression": expr, "frameId": frameID, "context": "watch"})
	r := p.call("evaluate", args, 10*time.Second)
	if r == nil || r.Success == nil || !*r.Success {
		return 0, fmt.Errorf("%s: %s", expr, messageOf(r))
	}
	var body struct {
		Result string `json:"result"`
	}
	_ = json.Unmarshal(r.Body, &body)
	m := numberText.FindStringSubmatch(strings.TrimSpace(body.Result))
	if m == nil {
		return 0, fmt.Errorf("%s = %q: not a number", expr, body.Result)
	}
	return parseNumber(m[1])
}

// readWords reads n little-endian 32-bit words at addr.
func (p *Proxy) readWords(addr uint64, n int) ([]uint32, error) {
	args, _ := json.Marshal(map[string]any{"memoryReference": fmt.Sprintf("%#x", addr), "count": 4 * n})
	r := p.call("readMemory", args, 10*time.Second)
	if r == nil || r.Success == nil || !*r.Success {
		return nil, fmt.Errorf("reading %#x: %s", addr, messageOf(r))
	}
	var body struct {
		Data string `json:"data"`
	}
	_ = json.Unmarshal(r.Body, &body)
	data, err := base64.StdEncoding.DecodeString(body.Data)
	if err != nil || len(data) < 4*n {
		return nil, fmt.Errorf("reading %#x: got %d of %d bytes", addr, len(data), 4*n)
	}
	words := make([]uint32, n)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(data[4*i:])
	}
	return words, nil
}
