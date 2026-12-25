package middleware

import (
	"context"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/rsp"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func putWords(dst []byte, base uint32, words ...uint32) {
	for i, w := range words {
		off := int(base) + i*4
		binary.LittleEndian.PutUint32(dst[off:off+4], w)
	}
}

func TestDecodeCortexMSavedFrameBasicAndFPUAndSTKALIGN(t *testing.T) {
	mem := make([]byte, 0x1000)
	memRead := func(addr uint64, size int) ([]byte, error) {
		off := int(addr - 0x20000000)
		if off < 0 || off+size > len(mem) {
			return nil, fmt.Errorf("out of range 0x%x", addr)
		}
		out := make([]byte, size)
		copy(out, mem[off:off+size])
		return out, nil
	}

	// 1. Basic frame without STKALIGN (xPSR bit 9 == 0): total 68 bytes.
	const spBasic = uint32(0x20000100)
	putWords(mem, spBasic-0x20000000,
		// SW core block: r4..r11 + EXC_RETURN (0xFFFFFFFD -> bit 4 == 1, no FPU)
		0x44444444, 0x55555555, 0x66666666, 0x77777777,
		0x88888888, 0x99999999, 0xaaaaaaaa, 0xbbbbbbbb,
		0xfffffffd,
		// HW basic exception frame: r0, r1, r2, r3, r12, lr, pc (Thumb bit set), xPSR
		0x00000001, 0x00000002, 0x00000003, 0x00000004,
		0xcccccccc, 0x08001235, 0x08004569, 0x01000000,
	)

	basic, err := DecodeCortexMSavedFrame(spBasic, memRead)
	if err != nil {
		t.Fatalf("DecodeCortexMSavedFrame(basic): %v", err)
	}
	if basic.FPActive {
		t.Fatalf("expected FPActive=false for EXC_RETURN=0xFFFFFFFD")
	}
	if basic.SP != uint64(spBasic+68) {
		t.Fatalf("basic SP = 0x%x, want 0x%x", basic.SP, spBasic+68)
	}
	if basic.PC != 0x08004568 {
		t.Fatalf("basic PC = 0x%x, want 0x08004568 (Thumb bit cleared)", basic.PC)
	}
	for name, want := range map[string]uint64{
		"r0": 1, "r3": 4, "r4": 0x44444444, "r11": 0xbbbbbbbb,
		"r12": 0xcccccccc, "lr": 0x08001235, "xpsr": 0x01000000, "sp": uint64(spBasic + 68),
	} {
		got, ok := basic.Lookup(name)
		if !ok || got.Val != want {
			t.Fatalf("basic reg %s = 0x%x (ok=%v), want 0x%x", name, got.Val, ok, want)
		}
	}

	// 2. Basic frame WITH STKALIGN (xPSR bit 9 == 1): total 72 bytes.
	const spAligned = uint32(0x20000200)
	putWords(mem, spAligned-0x20000000,
		0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b,
		0xfffffffd,
		0x10, 0x11, 0x12, 0x13, 0x1c, 0x08000101, 0x08000201, 0x01000200, // bit 9 set!
	)
	aligned, err := DecodeCortexMSavedFrame(spAligned, memRead)
	if err != nil {
		t.Fatalf("DecodeCortexMSavedFrame(aligned): %v", err)
	}
	if aligned.SP != uint64(spAligned+72) {
		t.Fatalf("aligned SP = 0x%x, want 0x%x", aligned.SP, spAligned+72)
	}

	// 3. Extended FPU frame WITH STKALIGN (EXC_RETURN = 0xFFFFFFED, xPSR bit 9 == 1):
	//    36 (SW core) + 64 (SW s16..s31) + 32 (HW basic) + 72 (HW s0..s15+fpscr+res) + 4 (pad) = 208 bytes!
	const spFPU = uint32(0x20000400)
	var fpWords []uint32
	for i := 4; i <= 11; i++ {
		fpWords = append(fpWords, uint32(0x100+i))
	}
	fpWords = append(fpWords, 0xffffffed) // EXC_RETURN bit 4 == 0 -> FPU active
	for s := 16; s <= 31; s++ {
		fpWords = append(fpWords, uint32(0x3f800000+s))
	}
	// HW basic: r0..r3, r12, lr, pc, xpsr (with bit 9 set)
	fpWords = append(fpWords, 0xa0, 0xa1, 0xa2, 0xa3, 0xac, 0x08009991, 0x0800aaa1, 0x01000200)
	// HW FP: s0..s15, fpscr, reserved
	for s := 0; s <= 15; s++ {
		fpWords = append(fpWords, uint32(0x40000000+s))
	}
	fpWords = append(fpWords, 0x20000010, 0x00000000)
	putWords(mem, spFPU-0x20000000, fpWords...)

	fpuFrame, err := DecodeCortexMSavedFrame(spFPU, memRead)
	if err != nil {
		t.Fatalf("DecodeCortexMSavedFrame(fpu): %v", err)
	}
	if !fpuFrame.FPActive {
		t.Fatalf("expected FPActive=true for EXC_RETURN=0xFFFFFFED")
	}
	if fpuFrame.SP != uint64(spFPU+208) {
		t.Fatalf("FPU SP = 0x%x, want 0x%x", fpuFrame.SP, spFPU+208)
	}
	if fpuFrame.PC != 0x0800aaa0 {
		t.Fatalf("FPU PC = 0x%x, want 0x0800aaa0", fpuFrame.PC)
	}
	if s0, ok := fpuFrame.Lookup("s0"); !ok || s0.Val != 0x40000000 {
		t.Fatalf("s0 = 0x%x (ok=%v), want 0x40000000", s0.Val, ok)
	}
	if s31, ok := fpuFrame.Lookup("s31"); !ok || s31.Val != 0x3f80001f {
		t.Fatalf("s31 = 0x%x (ok=%v), want 0x3f80001f", s31.Val, ok)
	}
	if fpscr, ok := fpuFrame.Lookup("fpscr"); !ok || fpscr.Val != 0x20000010 {
		t.Fatalf("fpscr = 0x%x (ok=%v), want 0x20000010", fpscr.Val, ok)
	}
	wantD8 := uint64(0x3f800010) | (uint64(0x3f800011) << 32)
	if d8, ok := fpuFrame.Lookup("d8"); !ok || d8.Val != wantD8 {
		t.Fatalf("d8 = 0x%x (ok=%v), want 0x%x", d8.Val, ok, wantD8)
	}
}

func TestParseTargetXMLAnnexesAndRegFormatting(t *testing.T) {
	annexes := map[string]string{
		"target.xml": `<target version="1.0">
  <architecture>arm</architecture>
  <xi:include href="arm-m-profile.xml"/>
  <xi:include href="arm-vfp.xml"/>
</target>`,
		"arm-m-profile.xml": `<feature name="org.gnu.gdb.arm.m-profile">
  <reg name="r0" bitsize="32"/>
  <reg name="r1" bitsize="32"/>
  <reg name="r2" bitsize="32"/>
  <reg name="r3" bitsize="32"/>
  <reg name="r4" bitsize="32"/>
  <reg name="r5" bitsize="32"/>
  <reg name="r6" bitsize="32"/>
  <reg name="r7" bitsize="32"/>
  <reg name="r8" bitsize="32"/>
  <reg name="r9" bitsize="32"/>
  <reg name="r10" bitsize="32"/>
  <reg name="r11" bitsize="32"/>
  <reg name="r12" bitsize="32"/>
  <reg name="sp" bitsize="32"/>
  <reg name="lr" bitsize="32"/>
  <reg name="pc" bitsize="32"/>
  <reg name="xpsr" bitsize="32" regnum="25"/>
</feature>`,
		"arm-vfp.xml": `<feature name="org.gnu.gdb.arm.vfp">
  <reg name="d0" bitsize="64" regnum="58"/>
  <reg name="fpscr" bitsize="32"/>
</feature>`,
	}

	rm := ParseTargetXMLAnnexes(annexes)
	if rm == nil {
		t.Fatal("ParseTargetXMLAnnexes returned nil")
	}
	xpsrDesc, ok := rm.RegByNum(25)
	if !ok || xpsrDesc.Name != "xpsr" || xpsrDesc.GOffset != 64 {
		t.Fatalf("unexpected xpsr desc: %+v (ok=%v)", xpsrDesc, ok)
	}
	fpscrDesc, ok := rm.RegByNum(59)
	if !ok || fpscrDesc.Name != "fpscr" || fpscrDesc.GOffset != 76 {
		t.Fatalf("unexpected fpscr desc: %+v (ok=%v)", fpscrDesc, ok)
	}

	// Verify overlapping memory regions (e.g. STM32H7 FLASH + FLASH1 + FLASH2) coalesce cleanly.
	memXML := SynthesizeMemoryMapXML(&elfimg.TargetMetadata{
		Memories: []elfimg.MemoryRegion{
			{Name: "FLASH1", Origin: 0x08000000, Size: 0x00100000, NonVolatile: true},
			{Name: "FLASH2", Origin: 0x08100000, Size: 0x00100000, NonVolatile: true},
			{Name: "FLASH", Origin: 0x08000000, Size: 0x00200000, NonVolatile: true},
			{Name: "AXI_SRAM", Origin: 0x24000000, Size: 0x00080000},
		},
	})
	if strings.Count(memXML, `type="flash"`) != 1 || !strings.Contains(memXML, `start="0x8000000" length="0x200000"`) {
		t.Fatalf("expected single coalesced 2MB flash entry, got:\n%s", memXML)
	}
}

func TestMiddlewareGoroutinesAndMonitorCommands(t *testing.T) {
	// Simulated target RAM [0x20000000 .. 0x20010000)
	const ramBase = uint64(0x20000000)
	ram := make([]byte, 0x10000)

	writeU32 := func(addr uint64, val uint32) {
		off := int(addr - ramBase)
		binary.LittleEndian.PutUint32(ram[off:off+4], val)
	}

	// Symbol addresses in simulated RAM:
	const (
		addrHeadG      = 0x20000100
		addrCPUs       = 0x20000140
		addrNumCores   = 0x20000190
		addrDefStack   = 0x20000194
		addrSbrkStart  = 0x200001a0
		addrSbrkTop    = 0x200001a4
		addrFreeList   = 0x200001a8
		addrHeapStart  = 0x20008000
		addrHeapEnd    = 0x20010000 // 32 KB total heap
		addrGMain      = 0x20000200
		addrGWorker    = 0x20000300
		stackMainBase  = 0x20001000
		stackMainSize  = 0x00001000 // 4 KB
		stackWorkBase  = 0x20002000
		stackWorkSize  = 0x00000800 // 2 KB
		stackWorkSaved = 0x20002700
	)

	// Configure 1 core running gMain; gWorker is Parked in the ring.
	// Ring: headGoroutine -> gWorker (newest) -> gMain (oldest) -> gWorker
	writeU32(addrNumCores, 1)
	writeU32(addrDefStack, 2048)
	writeU32(addrHeadG, addrGWorker)
	writeU32(addrCPUs+0, addrGMain) // cpus[0].currentGoroutine = gMain

	// Write gMain struct (32 bytes):
	writeU32(addrGMain+0, stackMainBase+0xc00) // stale stackTop
	writeU32(addrGMain+4, 0x08001001)          // __func.f = main.main
	writeU32(addrGMain+12, stackMainSize)
	writeU32(addrGMain+16, stackMainBase)
	writeU32(addrGMain+20, addrGWorker) // next
	writeU32(addrGMain+24, addrGWorker) // prev
	ram[addrGMain-ramBase+28] = 2       // Running
	ram[addrGMain-ramBase+30] = 0       // activeCore = 0
	ram[addrGMain-ramBase+31] = 0xff    // pinnedCore = -1

	// Write gWorker struct (32 bytes) + saved Cortex-M basic frame at stackWorkSaved:
	writeU32(addrGWorker+0, stackWorkSaved)
	writeU32(addrGWorker+4, 0x08002001) // __func.f = main.worker
	writeU32(addrGWorker+12, stackWorkSize)
	writeU32(addrGWorker+16, stackWorkBase)
	writeU32(addrGWorker+20, addrGMain)
	writeU32(addrGWorker+24, addrGMain)
	ram[addrGWorker-ramBase+28] = 5    // Parked
	ram[addrGWorker-ramBase+30] = 0xff // activeCore = -1
	ram[addrGWorker-ramBase+31] = 0xff // pinnedCore = -1

	putWords(ram, uint32(stackWorkSaved-ramBase),
		0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0, 0xb0,
		0xfffffffd, // basic EXC_RETURN
		0x01, 0x02, 0x03, 0x04, 0xc0, 0x08002041, 0x08002089, 0x01000000,
	)

	// Configure picolibc heap: 8 KB arena (0x20008000..0x2000a000), with 1 free
	// chunk of 1024 bytes at 0x20009004 (size stored at 0x20009000 = -4, next=0).
	writeU32(addrSbrkStart, 0x20008000)
	writeU32(addrSbrkTop, 0x2000a000)
	writeU32(addrFreeList, 0x20009004)
	writeU32(0x20009000, 1024)
	writeU32(0x20009004, 0)

	syms := &Symbols{
		Machine:   elf.EM_ARM,
		PtrSize:   4,
		ByteOrder: binary.LittleEndian,
		TargetMeta: &elfimg.TargetMetadata{
			Arch:  "arm",
			Float: "softfp",
			Memories: []elfimg.MemoryRegion{
				{Name: "FLASH", Origin: 0x08000000, Size: 0x00100000, NonVolatile: true},
				{Name: "RAM", Origin: ramBase, Size: uint64(len(ram))},
			},
		},
		HeadGoroutine:      addrHeadG,
		CPUs:               addrCPUs,
		CPUsByteSize:       64,
		CurrentGoroutine:   addrCPUs,
		NumCores:           addrNumCores,
		GoroutineStackSize: addrDefStack,
		MallocSbrkStart:    addrSbrkStart,
		MallocSbrkTop:      addrSbrkTop,
		MallocFreeList:     addrFreeList,
		HeapStart:          addrHeapStart,
		HeapEnd:            addrHeapEnd,
		HasHeapStart:       true,
		HasHeapEnd:         true,
		Goroutine:          DefaultGoroutineLayout(4),
		CPUSlot:            DefaultCPUSlotLayout(4),
		MallocChunk:        DefaultMallocChunkLayout(4),
		Funcs: []FuncSym{
			{Addr: 0x08001000, Size: 0x200, Name: "main.main"},
			{Addr: 0x08002000, Size: 0x200, Name: "main.worker"},
		},
	}

	// Live CPU registers on core 0 (17 x 4 bytes = 68 bytes): SP = stackMainBase + 0xe00, PC = 0x08001050.
	liveRegs := make([]byte, 17*4)
	binary.LittleEndian.PutUint32(liveRegs[13*4:], uint32(stackMainBase+0xe00))
	binary.LittleEndian.PutUint32(liveRegs[15*4:], 0x08001050)
	binary.LittleEndian.PutUint32(liveRegs[16*4:], 0x01000000)

	clientPipe, proxyClientSide := net.Pipe()
	proxyUpSide, upPipe := net.Pipe()
	defer clientPipe.Close()
	defer upPipe.Close()

	// Mock upstream hardware GDB server.
	lastVCont := make(chan string, 2)
	// Focus scenario (step 7): upstream packets, and whether the target has
	// switched to gWorker.
	var focusMode atomic.Bool
	focusLog := make(chan string, 16)
	switchedToWorker := false
	go func() {
		defer upPipe.Close()
		up := rsp.NewConn(upPipe)
		for {
			ev, err := up.ReadEvent()
			if err != nil {
				return
			}
			pkt := ev.String()
			switch {
			case strings.HasPrefix(pkt, "qSupported"):
				_ = up.SendPacketString("PacketSize=4000;multiprocess+;QNonStop+;QStartNoAckMode+;qXfer:threads:read+;binary-upload+")
			case pkt == "QStartNoAckMode":
				_ = up.SendPacketString("OK")
				up.SetNoAck(true)
			case pkt == "?":
				_ = up.SendPacketString("T05thread:01;")
			case pkt == "g":
				_ = up.SendPacketString(hex.EncodeToString(liveRegs))
			case strings.HasPrefix(pkt, "m"):
				spec := pkt[1:]
				aStr, lStr, _ := strings.Cut(spec, ",")
				addr, _ := strconv.ParseUint(aStr, 16, 64)
				length, _ := strconv.ParseUint(lStr, 16, 32)
				off := int(addr - ramBase)
				if off < 0 || off+int(length) > len(ram) {
					_ = up.SendPacketString("E14")
					continue
				}
				_ = up.SendPacketString(hex.EncodeToString(ram[off : off+int(length)]))
			case focusMode.Load() && (strings.HasPrefix(pkt, "Z1,") || strings.HasPrefix(pkt, "z1,")):
				focusLog <- pkt
				_ = up.SendPacketString("OK")
			case focusMode.Load() && pkt == "s":
				// main steps off the breakpoint.
				focusLog <- pkt
				binary.LittleEndian.PutUint32(liveRegs[15*4:], 0x08001052)
				_ = up.SendPacketString("T05thread:01;")
			case focusMode.Load() && strings.HasPrefix(pkt, "vCont;"):
				focusLog <- pkt
				if !switchedToWorker {
					// main stops at the breakpoint at its PC.
					switchedToWorker = true
					_ = up.SendPacketString("T05thread:01;")
					continue
				}
				// The scheduler runs gWorker, which stops: main parks.
				writeU32(addrCPUs+0, addrGWorker)
				ram[addrGWorker-ramBase+28] = 2
				ram[addrGWorker-ramBase+30] = 0
				ram[addrGMain-ramBase+28] = 5
				ram[addrGMain-ramBase+30] = 0xff
				writeU32(addrGMain+0, stackMainBase+0xd00)
				binary.LittleEndian.PutUint32(liveRegs[13*4:], uint32(stackWorkBase+0x600))
				binary.LittleEndian.PutUint32(liveRegs[15*4:], 0x08002010)
				_ = up.SendPacketString("T05thread:01;")
			case strings.HasPrefix(pkt, "vCont;"):
				lastVCont <- pkt
				_ = up.SendPacketString("T05thread:01;")
			case strings.HasPrefix(pkt, "M"):
				spec, data, _ := strings.Cut(pkt[1:], ":")
				aStr, _, _ := strings.Cut(spec, ",")
				addr, _ := strconv.ParseUint(aStr, 16, 64)
				b, _ := hex.DecodeString(data)
				off := int(addr - ramBase)
				if off < 0 || off+len(b) > len(ram) {
					_ = up.SendPacketString("E14")
					continue
				}
				copy(ram[off:], b)
				_ = up.SendPacketString("OK")
			case strings.HasPrefix(pkt, "qRcmd,"):
				// Simulate J-Link sending an intermediate O<hex> console line before OK.
				_ = up.SendPacketString("O" + rsp.EncodeHex([]byte("Halting CPU\n")))
				_ = up.SendPacketString("OK")
			default:
				_ = up.SendPacketString("")
			}
		}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	handler := NewHandler(syms)
	go func() {
		_ = handler.ServeSession(ctx, rsp.NewConn(proxyClientSide), rsp.NewConn(proxyUpSide))
	}()

	gdb := rsp.NewConn(clientPipe)
	ask := func(cmd string) string {
		t.Helper()
		if err := gdb.SendPacketString(cmd); err != nil {
			t.Fatalf("send %q: %v", cmd, err)
		}
		ev, err := gdb.ReadEvent()
		if err != nil {
			t.Fatalf("recv for %q: %v", cmd, err)
		}
		return ev.String()
	}

	// 1. qSupported strips multiprocess+, QNonStop+, qXfer:threads:read+ and binary-upload+, and synthesizes memory-map & features.
	qSup := ask("qSupported:multiprocess+;swbreak+")
	if strings.Contains(qSup, "multiprocess") || strings.Contains(qSup, "QNonStop") || strings.Contains(qSup, "qXfer:threads") || strings.Contains(qSup, "binary-upload") {
		t.Fatalf("qSupported did not strip multiprocess/QNonStop/qXfer:threads/binary-upload: %s", qSup)
	}
	if !strings.Contains(qSup, "qXfer:memory-map:read+") || !strings.Contains(qSup, "QStartNoAckMode+") {
		t.Fatalf("qSupported missing features: %s", qSup)
	}
	if ask("QStartNoAckMode") != "OK" {
		t.Fatal("QStartNoAckMode failed")
	}
	gdb.SetNoAck(true)

	// 2. Halt query '?' rewrites thread to active goroutine (TID 1 = main.main).
	if stop := ask("?"); stop != "T05thread:1;" {
		t.Fatalf("? = %q, want T05thread:1;", stop)
	}
	if threads := ask("qfThreadInfo"); threads != "m1,2" {
		t.Fatalf("qfThreadInfo = %q, want m1,2", threads)
	}
	if ask("qsThreadInfo") != "l" {
		t.Fatal("expected qsThreadInfo = l")
	}
	if qc := ask("qC"); qc != "QC1" {
		t.Fatalf("qC = %q, want QC1", qc)
	}

	// 3. Thread extra info for TID 1 (main.main, live SP) and TID 2 (main.worker, parked).
	extra1, _ := hex.DecodeString(ask("qThreadExtraInfo,1"))
	if !strings.Contains(string(extra1), "main.main [Running, 0.5KB/4.0KB]") {
		t.Fatalf("extra1 = %q", string(extra1))
	}
	extra2, _ := hex.DecodeString(ask("qThreadExtraInfo,2"))
	if !strings.Contains(string(extra2), "main.worker [Parked,") {
		t.Fatalf("extra2 = %q", string(extra2))
	}

	// 4. Register switching: Hg1 returns live registers; Hg2 reconstructs saved PendSV frame!
	if ask("Hg1") != "OK" {
		t.Fatal("Hg1 failed")
	}
	g1Bytes, _ := hex.DecodeString(ask("g"))
	if pc1 := binary.LittleEndian.Uint32(g1Bytes[15*4:]); pc1 != 0x08001050 {
		t.Fatalf("TID 1 live PC = 0x%x, want 0x08001050", pc1)
	}

	if ask("Hg2") != "OK" {
		t.Fatal("Hg2 failed")
	}
	g2Bytes, _ := hex.DecodeString(ask("g"))
	if len(g2Bytes) != len(liveRegs) {
		t.Fatalf("TID 2 g byte length = %d, want %d", len(g2Bytes), len(liveRegs))
	}
	if pc2 := binary.LittleEndian.Uint32(g2Bytes[15*4:]); pc2 != 0x08002088 {
		t.Fatalf("TID 2 saved PC = 0x%x, want 0x08002088", pc2)
	}
	if sp2 := binary.LittleEndian.Uint32(g2Bytes[13*4:]); sp2 != stackWorkSaved+68 {
		t.Fatalf("TID 2 saved SP = 0x%x, want 0x%x", sp2, stackWorkSaved+68)
	}

	// 5. vCont translation strips synthetic goroutine TIDs.
	if stop := ask("vCont;s:1;c"); stop != "T05thread:1;" {
		t.Fatalf("vCont;s:1;c reply = %q", stop)
	}
	if got := <-lastVCont; got != "vCont;s" {
		t.Fatalf("upstream received %q for active step, want vCont;s", got)
	}

	if stop := ask("vCont;s:2;c"); stop != "T05thread:1;" {
		t.Fatalf("vCont;s:2;c reply = %q", stop)
	}
	if got := <-lastVCont; got != "vCont;c" {
		t.Fatalf("upstream received %q for parked step, want vCont;c", got)
	}

	// 6. Monitor commands: `monitor sigo goroutines`, `monitor sigo heap`, and upstream `monitor halt`.
	readMonitor := func(cmdText string) string {
		t.Helper()
		if err := gdb.SendPacketString("qRcmd," + rsp.EncodeHex([]byte(cmdText))); err != nil {
			t.Fatal(err)
		}
		var out strings.Builder
		for {
			ev, err := gdb.ReadEvent()
			if err != nil {
				t.Fatal(err)
			}
			s := ev.String()
			if s == "OK" {
				return out.String()
			}
			if strings.HasPrefix(s, "O") {
				b, _ := hex.DecodeString(s[1:])
				out.Write(b)
				continue
			}
			t.Fatalf("unexpected monitor packet %q", s)
		}
	}

	monG := readMonitor("sigo goroutines")
	if !strings.Contains(monG, "main.main") || !strings.Contains(monG, "main.worker") {
		t.Fatalf("unexpected monitor sigo goroutines output:\n%s", monG)
	}

	monH := readMonitor("sigo heap")
	// 8192 arena - 1024 free = 7168 B (7.0 KB) in use out of 32.0 KB total
	if !strings.Contains(monH, "7168 B") || !strings.Contains(monH, "32.0 KB total") {
		t.Fatalf("unexpected monitor sigo heap output:\n%s", monH)
	}

	// Stack peaks: the larger of the stack's high-water mark (its lowest
	// non-zero word above the canaries, as malloc zeroes stacks) and the
	// stack in use now.
	type gJSON struct {
		ID        int     `json:"id"`
		Function  string  `json:"function"`
		Current   bool    `json:"current"`
		Core      *int    `json:"core"`
		StackUsed *uint64 `json:"stackUsed"`
		StackPeak *uint64 `json:"stackPeak"`
		Location  string  `json:"location"`
	}
	report := func() (map[string]gJSON, bool) {
		t.Helper()
		var r struct {
			Goroutines []gJSON `json:"goroutines"`
			Peaks      bool    `json:"peaks"`
		}
		out := readMonitor("sigo goroutines json")
		if err := json.Unmarshal([]byte(out), &r); err != nil {
			t.Fatalf("goroutines json %q: %v", out, err)
		}
		byName := map[string]gJSON{}
		for _, g := range r.Goroutines {
			byName[g.Function] = g
		}
		return byName, r.Peaks
	}
	peakOf := func(g gJSON) int64 {
		if g.StackPeak == nil {
			return -1
		}
		return int64(*g.StackPeak)
	}
	// main's deepest write was 0xc00 below its top, above its canary
	// words; the worker's is its saved frame.
	for i := uint64(0); i < 16; i++ {
		writeU32(stackMainBase+4*i, stackCanary)
		writeU32(stackWorkBase+4*i, stackCanary)
	}
	writeU32(stackMainBase+0x400, 0xdeadbeef)
	gs, peaks := report()
	if !peaks || peakOf(gs["main.main"]) != 0xc00 || peakOf(gs["main.worker"]) != 0x100 {
		t.Fatalf("first report: peaks %v, %+v", peaks, gs)
	}
	if !gs["main.main"].Current || gs["main.main"].Core == nil || gs["main.worker"].Location != "main.worker+0x88" {
		t.Fatalf("first report: %+v", gs)
	}
	if monG := readMonitor("sigo goroutines"); !strings.Contains(monG, "peak=3.0KB") {
		t.Fatalf("text report without the peak:\n%s", monG)
	}
	// Nothing written below what is in use: the peak is the use.
	writeU32(stackMainBase+0x400, 0)
	if gs, _ = report(); peakOf(gs["main.main"]) != 0x200 {
		t.Fatalf("report with main's stack unwritten: %+v", gs)
	}
	// An overwritten canary: the stack overflowed, all of it was used.
	writeU32(stackWorkBase+4, 0x12345678)
	if gs, _ = report(); peakOf(gs["main.worker"]) != 0x800 {
		t.Fatalf("report with the worker's canary overwritten: %+v", gs)
	}
	writeU32(stackWorkBase+4, stackCanary)
	// Reset zeroes each stack between its canaries and its stack pointer,
	// less a margin, leaving what is in use.
	writeU32(stackMainBase+0x400, 0xdeadbeef)
	writeU32(stackMainBase+0xe00-stackResetMargin, 0xfeedface) // within the margin
	writeU32(stackWorkBase+0x50, 0xdeadbeef)
	readMonitor("sigo stacks reset")
	if binary.LittleEndian.Uint32(ram[stackMainBase+0x400-ramBase:]) != 0 || binary.LittleEndian.Uint32(ram[stackWorkBase+0x50-ramBase:]) != 0 {
		t.Fatal("stacks reset didn't zero the stacks below their pointers")
	}
	for i := uint64(0); i < 16; i++ {
		if binary.LittleEndian.Uint32(ram[stackMainBase+4*i-ramBase:]) != stackCanary || binary.LittleEndian.Uint32(ram[stackWorkBase+4*i-ramBase:]) != stackCanary {
			t.Fatalf("stacks reset zeroed canary word %d", i)
		}
	}
	if binary.LittleEndian.Uint32(ram[stackMainBase+0xe00-stackResetMargin-ramBase:]) != 0xfeedface ||
		binary.LittleEndian.Uint32(ram[stackWorkSaved-ramBase:]) == 0 {
		t.Fatal("stacks reset zeroed what is in use")
	}
	writeU32(stackMainBase+0xe00-stackResetMargin, 0)
	// main's core on another stack (an interrupt handler's): its use isn't
	// known, so its peak is the high-water mark alone.
	binary.LittleEndian.PutUint32(liveRegs[13*4:], 0x2000f000)
	if gs, _ = report(); gs["main.main"].StackUsed != nil || peakOf(gs["main.main"]) != 0 || peakOf(gs["main.worker"]) != 0x100 {
		t.Fatalf("report with main's SP unknown: %+v", gs)
	}
	binary.LittleEndian.PutUint32(liveRegs[13*4:], uint32(stackMainBase+0xe00))

	var heap struct {
		Used, Arena, Free, Total uint64
		FreeBlocks               int
	}
	if err := json.Unmarshal([]byte(readMonitor("sigo heap json")), &heap); err != nil ||
		heap.Used != 7168 || heap.Arena != 8192 || heap.Free != 1024 || heap.FreeBlocks != 1 || heap.Total != 0x8000 {
		t.Fatalf("heap json: %+v %v", heap, err)
	}

	monHalt := readMonitor("halt")
	if monHalt != "Halting CPU\n" {
		t.Fatalf("upstream monitor halt console = %q, want %q", monHalt, "Halting CPU\n")
	}

	// 7. Goroutine focus: main (TID 1) stops at a breakpoint while the focus
	// is on the worker (TID 2); the middleware steps it over and continues,
	// and GDB sees only the worker's stop.
	focusMode.Store(true)
	if rep := ask("Z1,8001050,2"); rep != "OK" {
		t.Fatalf("Z1 = %q", rep)
	}
	if out := readMonitor("sigo focus 2"); out != "" {
		t.Fatalf("monitor sigo focus 2: %q", out)
	}
	if stop := ask("vCont;c"); stop != "T05thread:2;" {
		t.Fatalf("stop under focus = %q, want the worker's (thread 2)", stop)
	}
	var upstream []string
	for len(focusLog) > 0 {
		upstream = append(upstream, <-focusLog)
	}
	want := []string{"Z1,8001050,2", "vCont;c", "z1,8001050,2", "s", "Z1,8001050,2", "vCont;c"}
	if !slices.Equal(upstream, want) {
		t.Fatalf("upstream packets = %q, want %q", upstream, want)
	}
	if out := readMonitor("sigo focus off"); out != "" {
		t.Fatalf("monitor sigo focus off: %q", out)
	}
	if out := readMonitor("sigo focus"); !strings.Contains(out, "No goroutine focus") {
		t.Fatalf("monitor sigo focus = %q", out)
	}
}

// TestLinkedSegmentsExtendMemoryMap covers a board linker script that adds
// external memory outside the chip's memory map, as the GIGA R1 example does:
// SDRAM at 0xC0000000 (heap and goroutine stacks) and QSPI flash at 0x90000000.
func TestLinkedSegmentsExtendMemoryMap(t *testing.T) {
	chip := &elfimg.TargetMetadata{
		Memories: []elfimg.MemoryRegion{
			{Name: "FLASH", Origin: 0x08000000, Size: 0x00200000, NonVolatile: true, Executable: true},
			{Name: "SRAM_AXI", Origin: 0x24000000, Size: 0x00080000},
		},
	}
	progs := []*elf.Prog{
		{ProgHeader: elf.ProgHeader{Type: elf.PT_LOAD, Flags: elf.PF_R | elf.PF_W, Vaddr: 0x24000000, Memsz: 0x38400}},
		{ProgHeader: elf.ProgHeader{Type: elf.PT_LOAD, Flags: elf.PF_R | elf.PF_W | elf.PF_X, Vaddr: 0x08000000, Memsz: 0xca51c}},
		{ProgHeader: elf.ProgHeader{Type: elf.PT_LOAD, Flags: elf.PF_R | elf.PF_W, Vaddr: 0xC0000000, Memsz: 0x800000}},
		{ProgHeader: elf.ProgHeader{Type: elf.PT_LOAD, Flags: elf.PF_R, Vaddr: 0x90000000, Memsz: 0x9b124}},
		{ProgHeader: elf.ProgHeader{Type: elf.PT_GNU_STACK, Flags: elf.PF_R | elf.PF_W}},
	}
	meta := withLinkedSegments(chip, progs)
	if len(chip.Memories) != 2 {
		t.Fatalf("input metadata was modified: %+v", chip.Memories)
	}
	if len(meta.Memories) != 4 {
		t.Fatalf("got %d regions, want 4: %+v", len(meta.Memories), meta.Memories)
	}
	syms := &Symbols{TargetMeta: meta}
	for _, tc := range []struct {
		addr, size uint64
		want       bool
	}{
		{0x24000100, 64, true},  // chip RAM
		{0xC047AF48, 64, true},  // goroutine on the SDRAM heap
		{0xC07FFFF0, 64, false}, // runs past the SDRAM segment
		{0x90000000, 4, false},  // QSPI flash is not RAM
		{0x08000000, 4, false},  // internal flash
		{0, 4, false},
	} {
		if got := syms.ValidRAMAddr(tc.addr, tc.size); got != tc.want {
			t.Errorf("ValidRAMAddr(%#x, %d) = %v, want %v", tc.addr, tc.size, got, tc.want)
		}
	}
	xml := SynthesizeMemoryMapXML(meta)
	for _, want := range []string{
		`<memory type="ram" start="0xc0000000" length="0x800000"/>`,
		`<memory type="flash" start="0x90000000" length="0x9b124">`,
	} {
		if !strings.Contains(xml, want) {
			t.Errorf("memory map lacks %s:\n%s", want, xml)
		}
	}
}

func TestIsConsoleOutputPacket(t *testing.T) {
	for pkt, want := range map[string]bool{
		"O":            true,
		"O48690a":      true,
		"OK":           false,
		"O4":           false,
		"T05thread:1;": false,
		"S05":          false,
		"":             false,
	} {
		if got := isConsoleOutputPacket(pkt); got != want {
			t.Errorf("isConsoleOutputPacket(%q) = %v, want %v", pkt, got, want)
		}
	}
}

func TestMergeMemoryMapXML(t *testing.T) {
	upstream := `<?xml version="1.0"?>
<memory-map>
<memory type="flash" start="0x08000000" length="0x200000"><property name="blocksize">0x20000</property></memory>
<memory type="ram" start="0x24000000" length="0x80000"/>
</memory-map>`
	meta := &elfimg.TargetMetadata{Memories: []elfimg.MemoryRegion{
		{Name: "FLASH", Origin: 0x08000000, Size: 0x200000, NonVolatile: true},
		{Name: "AXI", Origin: 0x24000000, Size: 0x80000},
		{Name: "LINKED_C0000000", Origin: 0xC0000000, Size: 0x800000},
		{Name: "LINKED_90000000", Origin: 0x90000000, Size: 0x1000, NonVolatile: true},
	}}
	got := mergeMemoryMapXML(upstream, meta)
	for _, want := range []string{
		`<memory type="ram" start="0xc0000000" length="0x800000"/>`,
		`<memory type="rom" start="0x90000000" length="0x1000"/>`,
		`<property name="blocksize">0x20000</property>`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("merged map lacks %s:\n%s", want, got)
		}
	}
	if strings.Count(got, `start="0x24000000"`) != 1 || strings.Count(got, "0x08000000") != 1 {
		t.Errorf("merged map repeats an upstream region:\n%s", got)
	}
	if !strings.HasSuffix(got, "</memory-map>") {
		t.Errorf("merged map lost its closing tag:\n%s", got)
	}
	if mergeMemoryMapXML(upstream, nil) != upstream {
		t.Error("nil metadata changed the map")
	}
}

func TestDisplayFuncName(t *testing.T) {
	for in, want := range map[string]string{
		"wlanipc.Server.worker$instance_1b6cf3e6b6561a8c": "wlanipc.Server.worker[...]",
		"pkg.F$instance_166e10daec00241a_1":               "pkg.F[...]",
		"net/backend/lwip.pollLoop$shim":                  "net/backend/lwip.pollLoop$shim",
		"main.main":                                       "main.main",
		"pkg.Map$instance_0a.Range$instance_ff":           "pkg.Map[...].Range[...]",
	} {
		if got := displayFuncName(in); got != want {
			t.Errorf("displayFuncName(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestDecodeXtensaSavedFrame(t *testing.T) {
	const top = 0x3fc9af00
	mem := make([]byte, 240)
	put := func(off int, v uint32) { binary.LittleEndian.PutUint32(mem[off:], v) }
	put(0, 0x42016ca3) // pc
	put(4, 0x00060730) // ps, with EXCM: as the trap read it
	for i := 0; i < 16; i++ {
		put(8+i*4, 0x1000+uint32(i))
	}
	put(12, 0x3fc9b000) // a1, the interrupted stack pointer
	put(72, 7)          // sar
	put(92, 3)          // lcount
	put(120+15*4, 0xf15)
	read := func(addr uint64, size int) ([]byte, error) {
		if addr != top || size != len(mem) {
			t.Fatalf("read(0x%x, %d), want the frame at 0x%x", addr, size, top)
		}
		return mem, nil
	}
	f, err := DecodeSavedFrame(elf.EM_XTENSA, top, read)
	if err != nil {
		t.Fatal(err)
	}
	if f.PC != 0x42016ca3 || f.SP != 0x3fc9b000 {
		t.Errorf("PC, SP = 0x%x, 0x%x", f.PC, f.SP)
	}
	for name, want := range map[string]uint64{
		"pc": 0x42016ca3, "ps": 0x00060720, "a0": 0x1000, "ar0": 0x1000, "a1": 0x3fc9b000, "sp": 0x3fc9b000,
		"a15": 0x100f, "ar15": 0x100f, "sar": 7, "lcount": 3, "f15": 0xf15, "windowbase": 0, "windowstart": 1,
	} {
		v, ok := f.Lookup(name)
		if !ok || v.Val != want {
			t.Errorf("%s = 0x%x (%v), want 0x%x", name, v.Val, ok, want)
		}
	}
	if v, _ := f.Lookup("a2"); v.StackAddr != top+16 {
		t.Errorf("a2's stack slot = 0x%x, want 0x%x", v.StackAddr, top+16)
	}
	if _, ok := f.Lookup("ar16"); ok {
		t.Error("ar16 is outside the live window and shouldn't be in the frame")
	}
}

func TestXtensaRegMapGPacket(t *testing.T) {
	if XtensaRegMap("rp2040") != nil {
		t.Error("a register map for a non-Xtensa chip")
	}
	m := XtensaRegMap("esp32s3")
	frame := &SavedFrame{Regs: map[string]SavedRegValue{
		"pc": {Val: 0x42016ca3, ByteSize: 4}, "ar1": {Val: 0x3fc9b000, ByteSize: 4},
		"windowbase": {Val: 0, ByteSize: 4}, "windowstart": {Val: 1, ByteSize: 4}, "ps": {Val: 0x40023, ByteSize: 4},
	}}
	live := make([]byte, 512) // OpenOCD's g reply for an ESP32-S3
	for i := range live {
		live[i] = 0xee
	}
	g, err := hex.DecodeString(m.FormatGPacket(frame, live))
	if err != nil || len(g) != len(live) {
		t.Fatalf("g packet: %d bytes, %v", len(g), err)
	}
	word := func(reg int) uint32 { return binary.LittleEndian.Uint32(g[reg*4:]) }
	// GDB's ESP32-S3 numbers: pc 0, ar1 2, windowbase 69, windowstart 70, ps 73.
	for reg, want := range map[int]uint32{0: 0x42016ca3, 2: 0x3fc9b000, 69: 0, 70: 1, 73: 0x40023, 20: 0xeeeeeeee} {
		if got := word(reg); got != want {
			t.Errorf("register %d = 0x%x, want 0x%x", reg, got, want)
		}
	}
	if p, ok := m.FormatPPacket(70, frame); !ok || p != "01000000" {
		t.Errorf("p70 (windowstart) = %q, %v", p, ok)
	}
}

func TestXtensaLiveSP(t *testing.T) {
	m := XtensaRegMap("esp32s3")
	g := make([]byte, 512)
	put := func(reg int, v uint32) { binary.LittleEndian.PutUint32(g[reg*4:], v) }
	put(69, 5)            // windowbase: a0..a15 are ar20..ar35
	put(1+21, 0x3fc9a290) // ar21, a1
	put(1+1, 0xdeadbeef)  // ar1, another window's
	if sp, ok := xtensaLiveSP(m, g); !ok || sp != 0x3fc9a290 {
		t.Errorf("windowbase 5: sp = 0x%x, %v", sp, ok)
	}
	put(69, 15) // a1 wraps to ar61... (15*4+1) % 64 = 61
	put(1+61, 0x3fc9b000)
	if sp, _ := xtensaLiveSP(m, g); sp != 0x3fc9b000 {
		t.Errorf("windowbase 15: sp = 0x%x", sp)
	}
	if _, ok := xtensaLiveSP(DefaultRegMap(elf.EM_ARM, 0), g); ok {
		t.Error("a Cortex-M map read as Xtensa")
	}
}
