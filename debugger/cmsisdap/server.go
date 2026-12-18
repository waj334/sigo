package cmsisdap

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"strconv"
	"strings"
	"sync"
	"time"

	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/debugger/middleware"
	"pkg.si-go.dev/sigo/debugger/rsp"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
	"pkg.si-go.dev/sigo/programmer/flm"
)

// Config configures a native CMSIS-DAP v1/v2 ARM CoreSight GDB RSP server Spawner.
type Config struct {
	Target       *elfimg.TargetMetadata
	Loaders      []flm.Loader
	Probe        string
	DeviceID     string
	SpeedKHz     int
	SelectDevice programmer.DeviceSelectorFunc
	HaltOnAttach bool
	LogWriter    io.Writer

	// OpenProbe overrides USB CMSIS-DAP discovery in unit tests.
	OpenProbe func(ctx context.Context) (Probe, error)
}

// Spawner implements forward.Spawner for `-p cmsis-dap`.
type Spawner struct {
	cfg Config
}

// New creates a native CMSIS-DAP GDB server Spawner.
func New(cfg Config) *Spawner {
	if cfg.SpeedKHz <= 0 {
		cfg.SpeedKHz = 4000
	}
	return &Spawner{cfg: cfg}
}

func (s *Spawner) Name() string { return "cmsis-dap" }

func (s *Spawner) PlanCommand(port int) (programmer.CommandStep, error) {
	args := []string{"cmsis-dap", "--interface", "swd", "--speed", strconv.Itoa(s.cfg.SpeedKHz), "--listen", fmt.Sprintf("127.0.0.1:%d", port)}
	if sel := firstNonEmpty(s.cfg.DeviceID, s.cfg.Probe); sel != "" {
		args = append(args, "--device-id", sel)
	}
	for _, ldr := range s.cfg.Loaders {
		args = append(args, "--flash-loader", ldr.Path)
	}
	return programmer.CommandStep{
		Binary: "sigoc-cmsis-dap",
		Args:   args,
	}, nil
}

func (s *Spawner) Start(ctx context.Context) (forward.ChildProcess, error) {
	openFn := s.cfg.OpenProbe
	if openFn == nil {
		sel := firstNonEmpty(s.cfg.DeviceID, s.cfg.Probe)
		openFn = func(dialCtx context.Context) (Probe, error) {
			return DiscoverAndOpen(dialCtx, sel, s.cfg.SelectDevice)
		}
	}

	probe, err := openFn(ctx)
	if err != nil {
		return nil, err
	}
	target, err := ConnectTarget(probe, s.cfg.SpeedKHz)
	if err != nil {
		_ = probe.Close()
		return nil, err
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		_ = probe.Close()
		return nil, err
	}

	meta := s.cfg.Target
	if meta == nil {
		meta = &elfimg.TargetMetadata{Arch: "thumb2", CPU: "cortex-m4"}
	}
	hasFPU := strings.EqualFold(meta.Float, "hardfp")

	srvCtx, cancel := context.WithCancel(context.Background())
	proc := &dapServer{
		cfg:       s.cfg,
		probe:     probe,
		target:    target,
		hasFPU:    hasFPU,
		flash:     NewFlashSession(meta, s.cfg.Loaders),
		ln:        ln,
		targetXML: middleware.SynthesizeTargetXML(meta),
		memMapXML: synthesizeMemoryMapWithLoaders(meta, s.cfg.Loaders),
		cancel:    cancel,
		doneCh:    make(chan error, 1),
	}
	proc.logf("Attached to %s (DPIDR 0x%08x, CPUID 0x%08x)\n", probe.Label(), target.DPIDR(), target.CPUID())

	go proc.acceptLoop(srvCtx)
	return proc, nil
}

func synthesizeMemoryMapWithLoaders(meta *elfimg.TargetMetadata, loaders []flm.Loader) string {
	if meta == nil && len(loaders) == 0 {
		return ""
	}
	var merged elfimg.TargetMetadata
	if meta != nil {
		merged = *meta
		merged.Memories = append([]elfimg.MemoryRegion(nil), meta.Memories...)
	}
	for _, ldr := range loaders {
		if ldr.Size > 0 {
			merged.Memories = append(merged.Memories, elfimg.MemoryRegion{
				Name:        ldr.RangeName(),
				Origin:      ldr.BaseAddr,
				Size:        ldr.Size,
				NonVolatile: true,
			})
		}
	}
	xml := middleware.SynthesizeMemoryMapXML(&merged)
	// Patch in exact .FLM erase sector blocksize when larger than the generic 0x1000 default
	// (e.g. STM32H7 internal Flash uses 128 KB = 0x20000 sectors).
	for _, ldr := range loaders {
		if len(ldr.Sectors) == 1 && ldr.Sectors[0].Size > 0x1000 {
			oldTag := fmt.Sprintf("<memory type=\"flash\" start=\"0x%x\" length=\"0x%x\">\n    <property name=\"blocksize\">0x1000</property>", ldr.BaseAddr, ldr.Size)
			newTag := fmt.Sprintf("<memory type=\"flash\" start=\"0x%x\" length=\"0x%x\">\n    <property name=\"blocksize\">0x%x</property>", ldr.BaseAddr, ldr.Size, ldr.Sectors[0].Size)
			xml = strings.Replace(xml, oldTag, newTag, 1)
		}
	}
	return xml
}

type dapServer struct {
	cfg       Config
	probe     Probe
	target    *Target
	hasFPU    bool
	flash     *FlashSession
	ln        net.Listener
	targetXML string
	memMapXML string

	mu         sync.Mutex
	activeConn net.Conn
	logs       strings.Builder
	stopped    bool

	cancel context.CancelFunc
	doneCh chan error
}

func (s *dapServer) Addr() string        { return s.ln.Addr().String() }
func (s *dapServer) CommandLine() string { return "sigoc-cmsis-dap (" + s.Addr() + ")" }
func (s *dapServer) Done() <-chan error  { return s.doneCh }

func (s *dapServer) Logs() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.logs.String()
}

func (s *dapServer) logf(format string, args ...any) {
	msg := fmt.Sprintf(format, args...)
	s.mu.Lock()
	s.logs.WriteString(msg)
	s.mu.Unlock()
	if s.cfg.LogWriter != nil {
		_, _ = io.WriteString(s.cfg.LogWriter, msg)
	}
}

func (s *dapServer) Stop() error {
	s.mu.Lock()
	if s.stopped {
		s.mu.Unlock()
		return nil
	}
	s.stopped = true
	ac := s.activeConn
	s.activeConn = nil
	s.mu.Unlock()

	s.cancel()
	_ = s.ln.Close()
	if ac != nil {
		_ = ac.Close()
	}
	select {
	case <-s.doneCh:
	case <-time.After(2 * time.Second):
	}
	_ = s.probe.Close()
	return nil
}

func (s *dapServer) acceptLoop(ctx context.Context) {
	defer close(s.doneCh)
	for {
		conn, err := s.ln.Accept()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return
			}
			s.doneCh <- err
			return
		}
		s.mu.Lock()
		s.activeConn = conn
		s.mu.Unlock()

		s.serveSession(ctx, conn)

		s.mu.Lock()
		if s.activeConn == conn {
			s.activeConn = nil
		}
		s.mu.Unlock()
		_ = conn.Close()
	}
}

type rspClientEv struct {
	ev  rsp.Event
	err error
}

func (s *dapServer) serveSession(ctx context.Context, netConn net.Conn) {
	sessCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	client := rsp.NewConn(netConn)
	clientCh := make(chan rspClientEv, 8)
	go func() {
		for {
			ev, err := client.ReadEvent()
			select {
			case clientCh <- rspClientEv{ev: ev, err: err}:
			case <-sessCtx.Done():
				return
			}
			if err != nil {
				return
			}
		}
	}()

	haltedOnAttach := false
	running := false
	lastSig := uint8(5)

	ensureInitialHalt := func() {
		if haltedOnAttach {
			return
		}
		haltedOnAttach = true
		if s.cfg.HaltOnAttach {
			_ = s.target.Halt()
		} else if h, err := s.target.IsHalted(); err == nil && h {
			s.target.ensureDebugUnitsProbed()
		}
	}

	var pollTicker *time.Ticker
	var pollCh <-chan time.Time
	setRunning := func(r bool) {
		running = r
		if r {
			if pollTicker == nil {
				pollTicker = time.NewTicker(15 * time.Millisecond)
			}
			pollCh = pollTicker.C
		} else {
			if pollTicker != nil {
				pollTicker.Stop()
				pollTicker = nil
			}
			pollCh = nil
		}
	}
	defer func() {
		if pollTicker != nil {
			pollTicker.Stop()
		}
	}()
	// A client that goes away without detaching (an IDE that crashed or was
	// killed) would leave its breakpoints armed and the core possibly halted,
	// and an armed comparator halts the core at the next hit. Detach for it,
	// as OpenOCD and J-Link do.
	defer func() {
		if haltedOnAttach {
			s.target.ClearAllBreakpoints()
			_ = s.target.Resume()
		}
	}()

	for {
		select {
		case <-sessCtx.Done():
			return

		case <-pollCh:
			if !running {
				continue
			}
			halted, err := s.target.IsHalted()
			if err != nil {
				s.logf("CMSIS-DAP poll error: %v\n", err)
				return
			}
			if halted {
				setRunning(false)
				lastSig = 5
				_ = client.SendPacketString(s.formatStopReply(lastSig, true))
			}

		case cev := <-clientCh:
			if cev.err != nil {
				return
			}
			if cev.ev.Kind == rsp.EventInterrupt {
				if running {
					if err := s.target.Halt(); err == nil {
						setRunning(false)
						lastSig = 2 // SIGINT
						_ = client.SendPacketString(s.formatStopReply(lastSig, false))
					}
				}
				continue
			}

			ensureInitialHalt()
			pkt := string(cev.ev.Payload)
			resumed, detach := s.handlePacket(client, pkt, &lastSig)
			if detach {
				setRunning(false)
				haltedOnAttach = false
				continue
			}
			if resumed {
				setRunning(true)
			}
		}
	}
}

func (s *dapServer) formatStopReply(sig uint8, checkWatch bool) string {
	sp, _ := s.target.ReadCoreReg(13)
	lr, _ := s.target.ReadCoreReg(14)
	pc, _ := s.target.ReadCoreReg(15)
	extra := ""
	if checkWatch {
		if wk, wAddr, ok := s.target.CheckWatchpointHit(); ok {
			switch wk {
			case WatchWrite:
				extra = fmt.Sprintf("watch:%x;", wAddr)
			case WatchRead:
				extra = fmt.Sprintf("rwatch:%x;", wAddr)
			case WatchAccess:
				extra = fmt.Sprintf("awatch:%x;", wAddr)
			}
		}
	}
	return fmt.Sprintf("T%02x0d:%s;0e:%s;0f:%s;%s", sig, encodeLE32(sp), encodeLE32(lr), encodeLE32(pc), extra)
}

func (s *dapServer) gdbRegToSelector(reg int) (uint16, bool) {
	switch {
	case reg >= 0 && reg <= 16:
		return uint16(reg), true
	case s.hasFPU && reg >= 17 && reg <= 48:
		return dcrsrRegFPBaseS0 + uint16(reg-17), true
	case s.hasFPU && reg == 49:
		return dcrsrRegFPSCR, true
	default:
		return 0, false
	}
}

func (s *dapServer) numGDBRegs() int {
	if s.hasFPU {
		return 50
	}
	return 17
}

func (s *dapServer) handlePacket(client *rsp.Conn, pkt string, lastSig *uint8) (resumed bool, detached bool) {
	switch {
	case strings.HasPrefix(pkt, "qSupported"):
		feats := []string{"PacketSize=1000", "QStartNoAckMode+", "swbreak+", "hwbreak+"}
		if s.targetXML != "" {
			feats = append(feats, "qXfer:features:read+")
		}
		if s.memMapXML != "" {
			feats = append(feats, "qXfer:memory-map:read+")
		}
		_ = client.SendPacketString(strings.Join(feats, ";"))

	case pkt == "QStartNoAckMode":
		_ = client.SendPacketString("OK")
		client.SetNoAck(true)

	case strings.HasPrefix(pkt, "qXfer:features:read:"):
		replyQXferDoc(client, strings.TrimPrefix(pkt, "qXfer:features:read:"), "target.xml", s.targetXML)

	case strings.HasPrefix(pkt, "qXfer:memory-map:read:"):
		replyQXferDoc(client, strings.TrimPrefix(pkt, "qXfer:memory-map:read:"), "", s.memMapXML)

	case pkt == "?":
		_ = client.SendPacketString(s.formatStopReply(*lastSig, false))

	case strings.HasPrefix(pkt, "H"), strings.HasPrefix(pkt, "T"):
		_ = client.SendPacketString("OK")

	case pkt == "qC":
		_ = client.SendPacketString("QC1")

	case pkt == "qfThreadInfo":
		_ = client.SendPacketString("m1")

	case pkt == "qsThreadInfo":
		_ = client.SendPacketString("l")

	case strings.HasPrefix(pkt, "qAttached"):
		_ = client.SendPacketString("1")

	case pkt == "qOffsets":
		_ = client.SendPacketString("")

	case strings.HasPrefix(pkt, "qRcmd,"):
		s.handleMonitor(client, pkt[6:])

	case pkt == "g":
		nRegs := s.numGDBRegs()
		var b strings.Builder
		b.Grow(nRegs * 8)
		for i := 0; i < nRegs; i++ {
			sel, _ := s.gdbRegToSelector(i)
			v, _ := s.target.ReadCoreReg(sel)
			b.WriteString(encodeLE32(v))
		}
		_ = client.SendPacketString(b.String())

	case strings.HasPrefix(pkt, "G"):
		hexData := pkt[1:]
		nRegs := s.numGDBRegs()
		for i := 0; i < nRegs && (i+1)*8 <= len(hexData); i++ {
			v, ok := decodeLE32(hexData[i*8 : (i+1)*8])
			if !ok {
				_ = client.SendPacketString("E01")
				return false, false
			}
			if sel, ok := s.gdbRegToSelector(i); ok {
				_ = s.target.WriteCoreReg(sel, v)
			}
		}
		_ = client.SendPacketString("OK")

	case strings.HasPrefix(pkt, "p"):
		regNum, err := strconv.ParseUint(pkt[1:], 16, 32)
		if err != nil {
			_ = client.SendPacketString("E01")
			return false, false
		}
		sel, ok := s.gdbRegToSelector(int(regNum))
		if !ok {
			_ = client.SendPacketString("E01")
			return false, false
		}
		v, err := s.target.ReadCoreReg(sel)
		if err != nil {
			_ = client.SendPacketString("E01")
			return false, false
		}
		_ = client.SendPacketString(encodeLE32(v))

	case strings.HasPrefix(pkt, "P"):
		regStr, valStr, ok := strings.Cut(pkt[1:], "=")
		if !ok {
			_ = client.SendPacketString("E01")
			return false, false
		}
		regNum, err := strconv.ParseUint(regStr, 16, 32)
		v, vok := decodeLE32(valStr)
		sel, sok := s.gdbRegToSelector(int(regNum))
		if err != nil || !vok || !sok || s.target.WriteCoreReg(sel, v) != nil {
			_ = client.SendPacketString("E01")
			return false, false
		}
		_ = client.SendPacketString("OK")

	case strings.HasPrefix(pkt, "m"):
		addr, length, ok := parseRSPAddrLen(pkt[1:])
		if !ok {
			_ = client.SendPacketString("E01")
			return false, false
		}
		if length == 0 {
			_ = client.SendPacketString("")
			return false, false
		}
		buf := make([]byte, length)
		if err := s.target.ReadMemory(addr, buf); err != nil {
			_ = client.SendPacketString("E14")
			return false, false
		}
		_ = client.SendPacketString(hex.EncodeToString(buf))

	case strings.HasPrefix(pkt, "M"):
		head, hexData, ok := strings.Cut(pkt[1:], ":")
		addr, length, ok2 := parseRSPAddrLen(head)
		if !ok || !ok2 {
			_ = client.SendPacketString("E01")
			return false, false
		}
		raw, err := hex.DecodeString(hexData)
		if err != nil || uint32(len(raw)) != length {
			_ = client.SendPacketString("E01")
			return false, false
		}
		if err := s.target.WriteMemory(addr, raw); err != nil {
			_ = client.SendPacketString("E14")
			return false, false
		}
		_ = client.SendPacketString("OK")

	case strings.HasPrefix(pkt, "X"):
		head, binPart, ok := strings.Cut(pkt[1:], ":")
		addr, length, ok2 := parseRSPAddrLen(head)
		if !ok || !ok2 {
			_ = client.SendPacketString("E01")
			return false, false
		}
		raw := rsp.UnescapeBinary([]byte(binPart))
		if uint32(len(raw)) != length {
			_ = client.SendPacketString("E01")
			return false, false
		}
		if err := s.target.WriteMemory(addr, raw); err != nil {
			_ = client.SendPacketString("E14")
			return false, false
		}
		_ = client.SendPacketString("OK")

	case strings.HasPrefix(pkt, "vFlashErase:"):
		addr, length, ok := parseRSPAddrLen(strings.TrimPrefix(pkt, "vFlashErase:"))
		if !ok {
			_ = client.SendPacketString("E01")
			return false, false
		}
		if err := s.flash.QueueErase(addr, length); err != nil {
			s.logf("vFlashErase error: %v\n", err)
			_ = client.SendPacketString("E01")
			return false, false
		}
		_ = client.SendPacketString("OK")

	case strings.HasPrefix(pkt, "vFlashWrite:"):
		rest := strings.TrimPrefix(pkt, "vFlashWrite:")
		addrStr, binPart, ok := strings.Cut(rest, ":")
		if !ok {
			_ = client.SendPacketString("E01")
			return false, false
		}
		addr, err := strconv.ParseUint(addrStr, 16, 32)
		if err != nil {
			_ = client.SendPacketString("E01")
			return false, false
		}
		raw := rsp.UnescapeBinary([]byte(binPart))
		if err := s.flash.QueueWrite(uint32(addr), raw); err != nil {
			s.logf("vFlashWrite error: %v\n", err)
			_ = client.SendPacketString("E01")
			return false, false
		}
		_ = client.SendPacketString("OK")

	case pkt == "vFlashDone":
		if err := s.flash.Commit(s.target); err != nil {
			s.logf("vFlashDone error: %v\n", err)
			_ = client.SendPacketString("E01")
			return false, false
		}
		_ = client.SendPacketString("OK")

	case strings.HasPrefix(pkt, "Z"), strings.HasPrefix(pkt, "z"):
		s.handleBreakWatch(client, pkt[0] == 'Z', pkt[1:])

	case pkt == "vCont?":
		_ = client.SendPacketString("vCont;c;C;s;S;t")

	case strings.HasPrefix(pkt, "vCont;"):
		act := pkt[6:]
		if strings.HasPrefix(act, "s") || strings.HasPrefix(act, "S") {
			if err := s.target.Step(); err != nil {
				_ = client.SendPacketString("E01")
				return false, false
			}
			*lastSig = 5
			_ = client.SendPacketString(s.formatStopReply(*lastSig, false))
			return false, false
		}
		if strings.HasPrefix(act, "c") || strings.HasPrefix(act, "C") {
			if err := s.target.Resume(); err != nil {
				_ = client.SendPacketString("E01")
				return false, false
			}
			return true, false
		}
		if strings.HasPrefix(act, "t") {
			_ = client.SendPacketString(s.formatStopReply(*lastSig, false))
			return false, false
		}
		_ = client.SendPacketString("")

	case pkt == "s" || strings.HasPrefix(pkt, "s"):
		if len(pkt) > 1 {
			if addr, err := strconv.ParseUint(pkt[1:], 16, 32); err == nil {
				_ = s.target.WriteCoreReg(15, uint32(addr))
			}
		}
		if err := s.target.Step(); err != nil {
			_ = client.SendPacketString("E01")
			return false, false
		}
		*lastSig = 5
		_ = client.SendPacketString(s.formatStopReply(*lastSig, false))

	case pkt == "c" || strings.HasPrefix(pkt, "c") || strings.HasPrefix(pkt, "C"):
		if pkt[0] == 'c' && len(pkt) > 1 {
			if addr, err := strconv.ParseUint(pkt[1:], 16, 32); err == nil {
				_ = s.target.WriteCoreReg(15, uint32(addr))
			}
		}
		if err := s.target.Resume(); err != nil {
			_ = client.SendPacketString("E01")
			return false, false
		}
		return true, false

	case pkt == "D" || strings.HasPrefix(pkt, "D;"):
		s.target.ClearAllBreakpoints()
		_ = s.target.Resume()
		_ = client.SendPacketString("OK")
		return false, true

	case pkt == "k" || strings.HasPrefix(pkt, "vKill"):
		s.target.ClearAllBreakpoints()
		if strings.HasPrefix(pkt, "vKill") {
			_ = client.SendPacketString("OK")
		}
		return false, true

	case strings.HasPrefix(pkt, "R"):
		_ = s.target.ResetAndHalt()

	default:
		_ = client.SendPacketString("")
	}
	return false, false
}

func (s *dapServer) handleBreakWatch(client *rsp.Conn, insert bool, body string) {
	parts := strings.Split(body, ",")
	if len(parts) < 3 {
		_ = client.SendPacketString("E01")
		return
	}
	addr64, err1 := strconv.ParseUint(parts[1], 16, 32)
	kind64, err2 := strconv.ParseUint(parts[2], 16, 32)
	if err1 != nil || err2 != nil {
		_ = client.SendPacketString("E01")
		return
	}
	addr := uint32(addr64)
	kind := uint32(kind64)

	var err error
	switch parts[0] {
	case "0":
		if insert {
			err = s.target.InsertSWBreakpoint(addr)
		} else {
			err = s.target.RemoveSWBreakpoint(addr)
		}
	case "1":
		if insert {
			err = s.target.InsertHWBreakpoint(addr)
		} else {
			err = s.target.RemoveHWBreakpoint(addr)
		}
	case "2":
		if insert {
			err = s.target.InsertWatchpoint(addr, kind, WatchWrite)
		} else {
			err = s.target.RemoveWatchpoint(addr, kind, WatchWrite)
		}
	case "3":
		if insert {
			err = s.target.InsertWatchpoint(addr, kind, WatchRead)
		} else {
			err = s.target.RemoveWatchpoint(addr, kind, WatchRead)
		}
	case "4":
		if insert {
			err = s.target.InsertWatchpoint(addr, kind, WatchAccess)
		} else {
			err = s.target.RemoveWatchpoint(addr, kind, WatchAccess)
		}
	default:
		_ = client.SendPacketString("")
		return
	}
	if err != nil {
		_ = client.SendPacketString("E01")
		return
	}
	_ = client.SendPacketString("OK")
}

func (s *dapServer) handleMonitor(client *rsp.Conn, cmdHex string) {
	raw, err := hex.DecodeString(cmdHex)
	if err != nil {
		_ = client.SendPacketString("E01")
		return
	}
	cmd := strings.TrimSpace(strings.ToLower(string(raw)))
	switch {
	case cmd == "reset" || cmd == "reset halt":
		if err := s.target.ResetAndHalt(); err != nil {
			_ = client.SendPacketString("E01")
			return
		}
		_ = client.SendPacketString("OK")
	case cmd == "halt":
		if err := s.target.Halt(); err != nil {
			_ = client.SendPacketString("E01")
			return
		}
		_ = client.SendPacketString("OK")
	default:
		_ = client.SendPacketString("")
	}
}

func encodeLE32(v uint32) string {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	return hex.EncodeToString(b[:])
}

func decodeLE32(s string) (uint32, bool) {
	if len(s) < 8 {
		return 0, false
	}
	raw, err := hex.DecodeString(s[:8])
	if err != nil || len(raw) != 4 {
		return 0, false
	}
	return binary.LittleEndian.Uint32(raw), true
}

func parseRSPAddrLen(s string) (uint32, uint32, bool) {
	aStr, lStr, ok := strings.Cut(s, ",")
	if !ok {
		return 0, 0, false
	}
	a, err1 := strconv.ParseUint(aStr, 16, 32)
	l, err2 := strconv.ParseUint(lStr, 16, 32)
	if err1 != nil || err2 != nil {
		return 0, 0, false
	}
	return uint32(a), uint32(l), true
}

func replyQXferDoc(client *rsp.Conn, rest, wantAnnex, xmlDoc string) {
	annex, rangeSpec, ok := strings.Cut(rest, ":")
	if !ok {
		_ = client.SendPacketString("E01")
		return
	}
	if annex != wantAnnex || xmlDoc == "" {
		_ = client.SendPacketString("")
		return
	}
	offStr, lenStr, ok := strings.Cut(rangeSpec, ",")
	if !ok {
		_ = client.SendPacketString("E01")
		return
	}
	off, err1 := strconv.ParseUint(offStr, 16, 64)
	length, err2 := strconv.ParseUint(lenStr, 16, 64)
	if err1 != nil || err2 != nil {
		_ = client.SendPacketString("E01")
		return
	}
	data := []byte(xmlDoc)
	if off >= uint64(len(data)) {
		_ = client.SendPacket([]byte{'l'})
		return
	}
	end := min(off+length, uint64(len(data)))
	prefix := byte('m')
	if end >= uint64(len(data)) {
		prefix = 'l'
	}
	escaped := rsp.EscapeBinary(data[off:end])
	out := make([]byte, 1+len(escaped))
	out[0] = prefix
	copy(out[1:], escaped)
	_ = client.SendPacket(out)
}
