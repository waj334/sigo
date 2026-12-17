package espjtag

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
)

// Config configures an Espressif USB-JTAG RISC-V GDB RSP server Spawner.
type Config struct {
	Target       *elfimg.TargetMetadata
	Probe        string
	DeviceID     string
	SpeedKHz     int
	SelectDevice programmer.DeviceSelectorFunc
	HaltOnAttach bool
	LogWriter    io.Writer

	// OpenTAP overrides USB-JTAG discovery in unit tests.
	OpenTAP func(ctx context.Context) (TAP, error)
}

// Spawner implements forward.Spawner for `-p esp-usb-jtag`.
type Spawner struct {
	cfg Config
}

// New creates an Espressif USB-JTAG RISC-V GDB server Spawner.
func New(cfg Config) *Spawner {
	if cfg.SpeedKHz <= 0 {
		cfg.SpeedKHz = 5000
	}
	return &Spawner{cfg: cfg}
}

func (s *Spawner) Name() string { return "esp-usb-jtag" }

func (s *Spawner) PlanCommand(port int) (programmer.CommandStep, error) {
	args := []string{"esp-usb-jtag", "--speed", strconv.Itoa(s.cfg.SpeedKHz), "--listen", fmt.Sprintf("127.0.0.1:%d", port)}
	if sel := firstNonEmpty(s.cfg.DeviceID, s.cfg.Probe); sel != "" {
		args = append(args, "--device-id", sel)
	}
	return programmer.CommandStep{
		Binary: "sigoc-esp-usb-jtag",
		Args:   args,
	}, nil
}

func (s *Spawner) Start(ctx context.Context) (forward.ChildProcess, error) {
	openFn := s.cfg.OpenTAP
	if openFn == nil {
		sel := firstNonEmpty(s.cfg.DeviceID, s.cfg.Probe)
		openFn = func(dialCtx context.Context) (TAP, error) {
			return DiscoverAndOpen(dialCtx, sel, s.cfg.SpeedKHz, s.cfg.SelectDevice)
		}
	}

	tap, err := openFn(ctx)
	if err != nil {
		return nil, err
	}
	dm, err := NewDebugModule(tap)
	if err != nil {
		_ = tap.Close()
		return nil, err
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		_ = tap.Close()
		return nil, err
	}

	meta := s.cfg.Target
	if meta == nil {
		meta = &elfimg.TargetMetadata{Arch: "riscv32", CPU: "esp32c3"}
	}

	srvCtx, cancel := context.WithCancel(context.Background())
	proc := &jtagServer{
		cfg:       s.cfg,
		tap:       tap,
		dm:        dm,
		ln:        ln,
		targetXML: middleware.SynthesizeTargetXML(meta),
		memMapXML: middleware.SynthesizeMemoryMapXML(meta),
		cancel:    cancel,
		doneCh:    make(chan error, 1),
	}
	proc.logf("Attached to %s (IDCODE 0x%08x)\n", tap.Label(), dm.IDCODE())

	go proc.acceptLoop(srvCtx)
	return proc, nil
}

type jtagServer struct {
	cfg       Config
	tap       TAP
	dm        *DebugModule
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

func (s *jtagServer) Addr() string        { return s.ln.Addr().String() }
func (s *jtagServer) CommandLine() string { return "sigoc-esp-usb-jtag (" + s.Addr() + ")" }
func (s *jtagServer) Done() <-chan error  { return s.doneCh }

func (s *jtagServer) Logs() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.logs.String()
}

func (s *jtagServer) logf(format string, args ...any) {
	msg := fmt.Sprintf(format, args...)
	s.mu.Lock()
	s.logs.WriteString(msg)
	s.mu.Unlock()
	if s.cfg.LogWriter != nil {
		_, _ = io.WriteString(s.cfg.LogWriter, msg)
	}
}

func (s *jtagServer) Stop() error {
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
	_ = s.tap.Close()
	return nil
}

func (s *jtagServer) acceptLoop(ctx context.Context) {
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

func (s *jtagServer) serveSession(ctx context.Context, netConn net.Conn) {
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
			_ = s.dm.Halt()
		} else if h, err := s.dm.IsHalted(); err == nil && h {
			_ = s.dm.onHaltedSetup()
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

	for {
		select {
		case <-sessCtx.Done():
			return

		case <-pollCh:
			if !running {
				continue
			}
			halted, err := s.dm.IsHalted()
			if err != nil {
				s.logf("RISC-V poll error: %v\n", err)
				return
			}
			if halted {
				_ = s.dm.onHaltedSetup()
				setRunning(false)
				lastSig = 5
				_ = client.SendPacketString(s.formatStopReply(lastSig))
			}

		case cev := <-clientCh:
			if cev.err != nil {
				return
			}
			if cev.ev.Kind == rsp.EventInterrupt {
				if running {
					if err := s.dm.Halt(); err == nil {
						setRunning(false)
						lastSig = 2 // SIGINT
						_ = client.SendPacketString(s.formatStopReply(lastSig))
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

func (s *jtagServer) formatStopReply(sig uint8) string {
	sp, _ := s.dm.ReadGPR(2)
	ra, _ := s.dm.ReadGPR(1)
	pc, _ := s.dm.ReadPC()
	return fmt.Sprintf("T%02x01:%s;02:%s;20:%s;", sig, encodeLE32(ra), encodeLE32(sp), encodeLE32(pc))
}

func (s *jtagServer) handlePacket(client *rsp.Conn, pkt string, lastSig *uint8) (resumed bool, detached bool) {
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
		_ = client.SendPacketString(s.formatStopReply(*lastSig))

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
		var b strings.Builder
		b.Grow(33 * 8)
		for i := 0; i < 32; i++ {
			v, _ := s.dm.ReadGPR(i)
			b.WriteString(encodeLE32(v))
		}
		pc, _ := s.dm.ReadPC()
		b.WriteString(encodeLE32(pc))
		_ = client.SendPacketString(b.String())

	case strings.HasPrefix(pkt, "G"):
		hexData := pkt[1:]
		for i := 0; i < 33 && (i+1)*8 <= len(hexData); i++ {
			v, ok := decodeLE32(hexData[i*8 : (i+1)*8])
			if !ok {
				_ = client.SendPacketString("E01")
				return false, false
			}
			if i < 32 {
				_ = s.dm.WriteGPR(i, v)
			} else {
				_ = s.dm.WritePC(v)
			}
		}
		_ = client.SendPacketString("OK")

	case strings.HasPrefix(pkt, "p"):
		regNum, err := strconv.ParseUint(pkt[1:], 16, 32)
		if err != nil {
			_ = client.SendPacketString("E01")
			return false, false
		}
		v, err := s.readRegByGDBNum(int(regNum))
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
		if err != nil || !vok || s.writeRegByGDBNum(int(regNum), v) != nil {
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
		if err := s.dm.ReadMemory(addr, buf); err != nil {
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
		if err := s.dm.WriteMemory(addr, raw); err != nil {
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
		if err := s.dm.WriteMemory(addr, raw); err != nil {
			_ = client.SendPacketString("E14")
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
			if err := s.dm.Step(); err != nil {
				_ = client.SendPacketString("E01")
				return false, false
			}
			*lastSig = 5
			_ = client.SendPacketString(s.formatStopReply(*lastSig))
			return false, false
		}
		if strings.HasPrefix(act, "c") || strings.HasPrefix(act, "C") {
			if err := s.dm.Resume(); err != nil {
				_ = client.SendPacketString("E01")
				return false, false
			}
			return true, false
		}
		if strings.HasPrefix(act, "t") {
			_ = client.SendPacketString(s.formatStopReply(*lastSig))
			return false, false
		}
		_ = client.SendPacketString("")

	case pkt == "s" || strings.HasPrefix(pkt, "s"):
		if len(pkt) > 1 {
			if addr, err := strconv.ParseUint(pkt[1:], 16, 32); err == nil {
				_ = s.dm.WritePC(uint32(addr))
			}
		}
		if err := s.dm.Step(); err != nil {
			_ = client.SendPacketString("E01")
			return false, false
		}
		*lastSig = 5
		_ = client.SendPacketString(s.formatStopReply(*lastSig))

	case pkt == "c" || strings.HasPrefix(pkt, "c") || strings.HasPrefix(pkt, "C"):
		if pkt[0] == 'c' && len(pkt) > 1 {
			if addr, err := strconv.ParseUint(pkt[1:], 16, 32); err == nil {
				_ = s.dm.WritePC(uint32(addr))
			}
		}
		if err := s.dm.Resume(); err != nil {
			_ = client.SendPacketString("E01")
			return false, false
		}
		return true, false

	case pkt == "D" || strings.HasPrefix(pkt, "D;"):
		s.dm.ClearAllBreakpoints()
		_ = s.dm.Resume()
		_ = client.SendPacketString("OK")
		return false, true

	case pkt == "k" || strings.HasPrefix(pkt, "vKill"):
		s.dm.ClearAllBreakpoints()
		if strings.HasPrefix(pkt, "vKill") {
			_ = client.SendPacketString("OK")
		}
		return false, true

	case strings.HasPrefix(pkt, "R"):
		_ = s.dm.ResetAndHalt()

	default:
		_ = client.SendPacketString("")
	}
	return false, false
}

func (s *jtagServer) readRegByGDBNum(reg int) (uint32, error) {
	switch {
	case reg >= 0 && reg <= 31:
		return s.dm.ReadGPR(reg)
	case reg == 32:
		return s.dm.ReadPC()
	case reg >= 65 && reg <= 4160: // Standard GDB RISC-V CSR numbering (65 + csr)
		return s.dm.ReadCSR(uint16(reg - 65))
	default:
		return 0, fmt.Errorf("unknown RISC-V register %d", reg)
	}
}

func (s *jtagServer) writeRegByGDBNum(reg int, val uint32) error {
	switch {
	case reg >= 0 && reg <= 31:
		return s.dm.WriteGPR(reg, val)
	case reg == 32:
		return s.dm.WritePC(val)
	case reg >= 65 && reg <= 4160:
		return s.dm.WriteCSR(uint16(reg-65), val)
	default:
		return fmt.Errorf("unknown RISC-V register %d", reg)
	}
}

func (s *jtagServer) handleBreakWatch(client *rsp.Conn, insert bool, body string) {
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
			err = s.dm.InsertSWBreakpoint(addr, kind)
		} else {
			err = s.dm.RemoveSWBreakpoint(addr)
		}
	case "1":
		if insert {
			err = s.dm.InsertHWTrigger(addr, TriggerExec)
		} else {
			err = s.dm.RemoveHWTrigger(addr, TriggerExec)
		}
	case "2":
		if insert {
			err = s.dm.InsertHWTrigger(addr, TriggerWrite)
		} else {
			err = s.dm.RemoveHWTrigger(addr, TriggerWrite)
		}
	case "3":
		if insert {
			err = s.dm.InsertHWTrigger(addr, TriggerRead)
		} else {
			err = s.dm.RemoveHWTrigger(addr, TriggerRead)
		}
	case "4":
		if insert {
			err = s.dm.InsertHWTrigger(addr, TriggerAccess)
		} else {
			err = s.dm.RemoveHWTrigger(addr, TriggerAccess)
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

func (s *jtagServer) handleMonitor(client *rsp.Conn, cmdHex string) {
	raw, err := hex.DecodeString(cmdHex)
	if err != nil {
		_ = client.SendPacketString("E01")
		return
	}
	cmd := strings.TrimSpace(strings.ToLower(string(raw)))
	switch {
	case cmd == "reset" || cmd == "reset halt":
		if err := s.dm.ResetAndHalt(); err != nil {
			_ = client.SendPacketString("E01")
			return
		}
		_ = client.SendPacketString("OK")
	case cmd == "halt":
		if err := s.dm.Halt(); err != nil {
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
