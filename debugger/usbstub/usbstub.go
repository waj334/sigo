// Package usbstub implements the host-side GDB RSP bridge for SiGo's target
// Cortex-M DebugMonitor USB stub (`sigoc gdb -p usb-stub`).
//
// It discovers attached "SiGo GDB" Vendor Bulk WinUSB interfaces (class 0xFF,
// subclass 0x53, protocol 0x47) — or optional "SiGo GDB" CDC-ACM serial ports —
// bridges TCP RSP sessions to USB Bulk IN/OUT, injects `.sigo.target`
// `target.xml` and `memory-map` XML on the host (saving target Flash), and
// transparently reconnects across USB re-enumeration when the target resets.
package usbstub

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"go.bug.st/serial"

	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/debugger/middleware"
	"pkg.si-go.dev/sigo/debugger/rsp"
	"pkg.si-go.dev/sigo/debugger/usbtransport"
	"pkg.si-go.dev/sigo/programmer"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// Target USB interface constants matching pkg.si-go.dev/chip/arm/cortexm/gdbstub.
const (
	USBInterfaceClass    uint8  = 0xFF
	USBInterfaceSubClass uint8  = 0x53 // 'S'
	USBInterfaceProtocol uint8  = 0x47 // 'G'
	USBInterfaceName     string = "SiGo GDB"
	USBWinUSBGUID        string = "{CDB3B5AD-293B-4663-AA36-1AAE46463776}"
)

// LinuxPermissionHint tells how to let a user open the stub's USB device:
// a udev rule matching its "SiGo GDB" interface, whatever the device's IDs.
const LinuxPermissionHint = "install the udev rule for SiGo's GDB stub (docs/debugging.md, \"USB stub permissions on Linux\") " +
	"to let the plugdev group open any device with a SiGo GDB interface"

// Stream abstracts a byte-oriented USB Bulk or CDC serial link to the target stub.
type Stream interface {
	// ReadTimed reads up to len(p) bytes, returning usbtransport.ErrTimeout if no
	// data arrives within timeout so callers can check context cancellation.
	ReadTimed(p []byte, timeout time.Duration) (int, error)
	Write(p []byte) (int, error)
	Close() error
	Label() string
}

// Config configures a USB stub RSP host bridge Spawner.
type Config struct {
	Target         *elfimg.TargetMetadata
	Probe          string
	DeviceID       string
	SelectDevice   programmer.DeviceSelectorFunc
	HaltOnAttach   bool
	ConnectTimeout time.Duration
	ReconnectWait  time.Duration
	LogWriter      io.Writer

	// OpenStream overrides USB discovery in unit tests.
	OpenStream func(ctx context.Context) (Stream, error)
}

// Bridge implements forward.Spawner for `-p usb-stub`.
type Bridge struct {
	cfg Config
}

// New creates a USB stub bridge Spawner.
func New(cfg Config) *Bridge {
	if cfg.ConnectTimeout <= 0 {
		cfg.ConnectTimeout = 12 * time.Second
	}
	if cfg.ReconnectWait <= 0 {
		cfg.ReconnectWait = 8 * time.Second
	}
	return &Bridge{cfg: cfg}
}

func (b *Bridge) Name() string { return "usb-stub" }

func (b *Bridge) PlanCommand(port int) (programmer.CommandStep, error) {
	args := []string{"usb-stub", "--listen", fmt.Sprintf("127.0.0.1:%d", port)}
	sel := firstNonEmpty(b.cfg.DeviceID, b.cfg.Probe)
	if sel != "" {
		args = append(args, "--device-id", sel)
	}
	return programmer.CommandStep{
		Binary: "sigoc-usbstub",
		Args:   args,
	}, nil
}

// Start discovers and opens the target USB stub interface (waiting up to
// ConnectTimeout for post-flash USB enumeration) and starts an ephemeral
// loopback RSP server for forward.Server.
func (b *Bridge) Start(ctx context.Context) (forward.ChildProcess, error) {
	openFn := b.cfg.OpenStream
	var lockedSelector string

	if openFn == nil {
		lockedSelector = strings.TrimSpace(firstNonEmpty(b.cfg.DeviceID, b.cfg.Probe))
		openFn = func(dialCtx context.Context) (Stream, error) {
			st, resolvedID, err := discoverAndOpen(dialCtx, lockedSelector, b.cfg.SelectDevice, b.cfg.ConnectTimeout)
			if err != nil {
				return nil, err
			}
			if lockedSelector == "" && resolvedID != "" {
				lockedSelector = resolvedID
			}
			return st, nil
		}
	}

	initialStream, err := openFn(ctx)
	if err != nil {
		return nil, err
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		_ = initialStream.Close()
		return nil, err
	}

	srvCtx, cancel := context.WithCancel(context.Background())
	proc := &bridgeProcess{
		cfg:         b.cfg,
		ln:          ln,
		openFn:      openFn,
		readyStream: initialStream,
		cancel:      cancel,
		doneCh:      make(chan error, 1),
		targetXML:   middleware.SynthesizeStubTargetXML(b.cfg.Target),
		memMapXML:   middleware.SynthesizeMemoryMapXML(b.cfg.Target),
	}
	proc.logf("Attached to %s\n", initialStream.Label())

	go proc.acceptLoop(srvCtx)
	return proc, nil
}

type bridgeProcess struct {
	cfg       Config
	ln        net.Listener
	openFn    func(ctx context.Context) (Stream, error)
	targetXML string
	memMapXML string

	mu          sync.Mutex
	readyStream Stream
	activeConn  net.Conn
	logs        strings.Builder
	stopped     bool

	cancel context.CancelFunc
	doneCh chan error
}

func (p *bridgeProcess) Addr() string        { return p.ln.Addr().String() }
func (p *bridgeProcess) CommandLine() string { return "sigoc-usbstub (" + p.Addr() + ")" }
func (p *bridgeProcess) Done() <-chan error  { return p.doneCh }

func (p *bridgeProcess) Logs() string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.logs.String()
}

func (p *bridgeProcess) logf(format string, args ...any) {
	msg := fmt.Sprintf(format, args...)
	p.mu.Lock()
	p.logs.WriteString(msg)
	p.mu.Unlock()
	if p.cfg.LogWriter != nil {
		_, _ = io.WriteString(p.cfg.LogWriter, msg)
	}
}

func (p *bridgeProcess) Stop() error {
	p.mu.Lock()
	if p.stopped {
		p.mu.Unlock()
		return nil
	}
	p.stopped = true
	st := p.readyStream
	p.readyStream = nil
	ac := p.activeConn
	p.activeConn = nil
	p.mu.Unlock()

	p.cancel()
	_ = p.ln.Close()
	if ac != nil {
		_ = ac.Close()
	}
	if st != nil {
		_ = st.Close()
	}
	select {
	case <-p.doneCh:
	case <-time.After(2 * time.Second):
	}
	return nil
}

func (p *bridgeProcess) takeStream(ctx context.Context) (Stream, error) {
	p.mu.Lock()
	st := p.readyStream
	p.readyStream = nil
	p.mu.Unlock()
	if st != nil {
		return st, nil
	}
	reconnCtx, cancel := context.WithTimeout(ctx, p.cfg.ReconnectWait)
	defer cancel()
	return p.openFn(reconnCtx)
}

func (p *bridgeProcess) stashStream(st Stream) {
	if st == nil {
		return
	}
	p.mu.Lock()
	if p.stopped || p.readyStream != nil {
		p.mu.Unlock()
		_ = st.Close()
		return
	}
	p.readyStream = st
	p.mu.Unlock()
}

func (p *bridgeProcess) acceptLoop(ctx context.Context) {
	defer close(p.doneCh)
	for {
		conn, err := p.ln.Accept()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return
			}
			p.doneCh <- err
			return
		}
		p.mu.Lock()
		p.activeConn = conn
		p.mu.Unlock()

		p.serveClient(ctx, conn)

		p.mu.Lock()
		if p.activeConn == conn {
			p.activeConn = nil
		}
		p.mu.Unlock()
		_ = conn.Close()
	}
}

type clientRx struct {
	ev  rsp.Event
	err error
}

type targetRx struct {
	ev  rsp.Event
	err error
}

func (p *bridgeProcess) serveClient(ctx context.Context, tcpConn net.Conn) {
	sessCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	client := rsp.NewConn(tcpConn)
	clientCh := make(chan clientRx, 8)
	go func() {
		for {
			ev, err := client.ReadEvent()
			select {
			case clientCh <- clientRx{ev: ev, err: err}:
			case <-sessCtx.Done():
				return
			}
			if err != nil {
				return
			}
		}
	}()

	var (
		st            Stream
		targetConn    *rsp.Conn
		targetCh      chan targetRx
		stopTargetRdr context.CancelFunc
		targetRdrDone chan struct{}
		sentInitHalt  bool
		sessionNoAck  bool
		pendingNoAck  bool
		pendingReset  bool
	)

	closeTarget := func(keepForReuse bool) {
		if stopTargetRdr != nil {
			stopTargetRdr()
			stopTargetRdr = nil
		}
		if targetRdrDone != nil {
			<-targetRdrDone
			targetRdrDone = nil
		}
		if st != nil {
			if keepForReuse {
				p.stashStream(st)
			} else {
				_ = st.Close()
			}
			st = nil
		}
		targetConn = nil
		targetCh = nil
	}
	defer func() {
		// Stash clean USB handle so --server-only reconnects reuse it immediately.
		closeTarget(st != nil && !pendingReset)
	}()

	connectTarget := func(isReconnect bool) error {
		closeTarget(false)
		opened, err := p.takeStream(sessCtx)
		if err != nil {
			return err
		}
		st = opened
		rdrCtx, rdrCancel := context.WithCancel(sessCtx)
		stopTargetRdr = rdrCancel
		adapter := &streamReadWriter{ctx: rdrCtx, st: st}
		targetConn = rsp.NewConn(adapter)
		tch := make(chan targetRx, 8)
		targetCh = tch
		done := make(chan struct{})
		targetRdrDone = done

		go func() {
			defer close(done)
			for {
				ev, rErr := targetConn.ReadEvent()
				select {
				case tch <- targetRx{ev: ev, err: rErr}:
				case <-rdrCtx.Done():
					return
				}
				if rErr != nil {
					return
				}
			}
		}()

		if isReconnect {
			p.logf("Reconnected to %s\n", st.Label())
			// If the active GDB session had already negotiated QStartNoAckMode before
			// target reset, halt the freshly booted stub and re-enable NoAck mode.
			if p.cfg.HaltOnAttach {
				_ = targetConn.SendInterrupt()
			}
			if sessionNoAck {
				if err := targetConn.SendPacketString("QStartNoAckMode"); err == nil {
					select {
					case tev := <-tch:
						if tev.err == nil && tev.ev.Kind == rsp.EventPacket && string(tev.ev.Payload) == "OK" {
							targetConn.SetNoAck(true)
						}
					case <-time.After(1500 * time.Millisecond):
					case <-sessCtx.Done():
					}
				}
			}
		}
		return nil
	}

	if err := connectTarget(false); err != nil {
		p.logf("USB target connect error: %v\n", err)
		return
	}

	for {
		select {
		case <-sessCtx.Done():
			return

		case cev := <-clientCh:
			if cev.err != nil {
				return
			}
			if cev.ev.Kind == rsp.EventInterrupt {
				if targetConn != nil {
					if err := targetConn.SendInterrupt(); err != nil {
						if rErr := connectTarget(true); rErr != nil {
							return
						}
						_ = targetConn.SendInterrupt()
					}
				}
				continue
			}

			pkt := string(cev.ev.Payload)

			// Serve synthesized target.xml and memory-map directly on the host so
			// zero bytes of XML live in target MCU Flash (even with --no-goroutines).
			if strings.HasPrefix(pkt, "qXfer:features:read:") && p.targetXML != "" {
				p.replyQXfer(client, strings.TrimPrefix(pkt, "qXfer:features:read:"), "target.xml", p.targetXML)
				continue
			}
			if strings.HasPrefix(pkt, "qXfer:memory-map:read:") && p.memMapXML != "" {
				p.replyQXfer(client, strings.TrimPrefix(pkt, "qXfer:memory-map:read:"), "", p.memMapXML)
				continue
			}

			// Send initial 0x03 halt right before forwarding the first RSP command of
			// an attaching GDB client (avoiding halting prematurely on warmConn accept).
			if !sentInitHalt {
				sentInitHalt = true
				if p.cfg.HaltOnAttach {
					_ = targetConn.SendInterrupt()
					// Brief yield so USB OUT delivers 0x03 and DebugMonitorHandler traps.
					time.Sleep(5 * time.Millisecond)
				}
			}

			if strings.HasPrefix(pkt, "qSupported") {
				// Forward qSupported and augment the reply with host XML capabilities.
				if err := targetConn.SendPacket(cev.ev.Payload); err != nil {
					if rErr := connectTarget(true); rErr != nil {
						return
					}
					if err := targetConn.SendPacket(cev.ev.Payload); err != nil {
						return
					}
				}
				// Wait synchronously for qSupported reply so we can append qXfer flags
				// (discarding any unsolicited T../S.. stop reply triggered by the initial
				// 0x03 halt when re-attaching after an abrupt prior client disconnect).
				for {
					select {
					case <-sessCtx.Done():
						return
					case tev := <-targetCh:
						if tev.err != nil {
							return
						}
						rep := string(tev.ev.Payload)
						if isStopReplyPacket(rep) {
							continue
						}
						if p.targetXML != "" && !strings.Contains(rep, "qXfer:features:read+") {
							rep += ";qXfer:features:read+"
						}
						if p.memMapXML != "" && !strings.Contains(rep, "qXfer:memory-map:read+") {
							rep += ";qXfer:memory-map:read+"
						}
						if err := client.SendPacketString(rep); err != nil {
							return
						}
					}
					break
				}
				continue
			}

			if pkt == "QStartNoAckMode" {
				pendingNoAck = true
			}
			if pkt == "R" || strings.HasPrefix(pkt, "R") || isMonitorResetPacket(pkt) {
				pendingReset = true
			}
			if pkt == "D" || strings.HasPrefix(pkt, "D;") {
				// Next client session on --server-only should re-halt on attach.
				sentInitHalt = false
				sessionNoAck = false
			}

			outPayload := cev.ev.Payload
			if promoted, ok := p.promoteFlashSWBreakPacket(pkt); ok {
				outPayload = []byte(promoted)
			}

			if err := targetConn.SendPacket(outPayload); err != nil {
				p.logf("Sending to the stub failed (%v); reconnecting\n", err)
				if rErr := connectTarget(true); rErr != nil {
					return
				}
				if err := targetConn.SendPacket(outPayload); err != nil {
					return
				}
			}

		case tev := <-targetCh:
			if tev.err != nil {
				if sessCtx.Err() != nil {
					return
				}
				// Target reset or re-enumerated on USB: attempt transparent reconnect.
				p.logf("Lost the stub (%v); reconnecting\n", tev.err)
				if rErr := connectTarget(true); rErr != nil {
					return
				}
				pendingReset = false
				continue
			}
			if tev.ev.Kind == rsp.EventInterrupt {
				_ = client.SendInterrupt()
				continue
			}
			if pendingNoAck {
				pendingNoAck = false
				if string(tev.ev.Payload) == "OK" {
					sessionNoAck = true
					targetConn.SetNoAck(true)
					if err := client.SendPacket(tev.ev.Payload); err != nil {
						return
					}
					client.SetNoAck(true)
					continue
				}
			}
			if err := client.SendPacket(tev.ev.Payload); err != nil {
				return
			}
		}
	}
}

func (p *bridgeProcess) replyQXfer(client *rsp.Conn, rest, wantAnnex, xmlDoc string) {
	annex, rangeSpec, ok := strings.Cut(rest, ":")
	if !ok {
		_ = client.SendPacketString("E01")
		return
	}
	if annex != wantAnnex {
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
	end := off + length
	prefix := byte('m')
	if end >= uint64(len(data)) {
		end = uint64(len(data))
		prefix = 'l'
	}
	chunk := rsp.EscapeBinary(data[off:end])
	out := make([]byte, 1+len(chunk))
	out[0] = prefix
	copy(out[1:], chunk)
	_ = client.SendPacket(out)
}

func isMonitorResetPacket(pkt string) bool {
	if !strings.HasPrefix(pkt, "qRcmd,") {
		return false
	}
	return strings.HasPrefix(strings.ToLower(pkt[6:]), "7265736574") // "reset"
}

// streamReadWriter adapts a timed Stream to io.ReadWriter for rsp.NewConn.
type streamReadWriter struct {
	ctx context.Context
	st  Stream
}

func (s *streamReadWriter) Read(p []byte) (int, error) {
	for {
		if err := s.ctx.Err(); err != nil {
			return 0, io.EOF
		}
		n, err := s.st.ReadTimed(p, 25*time.Millisecond)
		if n > 0 {
			return n, nil
		}
		if err != nil {
			if usbtransport.IsTimeout(err) {
				continue
			}
			return 0, err
		}
	}
}

func (s *streamReadWriter) Write(p []byte) (int, error) {
	return s.st.Write(p)
}

// -----------------------------------------------------------------------------
// USB Bulk & CDC Serial Stream Discovery and Implementations
// -----------------------------------------------------------------------------

type usbBulkStream struct {
	h      usbtransport.Handle
	rxBuf  []byte
	rxPend []byte
}

func newUSBBulkStream(h usbtransport.Handle) *usbBulkStream {
	bufCap := int(h.Interface().MaxPacketIn)
	if bufCap < 512 {
		bufCap = 512
	}
	return &usbBulkStream{
		h:     h,
		rxBuf: make([]byte, bufCap),
	}
}

func (u *usbBulkStream) Label() string {
	d := u.h.Device()
	ifc := u.h.Interface()
	if d.Serial != "" {
		return fmt.Sprintf("USB Bulk %s [SN:%s] iface %d (%s)", d.VIDPID(), d.Serial, ifc.Number, d.Path)
	}
	return fmt.Sprintf("USB Bulk %s iface %d (%s)", d.VIDPID(), ifc.Number, d.Path)
}

func (u *usbBulkStream) ReadTimed(p []byte, timeout time.Duration) (int, error) {
	if len(u.rxPend) > 0 {
		n := copy(p, u.rxPend)
		u.rxPend = u.rxPend[n:]
		return n, nil
	}
	n, err := u.h.BulkRead(u.rxBuf, timeout)
	if n > 0 {
		copied := copy(p, u.rxBuf[:n])
		if copied < n {
			u.rxPend = u.rxBuf[copied:n]
		}
		return copied, nil
	}
	if err == nil {
		// Received a USB ZLP (0 bytes): treat as poll timeout so io.Reader never sees (0, nil) EOF.
		return 0, usbtransport.ErrTimeout
	}
	return 0, err
}

func (u *usbBulkStream) Write(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	n, err := u.h.BulkWrite(p, 2*time.Second)
	if err != nil {
		return n, err
	}
	// Terminate exact MaxPacketOut transfers with a ZLP if needed.
	mps := int(u.h.Interface().MaxPacketOut)
	if mps > 0 && (len(p)%mps) == 0 {
		_, _ = u.h.BulkWrite(nil, 500*time.Millisecond)
	}
	return n, nil
}

func (u *usbBulkStream) Close() error {
	return u.h.Close()
}

type cdcSerialStream struct {
	port serial.Port
	name string
}

func openCDCSerialStream(portName string) (*cdcSerialStream, error) {
	p, err := serial.Open(portName, &serial.Mode{
		BaudRate: 115200,
		DataBits: 8,
		Parity:   serial.NoParity,
		StopBits: serial.OneStopBit,
	})
	if err != nil {
		return nil, err
	}
	_ = p.SetDTR(true)
	_ = p.SetRTS(true)
	return &cdcSerialStream{port: p, name: portName}, nil
}

func (c *cdcSerialStream) Label() string {
	return fmt.Sprintf("USB CDC %s", c.name)
}

func (c *cdcSerialStream) ReadTimed(p []byte, timeout time.Duration) (int, error) {
	_ = c.port.SetReadTimeout(timeout)
	n, err := c.port.Read(p)
	if n > 0 {
		return n, nil
	}
	if err == nil {
		return 0, usbtransport.ErrTimeout
	}
	return 0, err
}

func (c *cdcSerialStream) Write(p []byte) (int, error) {
	return c.port.Write(p)
}

func (c *cdcSerialStream) Close() error {
	return c.port.Close()
}

type discoveredCandidate struct {
	id         string
	label      string
	isSerial   bool
	serialPath string
	// usbSerial is a serial candidate's USB serial number, if it has one.
	usbSerial string
	usbDev    usbtransport.DeviceInfo
	usbIface  uint8
}

func isExplicitSerialDevicePath(sel string) bool {
	if sel == "" {
		return false
	}
	if strings.HasPrefix(sel, "/dev/tty") || strings.HasPrefix(sel, "/dev/cu.") {
		return true
	}
	up := strings.ToUpper(sel)
	if strings.HasPrefix(up, `\\.\COM`) {
		return true
	}
	if strings.HasPrefix(up, "COM") && len(up) > 3 {
		_, err := strconv.Atoi(up[3:])
		return err == nil
	}
	return false
}

func discoverCandidates() ([]discoveredCandidate, error) {
	var out []discoveredCandidate

	// 1. Primary: Vendor Bulk WinUSB interfaces (0xFF / 0x53 / 0x47).
	filter := usbtransport.Filter{
		InterfaceClass:    usbtransport.Uint8Ptr(USBInterfaceClass),
		InterfaceSubClass: usbtransport.Uint8Ptr(USBInterfaceSubClass),
		InterfaceProtocol: usbtransport.Uint8Ptr(USBInterfaceProtocol),
		RequireBulkPair:   true,
		WinUSBGUIDs:       []string{USBWinUSBGUID},
	}
	devs, err := usbtransport.Enumerate(filter)
	if err == nil {
		for _, d := range devs {
			ifc, ok := filter.MatchDevice(d)
			if !ok {
				continue
			}
			id := d.VIDPID()
			if d.Serial != "" {
				id = d.Serial
			}
			lbl := strings.TrimSpace(d.Product)
			if lbl == "" {
				lbl = "SiGo GDB USB Stub"
			}
			out = append(out, discoveredCandidate{
				id:       id,
				label:    fmt.Sprintf("%s (%s)", lbl, d.VIDPID()),
				usbDev:   d,
				usbIface: ifc.Number,
			})
		}
	}

	// 2. Fallback: CDC-ACM serial ports advertising "SiGo GDB" (-tags gdbstub,gdbstub_cdc).
	for _, portPath := range findSiGoGDBSerialPorts() {
		out = append(out, discoveredCandidate{
			id:         portPath,
			label:      fmt.Sprintf("SiGo GDB CDC (%s)", portPath),
			isSerial:   true,
			serialPath: portPath,
			usbSerial:  usbSerialOfPort(portPath),
		})
	}

	return out, nil
}

func findSiGoGDBSerialPorts() []string {
	seen := map[string]bool{}
	var ports []string

	// Linux sysfs interface string check (/sys/class/tty/ttyACM*/device/interface == "SiGo GDB").
	if runtime.GOOS == "linux" {
		matches, _ := filepath.Glob("/sys/class/tty/ttyACM*")
		for _, m := range matches {
			raw, err := os.ReadFile(filepath.Join(m, "device", "interface"))
			if err != nil {
				continue
			}
			if strings.EqualFold(strings.TrimSpace(string(raw)), USBInterfaceName) {
				devPath := "/dev/" + filepath.Base(m)
				seen[devPath] = true
				ports = append(ports, devPath)
			}
		}
	}

	// Cross-platform detailed USB serial port product check.
	if detailed, err := listDetailedSerialPorts(); err == nil {
		for _, p := range detailed {
			if p == nil || !p.IsUSB {
				continue
			}
			if strings.Contains(strings.ToLower(p.Product), strings.ToLower(USBInterfaceName)) {
				if !seen[p.Name] {
					seen[p.Name] = true
					ports = append(ports, p.Name)
				}
			}
		}
	}

	return ports
}

// isSiGoGDBSerialPort reports whether port is a stub's own CDC port.
func isSiGoGDBSerialPort(port string) bool {
	for _, p := range findSiGoGDBSerialPorts() {
		if strings.EqualFold(p, port) {
			return true
		}
	}
	return false
}

// usbSerialOfPort returns the USB serial number of the device a serial port
// belongs to, or "" if the port isn't there or has none.
func usbSerialOfPort(port string) string {
	ports, err := listDetailedSerialPorts()
	if err != nil {
		return ""
	}
	for _, p := range ports {
		if p != nil && p.IsUSB && strings.EqualFold(p.Name, port) {
			return strings.TrimSpace(p.SerialNumber)
		}
	}
	return ""
}

func matchesSelector(c discoveredCandidate, sel string) bool {
	sel = strings.TrimSpace(sel)
	if sel == "" {
		return true
	}
	if strings.EqualFold(c.id, sel) {
		return true
	}
	if c.isSerial {
		return strings.EqualFold(c.serialPath, sel) || (c.usbSerial != "" && strings.EqualFold(c.usbSerial, sel))
	}
	if strings.EqualFold(c.usbDev.Serial, sel) ||
		strings.EqualFold(c.usbDev.VIDPID(), sel) ||
		strings.EqualFold(c.usbDev.Path, sel) {
		return true
	}
	return false
}

func discoverAndOpen(
	ctx context.Context,
	selector string,
	selectFn programmer.DeviceSelectorFunc,
	timeout time.Duration,
) (Stream, string, error) {
	deadline := time.Now().Add(timeout)

	if isExplicitSerialDevicePath(selector) {
		// The stub's own CDC port ("SiGo GDB") opens directly. Any other port
		// names the board, as 'sigoc devices' lists it (its stdio port): its
		// stub is the GDB interface of the same USB device, found by serial
		// number. The port may be gone for a while as the board re-enumerates.
		port := selector
		for {
			if isSiGoGDBSerialPort(port) {
				break
			}
			if sn := usbSerialOfPort(port); sn != "" {
				selector = sn
				break
			}
			if time.Now().After(deadline) {
				break // no USB serial number to go by: try the port itself
			}
			select {
			case <-ctx.Done():
				return nil, "", ctx.Err()
			case <-time.After(150 * time.Millisecond):
			}
		}
		for selector == port {
			st, err := openCDCSerialStream(port)
			if err == nil {
				return st, port, nil
			}
			if time.Now().After(deadline) {
				return nil, "", fmt.Errorf("opening SiGo GDB serial port %s: %w", port, err)
			}
			select {
			case <-ctx.Done():
				return nil, "", ctx.Err()
			case <-time.After(150 * time.Millisecond):
			}
		}
	}

	var lastOpenErr error
	for {
		cands, _ := discoverCandidates()
		var filtered []discoveredCandidate
		for _, c := range cands {
			if matchesSelector(c, selector) {
				filtered = append(filtered, c)
			}
		}

		if len(filtered) > 0 {
			chosen := filtered[0]
			if len(filtered) > 1 && selector == "" {
				if selectFn == nil {
					var ids []string
					for _, c := range filtered {
						ids = append(ids, fmt.Sprintf("%s (%s)", c.id, c.label))
					}
					return nil, "", fmt.Errorf(
						"multiple SiGo GDB USB devices connected (%s); pass --device-id to select one",
						strings.Join(ids, ", "),
					)
				}
				progCands := make([]programmer.CandidateDevice, len(filtered))
				for i, c := range filtered {
					cand := programmer.CandidateDevice{
						ID:      c.id,
						Product: c.label,
						Kind:    "usb-stub",
					}
					if c.isSerial {
						cand.Port = c.serialPath
					} else {
						cand.Port = c.usbDev.Path
						cand.VID = fmt.Sprintf("%04x", c.usbDev.VID)
						cand.PID = fmt.Sprintf("%04x", c.usbDev.PID)
						cand.Serial = c.usbDev.Serial
					}
					progCands[i] = cand
				}
				picked, err := selectFn(ctx, "usb-stub", progCands)
				if err != nil {
					return nil, "", err
				}
				for _, c := range filtered {
					if c.id == picked.ID {
						chosen = c
						break
					}
				}
			}

			if chosen.isSerial {
				st, err := openCDCSerialStream(chosen.serialPath)
				if err == nil {
					return st, chosen.serialPath, nil
				}
				lastOpenErr = err
			} else {
				h, err := usbtransport.Open(chosen.usbDev, chosen.usbIface)
				if err == nil {
					resolved := chosen.usbDev.Serial
					if resolved == "" {
						resolved = chosen.usbDev.VIDPID()
					}
					return newUSBBulkStream(h), resolved, nil
				}
				lastOpenErr = err
			}
		}

		if time.Now().After(deadline) {
			if lastOpenErr != nil {
				if runtime.GOOS == "linux" && errors.Is(lastOpenErr, os.ErrPermission) {
					return nil, "", fmt.Errorf("opening SiGo GDB USB interface failed: %w; %s", lastOpenErr, LinuxPermissionHint)
				}
				return nil, "", fmt.Errorf("opening SiGo GDB USB interface failed: %w", lastOpenErr)
			}
			if selector != "" {
				return nil, "", fmt.Errorf(
					"no SiGo GDB USB interface matching %q found (ensure target firmware was built with -tags gdbstub and flashed)",
					selector,
				)
			}
			return nil, "", errors.New(
				"no SiGo GDB USB interface (0xFF/0x53/0x47 or CDC \"SiGo GDB\") found on USB; pass --flash to build and flash with -tags gdbstub first",
			)
		}

		select {
		case <-ctx.Done():
			return nil, "", ctx.Err()
		case <-time.After(150 * time.Millisecond):
		}
	}
}

func isStopReplyPacket(s string) bool {
	if len(s) < 3 || (s[0] != 'T' && s[0] != 'S') {
		return false
	}
	return isHexChar(s[1]) && isHexChar(s[2])
}

// promoteFlashSWBreakPacket rewrites Z0/z0 software breakpoint packets whose
// target address falls inside a NonVolatile (.sigo.target Flash/XIP) region
// into Z1/z1 hardware FPB breakpoints.
func (p *bridgeProcess) promoteFlashSWBreakPacket(pkt string) (string, bool) {
	if p.cfg.Target == nil || len(pkt) < 5 {
		return "", false
	}
	if (pkt[0] != 'Z' && pkt[0] != 'z') || pkt[1] != '0' || pkt[2] != ',' {
		return "", false
	}
	rest := pkt[3:]
	comma := strings.IndexByte(rest, ',')
	if comma <= 0 {
		return "", false
	}
	addr, err := strconv.ParseUint(rest[:comma], 16, 64)
	if err != nil {
		return "", false
	}
	for _, m := range p.cfg.Target.Memories {
		if m.NonVolatile && m.Contains(addr, 2) {
			return string(pkt[0]) + "1," + rest, true
		}
	}
	return "", false
}

func isHexChar(c byte) bool {
	return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}
