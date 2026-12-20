package usbstub

import (
	"bytes"
	"context"
	"net"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/forward"
	"pkg.si-go.dev/sigo/debugger/rsp"
	"pkg.si-go.dev/sigo/debugger/usbtransport"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// fakeMCUStub simulates a Cortex-M target running chip/arm/cortexm/gdbstub over
// an in-memory USB Bulk stream, including 0x03 Ctrl-C, QStartNoAckMode, and reset.
type fakeMCUStub struct {
	mu           sync.Mutex
	hostToTarget bytes.Buffer
	targetToHost bytes.Buffer
	closed       bool
	disconnected bool

	noAck               bool
	emitStopOnInterrupt bool
	sawInterrupt        atomic.Int32
	onReset             func()
}

func newFakeMCUStub() *fakeMCUStub {
	return &fakeMCUStub{}
}

func (f *fakeMCUStub) Label() string { return "mock-usb-stub (0483:5740)" }

func (f *fakeMCUStub) ReadTimed(p []byte, timeout time.Duration) (int, error) {
	deadline := time.Now().Add(timeout)
	for {
		f.mu.Lock()
		if f.targetToHost.Len() > 0 {
			n, _ := f.targetToHost.Read(p)
			f.mu.Unlock()
			return n, nil
		}
		if f.closed || f.disconnected {
			f.mu.Unlock()
			return 0, usbtransport.ErrDisconnected
		}
		f.mu.Unlock()

		if time.Now().After(deadline) {
			return 0, usbtransport.ErrTimeout
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func (f *fakeMCUStub) Write(p []byte) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed || f.disconnected {
		return 0, usbtransport.ErrDisconnected
	}
	f.hostToTarget.Write(p)
	f.processLocked()
	return len(p), nil
}

func (f *fakeMCUStub) Close() error {
	f.mu.Lock()
	f.closed = true
	f.mu.Unlock()
	return nil
}

func (f *fakeMCUStub) sendReplyLocked(payload string) {
	var csum uint8
	for i := 0; i < len(payload); i++ {
		csum += payload[i]
	}
	const hex = "0123456789abcdef"
	f.targetToHost.WriteByte('$')
	f.targetToHost.WriteString(payload)
	f.targetToHost.WriteByte('#')
	f.targetToHost.WriteByte(hex[csum>>4])
	f.targetToHost.WriteByte(hex[csum&0xF])
}

func (f *fakeMCUStub) processLocked() {
	for f.hostToTarget.Len() > 0 {
		raw := f.hostToTarget.Bytes()
		b := raw[0]
		if b == 0x03 {
			f.hostToTarget.Next(1)
			f.sawInterrupt.Add(1)
			if f.emitStopOnInterrupt {
				f.sendReplyLocked("T020d:00000420;0e:01100008;0f:00120008;")
			}
			continue
		}
		if b == '+' || b == '-' {
			f.hostToTarget.Next(1)
			continue
		}
		if b != '$' {
			f.hostToTarget.Next(1)
			continue
		}
		hashIdx := bytes.IndexByte(raw[1:], '#')
		if hashIdx < 0 || 1+hashIdx+3 > len(raw) {
			return // wait for complete frame
		}
		pkt := string(raw[1 : 1+hashIdx])
		f.hostToTarget.Next(1 + hashIdx + 3)

		if strings.HasPrefix(pkt, "qSupported") {
			f.noAck = false
		}
		if !f.noAck {
			f.targetToHost.WriteByte('+')
		}

		switch {
		case strings.HasPrefix(pkt, "qSupported"):
			f.sendReplyLocked("PacketSize=210;QStartNoAckMode+;swbreak+;hwbreak+")
		case pkt == "QStartNoAckMode":
			f.sendReplyLocked("OK")
			f.noAck = true
		case pkt == "?":
			f.sendReplyLocked("T050d:00000420;0e:01100008;0f:00120008;")
		case pkt == "g":
			f.sendReplyLocked(strings.Repeat("00000000", 17))
		case strings.HasPrefix(pkt, "Z1,"):
			f.sendReplyLocked("OK")
		case strings.HasPrefix(pkt, "mdead0000"):
			f.sendReplyLocked("E14")
		case strings.HasPrefix(pkt, "qRcmd,7265736574"): // monitor reset
			f.sendReplyLocked("OK")
			f.disconnected = true
			if f.onReset != nil {
				f.onReset()
			}
			return
		case pkt == "D":
			f.sendReplyLocked("OK")
			f.noAck = false
		default:
			f.sendReplyLocked("")
		}
	}
}

func TestUSBStubBridgeXMLInjectionAndReconnect(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	stub1 := newFakeMCUStub()
	stub2 := newFakeMCUStub()
	var active atomic.Pointer[fakeMCUStub]
	active.Store(stub1)

	stub1.onReset = func() {
		active.Store(stub2)
	}

	meta := &elfimg.TargetMetadata{
		Arch:  "arm",
		CPU:   "cortex-m7",
		Float: "hardfp",
		Memories: []elfimg.MemoryRegion{
			{Name: "FLASH", Origin: 0x08000000, Size: 0x20000, NonVolatile: true},
			{Name: "SRAM_AXI", Origin: 0x24000000, Size: 0x80000, NonVolatile: false},
		},
	}

	spawner := New(Config{
		Target:       meta,
		HaltOnAttach: true,
		OpenStream: func(_ context.Context) (Stream, error) {
			return active.Load(), nil
		},
	})

	srv, err := forward.Start(ctx, forward.Config{
		ListenAddr:          "127.0.0.1:0",
		Spawner:             spawner,
		RespawnOnDisconnect: true,
	})
	if err != nil {
		t.Fatalf("forward.Start: %v", err)
	}
	defer srv.Close()

	serveDone := make(chan error, 1)
	go func() {
		serveDone <- srv.Serve(ctx)
	}()

	// Before GDB sends its first packet, warmConn must NOT have sent 0x03 yet.
	if got := stub1.sawInterrupt.Load(); got != 0 {
		t.Fatalf("premature 0x03 interrupt on warmConn: got %d, want 0", got)
	}

	rawConn, err := net.DialTimeout("tcp", srv.ClientConnectAddr(), 6*time.Second)
	if err != nil {
		t.Fatalf("net.Dial: %v", err)
	}
	defer rawConn.Close()
	gdb := rsp.NewConn(rawConn)

	// 1. qSupported should trigger HaltOnAttach (0x03) and inject qXfer features + memory-map.
	if err := gdb.SendPacketString("qSupported:multiprocess+;swbreak+;hwbreak+"); err != nil {
		t.Fatalf("SendPacket qSupported: %v", err)
	}
	ev, err := gdb.ReadEvent()
	if err != nil {
		t.Fatalf("ReadEvent qSupported: %v", err)
	}
	rep := string(ev.Payload)
	if !strings.Contains(rep, "qXfer:features:read+") || !strings.Contains(rep, "qXfer:memory-map:read+") {
		t.Fatalf("qSupported reply missing host XML features: %q", rep)
	}
	if stub1.sawInterrupt.Load() == 0 {
		t.Fatalf("expected HaltOnAttach 0x03 interrupt to be delivered before qSupported")
	}

	// 2. QStartNoAckMode
	if err := gdb.SendPacketString("QStartNoAckMode"); err != nil {
		t.Fatalf("QStartNoAckMode: %v", err)
	}
	ev, err = gdb.ReadEvent()
	if err != nil || string(ev.Payload) != "OK" {
		t.Fatalf("QStartNoAckMode reply = (%q, %v)", ev.Payload, err)
	}
	gdb.SetNoAck(true)

	// 3. Host-synthesized target.xml & memory-map
	if err := gdb.SendPacketString("qXfer:features:read:target.xml:0,7ff"); err != nil {
		t.Fatalf("qXfer features: %v", err)
	}
	ev, err = gdb.ReadEvent()
	if err != nil || !strings.Contains(string(ev.Payload), "org.gnu.gdb.arm.m-profile-vfp") {
		t.Fatalf("target.xml = (%q, %v)", ev.Payload, err)
	}

	if err := gdb.SendPacketString("qXfer:memory-map:read::0,7ff"); err != nil {
		t.Fatalf("qXfer memory-map: %v", err)
	}
	ev, err = gdb.ReadEvent()
	if err != nil || !strings.Contains(string(ev.Payload), `type="flash" start="0x8000000"`) {
		t.Fatalf("memory-map = (%q, %v)", ev.Payload, err)
	}

	// 4. Fault-safe E14 pass-through
	if err := gdb.SendPacketString("mdead0000,4"); err != nil {
		t.Fatalf("SendPacket mdead0000: %v", err)
	}
	ev, err = gdb.ReadEvent()
	if err != nil || string(ev.Payload) != "E14" {
		t.Fatalf("mdead0000 reply = (%q, %v), want E14", ev.Payload, err)
	}

	// 5. Target reset -> USB disconnect -> automatic reconnect onto stub2 in NoAck mode!
	if err := gdb.SendPacketString("qRcmd,7265736574"); err != nil {
		t.Fatalf("monitor reset: %v", err)
	}
	ev, err = gdb.ReadEvent()
	if err != nil || string(ev.Payload) != "OK" {
		t.Fatalf("monitor reset reply = (%q, %v)", ev.Payload, err)
	}

	// Wait briefly for bridge to notice stub1 disconnect and reconnect to stub2.
	time.Sleep(80 * time.Millisecond)

	if err := gdb.SendPacketString("?"); err != nil {
		t.Fatalf("post-reset ?: %v", err)
	}
	ev, err = gdb.ReadEvent()
	if err != nil || !strings.HasPrefix(string(ev.Payload), "T05") {
		t.Fatalf("post-reset ? reply = (%q, %v), want T05...", ev.Payload, err)
	}
}

func TestUSBStubReconnectDiscardsInitialStopReply(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	stub := newFakeMCUStub()
	stub.noAck = true
	stub.emitStopOnInterrupt = true

	spawner := New(Config{
		Target:       &elfimg.TargetMetadata{Arch: "thumb2", CPU: "nrf52840", Float: "hardfp"},
		HaltOnAttach: true,
		OpenStream:   func(_ context.Context) (Stream, error) { return stub, nil },
	})
	srv, err := forward.Start(ctx, forward.Config{
		ListenAddr: "127.0.0.1:0",
		Spawner:    spawner,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	go func() { _ = srv.Serve(ctx) }()

	rawConn, err := net.DialTimeout("tcp", srv.ClientConnectAddr(), 6*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer rawConn.Close()
	gdb := rsp.NewConn(rawConn)

	if err := gdb.SendPacketString("qSupported:swbreak+;hwbreak+"); err != nil {
		t.Fatal(err)
	}
	ev, err := gdb.ReadEvent()
	if err != nil {
		t.Fatal(err)
	}
	if strings.HasPrefix(string(ev.Payload), "T02") || !strings.Contains(string(ev.Payload), "PacketSize=210") {
		t.Fatalf("expected clean qSupported reply without T02 desync, got %q", ev.Payload)
	}
}

func TestPromoteFlashSWBreakPacket(t *testing.T) {
	bp := &bridgeProcess{
		cfg: Config{
			Target: &elfimg.TargetMetadata{
				Memories: []elfimg.MemoryRegion{
					{Name: "FLASH", Origin: 0x10000000, Size: 0x400000, NonVolatile: true},
					{Name: "SRAM", Origin: 0x20000000, Size: 0x82000, NonVolatile: false},
				},
			},
		},
	}

	if got, ok := bp.promoteFlashSWBreakPacket("Z0,1000ac26,2"); !ok || got != "Z1,1000ac26,2" {
		t.Fatalf("promote Z0 in FLASH = (%q, %v), want (Z1,1000ac26,2, true)", got, ok)
	}
	if got, ok := bp.promoteFlashSWBreakPacket("z0,1000ac26,2"); !ok || got != "z1,1000ac26,2" {
		t.Fatalf("promote z0 in FLASH = (%q, %v), want (z1,1000ac26,2, true)", got, ok)
	}
	if got, ok := bp.promoteFlashSWBreakPacket("Z0,20001000,2"); ok {
		t.Fatalf("unexpected promotion for SRAM Z0: %q", got)
	}
}
