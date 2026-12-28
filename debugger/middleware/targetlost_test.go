package middleware

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"net"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/rsp"
)

// TestTargetLostOnAllFFRegisters checks that when an upstream server (like
// J-Link after "Target connection lost") fails memory reads and returns all
// 0xFFFFFFFF core registers on a stop reply, ServeSession invokes OnTargetLost
// and exits with ErrTargetLost instead of fabricating a stuck boot stop.
func TestTargetLostOnAllFFRegisters(t *testing.T) {
	clientPipe, proxyClientSide := net.Pipe()
	proxyUpSide, upPipe := net.Pipe()
	defer clientPipe.Close()
	defer upPipe.Close()

	allFF := strings.Repeat("ff", 68)
	go func() {
		up := rsp.NewConn(upPipe)
		up.SetNoAck(true)
		for {
			ev, err := up.ReadEvent()
			if err != nil {
				return
			}
			if ev.Kind != rsp.EventPacket {
				continue
			}
			pkt := string(ev.Payload)
			switch {
			case pkt == "vCont;c" || pkt == "c":
				_ = up.SendPacketString("S05")
			case pkt == "qfThreadInfo":
				_ = up.SendPacketString("l")
			case strings.HasPrefix(pkt, "m"):
				_ = up.SendPacketString("E01")
			case pkt == "g":
				_ = up.SendPacketString(allFF)
			default:
				_ = up.SendPacketString("OK")
			}
		}
	}()

	syms := &Symbols{
		PtrSize:          4,
		ByteOrder:        binary.LittleEndian,
		CurrentGoroutine: 0x24003774,
		HeadGoroutine:    0x240039e4,
		Goroutine:        DefaultGoroutineLayout(4),
	}
	h := NewHandler(syms)
	var lostReason atomic.Value
	h.OnTargetLost = func(reason string) { lostReason.Store(reason) }

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	proxyClient := rsp.NewConn(proxyClientSide)
	proxyUp := rsp.NewConn(proxyUpSide)
	proxyClient.SetNoAck(true)
	proxyUp.SetNoAck(true)
	done := make(chan error, 1)
	go func() {
		done <- h.ServeSession(ctx, proxyClient, proxyUp)
	}()

	gdb := rsp.NewConn(clientPipe)
	gdb.SetNoAck(true)
	if err := gdb.SendPacketString("vCont;c"); err != nil {
		t.Fatal(err)
	}

	select {
	case err := <-done:
		if !errors.Is(err, ErrTargetLost) {
			t.Fatalf("ServeSession returned %v, want ErrTargetLost", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for ServeSession to exit on target loss")
	}
	if reason, _ := lostReason.Load().(string); reason == "" {
		t.Error("OnTargetLost was not called")
	}
}

// TestTargetLostOnReadAllRegsAllFF checks that reading all-0xFF registers
// directly via 'g' (even without goroutine symbols) reports ErrTargetLost.
func TestTargetLostOnReadAllRegsAllFF(t *testing.T) {
	clientPipe, proxyClientSide := net.Pipe()
	proxyUpSide, upPipe := net.Pipe()
	defer clientPipe.Close()
	defer upPipe.Close()

	allFF := strings.Repeat("ff", 68)
	go func() {
		up := rsp.NewConn(upPipe)
		up.SetNoAck(true)
		for {
			ev, err := up.ReadEvent()
			if err != nil {
				return
			}
			if ev.Kind == rsp.EventPacket && string(ev.Payload) == "g" {
				_ = up.SendPacketString(allFF)
			}
		}
	}()

	h := NewHandler(nil)
	var lost atomic.Bool
	h.OnTargetLost = func(string) { lost.Store(true) }

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	proxyClient := rsp.NewConn(proxyClientSide)
	proxyUp := rsp.NewConn(proxyUpSide)
	proxyClient.SetNoAck(true)
	proxyUp.SetNoAck(true)
	done := make(chan error, 1)
	go func() {
		done <- h.ServeSession(ctx, proxyClient, proxyUp)
	}()

	gdb := rsp.NewConn(clientPipe)
	gdb.SetNoAck(true)
	if err := gdb.SendPacketString("g"); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		if !errors.Is(err, ErrTargetLost) {
			t.Fatalf("ServeSession returned %v, want ErrTargetLost", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for ServeSession to exit on all-0xFF g packet")
	}
	if !lost.Load() {
		t.Error("OnTargetLost was not called")
	}
}

// TestRetryHaltOnDeadbeefRegisters checks that when J-Link answers Ctrl-C with
// a stop reply while the CPU is still running (all registers 0xDEADBEEF), the
// middleware retries 'monitor halt' until real registers are returned.
func TestRetryHaltOnDeadbeefRegisters(t *testing.T) {
	oldDelay := haltRetryDelay
	haltRetryDelay = time.Millisecond
	t.Cleanup(func() { haltRetryDelay = oldDelay })

	clientPipe, proxyClientSide := net.Pipe()
	proxyUpSide, upPipe := net.Pipe()
	defer clientPipe.Close()
	defer upPipe.Close()

	allDeadbeef := strings.Repeat("efbeadde", 17)
	validRegs := strings.Repeat("00000000", 13) + "00800024" + "01100408" + "10100408" + "00000001"
	haltPkt := "qRcmd," + hex.EncodeToString([]byte("halt"))
	var haltRetries atomic.Int32

	go func() {
		up := rsp.NewConn(upPipe)
		up.SetNoAck(true)
		for {
			ev, err := up.ReadEvent()
			if err != nil {
				return
			}
			if ev.Kind == rsp.EventInterrupt {
				_ = up.SendPacketString("S05")
				continue
			}
			pkt := string(ev.Payload)
			switch {
			case pkt == "vCont;c" || pkt == "c":
				// Wait for interrupt.
			case pkt == "qfThreadInfo":
				_ = up.SendPacketString("l")
			case pkt == haltPkt:
				haltRetries.Add(1)
				_ = up.SendPacketString("OK")
			case pkt == "g":
				if haltRetries.Load() >= 2 {
					_ = up.SendPacketString(validRegs)
				} else {
					_ = up.SendPacketString(allDeadbeef)
				}
			default:
				_ = up.SendPacketString("OK")
			}
		}
	}()

	h := NewHandler(nil)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	proxyClient := rsp.NewConn(proxyClientSide)
	proxyUp := rsp.NewConn(proxyUpSide)
	proxyClient.SetNoAck(true)
	proxyUp.SetNoAck(true)
	go func() {
		_ = h.ServeSession(ctx, proxyClient, proxyUp)
	}()

	gdb := rsp.NewConn(clientPipe)
	gdb.SetNoAck(true)
	if err := gdb.SendPacketString("vCont;c"); err != nil {
		t.Fatal(err)
	}
	if err := gdb.SendInterrupt(); err != nil {
		t.Fatal(err)
	}
	ev, err := gdb.ReadEvent()
	if err != nil {
		t.Fatalf("reading stop reply: %v", err)
	}
	if ev.Kind != rsp.EventPacket || !strings.HasPrefix(string(ev.Payload), "T05thread:") {
		t.Fatalf("stop reply = %v, want T05thread:...", ev)
	}
	if got := haltRetries.Load(); got != 2 {
		t.Errorf("monitor halt retries = %d, want 2", got)
	}
	if err := gdb.SendPacketString("g"); err != nil {
		t.Fatal(err)
	}
	ev, err = gdb.ReadEvent()
	if err != nil {
		t.Fatalf("reading g reply: %v", err)
	}
	if string(ev.Payload) != validRegs {
		t.Errorf("g reply = %q, want valid halted registers", string(ev.Payload))
	}
}
