package middleware

import (
	"context"
	"encoding/hex"
	"net"
	"strings"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/rsp"
	"pkg.si-go.dev/sigo/programmer/elfimg"
)

// TestResumeOnDetach checks that with ResumeOnDetach, GDB's detach reaches
// the upstream as 'monitor resume' and then the detach (upstream OpenOCD
// answers a detach without resuming), and without it, as the detach alone.
func TestResumeOnDetach(t *testing.T) {
	for _, resume := range []bool{true, false} {
		clientPipe, proxyClientSide := net.Pipe()
		proxyUpSide, upPipe := net.Pipe()
		got := make(chan string, 8)
		go func() {
			up := rsp.NewConn(upPipe)
			up.SetNoAck(true)
			for {
				ev, err := up.ReadEvent()
				if err != nil {
					return
				}
				got <- ev.String()
				_ = up.SendPacketString("OK")
			}
		}()
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		h := NewHandler(nil)
		h.ResumeOnDetach = resume
		go func() { _ = h.ServeSession(ctx, rsp.NewConn(proxyClientSide), rsp.NewConn(proxyUpSide)) }()

		gdb := rsp.NewConn(clientPipe)
		if err := gdb.SendPacketString("D"); err != nil {
			t.Fatal(err)
		}
		if ev, err := gdb.ReadEvent(); err != nil || ev.String() != "OK" {
			t.Fatalf("resume=%v: D answered %v, %v", resume, ev, err)
		}
		var packets []string
		for len(got) > 0 {
			packets = append(packets, <-got)
		}
		want := []string{"D"}
		if resume {
			want = []string{"qRcmd," + hex.EncodeToString([]byte("resume")), "D"}
		}
		if strings.Join(packets, " ") != strings.Join(want, " ") {
			t.Errorf("resume=%v: upstream got %q, want %q", resume, packets, want)
		}
		cancel()
		_ = clientPipe.Close()
		_ = upPipe.Close()
	}
}

// TestCoreCountFromTargetRecord checks that without a runtime._numCores
// symbol (folded away by the optimizer), the core count comes from the
// ELF's target record, capped by the runtime.cpus slots.
func TestCoreCountFromTargetRecord(t *testing.T) {
	syms := &Symbols{PtrSize: 4, CPUSlot: DefaultCPUSlotLayout(4), TargetMeta: &elfimg.TargetMetadata{NumCores: 2}}
	syms.CPUsByteSize = uint64(4 * syms.CPUSlot.SlotSize)
	h := NewHandler(syms)
	if n := h.coreCount(context.Background()); n != 2 {
		t.Errorf("core count = %d, want 2", n)
	}
	syms.CPUsByteSize = uint64(syms.CPUSlot.SlotSize)
	if n := h.coreCount(context.Background()); n != 1 {
		t.Errorf("one cpus slot: core count = %d, want 1", n)
	}
	syms.CPUsByteSize, syms.TargetMeta = 0, nil
	if n := h.coreCount(context.Background()); n != 1 {
		t.Errorf("no record: core count = %d, want 1", n)
	}
}

// TestHWCoreOf checks that OpenOCD's zero-padded hwthread ids match the
// short ones of its stop replies.
func TestHWCoreOf(t *testing.T) {
	h := NewHandler(nil)
	h.hwTIDs = []string{"0000000000000001", "0000000000000002"}
	for tid, want := range map[string]int{"2": 1, "1": 0, "0000000000000002": 1, "3": -1, "zz": -1} {
		if got := h.hwCoreOf(tid); got != want {
			t.Errorf("hwCoreOf(%q) = %d, want %d", tid, got, want)
		}
	}
	if got := h.stoppedCoreOf("T05thread:2;"); got != 1 {
		t.Errorf("stoppedCoreOf(T05thread:2;) = %d, want 1", got)
	}
}
