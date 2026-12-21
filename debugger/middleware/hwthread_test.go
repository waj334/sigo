package middleware

import (
	"context"
	"net"
	"testing"
	"time"

	"pkg.si-go.dev/sigo/debugger/rsp"
)

// scriptedUpstream connects h to a fake upstream that answers each packet
// with answer and records what it was sent.
func scriptedUpstream(t *testing.T, h *Handler, answer func(pkt string) string) (sent func() []string) {
	t.Helper()
	proxySide, upSide := net.Pipe()
	t.Cleanup(func() { _ = proxySide.Close(); _ = upSide.Close() })
	got := make(chan string, 64)
	go func() {
		up := rsp.NewConn(upSide)
		up.SetNoAck(true)
		for {
			ev, err := up.ReadEvent()
			if err != nil {
				return
			}
			got <- ev.String()
			_ = up.SendPacketString(answer(ev.String()))
		}
	}()
	h.upstream = rsp.NewConn(proxySide)
	h.upstream.SetNoAck(true)
	h.upCh = make(chan rxEvent, 8)
	go func() {
		for {
			ev, err := h.upstream.ReadEvent()
			h.upCh <- rxEvent{ev: ev, err: err}
			if err != nil {
				return
			}
		}
	}()
	return func() []string {
		var out []string
		for len(got) > 0 {
			out = append(out, <-got)
		}
		return out
	}
}

// TestHardwareThreadsRediscovered checks that a stop naming a thread the
// upstream did not list when first asked (OpenOCD lists only the ESP32-S3
// cores it has examined, and the second can join after attach) learns the
// thread ids again, and that a known thread does not.
func TestHardwareThreadsRediscovered(t *testing.T) {
	h := NewHandler(nil)
	lists := []string{"m0000000000000001", "m0000000000000001,0000000000000002"}
	asked := 0
	sent := scriptedUpstream(t, h, func(pkt string) string {
		switch pkt {
		case "qfThreadInfo":
			list := lists[min(asked, len(lists)-1)]
			asked++
			return list
		case "qsThreadInfo":
			return "l"
		}
		return ""
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	h.ensureHardwareThreads(ctx, "")
	if len(h.hwTIDs) != 1 {
		t.Fatalf("first discovery: hwTIDs = %q, want one", h.hwTIDs)
	}
	h.ensureHardwareThreads(ctx, "T05thread:1;")
	if n := len(sent()); n != 2 {
		t.Errorf("a known stop thread sent %d more packets, want only the first discovery's 2", n)
	}
	h.ensureHardwareThreads(ctx, "T05thread:2;")
	if len(h.hwTIDs) != 2 || h.stoppedCoreOf("T05thread:2;") != 1 {
		t.Errorf("after a stop on thread 2: hwTIDs = %q, want both cores", h.hwTIDs)
	}
}

// TestStepNamesTheOnlyCore checks that a step of the live goroutine names
// its core even when the upstream lists a single thread: OpenOCD steps a
// bare s on its current thread, which after attach can be none, and the PC
// then does not move.
func TestStepNamesTheOnlyCore(t *testing.T) {
	h := NewHandler(nil)
	h.hwTIDs = []string{"0000000000000001"}
	g := &GoroutineInfo{TID: 1, IsLive: true, LiveCore: 0}
	h.byTID = map[int]*GoroutineInfo{1: g}
	h.goroutines = []*GoroutineInfo{g}
	for pkt, want := range map[string]string{
		"vCont;s:1":   "vCont;s:0000000000000001",
		"vCont;s:1;c": "vCont;s:0000000000000001;c",
		"vCont;c":     "vCont;c",
	} {
		if got := h.translateVCont(pkt); got != want {
			t.Errorf("translateVCont(%q) = %q, want %q", pkt, got, want)
		}
	}
}
