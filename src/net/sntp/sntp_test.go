package sntp

import (
	"encoding/binary"
	"errors"
	"net"
	"os"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func unixNanoToNTP(unixNano int64) (sec, frac uint32) {
	unixSec := unixSecFloor(unixNano)
	remNano := unixNano - unixSec*nanosPerSecond
	ntpSec := uint64(unixSec + ntpEpochOffset)
	sec = uint32(ntpSec)
	frac = uint32((uint64(remNano) << 32) / uint64(nanosPerSecond))
	return sec, frac
}

func buildServerPacket(nonce [8]byte, t2Nano, t3Nano int64, stratum, leap, version uint8) []byte {
	pkt := make([]byte, packetLen)
	pkt[0] = (leap << 6) | (version << 3) | modeServer
	pkt[1] = stratum
	pkt[3] = 0xec // precision = -20
	copy(pkt[24:32], nonce[:])
	if t2Nano != 0 {
		s, f := unixNanoToNTP(t2Nano)
		binary.BigEndian.PutUint32(pkt[32:36], s)
		binary.BigEndian.PutUint32(pkt[36:40], f)
	}
	if t3Nano != 0 {
		s, f := unixNanoToNTP(t3Nano)
		binary.BigEndian.PutUint32(pkt[40:44], s)
		binary.BigEndian.PutUint32(pkt[44:48], f)
	}
	return pkt
}

func TestEncodeRequest(t *testing.T) {
	nonce := [8]byte{1, 2, 3, 4, 5, 6, 7, 8}
	pkt := encodeRequest(nonce)
	if len(pkt) != 48 {
		t.Fatalf("len(pkt) = %d, want 48", len(pkt))
	}
	if pkt[0] != 0x23 {
		t.Fatalf("pkt[0] = 0x%02x, want 0x23 (LI=0, VN=4, Mode=3)", pkt[0])
	}
	for i := 1; i < 40; i++ {
		if pkt[i] != 0 {
			t.Fatalf("pkt[%d] = %d, want 0", i, pkt[i])
		}
	}
	for i := 0; i < 8; i++ {
		if pkt[40+i] != nonce[i] {
			t.Fatalf("pkt[%d] = %d, want %d", 40+i, pkt[40+i], nonce[i])
		}
	}
}

func TestNTPToUnixNanoErasAndFraction(t *testing.T) {
	tests := []struct {
		name     string
		sec      uint32
		frac     uint32
		wantSec  int64
		wantFrac int64
	}{
		{
			name:     "unix epoch 1970",
			sec:      uint32(ntpEpochOffset),
			frac:     0,
			wantSec:  0,
			wantFrac: 0,
		},
		{
			name:     "era 0 year 2026 + 0.5s",
			sec:      uint32(1795910400 + ntpEpochOffset),
			frac:     0x80000000,
			wantSec:  1795910400,
			wantFrac: 500_000_000,
		},
		{
			name:     "era 0 final second before rollover",
			sec:      0xffffffff,
			frac:     0x40000000,
			wantSec:  2085978495,
			wantFrac: 250_000_000,
		},
		{
			name:     "era 1 rollover instant 2036-02-07T06:28:16Z",
			sec:      0x00000000,
			frac:     0,
			wantSec:  2085978496,
			wantFrac: 0,
		},
		{
			name:     "era 1 year 2037 + max frac",
			sec:      uint32(2114380800 - ntpEra1Offset),
			frac:     0xffffffff,
			wantSec:  2114380800,
			wantFrac: 999_999_999,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := ntpToUnixNano(tc.sec, tc.frac)
			want := tc.wantSec*nanosPerSecond + tc.wantFrac
			if got != want {
				t.Fatalf("ntpToUnixNano(0x%x, 0x%x) = %d, want %d", tc.sec, tc.frac, got, want)
			}
		})
	}
}

func TestParseResponseRTTAndMidpoint(t *testing.T) {
	nonce := [8]byte{0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe}
	t1 := time.Now()
	t4 := t1.Add(100 * time.Millisecond)

	// Server received at T2, processed for 20ms, transmitted at T3.
	// Expected RTT = 100ms - 20ms = 80ms; wall at T4 = T3 + 40ms.
	baseSec := int64(1795910400)
	t2Nano := baseSec*nanosPerSecond + int64(100*time.Millisecond)
	t3Nano := t2Nano + int64(20*time.Millisecond)

	pkt := buildServerPacket(nonce, t2Nano, t3Nano, 2, 0, 4)
	resp, err := parseResponse(pkt, nonce, t1, t4)
	if err != nil {
		t.Fatalf("parseResponse error: %v", err)
	}

	if resp.Stratum != 2 || resp.Leap != 0 || resp.Precision != -20 {
		t.Fatalf("unexpected header fields: %+v", resp)
	}
	if resp.RTT < 79*time.Millisecond || resp.RTT > 81*time.Millisecond {
		t.Fatalf("RTT = %v, want ~80ms", resp.RTT)
	}
	wantWall := t3Nano + int64(40*time.Millisecond)
	diff := resp.UnixNano - wantWall
	if diff < -int64(time.Microsecond) || diff > int64(time.Microsecond) {
		t.Fatalf("UnixNano = %d, want ~%d (diff=%d)", resp.UnixNano, wantWall, diff)
	}
	if resp.UnixSec != baseSec {
		t.Fatalf("UnixSec = %d, want %d", resp.UnixSec, baseSec)
	}
}

func TestParseResponseValidationErrors(t *testing.T) {
	nonce := [8]byte{1, 2, 3, 4, 5, 6, 7, 8}
	t1 := time.Now()
	t4 := t1.Add(10 * time.Millisecond)
	nowNano := int64(1795910400) * nanosPerSecond

	t.Run("short packet", func(t *testing.T) {
		_, err := parseResponse(make([]byte, 47), nonce, t1, t4)
		if !errors.Is(err, ErrInvalidResponse) {
			t.Fatalf("err = %v, want ErrInvalidResponse", err)
		}
	})

	t.Run("bad version", func(t *testing.T) {
		pkt := buildServerPacket(nonce, nowNano, nowNano, 2, 0, 2)
		_, err := parseResponse(pkt, nonce, t1, t4)
		if !errors.Is(err, ErrInvalidResponse) {
			t.Fatalf("err = %v, want ErrInvalidResponse", err)
		}
	})

	t.Run("v3 accepted", func(t *testing.T) {
		pkt := buildServerPacket(nonce, nowNano, nowNano, 2, 0, 3)
		if _, err := parseResponse(pkt, nonce, t1, t4); err != nil {
			t.Fatalf("v3 rejected: %v", err)
		}
	})

	t.Run("bad mode", func(t *testing.T) {
		pkt := buildServerPacket(nonce, nowNano, nowNano, 2, 0, 4)
		pkt[0] = (4 << 3) | modeClient
		_, err := parseResponse(pkt, nonce, t1, t4)
		if !errors.Is(err, ErrInvalidResponse) {
			t.Fatalf("err = %v, want ErrInvalidResponse", err)
		}
	})

	t.Run("originate mismatch", func(t *testing.T) {
		pkt := buildServerPacket(nonce, nowNano, nowNano, 2, 0, 4)
		pkt[24] ^= 0xff
		_, err := parseResponse(pkt, nonce, t1, t4)
		if !errors.Is(err, ErrOriginateMismatch) {
			t.Fatalf("err = %v, want ErrOriginateMismatch", err)
		}
	})

	t.Run("kiss of death", func(t *testing.T) {
		pkt := buildServerPacket(nonce, nowNano, nowNano, 0, 3, 4)
		copy(pkt[12:16], "RATE")
		_, err := parseResponse(pkt, nonce, t1, t4)
		if !errors.Is(err, ErrKissOfDeath) {
			t.Fatalf("err = %v, want ErrKissOfDeath", err)
		}
		var kod *KissOfDeathError
		if !errors.As(err, &kod) || kod.Code != "RATE" {
			t.Fatalf("kod = %+v, want Code=RATE", kod)
		}
	})

	t.Run("server unsynchronized", func(t *testing.T) {
		pkt := buildServerPacket(nonce, nowNano, nowNano, 2, 3, 4)
		_, err := parseResponse(pkt, nonce, t1, t4)
		if !errors.Is(err, ErrServerUnsynchronized) {
			t.Fatalf("err = %v, want ErrServerUnsynchronized", err)
		}
	})

	t.Run("stratum 16", func(t *testing.T) {
		pkt := buildServerPacket(nonce, nowNano, nowNano, 16, 0, 4)
		_, err := parseResponse(pkt, nonce, t1, t4)
		if !errors.Is(err, ErrInvalidResponse) {
			t.Fatalf("err = %v, want ErrInvalidResponse", err)
		}
	})

	t.Run("zero transmit timestamp", func(t *testing.T) {
		pkt := buildServerPacket(nonce, nowNano, 0, 2, 0, 4)
		_, err := parseResponse(pkt, nonce, t1, t4)
		if !errors.Is(err, ErrInvalidResponse) {
			t.Fatalf("err = %v, want ErrInvalidResponse", err)
		}
	})
}

func TestNormalizeServerAddr(t *testing.T) {
	cases := map[string]string{
		"":                         "",
		"time.cloudflare.com":      "time.cloudflare.com:123",
		"time.cloudflare.com:123":  "time.cloudflare.com:123",
		"162.159.200.1":            "162.159.200.1:123",
		"162.159.200.1:1234":       "162.159.200.1:1234",
		"[::1]":                    "[::1]:123",
		"[::1]:5123":               "[::1]:5123",
		"::1":                      "[::1]:123",
	}
	for in, want := range cases {
		if got := normalizeServerAddr(in); got != want {
			t.Errorf("normalizeServerAddr(%q) = %q, want %q", in, got, want)
		}
	}
}

type mockServerHandler func(pc net.PacketConn, req []byte, from net.Addr, count int32)

func startMockUDPServer(t *testing.T, handler mockServerHandler) (addr string, hits *atomic.Int32, closeFn func()) {
	t.Helper()
	pc, err := net.ListenPacket("udp4", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("ListenPacket: %v", err)
	}
	hits = &atomic.Int32{}
	done := make(chan struct{})
	go func() {
		defer close(done)
		buf := make([]byte, 128)
		for {
			n, from, err := pc.ReadFrom(buf)
			if err != nil {
				return
			}
			c := hits.Add(1)
			pkt := make([]byte, n)
			copy(pkt, buf[:n])
			handler(pc, pkt, from, c)
		}
	}()
	return pc.LocalAddr().String(), hits, func() {
		pc.Close()
		<-done
	}
}

func TestQueryUDPAndRetries(t *testing.T) {
	wantSec := int64(1795910455)
	wantNano := wantSec * nanosPerSecond

	t.Run("success and ignores spoofed packet", func(t *testing.T) {
		addr, _, stop := startMockUDPServer(t, func(pc net.PacketConn, req []byte, from net.Addr, _ int32) {
			var nonce [8]byte
			copy(nonce[:], req[40:48])
			// First send a packet with a mismatched originate timestamp.
			badNonce := nonce
			badNonce[0] ^= 0xaa
			_, _ = pc.WriteTo(buildServerPacket(badNonce, wantNano, wantNano, 1, 0, 4), from)
			// Then send the genuine reply.
			_, _ = pc.WriteTo(buildServerPacket(nonce, wantNano, wantNano, 1, 0, 4), from)
		})
		defer stop()

		resp, err := QueryWithConfig(addr, Config{Timeout: time.Second, Retries: -1})
		if err != nil {
			t.Fatalf("QueryWithConfig error: %v", err)
		}
		if resp.UnixSec != wantSec {
			t.Fatalf("UnixSec = %d, want %d", resp.UnixSec, wantSec)
		}
		if resp.Server != addr {
			t.Fatalf("Server = %q, want %q", resp.Server, addr)
		}
	})

	t.Run("retry succeeds after packet drop", func(t *testing.T) {
		addr, hits, stop := startMockUDPServer(t, func(pc net.PacketConn, req []byte, from net.Addr, count int32) {
			if count == 1 {
				return // drop first request
			}
			var nonce [8]byte
			copy(nonce[:], req[40:48])
			_, _ = pc.WriteTo(buildServerPacket(nonce, wantNano, wantNano, 2, 0, 4), from)
		})
		defer stop()

		resp, err := QueryWithConfig(addr, Config{Timeout: 100 * time.Millisecond, Retries: 2})
		if err != nil {
			t.Fatalf("QueryWithConfig error: %v", err)
		}
		if resp.UnixSec != wantSec {
			t.Fatalf("UnixSec = %d, want %d", resp.UnixSec, wantSec)
		}
		if hits.Load() != 2 {
			t.Fatalf("hits = %d, want 2", hits.Load())
		}
	})

	t.Run("timeout returns deadline exceeded", func(t *testing.T) {
		addr, hits, stop := startMockUDPServer(t, func(pc net.PacketConn, req []byte, from net.Addr, _ int32) {
			// silent blackhole
		})
		defer stop()

		_, err := QueryWithConfig(addr, Config{Timeout: 60 * time.Millisecond, Retries: 1})
		if !errors.Is(err, os.ErrDeadlineExceeded) {
			t.Fatalf("err = %v, want os.ErrDeadlineExceeded", err)
		}
		if hits.Load() != 2 {
			t.Fatalf("hits = %d, want 2", hits.Load())
		}
	})

	t.Run("kiss of death does not retry", func(t *testing.T) {
		addr, hits, stop := startMockUDPServer(t, func(pc net.PacketConn, req []byte, from net.Addr, _ int32) {
			var nonce [8]byte
			copy(nonce[:], req[40:48])
			pkt := buildServerPacket(nonce, wantNano, wantNano, 0, 3, 4)
			copy(pkt[12:16], "DENY")
			_, _ = pc.WriteTo(pkt, from)
		})
		defer stop()

		_, err := QueryWithConfig(addr, Config{Timeout: 200 * time.Millisecond, Retries: 3})
		if !errors.Is(err, ErrKissOfDeath) {
			t.Fatalf("err = %v, want ErrKissOfDeath", err)
		}
		if hits.Load() != 1 {
			t.Fatalf("hits = %d, want 1 (must not retry after KoD)", hits.Load())
		}
	})
}

func TestClockFailoverAndExtrapolation(t *testing.T) {
	baseSec := int64(1795910500)
	baseNano := baseSec * nanosPerSecond

	badAddr, badHits, stopBad := startMockUDPServer(t, func(pc net.PacketConn, req []byte, from net.Addr, _ int32) {
		var nonce [8]byte
		copy(nonce[:], req[40:48])
		pkt := buildServerPacket(nonce, baseNano, baseNano, 0, 3, 4)
		copy(pkt[12:16], "RATE")
		_, _ = pc.WriteTo(pkt, from)
	})
	defer stopBad()

	goodAddr, goodHits, stopGood := startMockUDPServer(t, func(pc net.PacketConn, req []byte, from net.Addr, _ int32) {
		var nonce [8]byte
		copy(nonce[:], req[40:48])
		_, _ = pc.WriteTo(buildServerPacket(nonce, baseNano, baseNano, 1, 0, 4), from)
	})
	defer stopGood()

	clk := NewClock(Config{
		Servers: []string{badAddr, goodAddr},
		Timeout: 100 * time.Millisecond,
		Retries: -1,
	})

	if clk.Synced() || clk.NowUnix() != 0 || clk.NowUnixNano() != 0 {
		t.Fatalf("unsynced clock should report Synced=false and 0 time")
	}

	resp, err := clk.Sync()
	if err != nil {
		t.Fatalf("Sync failed: %v", err)
	}
	if resp.Server != goodAddr {
		t.Fatalf("Server = %q, want %q", resp.Server, goodAddr)
	}
	if !clk.Synced() {
		t.Fatalf("expected Synced=true")
	}

	t0 := clk.NowUnixNano()
	time.Sleep(30 * time.Millisecond)
	t1 := clk.NowUnixNano()
	if delta := t1 - t0; delta < int64(20*time.Millisecond) {
		t.Fatalf("clock did not advance monotonically: delta=%v", time.Duration(delta))
	}

	// Second Sync should prefer goodAddr directly without hitting badAddr again.
	if _, err := clk.Sync(); err != nil {
		t.Fatalf("second Sync failed: %v", err)
	}
	if badHits.Load() != 1 || goodHits.Load() != 2 {
		t.Fatalf("badHits=%d goodHits=%d, want 1 and 2", badHits.Load(), goodHits.Load())
	}

	st := clk.Status()
	if !st.Synced || st.SyncCount != 2 || st.Server != goodAddr || st.Stratum != 1 || st.UnixSec < baseSec {
		t.Fatalf("unexpected Status: %+v", st)
	}
}

func TestClockBackgroundStartStopAndConcurrency(t *testing.T) {
	baseNano := int64(1795910600) * nanosPerSecond
	addr, _, stopSrv := startMockUDPServer(t, func(pc net.PacketConn, req []byte, from net.Addr, _ int32) {
		var nonce [8]byte
		copy(nonce[:], req[40:48])
		_, _ = pc.WriteTo(buildServerPacket(nonce, baseNano, baseNano, 2, 0, 4), from)
	})
	defer stopSrv()

	var syncEvents atomic.Int32
	syncedCh := make(chan struct{}, 8)

	clk := NewClock(Config{
		Servers:      []string{addr},
		Timeout:      200 * time.Millisecond,
		Retries:      -1,
		PollInterval: 25 * time.Millisecond,
		OnSync: func(r Response) {
			syncEvents.Add(1)
			select {
			case syncedCh <- struct{}{}:
			default:
			}
		},
	})
	clk.minPoll = 10 * time.Millisecond

	clk.Start()
	clk.Start() // idempotent

	// Wait for at least two periodic syncs.
	for i := 0; i < 2; i++ {
		select {
		case <-syncedCh:
		case <-time.After(time.Second):
			t.Fatalf("timed out waiting for background sync #%d", i+1)
		}
	}

	// Concurrent readers while background loop is running.
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				_ = clk.NowUnix()
				_ = clk.NowUnixNano()
				_ = clk.Status()
			}
		}()
	}
	wg.Wait()

	clk.Stop()
	clk.Stop() // idempotent

	if syncEvents.Load() < 2 {
		t.Fatalf("syncEvents = %d, want >= 2", syncEvents.Load())
	}
}

func TestClockBackgroundErrorBackoffAndRecovery(t *testing.T) {
	baseNano := int64(1795910700) * nanosPerSecond
	var allowReply atomic.Bool

	addr, _, stopSrv := startMockUDPServer(t, func(pc net.PacketConn, req []byte, from net.Addr, _ int32) {
		if !allowReply.Load() {
			return
		}
		var nonce [8]byte
		copy(nonce[:], req[40:48])
		_, _ = pc.WriteTo(buildServerPacket(nonce, baseNano, baseNano, 2, 0, 4), from)
	})
	defer stopSrv()

	errCh := make(chan error, 8)
	syncCh := make(chan Response, 4)

	clk := NewClock(Config{
		Servers:       []string{addr},
		Timeout:       30 * time.Millisecond,
		Retries:       -1,
		RetryInterval: 20 * time.Millisecond,
		PollInterval:  time.Second,
		OnError: func(err error) {
			select {
			case errCh <- err:
			default:
			}
		},
		OnSync: func(r Response) {
			select {
			case syncCh <- r:
			default:
			}
		},
	})
	clk.minPoll = 10 * time.Millisecond

	clk.Start()
	defer clk.Stop()

	// Expect an initial failure notification.
	select {
	case err := <-errCh:
		if !errors.Is(err, os.ErrDeadlineExceeded) {
			t.Fatalf("first OnError = %v, want os.ErrDeadlineExceeded", err)
		}
	case <-time.After(time.Second):
		t.Fatalf("timed out waiting for OnError")
	}

	// Enable server responses and verify background loop recovers automatically.
	allowReply.Store(true)
	select {
	case resp := <-syncCh:
		if resp.UnixSec != 1795910700 {
			t.Fatalf("recovered UnixSec = %d, want 1795910700", resp.UnixSec)
		}
	case <-time.After(time.Second):
		t.Fatalf("timed out waiting for recovery sync")
	}

	if !clk.Synced() || clk.Status().LastError != nil {
		t.Fatalf("expected clean synced status after recovery: %+v", clk.Status())
	}
}

func TestResponseExtrapolationAndManualUpdate(t *testing.T) {
	baseSec := int64(1795910800)
	resp := Response{
		UnixSec:   baseSec,
		UnixNano:  baseSec*nanosPerSecond + int64(250*time.Millisecond),
		Monotonic: time.Now().Add(-time.Second),
		RTT:       12 * time.Millisecond,
		Stratum:   1,
		Server:    "127.0.0.1:123",
	}

	if got := resp.NowUnix(); got < baseSec+1 {
		t.Fatalf("resp.NowUnix() = %d, want >= %d", got, baseSec+1)
	}

	clk := NewClock(Config{})
	clk.Update(resp)
	if !clk.Synced() {
		t.Fatalf("expected Synced() == true after Update")
	}
	if got := clk.NowUnix(); got < baseSec+1 {
		t.Fatalf("clk.NowUnix() = %d, want >= %d", got, baseSec+1)
	}
}
