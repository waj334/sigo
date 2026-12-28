//sigo:safe
package main

import (
	"mem"
	"safe/bytes"
	"safe/collections"
	"safe/errors"
	"safe/sync"
	"testing"
)

func TestRAIIAutoDrop(t *testing.T) {
	var bus BusController

	// Early error path must still auto-drop BusSession and clear bus.Active.
	_, err := readSensorSample(mem.BorrowMut(&bus), 1, 20000, 0)
	if !err.Is(errors.ErrInvalidArg) {
		t.Fatalf("expected ErrInvalidArg, got %s", err.Error())
	}
	if bus.Active {
		t.Fatalf("bus still active after early-return auto-drop")
	}

	// Normal path must also auto-drop BusSession.
	s, err := readSensorSample(mem.BorrowMut(&bus), 2, 24500, 95)
	if err.Failed() {
		t.Fatalf("unexpected error: %s", err.Error())
	}
	if bus.Active || bus.TxOps != 2 || s.Seq != 2 || s.TempMilli != 24500 {
		t.Fatalf("unexpected bus/sample state: active=%v ops=%d sample=%+v", bus.Active, bus.TxOps, s)
	}
}

func TestMutexGuardAutoUnlock(t *testing.T) {
	mu := sync.NewMutex(SensorStats{})

	// recordSample locks mu without calling Unlock(); AutoDropPass unlocks on return.
	recordSample(mem.BorrowMut(&mu), Sample{Seq: 1, TempMilli: 22000, Quality: 80})
	recordSample(mem.BorrowMut(&mu), Sample{Seq: 2, TempMilli: 26000, Quality: 90})

	// TryLock must succeed because recordSample's MutexGuard auto-unlocked.
	g, ok := mu.TryLock()
	if !ok {
		t.Fatalf("mutex still locked after recordSample returned")
	}
	ref := g.Ref()
	if ref.Ptr().Count != 2 || ref.Ptr().AverageMilli() != 24000 || ref.Ptr().BestQual != 90 {
		t.Fatalf("unexpected stats: count=%d avg=%d best=%d",
			ref.Ptr().Count, ref.Ptr().AverageMilli(), ref.Ptr().BestQual)
	}
}

func TestTelemetryRoundTripAndCRC(t *testing.T) {
	var buf [32]byte
	want := Sample{Seq: 7, TempMilli: 23750, Quality: 98}

	n, err := encodeTelemetryFrame(mem.BorrowSliceMut(buf[:]), want, 23500)
	if err.Failed() || n != telemetryFrameLen {
		t.Fatalf("encode failed: n=%d err=%s", n, err.Error())
	}

	got, avgDeci, err := decodeTelemetryFrame(mem.BorrowSlice(buf[:n]))
	if err.Failed() {
		t.Fatalf("decode failed: %s", err.Error())
	}
	if got != want || avgDeci != 235 {
		t.Fatalf("mismatch: got=%+v avgDeci=%d", got, avgDeci)
	}

	// Corrupt a byte and verify CRC rejection.
	buf[5] ^= 0xFF
	_, _, err = decodeTelemetryFrame(mem.BorrowSlice(buf[:n]))
	if !err.Is(errBadCRC) {
		t.Fatalf("expected errBadCRC, got %s", err.Error())
	}
}

func TestLifetimeAndRingViewAndJSON(t *testing.T) {
	var backing [2]Sample
	ring := collections.NewRingView(mem.BorrowSliceMut(backing[:]))
	if err := ring.Push(Sample{Seq: 1, TempMilli: 21000, Quality: 60}); err.Failed() {
		t.Fatalf("push 1 failed: %s", err.Error())
	}
	if err := ring.Push(Sample{Seq: 2, TempMilli: 25000, Quality: 99}); err.Failed() {
		t.Fatalf("push 2 failed: %s", err.Error())
	}
	if err := ring.Push(Sample{Seq: 3}); !err.Is(errors.ErrFull) {
		t.Fatalf("expected ErrFull, got %s", err.Error())
	}

	a, _ := ring.Pop()
	b, _ := ring.Pop()
	best := selectHigherQuality(mem.Borrow(&a), mem.Borrow(&b)).Load()
	if best.Seq != 2 || best.Quality != 99 {
		t.Fatalf("expected sample 2, got %+v", best)
	}

	var jsonBuf [128]byte
	jn, err := formatTelemetryJSON(mem.BorrowSliceMut(jsonBuf[:]), best, 230, 2)
	if err.Failed() {
		t.Fatalf("json failed: %s", err.Error())
	}
	wantJSON := bytes.FromString(`{"seq":2,"temp_mC":25000,"quality":99,"avg_dC":230,"samples":2}`)
	if !bytes.Equal(mem.BorrowSlice(jsonBuf[:jn]), wantJSON) {
		t.Fatalf("unexpected json: %s", string(jsonBuf[:jn]))
	}
}
