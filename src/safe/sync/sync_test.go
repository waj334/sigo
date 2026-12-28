//sigo:safe
package sync_test

import (
	"mem"
	ssync "safe/sync"
	"testing"
)

type sensorState struct {
	samples uint32
	last    int32
}

//sigo:safe
func updateWithAutoUnlock(mu *ssync.Mutex[sensorState], v int32) uint32 {
	g := mu.Lock()
	m := g.Mut()
	m.Ptr().samples++
	m.Ptr().last = v
	return g.Ref().Ptr().samples
	// g.Unlock() inserted automatically by AutoDropPass!
}

func TestMutexAndAutoDropGuard(t *testing.T) {
	mu := ssync.NewMutex(sensorState{samples: 10, last: -1})

	// Explicit Lock / Mut / Ref / Unlock
	g := mu.Lock()
	if !g.IsHeld() {
		t.Fatal("guard should be held")
	}
	g.Mut().Ptr().samples += 5
	if g.Ref().Ptr().samples != 15 {
		t.Fatal("guard Ref mismatch")
	}
	// Contended TryLock must fail while held
	if _, ok := mu.TryLock(); ok {
		t.Fatal("TryLock should fail while locked")
	}
	g.Unlock()

	// Auto-unlock via AutoDropPass across multiple calls (would deadlock if not unlocked!)
	for i := int32(0); i < 8; i++ {
		n := updateWithAutoUnlock(&mu, i*10)
		if n != uint32(16+i) {
			t.Fatalf("samples = %d, want %d", n, 16+i)
		}
	}

	// Scoped With helper
	mu.With(func(m mem.Mut[sensorState]) {
		m.Ptr().last = 777
	})

	g2, ok := mu.TryLock()
	if !ok {
		t.Fatal("TryLock should succeed after auto-unlock and With")
	}
	if g2.Ref().Ptr().last != 777 || g2.Ref().Ptr().samples != 23 {
		t.Fatalf("final state = %+v", g2.Ref().Load())
	}
	g2.Unlock()
}

func TestChanAndAtomics(t *testing.T) {
	before := mem.MemCheckStats()

	ch := ssync.MakeChan[uint32](4)
	if ch.Cap() != 4 || ch.Len() != 0 || ch.IsNil() {
		t.Fatal("MakeChan initial state mismatch")
	}
	if err := ch.Send(11); err.Failed() {
		t.Fatalf("Send 11 failed: %s", err.Error())
	}
	if err := ch.Send(22); err.Failed() {
		t.Fatalf("Send 22 failed: %s", err.Error())
	}
	v1, ok1 := ch.Recv()
	v2, ok2 := ch.Recv()
	if !ok1 || !ok2 || v1 != 11 || v2 != 22 {
		t.Fatalf("Recv = (%d,%v) (%d,%v)", v1, ok1, v2, ok2)
	}
	ch.Close()
	if _, ok := ch.Recv(); ok {
		t.Fatal("expected closed channel Recv to return false")
	}
	ch.Free()

	after := mem.MemCheckStats()
	if after.LiveChans != before.LiveChans {
		t.Fatalf("channel leaked: %d -> %d", before.LiveChans, after.LiveChans)
	}

	var au ssync.AtomicUint32
	au.Store(10)
	if au.Add(5) != 15 || !au.CompareAndSwap(15, 20) || au.Load() != 20 {
		t.Fatal("AtomicUint32 mismatch")
	}
	var ai ssync.AtomicInt32
	ai.Store(-4)
	if ai.Add(9) != 5 || ai.Swap(1) != 5 || ai.Load() != 1 {
		t.Fatal("AtomicInt32 mismatch")
	}
	var ab ssync.AtomicBool
	if ab.Load() || !ab.CompareAndSwap(false, true) || !ab.Load() {
		t.Fatal("AtomicBool mismatch")
	}

	var once ssync.Once
	calls := 0
	for i := 0; i < 4; i++ {
		once.Do(func() { calls++ })
	}
	if calls != 1 {
		t.Fatalf("Once ran %d times, want 1", calls)
	}
}
