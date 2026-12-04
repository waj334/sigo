package runtime_test

import (
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
)

func TestSMPNumCPUAndGOMAXPROCS(t *testing.T) {
	cpus := runtime.NumCPU()
	if cpus < 1 {
		t.Fatalf("NumCPU() = %d, want >= 1", cpus)
	}
	orig := runtime.GOMAXPROCS(0)
	if orig != cpus {
		t.Fatalf("initial GOMAXPROCS = %d, want %d", orig, cpus)
	}
	defer runtime.GOMAXPROCS(orig)

	prev := runtime.GOMAXPROCS(1)
	if prev != orig {
		t.Fatalf("GOMAXPROCS(1) returned %d, want %d", prev, orig)
	}
	if got := runtime.GOMAXPROCS(0); got != 1 {
		t.Fatalf("GOMAXPROCS(0) = %d, want 1", got)
	}
	runtime.GOMAXPROCS(orig)
}

func TestSMPConcurrentAtomics32And64(t *testing.T) {
	const workers = 4
	const iters = 500

	var sum32 uint32
	var sum64 uint64
	var casCount uint32
	var wg sync.WaitGroup

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(id uint64) {
			defer wg.Done()
			for i := 0; i < iters; i++ {
				atomic.AddUint32(&sum32, 3)
				atomic.AddUint64(&sum64, 0x100000001)
				for {
					old := atomic.LoadUint32(&casCount)
					if atomic.CompareAndSwapUint32(&casCount, old, old+1) {
						break
					}
				}
				if (i & 31) == 0 {
					runtime.Gosched()
				}
			}
		}(uint64(w))
	}
	wg.Wait()

	if want := uint32(workers * iters * 3); sum32 != want {
		t.Fatalf("sum32 = %d, want %d", sum32, want)
	}
	if want64 := uint64(workers*iters) * 0x100000001; sum64 != want64 {
		t.Fatalf("sum64 = %#x, want %#x", sum64, want64)
	}
	if wantCAS := uint32(workers * iters); casCount != wantCAS {
		t.Fatalf("casCount = %d, want %d", casCount, wantCAS)
	}
}

func TestSMPChannelsMutexAndCond(t *testing.T) {
	const producers = 3
	const consumers = 3
	const perProducer = 120

	ch := make(chan int, 8)
	var mu sync.Mutex
	cond := sync.NewCond(&mu)
	ready := false

	var consumed int
	var sum int
	var prodWG sync.WaitGroup
	var consWG sync.WaitGroup

	for p := 0; p < producers; p++ {
		prodWG.Add(1)
		go func() {
			defer prodWG.Done()
			mu.Lock()
			for !ready {
				cond.Wait()
			}
			mu.Unlock()
			for i := 1; i <= perProducer; i++ {
				ch <- i
			}
		}()
	}

	for c := 0; c < consumers; c++ {
		consWG.Add(1)
		go func() {
			defer consWG.Done()
			for v := range ch {
				mu.Lock()
				consumed++
				sum += v
				mu.Unlock()
			}
		}()
	}

	mu.Lock()
	ready = true
	cond.Broadcast()
	mu.Unlock()

	prodWG.Wait()
	close(ch)
	consWG.Wait()

	wantCount := producers * perProducer
	wantSum := producers * (perProducer * (perProducer + 1) / 2)
	if consumed != wantCount || sum != wantSum {
		t.Fatalf("consumed=%d (want %d), sum=%d (want %d)", consumed, wantCount, sum, wantSum)
	}
}

func TestSMPCorePinningAndLockOSThread(t *testing.T) {
	cpus := runtime.NumCPU()
	var wg sync.WaitGroup
	for targetCore := 0; targetCore < cpus; targetCore++ {
		wg.Add(1)
		go func(want int) {
			defer wg.Done()
			runtime.PinToCore(want)
			defer runtime.UnpinCore()
			for i := 0; i < 100; i++ {
				if got := runtime.CoreID(); got != want {
					t.Errorf("iter %d: CoreID() = %d while pinned to %d", i, got, want)
					return
				}
				runtime.Gosched()
			}
		}(targetCore)
	}
	wg.Wait()

	runtime.LockOSThread()
	lockedCore := runtime.CoreID()
	for i := 0; i < 50; i++ {
		runtime.Gosched()
		if got := runtime.CoreID(); got != lockedCore {
			runtime.UnlockOSThread()
			t.Fatalf("LockOSThread drifted from core %d to %d", lockedCore, got)
		}
	}
	runtime.UnlockOSThread()
}

type gcNode struct {
	val  int
	next *gcNode
}

func TestSMPConcurrentGCStress(t *testing.T) {
	var wg sync.WaitGroup
	for w := 0; w < 3; w++ {
		wg.Add(1)
		go func(seed int) {
			defer wg.Done()
			var anchor *gcNode
			for i := 0; i < 80; i++ {
				anchor = &gcNode{val: seed*1000 + i, next: anchor}
				// Allocate short-lived garbage alongside live chain.
				_ = make([]byte, 64)
				if i%20 == 19 {
					runtime.GC()
				}
			}
			count := 0
			for cur := anchor; cur != nil; cur = cur.next {
				count++
			}
			if count != 80 {
				t.Errorf("live chain corrupted during SMP GC: count=%d, want 80", count)
			}
		}(w + 1)
	}
	wg.Wait()
}
