package runtime_test

import (
	"sync"
	"testing"
)

// TestCoopPreemptAndFPUInterop stresses transitions between voluntary
// cooperative channel switches, SysTick preemption (PendSV promoting
// cooperatively-saved frames), and live callee-saved FPU registers (s16-s31).
func TestCoopPreemptAndFPUInterop(t *testing.T) {
	ping := make(chan int)
	pong := make(chan int)
	stopSpin := make(chan struct{})

	var wg sync.WaitGroup
	wg.Add(2)

	// Spinner goroutine forces 1 kHz SysTick preemptions while the two channel
	// goroutines switch cooperatively.
	go func() {
		defer wg.Done()
		var acc uint32 = 1
		for {
			select {
			case <-stopSpin:
				if acc == 0 {
					t.Error("unreachable")
				}
				return
			default:
				for i := 0; i < 200; i++ {
					acc = acc*1664525 + 1013904223
				}
			}
		}
	}()

	// Worker goroutine carries live float32 state across 2,000 unbuffered hops.
	var workerFP float32
	go func() {
		defer wg.Done()
		var f0, f1, f2, f3 float32 = 1.25, 2.5, 3.75, 4.125
		for v := range ping {
			f0 += 0.5
			f1 += 0.25
			f2 += 0.125
			f3 += 0.0625
			pong <- v + 1
		}
		workerFP = f0 + f1 + f2 + f3
	}()

	// Main goroutine also keeps live float32 registers across every hop.
	var m0, m1, m2, m3 float32 = 10.0, 20.0, 30.0, 40.0
	const iters = 2000
	sum := 0
	for i := 0; i < iters; i++ {
		m0 += 1.0
		m1 += 0.5
		m2 += 0.25
		m3 += 0.125
		ping <- i
		sum += <-pong
	}
	close(ping)
	close(stopSpin)
	wg.Wait()

	wantSum := iters * (iters + 1) / 2
	if sum != wantSum {
		t.Fatalf("pingpong sum = %d, want %d", sum, wantSum)
	}
	mainFP := m0 + m1 + m2 + m3
	wantMainFP := float32(100.0 + float32(iters)*1.875)
	if mainFP != wantMainFP {
		t.Fatalf("mainFP = %v, want %v (FPU state corrupted across coopSwitch)", mainFP, wantMainFP)
	}
	wantWorkerFP := float32(11.625 + float32(iters)*0.9375)
	if workerFP != wantWorkerFP {
		t.Fatalf("workerFP = %v, want %v (FPU state corrupted across coopSwitch)", workerFP, wantWorkerFP)
	}
}
