package main

import (
	"fmt"
	"runtime"
	"sync"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an521"
)

type dspFrame struct {
	seq     int
	samples [8]int32
}

func main() {
	fmt.Printf("SiGo QEMU mps2-an521 SMP Core Pinning Demo (NumCPU=%d)\n", runtime.NumCPU())

	frames := make(chan dspFrame, 4)
	acks := make(chan int32, 4)
	var wg sync.WaitGroup

	// Dedicated Core 0 supervisory/producer goroutine.
	wg.Add(1)
	go func() {
		defer wg.Done()
		runtime.PinToCore(0)
		defer runtime.UnpinCore()

		for seq := 1; seq <= 16; seq++ {
			if c := runtime.CoreID(); c != 0 {
				panic("producer migrated off Core 0")
			}
			var f dspFrame
			f.seq = seq
			for i := range f.samples {
				f.samples[i] = int32(seq*(i+1)) * 10
			}
			frames <- f
		}
		close(frames)
	}()

	// Dedicated Core 1 real-time DSP consumer goroutine.
	dstCore := 0
	if runtime.NumCPU() > 1 {
		dstCore = 1
	}
	wg.Add(1)
	go func(pinCore int) {
		defer wg.Done()
		runtime.PinToCore(pinCore)
		defer runtime.UnpinCore()

		var accum int32
		for f := range frames {
			if c := runtime.CoreID(); c != pinCore {
				panic("DSP stage migrated off pinned core")
			}
			for _, s := range f.samples {
				accum += s
			}
		}
		acks <- accum
	}(dstCore)

	totalEnergy := <-acks
	wg.Wait()

	fmt.Printf("Pinned pipeline verified (Core 0 -> Core %d): energy=%d\n", dstCore, totalEnergy)
}
