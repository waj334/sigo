package main

import (
	"fmt"
	"runtime"
	"sync"
	"time"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an500"
)

func main() {
	fmt.Printf("SiGo QEMU mps2-an500 (NumCPU=%d)\n", runtime.NumCPU())

	results := make(chan int, 4)
	var wg sync.WaitGroup

	for worker := 1; worker <= 4; worker++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			time.Sleep(time.Duration(id) * 2 * time.Millisecond)
			sum := 0
			for i := 1; i <= id*25; i++ {
				sum += i
			}
			fmt.Printf("  worker %d finished on core %d -> sum=%d\n", id, runtime.CoreID(), sum)
			results <- sum
		}(worker)
	}

	wg.Wait()
	close(results)

	total := 0
	for v := range results {
		total += v
	}
	fmt.Printf("Total across workers: %d\n", total)
}
