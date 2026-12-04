package main

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an521"
)

type job struct {
	id   uint32
	seed uint32
}

type result struct {
	jobID  uint32
	coreID int
	hash   uint32
}

func fnvMix(seed, rounds uint32) uint32 {
	h := uint32(2166136261) ^ seed
	for i := uint32(0); i < rounds; i++ {
		h ^= (seed + i)
		h *= 16777619
	}
	return h
}

func main() {
	fmt.Printf("SiGo QEMU mps2-an521 SMP Worker Pool (NumCPU=%d, GOMAXPROCS=%d)\n",
		runtime.NumCPU(), runtime.GOMAXPROCS(0))

	const numWorkers = 4
	const numJobs = 64

	jobs := make(chan job, 16)
	results := make(chan result, numJobs)
	var perCoreJobs [4]uint32
	var wg sync.WaitGroup

	for w := 0; w < numWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				c := runtime.CoreID()
				atomic.AddUint32(&perCoreJobs[c&3], 1)
				h := fnvMix(j.seed, 256)
				results <- result{jobID: j.id, coreID: c, hash: h}
			}
		}()
	}

	for i := uint32(0); i < numJobs; i++ {
		jobs <- job{id: i, seed: 0x9E3779B9 * (i + 1)}
	}
	close(jobs)

	wg.Wait()
	close(results)

	var combined uint32
	for r := range results {
		combined ^= r.hash
	}

	fmt.Printf("Completed %d jobs: core0=%d core1=%d xor=%#08x\n",
		numJobs,
		atomic.LoadUint32(&perCoreJobs[0]),
		atomic.LoadUint32(&perCoreJobs[1]),
		combined,
	)
}
