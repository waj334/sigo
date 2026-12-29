//go:build esp32s3

// SMP soak test for the Arduino Nano ESP32 (dual-core ESP32-S3). Goroutines
// run concurrently on both cores: unbuffered channel ping-pong, a mutex
// counter checked against an atomic one, allocation churn with content
// checks (so the garbage collector runs while both cores mutate the heap),
// select fan-in, and sleep timing. Every 10 s it prints progress, per-core
// activity, errors, and STALL for any test that made no progress.
package main

import (
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"pkg.si-go.dev/chip/xtensa/lx"
	_ "pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3"
)

const reportEvery = 10 * time.Second

type test struct {
	name   string
	iters  atomic.Uint64
	errors atomic.Uint64
	last   uint64
}

var (
	pingpong = &test{name: "pingpong"}
	mutex    = &test{name: "mutex"}
	alloc    = &test{name: "alloc"}
	fanin    = &test{name: "fanin"}
	sleeper  = &test{name: "sleep"}
	tests    = []*test{pingpong, mutex, alloc, fanin, sleeper}

	coreRuns [2]atomic.Uint64
	firstErr atomic.Pointer[string]
)

func fail(t *test, msg string) {
	t.errors.Add(1)
	firstErr.CompareAndSwap(nil, &msg)
}

func noteCore() {
	if c := lx.CoreID(); c < uint32(len(coreRuns)) {
		coreRuns[c].Add(1)
	}
}

// runPingPong passes an increasing counter back and forth; each side
// checks it sees exactly the value it expects.
func runPingPong() {
	a, b := make(chan uint32), make(chan uint32)
	go func() {
		for want := uint32(1); ; want += 2 {
			v := <-a
			if v != want {
				fail(pingpong, "pingpong: b got wrong value")
			}
			noteCore()
			b <- v + 1
		}
	}()
	for v := uint32(0); ; {
		a <- v + 1
		got := <-b
		if got != v+2 {
			fail(pingpong, "pingpong: a got wrong value")
		}
		v = got
		pingpong.iters.Add(1)
	}
}

// Mutex test state, global so a stalled round can be described.
var (
	mtxMu       sync.Mutex
	mtxPlain    uint64
	mtxAtom     atomic.Uint64
	mtxStarted  atomic.Uint32
	mtxFinished atomic.Uint32
	mtxWaiting  atomic.Uint32 // 1 while runMutex is inside wg.Wait
	mtxDone     atomic.Uint32 // wg.Done calls this round
)

// runMutex has workers bump a mutex-protected counter and an atomic one in
// rounds; at the end of each round both must equal the expected total.
func runMutex() {
	const workers, perRound = 6, 500
	for round := uint64(1); ; round++ {
		var wg sync.WaitGroup
		mtxStarted.Store(0)
		mtxFinished.Store(0)
		mtxDone.Store(0)
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			go func() {
				mtxStarted.Add(1)
				for i := 0; i < perRound; i++ {
					mtxMu.Lock()
					mtxPlain++
					mtxMu.Unlock()
					mtxAtom.Add(1)
				}
				mtxFinished.Add(1)
				noteCore()
				wg.Done()
				mtxDone.Add(1)
			}()
		}
		mtxWaiting.Store(1)
		wg.Wait()
		mtxWaiting.Store(0)
		want := round * workers * perRound
		mtxMu.Lock()
		p := mtxPlain
		mtxMu.Unlock()
		if p != want || mtxAtom.Load() != want {
			fail(mutex, "mutex: counter mismatch")
			mtxPlain, round = 0, 0
			mtxAtom.Store(0)
		}
		mutex.iters.Add(1)
	}
}

// describeMutex prints where a stalled mutex round stands.
func describeMutex() {
	free := mtxMu.TryLock()
	if free {
		mtxMu.Unlock()
	}
	print(" [mutex started=", mtxStarted.Load(), " finished=", mtxFinished.Load(),
		" done=", mtxDone.Load(), " waiting=", mtxWaiting.Load(),
		" atom=", mtxAtom.Load(), " free=", free, "]")
}

type node struct {
	next *node
	val  uint32
	pad  []byte
}

// runAlloc builds and verifies linked lists, maps and strings, dropping
// them so the collector reclaims memory while both cores allocate.
func runAlloc(seed uint32) {
	for {
		var head *node
		for i := uint32(0); i < 200; i++ {
			head = &node{next: head, val: seed ^ i, pad: make([]byte, 16+i%48)}
			head.pad[0] = byte(i)
		}
		for i := int32(199); head != nil; i-- {
			if head.val != seed^uint32(i) || head.pad[0] != byte(i) {
				fail(alloc, "alloc: list corrupted")
				break
			}
			head = head.next
		}
		m := make(map[uint32]string, 64)
		for i := uint32(0); i < 64; i++ {
			m[i*seed] = string(rune('a' + i%26))
		}
		for i := uint32(0); i < 64; i++ {
			if m[i*seed] != string(rune('a'+i%26)) {
				fail(alloc, "alloc: map corrupted")
				break
			}
		}
		noteCore()
		alloc.iters.Add(1)
		seed = seed*1664525 + 1013904223
	}
}

// runFanIn has producers send numbered values on buffered channels and a
// consumer select across them; per-producer sequences must stay in order.
func runFanIn() {
	const producers = 4
	var chs [producers]chan uint32
	for p := range chs {
		chs[p] = make(chan uint32, 8)
		go func(c chan<- uint32) {
			for i := uint32(0); ; i++ {
				c <- i
			}
		}(chs[p])
	}
	var next [producers]uint32
	timer := time.NewTimer(time.Second)
	for {
		var p int
		var v uint32
		select {
		case v = <-chs[0]:
			p = 0
		case v = <-chs[1]:
			p = 1
		case v = <-chs[2]:
			p = 2
		case v = <-chs[3]:
			p = 3
		case <-timer.C:
			fail(fanin, "fanin: no value within 1 s")
			timer.Reset(time.Second)
			continue
		}
		if !timer.Stop() {
			select {
			case <-timer.C:
			default:
			}
		}
		timer.Reset(time.Second)
		if v != next[p] {
			fail(fanin, "fanin: out of order")
		}
		next[p] = v + 1
		noteCore()
		fanin.iters.Add(1)
	}
}

// runSleeper sleeps for varying times and checks it never wakes early.
func runSleeper(seed uint32) {
	for {
		seed = seed*1103515245 + 12345
		d := time.Duration(1+seed>>16%20) * time.Millisecond
		t0 := time.Now()
		time.Sleep(d)
		if time.Since(t0) < d-time.Millisecond {
			fail(sleeper, "sleep: woke early")
		}
		noteCore()
		sleeper.iters.Add(1)
	}
}

func main() {
	time.Sleep(2 * time.Second) // let the host reopen the USB serial port
	println("=== SMP soak: cpus", runtime.NumCPU(), "===")

	go runPingPong()
	go runMutex()
	for i := uint32(0); i < 3; i++ {
		go runAlloc(0x9E3779B9 + i)
	}
	go runFanIn()
	for i := uint32(0); i < 4; i++ {
		go runSleeper(i + 1)
	}

	start := time.Now()
	for {
		time.Sleep(reportEvery)
		print("t=", int(time.Since(start)/time.Second), "s")
		total := uint64(0)
		for _, t := range tests {
			n := t.iters.Load()
			print(" ", t.name, "=", n)
			if e := t.errors.Load(); e != 0 {
				print("(ERR ", e, ")")
			}
			if n == t.last {
				print("(STALL)")
				if t == mutex {
					describeMutex()
				}
			}
			t.last = n
			total += t.errors.Load()
		}
		print(" core0=", coreRuns[0].Load(), " core1=", coreRuns[1].Load())
		if total == 0 {
			println(" OK")
		} else {
			println(" FAIL first=", *firstErr.Load())
		}
	}
}
