package main

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"pkg.si-go.dev/chip/platform/raspberrypi/rp2350/hal/pin"
	"pkg.si-go.dev/chip/platform/raspberrypi/rp2350/hal/usb"
	"pkg.si-go.dev/drivers/arduino/bootloader"
	"pkg.si-go.dev/drivers/usb/cdc"
)

// led is the green channel of the active-low RGB LED on the Pimoroni
// Plasma 2350 W (GPIO25 there is the RM2 wireless module chip select).
const led = pin.GPIO17

var (
	usbRxBuf  [256]byte
	usbTxBuf  [512]byte
	usbSerial cdc.Device[*usb.DeviceController]
)

func init() {
	led.SetMode(pin.Output)

	if err := bootloader.InitAutoReset(&usbSerial, &usb.Controller, bootloader.Config{
		VendorID:     0x2E8A,
		ProductID:    0x000F,
		Manufacturer: "SiGo",
		Product:      "RP2350 Dual-Core SMP",
		RXBuffer:     usbRxBuf[:],
		TXBuffer:     usbTxBuf[:],
	}); err != nil {
		panic(err)
	}

	os.Stdin = &usbSerial
	os.Stdout = &usbSerial
	os.Stderr = &usbSerial
}

type workItem struct {
	seq  uint32
	seed uint32
}

func main() {
	var (
		coreJobs     [2]uint32
		pinnedTicks  uint32
		pinDrift     uint32
		atomic64Sum  uint64
		atomic64Ops  uint32
		mutexCounter uint32
		mu           sync.Mutex
	)

	jobs := make(chan workItem, 16)

	// Spawn 4 unpinned worker goroutines scheduled automatically across Core 0 & Core 1.
	for w := 0; w < 4; w++ {
		go func() {
			for item := range jobs {
				c := runtime.CoreID() & 1
				atomic.AddUint32(&coreJobs[c], 1)

				// Exercise 64-bit cross-core LDREX/STREX atomics and contended sync.Mutex.
				atomic.AddUint64(&atomic64Sum, 0x100000003)
				atomic.AddUint32(&atomic64Ops, 1)

				h := uint32(2166136261) ^ item.seed
				for i := uint32(0); i < 64; i++ {
					h = (h ^ (item.seq + i)) * 16777619
				}

				mu.Lock()
				mutexCounter += (h & 1) | 1
				mu.Unlock()
			}
		}()
	}

	// Spawn a dedicated real-time goroutine pinned strictly to Core 1 (or Core 0 when built with -tags nosmp).
	go func() {
		pinnedTarget := 0
		if runtime.NumCPU() > 1 {
			pinnedTarget = 1
		}
		runtime.PinToCore(pinnedTarget)
		for {
			if runtime.CoreID() != pinnedTarget {
				atomic.AddUint32(&pinDrift, 1)
			}
			led.Toggle()
			atomic.AddUint32(&pinnedTicks, 1)
			time.Sleep(100 * time.Millisecond)
		}
	}()

	// Wait briefly for host terminal to open USB CDC before printing banner.
	for i := 0; i < 20 && !usbSerial.Connected(); i++ {
		time.Sleep(100 * time.Millisecond)
	}

	var seq uint32
	var gcRuns uint32
	for epoch := uint32(1); ; epoch++ {
		for batch := 0; batch < 100; batch++ {
			seq++
			jobs <- workItem{seq: seq, seed: seq * 0x9E3779B9}
		}

		// Periodically run a full SMP stop-the-world + sweep GC cycle while both cores are busy.
		runtime.GC()
		gcRuns++

		ops := atomic.LoadUint32(&atomic64Ops)
		got64 := atomic.LoadUint64(&atomic64Sum)
		want64 := uint64(ops) * 0x100000003
		a64Status := "OK"
		if got64 != want64 {
			a64Status = "MISMATCH"
		}

		if usbSerial.Connected() {
			fmt.Printf("[RP2350 SMP] epoch=%d caller_core=%d NumCPU=%d GOMAXPROCS=%d core0_jobs=%d core1_jobs=%d pin1_ticks=%d pin_drift=%d mutex=%d atomic64=%s gc=%d\r\n",
				epoch,
				runtime.CoreID(),
				runtime.NumCPU(),
				runtime.GOMAXPROCS(0),
				atomic.LoadUint32(&coreJobs[0]),
				atomic.LoadUint32(&coreJobs[1]),
				atomic.LoadUint32(&pinnedTicks),
				atomic.LoadUint32(&pinDrift),
				mutexCounter,
				a64Status,
				gcRuns,
			)
		}

		time.Sleep(500 * time.Millisecond)
	}
}
