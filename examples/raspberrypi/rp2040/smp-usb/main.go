package main

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/raspberrypi/rp2040/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/raspberrypi/rp2040/hal/usb"
	"pkg.si-go.dev/drivers/arduino/bootloader"
	"pkg.si-go.dev/drivers/usb/cdc"
)

// ledPin is the Raspberry Pi Pico on-board LED.
const ledPin = pin.GPIO25

var (
	usbRxBuf  [256]byte
	usbTxBuf  [512]byte
	usbSerial cdc.Device[*usb.DeviceController]
)

func init() {
	ledPin.SetMode(pin.Output)

	if err := bootloader.InitAutoReset(&usbSerial, &usb.Controller, bootloader.Config{
		VendorID:     0x2E8A,
		ProductID:    0x000A,
		Manufacturer: "SiGo",
		Product:      "RP2040 Dual-Core SMP",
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

				// Exercise 64-bit cross-core SIO.SPINLOCK atomics and contended sync.Mutex.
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

	// Spawn a dedicated real-time goroutine pinned strictly to Core 1.
	go func() {
		runtime.PinToCore(1)
		for {
			if runtime.CoreID() != 1 {
				atomic.AddUint32(&pinDrift, 1)
			}
			ledPin.Toggle()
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
			fmt.Printf("[RP2040 SMP] epoch=%d caller_core=%d NumCPU=%d GOMAXPROCS=%d core0_jobs=%d core1_jobs=%d pin1_ticks=%d pin_drift=%d mutex=%d atomic64=%s gc=%d\r\n",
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
