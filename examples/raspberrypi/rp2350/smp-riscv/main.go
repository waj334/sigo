// Command smp-riscv runs one Go program across both RP2350 cores in Hazard3
// RISC-V mode (symmetric multiprocessing). The runtime starts Core 1, and
// goroutines are scheduled across both harts.
//
// It reports over USB CDC, once per epoch:
//   - which hart each pinned goroutine actually ran on (mhartid must equal
//     runtime.CoreID() and the SIO CPUID),
//   - how unpinned work was spread across both harts,
//   - whether cross-hart 32-bit atomics (AMO instructions), 64-bit atomics
//     (lock-based on RV32), and a contended sync.Mutex lost any updates.
package main

import (
	"asm"
	"fmt"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"pkg.si-go.dev/chip/platform/raspberrypi/rp2350"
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
	usbSerial cdc.Device[*usb.UsbCtrl]
)

func init() {
	led.SetMode(pin.Output)

	// A 1200-baud touch on the CDC port reboots into the UF2 bootloader, so
	// `sigoc flash` works from Hazard3 mode as well.
	if err := bootloader.InitAutoReset(&usbSerial, &usb.USBCTRL, bootloader.Config{
		VendorID:     0x2E8A,
		ProductID:    0x000F,
		Manufacturer: "SiGo",
		Product:      "RP2350 Hazard3 SMP",
		RXBuffer:     usbRxBuf[:],
		TXBuffer:     usbTxBuf[:],
	}); err != nil {
		panic(err)
	}

	os.Stdin = &usbSerial
	os.Stdout = &usbSerial
	os.Stderr = &usbSerial
}

// hartInfo is what a goroutine pinned to one hart observed about it.
type hartInfo struct {
	mhartid uint32 // Hazard3 hart ID CSR
	sioCPU  uint32 // RP2350 SIO.CPUID for the same core
	misa    uint32 // ISA extensions the hart reports
	runtime int    // runtime.CoreID() as seen by the goroutine
	samples uint32
}

func readHartCSRs() (hartid, misa uint32) {
	asm.Inline(`csrr {{hartid}}, mhartid`, asm.Out(&hartid))
	asm.Inline(`csrr {{misa}}, misa`, asm.Out(&misa))
	return
}

type workItem struct {
	seq  uint32
	seed uint32
}

func main() {
	var (
		harts       [2]hartInfo
		hartsMu     sync.Mutex
		hartJobs    [2]uint32
		completed   uint32
		amoCounter  uint32
		atomic64Sum uint64
		atomic64Ops uint32
		mutexTotal  uint32
		mu          sync.Mutex
	)

	// Pin one sampler goroutine to each hart. Each reads its hart's CSRs, so a
	// goroutine that migrated or a mis-numbered hart shows up as a mismatch.
	for core := 0; core < runtime.NumCPU() && core < len(harts); core++ {
		go func(core int) {
			runtime.PinToCore(core)
			for {
				hartid, misa := readHartCSRs()
				info := hartInfo{
					mhartid: hartid,
					sioCPU:  rp2350.HardwareCoreID(),
					misa:    misa,
					runtime: runtime.CoreID(),
				}
				hartsMu.Lock()
				info.samples = harts[core].samples + 1
				harts[core] = info
				hartsMu.Unlock()

				// The Core 1 sampler also blinks the LED.
				if core == 1 {
					led.Toggle()
				}
				time.Sleep(100 * time.Millisecond)
			}
		}(core)
	}

	jobs := make(chan workItem, 16)

	// Four unpinned workers; the scheduler spreads them across both harts.
	for w := 0; w < 4; w++ {
		go func() {
			for item := range jobs {
				atomic.AddUint32(&hartJobs[runtime.CoreID()&1], 1)

				// 32-bit atomics compile to RV32 'A' extension AMOs.
				atomic.AddUint32(&amoCounter, 3)

				// RV32 has no 64-bit AMOs, so these go through the runtime's
				// cross-hart lock.
				atomic.AddUint64(&atomic64Sum, 0x100000003)
				atomic.AddUint32(&atomic64Ops, 1)

				h := uint32(2166136261) ^ item.seed
				for i := uint32(0); i < 64; i++ {
					h = (h ^ (item.seq + i)) * 16777619
				}

				mu.Lock()
				mutexTotal += (h & 1) | 1 // always 1, from data the compiler can't fold
				mu.Unlock()

				atomic.AddUint32(&completed, 1)
			}
		}()
	}

	// Wait briefly for a host terminal to open the CDC port.
	for i := 0; i < 20 && !usbSerial.Connected(); i++ {
		time.Sleep(100 * time.Millisecond)
	}

	var seq, gcRuns uint32
	for epoch := uint32(1); ; epoch++ {
		for batch := 0; batch < 100; batch++ {
			seq++
			jobs <- workItem{seq: seq, seed: seq * 0x9E3779B9}
		}

		// Let the workers drain the batch, then run a stop-the-world GC
		// across both harts.
		for atomic.LoadUint32(&completed) != seq {
			runtime.Gosched()
		}
		runtime.GC()
		gcRuns++

		done := atomic.LoadUint32(&completed)
		ops := atomic.LoadUint32(&atomic64Ops)
		mu.Lock()
		mutexNow := mutexTotal
		mu.Unlock()

		status := "OK"
		if atomic.LoadUint32(&amoCounter) != done*3 ||
			atomic.LoadUint64(&atomic64Sum) != uint64(ops)*0x100000003 ||
			mutexNow != done ||
			atomic.LoadUint32(&hartJobs[0])+atomic.LoadUint32(&hartJobs[1]) != done {
			status = "LOST-UPDATE"
		}

		hartsMu.Lock()
		h0, h1 := harts[0], harts[1]
		hartsMu.Unlock()
		pinning := "OK"
		for core, h := range [2]hartInfo{h0, h1} {
			if core >= runtime.NumCPU() {
				break
			}
			if h.samples > 0 && (h.mhartid != uint32(core) || h.sioCPU != uint32(core) || h.runtime != core) {
				pinning = "MISMATCH"
			}
		}

		if usbSerial.Connected() {
			fmt.Printf("[RP2350 Hazard3 SMP] epoch=%d NumCPU=%d GOMAXPROCS=%d misa=%#08x "+
				"hart0(mhartid=%d,sio=%d,samples=%d) hart1(mhartid=%d,sio=%d,samples=%d) pinning=%s "+
				"jobs=%d/%d atomics+mutex=%s gc=%d\r\n",
				epoch,
				runtime.NumCPU(),
				runtime.GOMAXPROCS(0),
				h0.misa,
				h0.mhartid, h0.sioCPU, h0.samples,
				h1.mhartid, h1.sioCPU, h1.samples,
				pinning,
				atomic.LoadUint32(&hartJobs[0]),
				atomic.LoadUint32(&hartJobs[1]),
				status,
				gcRuns,
			)
		}

		time.Sleep(500 * time.Millisecond)
	}
}
