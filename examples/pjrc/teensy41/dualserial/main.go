// Command dualserial demonstrates the PJRC Teensy 4.1's two High-Speed USB CDC
// ACM serial ports (16C0:048B):
//   - Port 1 ("stdio"): os.Stdin and os.Stdout (fmt.Printf / echo)
//   - Port 2 ("debug"): os.Stderr (println / runtime debug stream)
//
// Neither port blocks the other when left unopened, and a 134-baud touch on
// either port reboots into HalfKay.
package main

import (
	"fmt"
	"time"

	"pkg.si-go.dev/board/pjrc/teensy41"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/pin"
	"pkg.si-go.dev/chip/core/hal/usb"
)

var echoBuf [256]byte

func speedString(s usb.Speed) string {
	if s == usb.HighSpeed {
		return "High-Speed (480 Mbit/s)"
	}
	return "Full-Speed (12 Mbit/s)"
}

func main() {
	teensy41.LED.SetMode(pin.Output)

	// Background heartbeat emitting periodic status on both streams so opening
	// either port independently immediately shows its routed traffic.
	go func() {
		var seq uint32
		for {
			time.Sleep(time.Second)
			seq++
			teensy41.LED.Toggle()
			fmt.Printf("[stdio #%d] Teensy 4.1 @ %d MHz (%s) — type here to echo\r\n",
				seq, imxrt1062.CPUFrequency()/1_000_000, speedString(teensy41.USB.Speed()))
			println("[debug]", seq, "uptime_us=", imxrt1062.Micros64())
		}
	}()

	greeted := false
	for {
		if !teensy41.USBSerial.Connected() {
			greeted = false
			time.Sleep(10 * time.Millisecond)
			continue
		}
		if !greeted {
			greeted = true
			fmt.Printf("Teensy 4.1 Dual Serial ready (%s, UID %016X).\r\n",
				speedString(teensy41.USB.Speed()), imxrt1062.UniqueID())
			println("[debug] stdio terminal connected")
		}
		if teensy41.USBSerial.Buffered() == 0 {
			time.Sleep(2 * time.Millisecond)
			continue
		}
		n, err := teensy41.USBSerial.Read(echoBuf[:])
		if err != nil || n == 0 {
			continue
		}
		_, _ = teensy41.USBSerial.Write(echoBuf[:n])
		println("[debug] echoed", n, "byte(s) on stdio")
	}
}
