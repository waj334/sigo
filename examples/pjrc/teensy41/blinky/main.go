// Command blinky toggles the on-board orange LED (pin 13) of the PJRC Teensy 4.1
// running at 600 MHz while keeping both High-Speed USB CDC serial ports active
// so a 134-baud touch reboots cleanly into HalfKay without pressing the button.
package main

import (
	"time"

	"pkg.si-go.dev/board/pjrc/teensy41"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/pin"
)

func main() {
	teensy41.LED.SetMode(pin.Output)
	for {
		teensy41.LED.Toggle()
		time.Sleep(500 * time.Millisecond)
	}
}
