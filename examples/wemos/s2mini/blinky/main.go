//go:build esp32s2

// Blinks the Wemos S2 Mini's blue LED (GPIO15) and prints a counter on the
// USB serial port.
package main

import (
	"time"

	board "pkg.si-go.dev/board/wemos/s2mini"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s2/hal/pin"
)

func main() {
	board.LED.SetMode(pin.Output)
	for i := 0; ; i++ {
		board.LED.Toggle()
		println("blink", i)
		time.Sleep(500 * time.Millisecond)
	}
}
