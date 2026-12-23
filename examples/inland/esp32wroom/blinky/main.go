//go:build esp32

// Blinks the Inland ESP32-WROOM USB-C blue LED (GPIO2) and prints a
// heartbeat on UART0 (115200 baud via the on-board CP2102 bridge).
package main

import (
	"time"

	board "pkg.si-go.dev/board/inland/esp32wroom"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/pin"
)

func main() {
	board.LED.SetMode(pin.Output)
	for i := 0; ; i++ {
		board.LED.Toggle()
		println("esp32 blink", i)
		time.Sleep(500 * time.Millisecond)
	}
}
