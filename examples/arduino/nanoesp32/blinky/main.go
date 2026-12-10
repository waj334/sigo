//go:build esp32s3

// Blinks the Arduino Nano ESP32's yellow LED (D13) and prints a counter on
// the USB serial port.
package main

import (
	"time"

	board "pkg.si-go.dev/board/arduino/nanoesp32"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/pin"
)

func main() {
	board.LED.SetMode(pin.Output)
	for i := 0; ; i++ {
		board.LED.Toggle()
		println("blink", i)
		time.Sleep(500 * time.Millisecond)
	}
}
