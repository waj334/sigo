//go:build esp32s2

// Echoes text typed into the Wemos S2 Mini's USB serial port, toggling the
// LED for each line, and reports the button (GPIO0) as it changes.
package main

import (
	"fmt"
	"time"

	board "pkg.si-go.dev/board/wemos/s2mini"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s2"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s2/hal/pin"
)

func main() {
	board.LED.SetMode(pin.Output)
	board.Button.SetMode(pin.Input)
	board.Button.SetPullMode(pin.PullUp)

	serial := &board.USBSerial
	for !serial.Connected() {
		time.Sleep(10 * time.Millisecond)
	}
	fmt.Printf("ESP32-S2 at %d MHz. Type to echo.\n", esp32s2.CPUFrequency()/1_000_000)

	var buf [64]byte
	pressed := false
	for {
		if p := !board.Button.Get(); p != pressed {
			pressed = p
			fmt.Println("button pressed:", pressed)
		}
		if serial.Buffered() == 0 {
			time.Sleep(5 * time.Millisecond)
			continue
		}
		n, _ := serial.Read(buf[:])
		for _, c := range buf[:n] {
			if c == '\r' || c == '\n' {
				board.LED.Toggle()
			}
		}
		_, _ = serial.Write(buf[:n])
	}
}
