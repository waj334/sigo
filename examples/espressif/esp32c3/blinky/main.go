//go:build esp32c3

// Blinky for the ESP32-C3-DevKitM-1: its LED is an addressable RGB LED
// (WS2812-compatible) on GPIO8, so blinking it means sending it colors.
// The RMT peripheral generates the LED's 800 kHz bit timing.
package main

import (
	"time"

	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/pin"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/rmt"
)

const ledPin = pin.GPIO8

// WS2812 bit timing in 50 ns ticks (80 MHz / 4).
const (
	clockDivider = 4
	t0High       = 8  // 0.40 µs
	t0Low        = 17 // 0.85 µs
	t1High       = 16 // 0.80 µs
	t1Low        = 9  // 0.45 µs
)

var (
	zero = rmt.NewItem(true, t0High, false, t0Low)
	one  = rmt.NewItem(true, t1High, false, t1Low)
)

// setColor sends one LED's color, most significant bit first in the LED's
// green, red, blue order.
func setColor(r, g, b uint8) {
	var items [24]rmt.Item
	grb := uint32(g)<<16 | uint32(r)<<8 | uint32(b)
	for i := range items {
		if grb&(1<<(23-i)) != 0 {
			items[i] = one
		} else {
			items[i] = zero
		}
	}
	if err := rmt.TX0.Transmit(items[:]); err != nil {
		println("rmt:", err.Error())
	}
}

func main() {
	if err := rmt.TX0.Configure(rmt.TxConfig{Pin: ledPin, ClockDivider: clockDivider}); err != nil {
		println("rmt configure:", err.Error())
		return
	}

	colors := [][3]uint8{
		{32, 0, 0},   // red
		{0, 32, 0},   // green
		{0, 0, 32},   // blue
		{24, 24, 24}, // white
	}
	for i := 0; ; i++ {
		c := colors[i%len(colors)]
		println("on", i)
		setColor(c[0], c[1], c[2])
		time.Sleep(500 * time.Millisecond)
		setColor(0, 0, 0)
		time.Sleep(500 * time.Millisecond)
	}
}
