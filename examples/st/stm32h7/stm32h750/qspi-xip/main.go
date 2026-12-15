// Command qspi-xip runs from the memory-mapped QSPI flash of the FANKE
// FK750M1-VBT6 board: only the board's boot stub (the qspi_boot tag) is
// in the 128 KB internal flash. It blinks the LED at rates taken from a table
// built at start-up.
//
// `make` builds the program and the board's flash loader, and `make flash`
// writes both halves of the image.
package main

import (
	"time"

	board "pkg.si-go.dev/board/fanke/fk750m1"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal/pin"
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x3"
)

const led = board.LED

// delays holds the blink periods in milliseconds.
var delays = func() (t [1024]uint32) {
	for i := range t {
		t[i] = 100 + uint32(i%8)*50
	}
	return
}()

func main() {
	hal.ConfigureClocks()
	led.SetMode(pin.Output)
	for i := 0; ; i = (i + 4099) % len(delays) {
		led.Toggle()
		time.Sleep(time.Duration(delays[i]) * time.Millisecond)
	}
}
