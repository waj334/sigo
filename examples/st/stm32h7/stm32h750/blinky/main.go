// Command blinky toggles the LED of the FANKE FK750M1-VBT6 board.
package main

import (
	"time"

	"pkg.si-go.dev/board/fanke/fk750m1"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal/pin"
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x3"
)

const led = fk750m1.LED

func main() {
	hal.ConfigureClocks()
	led.SetMode(pin.Output)
	for {
		led.Toggle()
		time.Sleep(500 * time.Millisecond)
	}
}
