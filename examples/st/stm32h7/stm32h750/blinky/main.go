// Command blinky toggles the LED of the EC Buying STM32H750VBT6 core board.
package main

import (
	"time"

	"pkg.si-go.dev/board/ecbuying/stm32h750core"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal/pin"
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x3"
)

const led = stm32h750core.LED

func main() {
	hal.ConfigureClocks()
	led.SetMode(pin.Output)
	for {
		led.Toggle()
		time.Sleep(500 * time.Millisecond)
	}
}
