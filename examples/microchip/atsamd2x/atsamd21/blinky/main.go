//go:build atsamd21

package main

import (
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamd21"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamd21/hal/pin"
)

const led = pin.PA17

func main() {
	atsamd21.DefaultClocks()

	led.SetMode(pin.Output)
	for {
		led.Toggle()
		time.Sleep(500 * time.Millisecond)
	}
}
