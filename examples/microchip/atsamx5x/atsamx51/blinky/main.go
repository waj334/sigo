//go:build atsamx5x

package main

import (
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
)

const led = pin.PB11

func main() {
	atsamx5x.DefaultClocks()

	led.SetMode(pin.Output)
	for {
		led.Toggle()
		time.Sleep(500 * time.Millisecond)
	}
}
