//go:build atsamx5x

package main

import (
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
)

var (
	LED = pin.PB11
)

func main() {
	atsamx5x.DefaultClocks()

	LED.SetMode(pin.Output)
	LED.Set(true)

	for {
		time.Sleep(time.Millisecond * 500)
		LED.Toggle()
	}
}
