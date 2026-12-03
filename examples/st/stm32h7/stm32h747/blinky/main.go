package main

import (
	"time"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/pin"
)

const (
	ledR = pin.PI12
	ledG = pin.PJ13
	ledB = pin.PE3
)

func main() {
	hal.ConfigureClocks()

	ledR.SetMode(pin.Output)
	ledG.SetMode(pin.Output)
	ledB.SetMode(pin.Output)

	for {
		ledR.Toggle()
		time.Sleep(500 * time.Millisecond)
		ledG.Toggle()
		time.Sleep(500 * time.Millisecond)
		ledB.Toggle()
		time.Sleep(500 * time.Millisecond)
	}
}
