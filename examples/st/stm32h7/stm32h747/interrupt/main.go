package main

import (
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal/pin"
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
)

const (
	ledR = pin.PI12
	d2   = pin.PA3
)

func onRisingEdge(_ pin.Pin) {
	ledR.Toggle()
}

func main() {
	hal.ConfigureClocks()

	ledR.SetMode(pin.Output)
	ledR.High()

	d2.SetMode(pin.Input)
	d2.SetPullMode(pin.PullDown)
	d2.SetInterrupt(pin.RisingEdge, onRisingEdge)

	select {}
}
