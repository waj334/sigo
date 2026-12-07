package main

import (
	"time"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/adc"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/pin"
)

const (
	ledR = pin.PI12
	ledG = pin.PJ13
	ledB = pin.PE3
	a0   = pin.PC4
)

func main() {
	hal.ConfigureClocks()

	ledR.SetMode(pin.Output)
	ledG.SetMode(pin.Output)
	ledB.SetMode(pin.Output)
	a0.SetMode(pin.Analog)

	adc.ADC1.Configure(adc.Config{
		Enable:     true,
		Resolution: adc.Resolution16Bit,
	})

	for {
		value, err := adc.ADC1.Read(a0.ADCChannel())
		if err != nil {
			panic(err)
		}

		ledR.Set(value > 2000 && value <= 0x5555)
		ledG.Set(value > 0x5555 && value <= 0xAAAA)
		ledB.Set(value > 0xAAAA)

		time.Sleep(20 * time.Millisecond)
	}
}
