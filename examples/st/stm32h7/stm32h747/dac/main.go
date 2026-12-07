package main

import (
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/adc"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/dac"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/pin"
)

const a0 = pin.PC4

func main() {
	hal.ConfigureClocks()

	a0.SetMode(pin.Analog)

	adc.ADC1.Configure(adc.Config{
		Enable:     true,
		Resolution: adc.Resolution16Bit,
	})
	dac.DAC1.Configure(1, dac.Config{Enable: true})
	dac.DAC1.Configure(2, dac.Config{Enable: true})

	for {
		value, err := adc.ADC1.Read(a0.ADCChannel())
		if err != nil {
			panic(err)
		}

		// ADC readings and DAC values share the 16-bit left-justified scale.
		out := uint16(value)
		if err := dac.DAC1.Write(1, out); err != nil {
			panic(err)
		}
		if err := dac.DAC1.Write(2, out); err != nil {
			panic(err)
		}
	}
}
