package main

import (
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/adc"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/dac"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/pin"
)

const a0 = pin.PC4

func main() {
	hal.ConfigureClocks()

	a0.SetMode(pin.Analog)

	adc.ADC1.Configure(adc.Config{
		Enable:     true,
		Resolution: adc.Resolution16Bit,
	})
	dac.DAC1.Configure(dac.Config{
		Enable:     true,
		Resolution: dac.Resolution12Bit,
	})
	dac.DAC2.Configure(dac.Config{
		Enable:     true,
		Resolution: dac.Resolution12Bit,
	})

	for {
		value, err := a0.Value()
		if err != nil {
			panic(err)
		}

		// Scale 16-bit ADC reading down to 12-bit DAC output.
		out := (value * 0xFFF) / 0xFFFF
		if err := dac.DAC1.Write(out); err != nil {
			panic(err)
		}
		if err := dac.DAC2.Write(out); err != nil {
			panic(err)
		}
	}
}
