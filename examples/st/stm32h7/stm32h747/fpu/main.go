package main

import (
	"math"
	"time"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/dac"
)

// Build with `--float hardfp` on FPU-equipped Cortex-M7 targets to emit
// hardware floating-point instructions.
func main() {
	hal.ConfigureClocks()

	dac.DAC1.Configure(dac.Config{
		Enable:     true,
		Resolution: dac.Resolution12Bit,
	})

	phase := 0.0
	const step = 2.0 * math.Pi / 128.0

	for {
		sample := (math.Sin(phase) + 1.0) * 0.5 * 4095.0
		_ = dac.DAC1.Write(uint(sample))

		phase += step
		if phase >= 2.0*math.Pi {
			phase -= 2.0 * math.Pi
		}
		time.Sleep(time.Millisecond)
	}
}
