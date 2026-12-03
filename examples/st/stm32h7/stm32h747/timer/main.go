package main

import (
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/timer"
)

const (
	ledG       = pin.PJ13
	intervalUs = 500_000 // 500 ms at 1 MHz timer tick rate
)

func onTimerAlarm(now uint64) {
	ledG.Toggle()
	timer.TIM2.SetAlarm(now+intervalUs, onTimerAlarm)
}

func main() {
	hal.ConfigureClocks()

	ledG.SetMode(pin.Output)
	ledG.High()

	if err := timer.TIM2.Configure(timer.Config{Enable: true}); err != nil {
		panic(err)
	}
	timer.TIM2.SetAlarm(timer.TIM2.Tick()+intervalUs, onTimerAlarm)

	select {}
}
