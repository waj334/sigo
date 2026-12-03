//go:build atsamx5x

package main

import (
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/rtc"
)

const led = pin.PB11

func onCompare() {
	cmp := rtc.RTC.CompareValue()
	cmp[0] = rtc.RTC.Value() + rtc.RTC.Ticks(500*time.Millisecond)
	rtc.RTC.SetCompareValue(cmp)
	led.Toggle()
}

func main() {
	atsamx5x.DefaultClocks()

	led.SetMode(pin.Output)

	rtc.SOURCE_CLK_FREQUENCY = 32_768
	if err := rtc.RTC.Configure(rtc.Config{
		Prescaler:  rtc.DIV1,
		Compare:    [2]uint32{rtc.RTC.Ticks(500 * time.Millisecond), 0},
		OnCompare0: onCompare,
	}); err != nil {
		panic(err)
	}

	select {}
}
