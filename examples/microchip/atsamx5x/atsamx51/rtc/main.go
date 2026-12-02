//go:build atsamx5x

package main

import (
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/rtc"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/uart"
)

//sigo:export nanotime runtime.nanotime
func nanotime() uint64 {
	return RTC.ElapsedNanoseconds()
}

var (
	RTC  = rtc.RTC
	UART = uart.UART5
	LED  = pin.PB11
)

func init() {
	rtc.SOURCE_CLK_FREQUENCY = 32_768

	atsamx5x.DefaultClocks()

	if err := UART.Configure(uart.Config{
		TXD:             pin.PB02,
		RXD:             pin.PB03,
		FrameFormat:     uart.UsartFrame,
		BaudHz:          115_200,
		CharacterSize:   8,
		NumStopBits:     1,
		ReceiveEnabled:  true,
		TransmitEnabled: true,
	}); err != nil {
		panic(err)
	}

	if err := RTC.Configure(rtc.Config{
		Prescaler:    rtc.DIV1,
		ClearOnMatch: false,
		Value:        0,
		Compare:      [2]uint32{0, 0},
		OnCompare0:   blink,
	}); err != nil {
		UART.WriteString(err.Error() + "\n")
		panic(err)
	}

	LED.SetMode(pin.Output)
	LED.Set(true)
}

func main() {
	select {}
}

func blink() {
	cmp := RTC.CompareValue()
	cmp[0] = RTC.Value() + RTC.Ticks(time.Millisecond*500)
	RTC.SetCompareValue(cmp)
	LED.Toggle()
}
