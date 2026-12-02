//go:build atsamd21

package main

import (
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamd21"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamd21/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamd21/hal/uart"
)

var (
	UART = uart.UART5
)

func main() {
	atsamd21.DefaultClocks()
	if err := UART.Configure(uart.Config{
		TXD:             pin.PB22,
		RXD:             pin.PB23,
		FrameFormat:     uart.UsartFrame,
		BaudHz:          115_200,
		CharacterSize:   8,
		NumStopBits:     1,
		ReceiveEnabled:  true,
		TransmitEnabled: true,
	}); err != nil {
		panic(err)
	}

	for {
		UART.WriteString("hello\n")
		time.Sleep(time.Second)
	}
}
