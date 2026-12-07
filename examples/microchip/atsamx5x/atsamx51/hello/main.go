//go:build atsamx5x

package main

import (
	"fmt"
	"os"
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/uart"
)

func init() {
	atsamx5x.DefaultClocks()

	if err := uart.SERCOM5.Configure(uart.Config{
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

	os.Stdin = uart.SERCOM5
	os.Stdout = uart.SERCOM5
	os.Stderr = uart.SERCOM5
}

func main() {
	for {
		fmt.Println("Hello, World!")
		time.Sleep(time.Second)
	}
}
