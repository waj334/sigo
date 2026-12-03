package main

import (
	"fmt"
	"os"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/uart"
)

var rxBuf [32]byte

func init() {
	hal.ConfigureClocks()

	uart.UART1.Configure(uart.Config{
		Enable:          true,
		TX:              pin.PA9,
		RX:              pin.PB7,
		Baud:            115_200,
		CharacterSize:   8,
		NumStopBits:     1,
		ReceiveEnabled:  true,
		TransmitEnabled: true,
	})

	os.Stdin = uart.UART1
	os.Stdout = uart.UART1
	os.Stderr = uart.UART1
}

func main() {
	fmt.Println("Hello, World!")
	fmt.Println("Any message received will be echoed below:")

	for {
		n, err := os.Stdin.Read(rxBuf[:])
		if err != nil {
			panic(err)
		}
		if n > 0 {
			_, _ = os.Stdout.Write(rxBuf[:n])
		}
	}
}
