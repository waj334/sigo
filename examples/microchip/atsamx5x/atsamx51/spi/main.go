//go:build atsamx5x

package main

import (
	"fmt"
	"os"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/spi"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/uart"
)

var (
	bus   = spi.SPI0
	txBuf = [8]byte{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08}
	rxBuf [8]byte
)

func init() {
	atsamx5x.DefaultClocks()

	if err := uart.UART5.Configure(uart.Config{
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

	os.Stdin = uart.UART5
	os.Stdout = uart.UART5
	os.Stderr = uart.UART5
}

func main() {
	if err := bus.Configure(spi.Config{
		DI:             pin.PA04,
		DO:             pin.PA07,
		SCK:            pin.PA05,
		CS:             pin.PA06,
		BaudHz:         10_000_000,
		CharacterSize:  8,
		DataOrder:      spi.MSB,
		HardwareSelect: true,
		Phase:          spi.LeadingEdge,
		Polarity:       spi.IdleLow,
		ReceiveEnabled: true,
	}); err != nil {
		panic(err)
	}

	_, _ = bus.Write(txBuf[:])
	_, _ = bus.Read(rxBuf[:])
	fmt.Printf("SPI RX: % x\r\n", rxBuf)
}
