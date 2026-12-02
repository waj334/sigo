//go:build atsamx5x

package main

import (
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/spi"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/uart"
)

var (
	UART = uart.UART5
	SPI  = spi.SPI0
)

func main() {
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

	if err := SPI.Configure(spi.Config{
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
		UART.WriteString(err.Error() + "\n")
		panic(err)
	}

	buf := []byte{0, 1, 2, 3, 4, 5, 6, 7}
	UART.Write(buf)
	UART.WriteString("\n")
	SPI.Write(buf)
	SPI.Read(buf)
	UART.Write(buf)
	UART.WriteString("\n")
}
