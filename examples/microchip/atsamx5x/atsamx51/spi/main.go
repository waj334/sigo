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
	bus   = spi.SERCOM0
	txBuf = [8]byte{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08}
	rxBuf [8]byte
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
	// The SPI HAL leaves chip select to the application (or device driver).
	cs := pin.PA06
	cs.High()
	cs.SetMode(pin.Output)

	if err := bus.Configure(spi.Config{
		DI:        pin.PA04,
		DO:        pin.PA07,
		SCK:       pin.PA05,
		BaudHz:    10_000_000,
		Mode:      spi.Mode0,
		DataOrder: spi.MSB,
	}); err != nil {
		panic(err)
	}

	cs.Low()
	err := bus.Transfer(txBuf[:], rxBuf[:])
	cs.High()
	if err != nil {
		panic(err)
	}
	fmt.Printf("SPI RX: % x\r\n", rxBuf)
}
