//go:build atsamx5x

package main

import (
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/i2c"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/uart"
)

var (
	I2C  = i2c.I2C4
	UART = uart.UART5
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

	if err := I2C.Configure(i2c.Config{
		SDA:          pin.PB08,
		SCL:          pin.PB09,
		ClockSpeedHz: 1_000_000,
		MasterCode:   i2c.MasterCode1,
		Speed:        i2c.FastMode,
	}); err != nil {
		UART.WriteString(err.Error())
		UART.WriteString("\r\n")
		panic(err)
	}

	const address uint16 = 0xC0

	// ATECC608x wake sequence
	for {
		fSCL := I2C.GetClockFrequency()
		I2C.SetClockFrequency(100_000)
		I2C.WriteAddress(0x00, []byte{0x01})
		I2C.SetClockFrequency(fSCL)
		time.Sleep(time.Microsecond * 1500)

		wake := make([]byte, 4)
		if _, err := I2C.ReadAddress(address, wake); err != nil {
			UART.WriteString(err.Error())
			UART.WriteString("\r\n")
			continue
		}

		if wake[0] == 0x4 && wake[1] == 0x11 && wake[2] == 0x33 && wake[3] == 0x43 {
			UART.WriteString("ATECC608 Woke!\r\n")
			return
		} else if wake[0] == 0x4 && wake[1] == 0x07 && wake[2] == 0xC4 && wake[3] == 0x40 {
			UART.WriteString("Self-test error!\r\n")
			return
		}
		UART.WriteString("retrying wake sequence\r\n")
	}
}
