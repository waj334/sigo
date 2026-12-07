//go:build atsamx5x

package main

import (
	"fmt"
	"os"
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/i2c"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/uart"
)

const atecc608Addr uint16 = 0x60 // 7-bit

var (
	bus       = i2c.SERCOM4
	wakePulse = [1]byte{0x00}
	wakeResp  [4]byte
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
	if err := bus.Configure(i2c.Config{
		SDA:          pin.PB08,
		SCL:          pin.PB09,
		ClockSpeedHz: 100_000,
		MasterCode:   i2c.MasterCode1,
		Speed:        i2c.StandardAndFastMode,
	}); err != nil {
		panic(err)
	}

	for {
		_ = bus.Tx(0x00, wakePulse[:], nil)
		time.Sleep(1500 * time.Microsecond)

		if err := bus.Tx(atecc608Addr, nil, wakeResp[:]); err != nil {
			fmt.Println("I2C read error:", err)
			time.Sleep(500 * time.Millisecond)
			continue
		}

		if wakeResp == [4]byte{0x04, 0x11, 0x33, 0x43} {
			fmt.Println("ATECC608 awake")
			return
		}
		fmt.Printf("Unexpected wake response: % x\r\n", wakeResp)
		time.Sleep(500 * time.Millisecond)
	}
}
