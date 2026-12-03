package main

import (
	"fmt"
	"os"
	"time"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/i2c"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/uart"
)

const (
	// STM32CubeMX I2C timing values for a 120 MHz kernel clock.
	standardTiming     = 0x307075B1 // 100 kHz
	fastModePlusTiming = 0x301027FF // 1 MHz

	atecc608Addr = 0xC0

	ledR = pin.PI12
	ledG = pin.PJ13
)

var (
	bus       = i2c.I2C4
	wakePulse = [1]byte{0x00}
	wakeResp  [4]byte
)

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
	ledR.SetMode(pin.Output)
	ledG.SetMode(pin.Output)
	ledR.High()
	ledG.High()

	if err := bus.Configure(i2c.Config{
		Enabled:        true,
		SDA:            pin.PH12,
		SCL:            pin.PB6,
		ClockFrequency: 100_000,
		Timing:         standardTiming,
	}); err != nil {
		panic(err)
	}

	for {
		bus.SetTiming(100_000, standardTiming)
		_, _ = bus.WriteAddress(0x00, wakePulse[:])
		time.Sleep(1500 * time.Microsecond)
		bus.SetTiming(1_000_000, fastModePlusTiming)

		if _, err := bus.ReadAddress(atecc608Addr, wakeResp[:]); err != nil {
			fmt.Println("I2C read error:", err)
			time.Sleep(500 * time.Millisecond)
			continue
		}

		if wakeResp == [4]byte{0x04, 0x11, 0x33, 0x43} {
			fmt.Println("ATECC608 awake")
			ledG.Low()
			return
		}
		ledR.Low()
		fmt.Printf("Unexpected wake response: % x\r\n", wakeResp)
		time.Sleep(500 * time.Millisecond)
	}
}
