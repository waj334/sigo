// Command uart echoes text over the header serial port of the EC Buying
// STM32H750VBT6 core board: USART1, TX on PA9 and RX on PA10, at 115200
// 8N1. Connect a 3.3 V USB-to-UART adapter (its RX to PA9, its TX to PA10,
// and GND). The LED toggles at the end of each line.
//
// Runtime output (println, panics) goes to the same port.
package main

import (
	"os"
	"strconv"

	"pkg.si-go.dev/board/ecbuying/stm32h750core"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal/uart"
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x3"
)

var buf [64]byte

func main() {
	hal.ConfigureClocks()
	stm32h750core.LED.SetMode(pin.Output)

	port := stm32h750core.UART
	if err := port.Configure(uart.Config{
		Enable:          true,
		ReceiveEnabled:  true,
		TransmitEnabled: true,
		Baud:            115200,
		TX:              stm32h750core.TX,
		RX:              stm32h750core.RX,
	}); err != nil {
		panic(err)
	}
	os.Stdout = port
	os.Stderr = port

	var num [20]byte
	_, _ = port.WriteString("\r\nSTM32H750 at ")
	_, _ = port.Write(strconv.AppendUint(num[:0], hal.CoreFrequencyHz()/1_000_000, 10))
	_, _ = port.WriteString(" MHz, revision 0x")
	_, _ = port.Write(strconv.AppendUint(num[:0], uint64(hal.Revision()), 16))
	_, _ = port.WriteString(". Type to echo.\r\n")

	for {
		n, err := port.Read(buf[:])
		if err != nil {
			println("uart read:", err.Error())
			continue
		}
		for _, c := range buf[:n] {
			if c == '\r' || c == '\n' {
				stm32h750core.LED.Toggle()
			}
		}
		_, _ = port.Write(buf[:n])
	}
}
