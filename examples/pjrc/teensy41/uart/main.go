// Command uart echoes text over Serial1 (LPUART6: RX1 on pin 0, TX1 on pin 1)
// of the PJRC Teensy 4.1 at 115200 8N1 while mirroring line activity to the
// USB debug port.
package main

import (
	"fmt"

	"pkg.si-go.dev/board/pjrc/teensy41"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/uart"
)

var buf [128]byte

func main() {
	teensy41.LED.SetMode(pin.Output)

	port := teensy41.UART1
	if err := port.Configure(uart.Config{
		TX:   teensy41.TX1,
		RX:   teensy41.RX1,
		Baud: 115_200,
	}); err != nil {
		panic(err)
	}

	banner := fmt.Sprintf("\r\nTeensy 4.1 LPUART6 (pins 0/1) at %d MHz. Type to echo.\r\n",
		imxrt1062.CPUFrequency()/1_000_000)
	_, _ = port.WriteString(banner)
	println("[debug] LPUART6 ready at 115200 8N1 on D0/D1")

	for {
		n, err := port.Read(buf[:])
		if err != nil {
			println("[debug] uart read error:", err.Error())
			continue
		}
		for _, c := range buf[:n] {
			if c == '\r' || c == '\n' {
				teensy41.LED.Toggle()
			}
		}
		_, _ = port.Write(buf[:n])
	}
}
