// Command usb-serial echoes text over the USB-C serial port of the EC Buying
// STM32H750VBT6 core board.
//
// It avoids fmt to fit the 128 KB internal flash; programs that need more
// build for the stm32h750vb-qspi target and run from the QSPI flash.
package main

import (
	"os"
	"strconv"

	"pkg.si-go.dev/board/ecbuying/stm32h750core"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7/hal/pin"
	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x3"
)

var (
	usbRxBuf [256]byte
	usbTxBuf [256]byte
	echoBuf  [64]byte
)

func main() {
	hal.ConfigureClocks()
	stm32h750core.LED.SetMode(pin.Output)

	if err := stm32h750core.ConfigureUSBSerial(usbRxBuf[:], usbTxBuf[:]); err != nil {
		panic(err)
	}
	serial := &stm32h750core.USBSerial
	os.Stdout = serial
	os.Stderr = serial

	greeted := false
	for {
		if !serial.Connected() {
			greeted = false
			continue
		}
		if !greeted {
			greeted = true
			var num [20]byte
			_, _ = serial.WriteString("STM32H750 at ")
			_, _ = serial.Write(strconv.AppendUint(num[:0], hal.CoreFrequencyHz()/1_000_000, 10))
			_, _ = serial.WriteString(" MHz, revision 0x")
			_, _ = serial.Write(strconv.AppendUint(num[:0], uint64(hal.Revision()), 16))
			_, _ = serial.WriteString(". Type to echo.\r\n")
		}
		n, _ := serial.Read(echoBuf[:])
		if n > 0 {
			stm32h750core.LED.Toggle()
			_, _ = serial.Write(echoBuf[:n])
		}
	}
}
