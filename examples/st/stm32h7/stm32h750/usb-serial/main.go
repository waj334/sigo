// Command usb-serial echoes text over the USB-C serial port of the FANKE
// FK750M1-VBT6 board.
//
// It avoids fmt to fit the 128 KB internal flash; programs that need more
// run from the QSPI flash, as the qspi-xip example does.
package main

import (
	"os"
	"strconv"

	"pkg.si-go.dev/board/fanke/fk750m1"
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
	fk750m1.LED.SetMode(pin.Output)

	if err := fk750m1.ConfigureUSBSerial(usbRxBuf[:], usbTxBuf[:]); err != nil {
		panic(err)
	}
	serial := &fk750m1.USBSerial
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
			fk750m1.LED.Toggle()
			_, _ = serial.Write(echoBuf[:n])
		}
	}
}
