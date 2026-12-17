package main

import (
	"fmt"
	"os"
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamd21"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamd21/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamd21/hal/usb"
	"pkg.si-go.dev/drivers/arduino/bootloader"
	"pkg.si-go.dev/drivers/usb/cdc"
)

const led = pin.PA17 // Red user LED (D13) on Adafruit Feather M0 WiFi

var (
	usbRxBuf [128]byte
	usbTxBuf [256]byte
	serial   cdc.Device[*usb.Usb]
)

func init() {
	atsamd21.DefaultClocks()

	_ = bootloader.InitAutoReset(&serial, usb.USB, bootloader.Config{
		VendorID:     0x239A,
		ProductID:    0x800B,
		Manufacturer: "Adafruit",
		Product:      "Feather M0 WiFi (SiGo)",
		Magic:        bootloader.UF2Magic,
		RXBuffer:     usbRxBuf[:],
		TXBuffer:     usbTxBuf[:],
	})

	os.Stdin = &serial
	os.Stdout = &serial
	os.Stderr = &serial
}

func main() {
	led.SetMode(pin.Output)

	for {
		led.Set(true)
		fmt.Println("Feather M0 WiFi blink ON")
		time.Sleep(500 * time.Millisecond)

		led.Set(false)
		time.Sleep(500 * time.Millisecond)
	}
}
