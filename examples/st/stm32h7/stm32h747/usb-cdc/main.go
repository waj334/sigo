package main

import (
	"fmt"
	"os"
	"runtime"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/uart"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7/hal/usb"
	"pkg.si-go.dev/drivers/usb/cdc"
)

var (
	usbRxBuf [256]byte
	usbTxBuf [256]byte
	echoBuf  [64]byte
	serial   cdc.Device[*usb.Controller]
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
	serial.Init(usb.USB2, cdc.Config{
		VendorID:     0x0483,
		ProductID:    0x5740,
		Manufacturer: "SiGo",
		Product:      "STM32H747 USB CDC",
		RXBuffer:     usbRxBuf[:],
		TXBuffer:     usbTxBuf[:],
	})
	if err := serial.Start(); err != nil {
		panic(err)
	}
	fmt.Println("USB CDC started")

	greeted := false
	for {
		if serial.Connected() && !greeted {
			greeted = true
			fmt.Println("USB CDC host connected")
			_, _ = serial.WriteString("Hello from STM32H747 USB CDC!\r\n")
		} else if !serial.Connected() && greeted {
			greeted = false
			fmt.Println("USB CDC host disconnected")
		}

		n, _ := serial.Read(echoBuf[:])
		if n > 0 {
			_, _ = serial.Write(echoBuf[:n])
		} else {
			runtime.Gosched()
		}
	}
}
