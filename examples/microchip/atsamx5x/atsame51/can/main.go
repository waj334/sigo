//go:build atsame5x

package main

import (
	"fmt"
	"os"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/can"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/uart"
)

var (
	bus        = can.CAN0
	messageBuf [8]byte
	stdFilters = [1]can.Filter{
		{ID1: 1, ID2: 7, Type: can.Range, Config: can.StoreInFIFO0},
	}
)

func init() {
	atsamx5x.DefaultClocks()

	if err := uart.UART5.Configure(uart.Config{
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

	os.Stdin = uart.UART5
	os.Stdout = uart.UART5
	os.Stderr = uart.UART5
}

func onCANMessage(fifo can.FIFO) {
	frame, err := bus.ReceiveFrame(fifo, messageBuf[:])
	if err != nil {
		return
	}
	_ = bus.SendFrame(frame)
}

func main() {
	if err := bus.Configure(can.Config{
		TX:                 pin.PA24,
		RX:                 pin.PA23,
		TXQueueMode:        can.FIFOMode,
		TXNumElements:      1,
		TXDataLength:       can.DLC8,
		RX0NumElements:     1,
		RX0DataLength:      can.DLC8,
		StandardFilters:    stdFilters[:],
		StandardFilterMode: can.RejectAll,
		ExtendedFilterMode: can.RejectAll,
		FD:                 true,
		DataBitTiming: can.BitTiming{
			JumpWidth:    7,
			AfterSample:  7,
			BeforeSample: 20,
		},
		NominalBitTiming: can.BitTiming{
			JumpWidth:    29,
			AfterSample:  29,
			BeforeSample: 88,
		},
		OnNewMessage: onCANMessage,
	}); err != nil {
		fmt.Println("CAN configure failed:", err)
		panic(err)
	}

	fmt.Println("CAN-FD echo ready")
	select {}
}
