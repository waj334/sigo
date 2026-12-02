//go:build atsame5x

package main

import (
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/can"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/hal/uart"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/reg/gclk"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x/reg/mclk"
)

var (
	CAN        = can.CAN0
	UART       = uart.UART5
	messageBuf = make([]byte, can.FrameLengthInBytes(can.DLC8))
)

func main() {
	atsamx5x.DefaultClocks()

	mclk.Mclk.Ahbmask.SetCan0(true)
	for !mclk.Mclk.Intflag.GetCkrdy() {
	}

	gclk.Gclk.Pchctrl[atsamx5x.GCLK_CAN0].SetChen(false)
	for gclk.Gclk.Pchctrl[atsamx5x.GCLK_CAN0].GetChen() {
	}
	gclk.Gclk.Pchctrl[atsamx5x.GCLK_CAN0].SetGen(gclk.RegisterPchctrlFieldGenEnumGclk1)
	gclk.Gclk.Pchctrl[atsamx5x.GCLK_CAN0].SetChen(true)
	for !gclk.Gclk.Pchctrl[atsamx5x.GCLK_CAN0].GetChen() {
	}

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

	if err := CAN.Configure(can.Config{
		TX:             pin.PA24,
		RX:             pin.PA23,
		TXQueueMode:    can.FIFOMode,
		TXNumElements:  1,
		TXDataLength:   can.DLC8,
		RX0NumElements: 1,
		RX0DataLength:  can.DLC8,
		StandardFilters: []can.Filter{
			{
				ID1:    1,
				ID2:    7,
				Type:   can.Range,
				Config: can.StoreInFIFO0,
			},
		},
		ExtendedFilters: []can.Filter{
			{
				ID1:    0xFF0,
				ID2:    0xFFF,
				Type:   can.Range,
				Config: can.StoreInFIFO0,
			},
		},
		StandardFilterMode: can.RejectAll,
		ExtendedFilterMode: can.RejectAll,
		FD:                 true,
		DataBitTiming: can.BitTiming{
			JumpWidth:         7,
			AfterSample:       7,
			BeforeSample:      20,
			Prescaler:         0,
			DelayCompensation: false,
		},
		NominalBitTiming: can.BitTiming{
			JumpWidth:    29,
			AfterSample:  29,
			BeforeSample: 88,
			Prescaler:    0,
		},
		OnNewMessage: func(fifo can.FIFO) {
			if frame, err := CAN.ReceiveFrame(fifo, messageBuf); err != nil {
				UART.WriteString(err.Error())
				UART.WriteString("\r\n")
			} else {
				if err = CAN.SendFrame(frame); err != nil {
					UART.WriteString(err.Error())
					UART.WriteString("\r\n")
				}
			}
		},
	}); err != nil {
		UART.WriteString(err.Error())
		UART.WriteString("\r\n")
		panic(err)
	}

	select {}
}
