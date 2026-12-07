package main

import (
	"time"

	_ "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/sdmmc"
)

const (
	ledR = pin.PI12
	ledG = pin.PJ13
	ledB = pin.PE3

	bleOn        = pin.PA10
	wifiOn       = pin.PB10
	wifiHostWake = pin.PI8

	sdioD0  = pin.PC8
	sdioD1  = pin.PC9
	sdioD2  = pin.PC10
	sdioD3  = pin.PC11
	sdioCLK = pin.PC12
	sdioCMD = pin.PD2
)

func main() {
	hal.ConfigureClocks()

	ledR.SetMode(pin.Output)
	ledG.SetMode(pin.Output)
	ledB.SetMode(pin.Output)
	ledR.High()
	ledG.High()
	ledB.Low()

	for _, p := range []pin.Pin{sdioD0, sdioD1, sdioD2, sdioD3, sdioCLK, sdioCMD} {
		p.SetSpeedMode(pin.VeryHighSpeed)
	}

	wifiHostWake.SetMode(pin.Input)
	wifiOn.SetMode(pin.Output)
	wifiOn.High()
	bleOn.SetMode(pin.Output)
	bleOn.High()

	time.Sleep(250 * time.Millisecond)

	if err := sdmmc.SDMMC1.Configure(sdmmc.Config{
		Enable: true,
		CK:     sdioCLK,
		Dn:     [8]pin.Pin{sdioD0, sdioD1, sdioD2, sdioD3},
		CMD:    sdioCMD,
	}); err != nil {
		showStatus(false)
	}

	if _, err := sdmmc.SDMMC1.SendCommand(sdmmc.Command{Class: sdmmc.CMD0}); err != nil {
		showStatus(false)
	}

	var resp sdmmc.Response
	var err error
	ready := false
	for retry := 0; retry < 1000; retry++ {
		resp, err = sdmmc.SDMMC1.SendCommand(sdmmc.Command{Class: sdmmc.CMD5, Argument: 0x00FF8000})
		if err == nil && (resp[0]>>31) != 0 {
			ready = true
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if !ready {
		showStatus(false)
	}

	resp, err = sdmmc.SDMMC1.SendCommand(sdmmc.Command{Class: sdmmc.CMD3})
	if err != nil {
		showStatus(false)
	}

	if _, err := sdmmc.SDMMC1.SendCommand(sdmmc.Command{Class: sdmmc.CMD7, Argument: resp[0] & 0xFFFF0000}); err != nil {
		showStatus(false)
	}

	showStatus(true)
}

func showStatus(ok bool) {
	ledB.High()
	if ok {
		ledR.High()
		ledG.Low()
	} else {
		ledR.Low()
		ledG.High()
	}
	select {}
}
