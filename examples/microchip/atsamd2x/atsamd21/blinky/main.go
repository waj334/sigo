//go:build atsamd21

package main

import (
	"time"

	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamd21"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamd21/hal/pin"
)

var (
	LED = pin.PA17
)

func main() {
	atsamd21.DefaultClocks()

	LED.SetMode(pin.Output)
	LED.Set(true)

	blinkChan := make(chan struct{})
	blinkChan2 := make(chan struct{})

	go func() {
		for {
			time.Sleep(time.Millisecond * 500)
			blinkChan <- struct{}{}
			time.Sleep(time.Millisecond * 500)
			blinkChan2 <- struct{}{}
		}
	}()

	go func(blinkChan, blinkChan2 chan struct{}) {
		for {
			select {
			case <-blinkChan:
				LED.Toggle()
			case <-blinkChan2:
				LED.Toggle()
				time.Sleep(time.Millisecond * 100)
				LED.Toggle()
				time.Sleep(time.Millisecond * 100)
				LED.Toggle()
			}
		}
	}(blinkChan, blinkChan2)

	select {}
}
