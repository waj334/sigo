//go:build atsamx5x

package main

import (
	"time"

	"pkg.si-go.dev/chip/arm/cortexm"
	"pkg.si-go.dev/chip/arm/cortexm/platform/microchip/atsamx5x"
)

func main() {
	atsamx5x.DefaultClocks()

	cortexm.Semihosting.WriteString("Hello World\n")
	var input [128]byte
	for {
		count, err := cortexm.Semihosting.Read(input[:127])
		if err != nil {
			panic(err)
		}

		if count > 0 {
			cortexm.Semihosting.Write(input[:count])
			time.Sleep(time.Second)
		}
	}
}
