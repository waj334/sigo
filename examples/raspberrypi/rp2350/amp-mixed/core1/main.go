package main

import (
	"asm"
	"context"
	"runtime"
	"time"

	"pkg.si-go.dev/chip/platform/raspberrypi/rp2350"
	"pkg.si-go.dev/chip/platform/raspberrypi/rp2350/hal/pin"
	"pkg.si-go.dev/drivers/ipc"
	"pkg.si-go.dev/sigo/examples/raspberrypi/rp2350/amp-mixed/messages"
)

// led is the green channel of the active-low RGB LED on Plasma 2350 W.
const led = pin.GPIO17

//sigo:section .ipc_shared
var sharedIPC messages.SharedLayout

func readHazard3IDs() (vendor, arch, imp, misa uint32) {
	asm.Inline(`csrr {{vendor}}, mvendorid`, asm.Out(&vendor))
	asm.Inline(`csrr {{arch}}, marchid`, asm.Out(&arch))
	asm.Inline(`csrr {{imp}}, mimpid`, asm.Out(&imp))
	asm.Inline(`csrr {{misa}}, misa`, asm.Out(&misa))
	return
}

func computeFNV1a(seq, operand uint32) uint32 {
	h := uint32(2166136261) ^ operand
	for i := uint32(0); i < 32; i++ {
		h = (h ^ (seq + i)) * 16777619
	}
	return h
}

func main() {
	led.SetMode(pin.Output)

	// Blink the Plasma 2350 W RGB green LED from a concurrent Hazard3 goroutine.
	go func() {
		for {
			led.Toggle()
			time.Sleep(150 * time.Millisecond)
		}
	}()

	bell := &rp2350.SIODoorbell{Bit: 0}
	var cmdRx ipc.Channel[messages.Command, *rp2350.SIODoorbell]
	var telTx ipc.Channel[messages.Telemetry, *rp2350.SIODoorbell]

	if err := telTx.InitProducer(&sharedIPC.TelRing.Header, sharedIPC.TelRing.Slots[:], bell); err != nil {
		panic(err)
	}
	bell.Notify()

	if err := cmdRx.AttachConsumer(&sharedIPC.CmdRing.Header, sharedIPC.CmdRing.Slots[:], bell); err != nil {
		panic(err)
	}

	vendor, arch, imp, misa := readHazard3IDs()
	ctx := context.Background()
	var gcRuns uint32

	for {
		cmd, err := cmdRx.Recv(ctx)
		if err != nil {
			break
		}

		// Compute on a spawned worker goroutine and exercise Core 1's independent GC.
		resCh := make(chan uint32, 1)
		go func(s, op uint32) {
			resCh <- computeFNV1a(s, op)
		}(cmd.Seq, cmd.Operand)
		res := <-resCh

		runtime.GC()
		gcRuns++

		_ = telTx.Send(ctx, messages.Telemetry{
			Seq:       cmd.Seq,
			CoreID:    rp2350.HardwareCoreID(),
			MVendorID: vendor,
			MArchID:   arch,
			MImpID:    imp,
			MISA:      misa,
			GCRuns:    gcRuns,
			Result:    res,
		})
	}

	for {
		rp2350.WaitForEvent()
	}
}
