package main

import (
	"context"
	"runtime"
	"time"
	"unsafe"
	"volatile"

	"pkg.si-go.dev/chip/platform/raspberrypi/rp2350"
	"pkg.si-go.dev/chip/platform/raspberrypi/rp2350/hal/pin"
	"pkg.si-go.dev/drivers/ipc"
	"pkg.si-go.dev/sigo/examples/raspberrypi/rp2350/amp-mixed/messages"
)

const (
	led         = pin.GPIO17
	armSCBCPUID = uintptr(0xE000ED00)
	armSCBCPACR = uintptr(0xE000ED88)
)

//sigo:section .ipc_shared
var sharedIPC messages.SharedLayout

func computeFNV1aWithHardFP(seq, operand uint32) uint32 {
	// Exercise Cortex-M33 hardfp FPv5 single-precision FPU alongside integer FNV-1a.
	x := float32(seq)*1.5 + 0.25
	if uint32(x*4.0) != seq*6+1 {
		return 0
	}
	h := uint32(2166136261) ^ operand
	for i := uint32(0); i < 32; i++ {
		h = (h ^ (seq + i)) * 16777619
	}
	return h
}

func main() {
	led.SetMode(pin.Output)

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

	cpuid := volatile.LoadUint32((*uint32)(unsafe.Pointer(armSCBCPUID)))
	cpacr := volatile.LoadUint32((*uint32)(unsafe.Pointer(armSCBCPACR)))
	ctx := context.Background()
	var gcRuns uint32

	for {
		cmd, err := cmdRx.Recv(ctx)
		if err != nil {
			break
		}

		resCh := make(chan uint32, 1)
		go func(s, op uint32) {
			resCh <- computeFNV1aWithHardFP(s, op)
		}(cmd.Seq, cmd.Operand)
		res := <-resCh

		runtime.GC()
		gcRuns++

		_ = telTx.Send(ctx, messages.Telemetry{
			Seq:       cmd.Seq,
			CoreID:    rp2350.HardwareCoreID(),
			MVendorID: cpacr,
			MISA:      cpuid,
			GCRuns:    gcRuns,
			Result:    res,
		})
	}

	for {
		rp2350.WaitForEvent()
	}
}
