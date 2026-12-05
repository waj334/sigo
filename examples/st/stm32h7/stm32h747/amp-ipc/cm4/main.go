package main

import (
	"context"
	"sync/atomic"

	cm4 "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm4"
	"pkg.si-go.dev/drivers/ipc"
	"pkg.si-go.dev/sigo/examples/st/stm32h7/stm32h747/amp-ipc/messages"
)

//sigo:section .ipc_shared
var sharedIPC messages.SharedSRAM4Layout

func main() {
	bell := &cm4.Doorbell{TxSemID: 2, RxSemID: 1}
	var reqRx ipc.Channel[messages.SensorRequest, *cm4.Doorbell]
	var respTx ipc.Channel[messages.SensorReading, *cm4.Doorbell]

	if err := reqRx.AttachConsumer(&sharedIPC.ReqRing.Header, sharedIPC.ReqRing.Slots[:], bell); err != nil {
		panic(err)
	}
	if err := respTx.InitProducer(&sharedIPC.RespRing.Header, sharedIPC.RespRing.Slots[:], bell); err != nil {
		panic(err)
	}
	atomic.StoreUint32(&sharedIPC.Status.CM4Ready, 0x434D3421)
	bell.Notify()

	ctx := context.Background()
	var processed uint32
	for {
		req, err := reqRx.Recv(ctx)
		if err != nil {
			continue
		}
		raw := uint32(req.ChannelID)*100 + (req.Seq & 0xFF)
		processed++
		atomic.StoreUint32(&sharedIPC.Status.CM4Processed, processed)
		_ = respTx.Send(ctx, messages.SensorReading{
			Seq:       req.Seq,
			RawValue:  raw,
			ScaledVal: raw * uint32(req.Scale),
		})
	}
}
