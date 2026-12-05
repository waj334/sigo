package main

import (
	"context"

	"pkg.si-go.dev/chip/arm/cortexm"
	"pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an521"
	"pkg.si-go.dev/drivers/ipc"
	"pkg.si-go.dev/sigo/examples/qemu/mps2an521/amp-ipc/messages"
)

//sigo:section .ipc_shared
var sharedIPC messages.SharedLayout

func main() {
	bell := &mps2an521.MHUDoorbell{RemoteCore: 0}
	var cmdRx ipc.Channel[messages.Command, *mps2an521.MHUDoorbell]
	var telTx ipc.Channel[messages.Telemetry, *mps2an521.MHUDoorbell]

	if err := telTx.InitProducer(&sharedIPC.TelRing.Header, sharedIPC.TelRing.Slots[:], bell); err != nil {
		panic(err)
	}
	bell.Notify()

	if err := cmdRx.AttachConsumer(&sharedIPC.CmdRing.Header, sharedIPC.CmdRing.Slots[:], bell); err != nil {
		panic(err)
	}

	ctx := context.Background()
	for {
		cmd, err := cmdRx.Recv(ctx)
		if err != nil {
			break
		}
		res := cmd.Operand*cmd.Operand + 7
		_ = telTx.Send(ctx, messages.Telemetry{
			Seq:    cmd.Seq,
			CoreID: mps2an521.HardwareCoreID(),
			Result: res,
		})
	}

	for {
		cortexm.WFE()
	}
}
