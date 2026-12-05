package main

import (
	"context"
	"fmt"

	"pkg.si-go.dev/chip/arm/cortexm/platform/qemu/mps2an521"
	"pkg.si-go.dev/drivers/ipc"
	"pkg.si-go.dev/sigo/examples/qemu/mps2an521/amp-ipc/messages"
)

//sigo:section .ipc_shared
var sharedIPC messages.SharedLayout

func main() {
	fmt.Println("[CPU0] Initializing AMP shared-memory IPC rings...")

	bell := &mps2an521.MHUDoorbell{RemoteCore: 1}
	var cmdTx ipc.Channel[messages.Command, *mps2an521.MHUDoorbell]
	var telRx ipc.Channel[messages.Telemetry, *mps2an521.MHUDoorbell]

	if err := cmdTx.InitProducer(&sharedIPC.CmdRing.Header, sharedIPC.CmdRing.Slots[:], bell); err != nil {
		panic(err)
	}

	// Release CPU1 (vector table at 0x10200000).
	mps2an521.ReleaseCPU1(0x10200000)

	if err := telRx.AttachConsumer(&sharedIPC.TelRing.Header, sharedIPC.TelRing.Slots[:], bell); err != nil {
		panic(err)
	}

	ctx := context.Background()
	for seq := uint32(1); seq <= 8; seq++ {
		if err := cmdTx.Send(ctx, messages.Command{Seq: seq, Op: 1, Operand: seq * 12}); err != nil {
			panic(err)
		}
		reply, err := telRx.Recv(ctx)
		if err != nil {
			panic(err)
		}
		fmt.Printf("[CPU0] seq=%d <- CPU%d result=%d\n", reply.Seq, reply.CoreID, reply.Result)
	}
	cmdTx.Close()
	fmt.Println("[CPU0] AMP IPC exchange complete.")
}
