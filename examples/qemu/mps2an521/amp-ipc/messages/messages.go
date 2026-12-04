package messages

import "pkg.si-go.dev/drivers/ipc"

type Command struct {
	Seq     uint32
	Op      uint32
	Operand uint32
}

type Telemetry struct {
	Seq    uint32
	CoreID uint32
	Result uint32
}

// SharedLayout lives at the start of the NOLOAD .ipc_shared SRAM section
// (0x80F00000 on mps2-an521) in both CPU0 and CPU1 AMP images.
type SharedLayout struct {
	CmdRing ipc.SharedRing16[Command]
	TelRing ipc.SharedRing16[Telemetry]
}
