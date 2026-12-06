package messages

import "pkg.si-go.dev/drivers/ipc"

type Command struct {
	Seq     uint32
	Operand uint32
}

type Telemetry struct {
	Seq       uint32
	CoreID    uint32
	MVendorID uint32
	MArchID   uint32
	MImpID    uint32
	MISA      uint32
	GCRuns    uint32
	Result    uint32
}

// SharedLayout resides in the 8 KB NOLOAD .ipc_shared SRAM8-9 region
// (0x20080000..0x20082000) shared between ARM Cortex-M33 (Core 0) and
// Hazard3 RISC-V (Core 1).
type SharedLayout struct {
	CmdRing ipc.SharedRing16[Command]
	TelRing ipc.SharedRing16[Telemetry]
}
