package messages

import "pkg.si-go.dev/drivers/ipc"

type SensorRequest struct {
	Seq       uint32
	ChannelID uint16
	Scale     uint16
}

type SensorReading struct {
	Seq       uint32
	RawValue  uint32
	ScaledVal uint32
}

// SharedTelemetry exposes live cross-core counters in non-cacheable SRAM4 (0x38000000)
// for real-time SWD/J-Link inspection alongside UART1 logs.
type SharedTelemetry struct {
	Magic        uint32 // 0x414D5037 ("AMP7") once CM7 initializes SRAM4
	CM4Ready     uint32 // 0x434D3421 ("CM4!") once CM4 attaches to IPC
	CM7Sent      uint32
	CM4Processed uint32
	CM7Verified  uint32
	Mismatches   uint32
	LastSeq      uint32
	LastScaled   uint32
}

// SharedSRAM4Layout is placed in D3 SRAM4 (0x38000000) via //sigo:section .ipc_shared
// in both the Cortex-M7 (Flash Bank 1) and Cortex-M4 (Flash Bank 2) images.
type SharedSRAM4Layout struct {
	Status   SharedTelemetry
	ReqRing  ipc.SharedRing16[SensorRequest]
	RespRing ipc.SharedRing16[SensorReading]
}
