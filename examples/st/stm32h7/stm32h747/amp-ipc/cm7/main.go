package main

import (
	"context"
	"fmt"
	"os"
	"sync/atomic"
	"time"
	"unsafe"
	"volatile"

	cm7 "pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/cm7"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/st/stm32h7x7/hal/uart"
	"pkg.si-go.dev/drivers/ipc"
	"pkg.si-go.dev/sigo/examples/st/stm32h7/stm32h747/amp-ipc/messages"
)

//sigo:section .ipc_shared
var sharedIPC messages.SharedSRAM4Layout

// preinit scrubs the shared SRAM4 IPC block immediately out of reset before
// either core completes .bss initialization (ensuring stale RingMagic values
// from prior warm resets never cause premature AttachConsumer wakeups).
//
//sigo:export _preinit
func preinit() {
	const words = unsafe.Sizeof(messages.SharedSRAM4Layout{}) / 4
	base := uintptr(0x38000000)
	for i := uintptr(0); i < words; i++ {
		volatile.StoreUint32((*uint32)(unsafe.Pointer(base+i*4)), 0)
	}
}

const (
	gigaLedGreen = pin.PJ13
	gigaLedBlue  = pin.PE3
)

func init() {
	// Mark shared D3 SRAM4 (0x38000000, 64 KB) non-cacheable & shareable before IPC init.
	cm7.ConfigureSharedSRAM4MPU()
	hal.ConfigureClocks()
	hal.SetDefaultFrequencies()

	gigaLedGreen.SetMode(pin.Output)
	gigaLedBlue.SetMode(pin.Output)

	uart.USART1.Configure(uart.Config{
		Enable:          true,
		TX:              pin.PA9,
		RX:              pin.PB7,
		Baud:            115_200,
		CharacterSize:   8,
		NumStopBits:     1,
		ReceiveEnabled:  true,
		TransmitEnabled: true,
	})
	os.Stdout = uart.USART1
	os.Stderr = uart.USART1
}

func main() {
	atomic.StoreUint32(&sharedIPC.Status.Magic, 0x414D5037)
	fmt.Println("[CM7] Initializing SRAM4 + HSEM AMP IPC...")

	bell := &cm7.Doorbell{TxSemID: 1, RxSemID: 2}
	var reqTx ipc.Channel[messages.SensorRequest, *cm7.Doorbell]
	var respRx ipc.Channel[messages.SensorReading, *cm7.Doorbell]

	if err := reqTx.InitProducer(&sharedIPC.ReqRing.Header, sharedIPC.ReqRing.Slots[:], bell); err != nil {
		panic(err)
	}

	// Boot Cortex-M4 (Flash Bank 2 @ 0x08100000).
	cm7.BootCM4()

	if err := respRx.AttachConsumer(&sharedIPC.RespRing.Header, sharedIPC.RespRing.Slots[:], bell); err != nil {
		panic(err)
	}
	gigaLedGreen.High()
	fmt.Println("[CM7] Cortex-M4 attached to SRAM4 IPC channel!")

	ctx := context.Background()
	var verified, mismatches uint32
	for seq := uint32(1); ; seq++ {
		chID := uint16(seq & 3)
		const scale uint16 = 10
		_ = reqTx.Send(ctx, messages.SensorRequest{
			Seq:       seq,
			ChannelID: chID,
			Scale:     scale,
		})
		atomic.StoreUint32(&sharedIPC.Status.CM7Sent, seq)

		reading, err := respRx.Recv(ctx)
		if err != nil {
			panic(err)
		}

		wantRaw := uint32(chID)*100 + (seq & 0xFF)
		wantScaled := wantRaw * uint32(scale)
		if reading.Seq != seq || reading.RawValue != wantRaw || reading.ScaledVal != wantScaled {
			mismatches++
			atomic.StoreUint32(&sharedIPC.Status.Mismatches, mismatches)
		} else {
			verified++
			atomic.StoreUint32(&sharedIPC.Status.CM7Verified, verified)
		}
		atomic.StoreUint32(&sharedIPC.Status.LastSeq, reading.Seq)
		atomic.StoreUint32(&sharedIPC.Status.LastScaled, reading.ScaledVal)
		gigaLedBlue.Toggle()

		fmt.Printf("[CM7] seq=%d raw=%d scaled=%d cm4_processed=%d mismatches=%d\r\n",
			reading.Seq,
			reading.RawValue,
			reading.ScaledVal,
			atomic.LoadUint32(&sharedIPC.Status.CM4Processed),
			atomic.LoadUint32(&sharedIPC.Status.Mismatches),
		)
		time.Sleep(250 * time.Millisecond)
	}
}
