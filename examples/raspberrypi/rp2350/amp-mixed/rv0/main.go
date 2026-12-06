package main

import (
	"asm"
	"context"
	"fmt"
	"os"
	"runtime"
	"time"

	"pkg.si-go.dev/chip/platform/raspberrypi/rp2350"
	"pkg.si-go.dev/chip/platform/raspberrypi/rp2350/hal/usb"
	"pkg.si-go.dev/drivers/arduino/bootloader"
	"pkg.si-go.dev/drivers/ipc"
	"pkg.si-go.dev/drivers/usb/cdc"
	"pkg.si-go.dev/sigo/examples/raspberrypi/rp2350/amp-mixed/messages"
)

const core1VectorTable uintptr = 0x10080000

//sigo:section .ipc_shared
var sharedIPC messages.SharedLayout

var (
	usbRxBuf  [256]byte
	usbTxBuf  [512]byte
	usbSerial cdc.Device[*usb.DeviceController]
)

func init() {
	if err := bootloader.InitAutoReset(&usbSerial, &usb.Controller, bootloader.Config{
		VendorID:     0x2E8A,
		ProductID:    0x000F,
		Manufacturer: "SiGo",
		Product:      "RP2350 Mixed RISCV0+ARM1 AMP",
		RXBuffer:     usbRxBuf[:],
		TXBuffer:     usbTxBuf[:],
	}); err != nil {
		panic(err)
	}

	os.Stdin = &usbSerial
	os.Stdout = &usbSerial
	os.Stderr = &usbSerial
}

func readHazard3IDs() (vendor, arch, imp, misa uint32) {
	asm.Inline(`csrr {{vendor}}, mvendorid`, asm.Out(&vendor))
	asm.Inline(`csrr {{arch}}, marchid`, asm.Out(&arch))
	asm.Inline(`csrr {{imp}}, mimpid`, asm.Out(&imp))
	asm.Inline(`csrr {{misa}}, misa`, asm.Out(&misa))
	return
}

func fnv1a(seq, operand uint32) uint32 {
	h := uint32(2166136261) ^ operand
	for i := uint32(0); i < 32; i++ {
		h = (h ^ (seq + i)) * 16777619
	}
	return h
}

func main() {
	bell := &rp2350.SIODoorbell{Bit: 0}
	var cmdTx ipc.Channel[messages.Command, *rp2350.SIODoorbell]
	var telRx ipc.Channel[messages.Telemetry, *rp2350.SIODoorbell]

	if err := cmdTx.InitProducer(&sharedIPC.CmdRing.Header, sharedIPC.CmdRing.Slots[:], bell); err != nil {
		panic(err)
	}

	// Switch Core 1 to ARM Cortex-M33 via OTP.ARCHSEL + PSM warm reset and boot
	// the standalone Cortex-M33 Go firmware image at 0x10080000.
	launched := rp2350.LaunchCore1ARMImage(core1VectorTable)

	for i := 0; i < 20 && !usbSerial.Connected(); i++ {
		time.Sleep(100 * time.Millisecond)
	}

	vendor, arch, imp, misa := readHazard3IDs()

	if !launched {
		for {
			if usbSerial.Connected() {
				fmt.Printf("[RP2350 AMP RV0+ARM1] ERROR: Core 1 Cortex-M33 launch failed (core0_riscv=%v core1_riscv=%v)\r\n",
					rp2350.IsCoreRISCV(0), rp2350.IsCoreRISCV(1))
			}
			time.Sleep(500 * time.Millisecond)
		}
	}

	if err := telRx.AttachConsumer(&sharedIPC.TelRing.Header, sharedIPC.TelRing.Slots[:], bell); err != nil {
		panic(err)
	}

	var core0GCRuns uint32
	for seq := uint32(1); ; seq++ {
		operand := seq * 0x9E3779B9
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		err := cmdTx.Send(ctx, messages.Command{Seq: seq, Operand: operand})
		if err == nil {
			var reply messages.Telemetry
			reply, err = telRx.Recv(ctx)
			cancel()
			if err == nil {
				want := fnv1a(seq, operand)
				status := "OK"
				if reply.Seq != seq || reply.Result != want || reply.CoreID != 1 {
					status = "MISMATCH"
				}
				runtime.GC()
				core0GCRuns++
				if usbSerial.Connected() {
					fmt.Printf("[RP2350 AMP RV0+ARM1] seq=%d status=%s core0=Hazard3(hwcore=%d,riscv=%v,vendor=%#x,arch=%#x,imp=%#x,misa=%#08x,gc=%d) core1=ARM(hwcore=%d,riscv=%v,cpuid=%#08x,cpacr=%#08x,gc=%d) hash=%#08x\r\n",
						seq,
						status,
						rp2350.HardwareCoreID(),
						rp2350.IsCoreRISCV(0),
						vendor,
						arch,
						imp,
						misa,
						core0GCRuns,
						reply.CoreID,
						rp2350.IsCoreRISCV(1),
						reply.MISA,
						reply.MVendorID,
						reply.GCRuns,
						reply.Result,
					)
				}
			} else if usbSerial.Connected() {
				fmt.Printf("[RP2350 AMP RV0+ARM1] seq=%d Recv error: %v\r\n", seq, err)
			}
		} else {
			cancel()
			if usbSerial.Connected() {
				fmt.Printf("[RP2350 AMP RV0+ARM1] seq=%d Send error: %v\r\n", seq, err)
			}
		}
		time.Sleep(500 * time.Millisecond)
	}
}
