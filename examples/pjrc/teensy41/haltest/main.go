// Command haltest validates the i.MX RT1062 startup, memory map (ITCM .fastcode,
// uncached DTCM globals/stack, cached OCRAM2 Go heap + GC, FlexSPI2 PSRAM
// probe), 600 MHz ARM / 150 MHz IPG clocks, fast GPIO6..9 + GPIO edge IRQs,
// GPT1 OneShot + PIT0 periodic timers, TRNG, calibrated 12-bit ADC1 & ADC2,
// FlexPWM, LPUART, LPSPI, LPI2C, and High-Speed 480 Mbit/s Dual-Serial USB1 on
// a PJRC Teensy 4.1 without requiring external jumper wires.
package main

import (
	"fmt"
	"runtime"
	"sync/atomic"
	"time"
	"unsafe"

	"pkg.si-go.dev/board/pjrc/teensy41"
	"pkg.si-go.dev/chip/arm/cortexm"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/adc"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/i2c"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/pwm"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/rng"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/spi"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/timer"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nxp/imxrt1062/hal/uart"
	"pkg.si-go.dev/chip/core/hal/usb"
)

var (
	dtcmGlobal uint32 = 0xA55A_1234
	passed     int
	failed     int
)

// fastAdd executes from zero-wait-state ITCM (0x00000020..0x0001FFFF).
//
//sigo:section .fastcode
//go:noinline
func fastAdd(a, b uint32) uint32 {
	return a*3 + b
}

func check(name string, ok bool, detail string) {
	if ok {
		passed++
		fmt.Printf("  PASS %-24s %s\r\n", name, detail)
	} else {
		failed++
		fmt.Printf("  FAIL %-24s %s\r\n", name, detail)
		println("FAIL", name, detail)
	}
}

func testClocksAndMemory() {
	cpu := imxrt1062.CPUFrequency()
	ipg := imxrt1062.IPGFrequency()
	check("clock.cpu.600mhz", cpu == 600_000_000, fmt.Sprintf("cpu=%d Hz ipg=%d Hz", cpu, ipg))

	// DTCM globals & MSP stack top + OCRAM2 goroutine stack.
	gAddr := uintptr(unsafe.Pointer(&dtcmGlobal))
	mspTop := cortexm.StackTop()
	var stackLocal uint32 = 0x1234
	sAddr := uintptr(unsafe.Pointer(&stackLocal))
	check("mem.dtcm.globals", gAddr >= imxrt1062.DTCMStart && gAddr < imxrt1062.DTCMEnd && dtcmGlobal == 0xA55A_1234,
		fmt.Sprintf("global=0x%08x val=0x%08x", uint32(gAddr), dtcmGlobal))
	check("mem.dtcm.msp_stack", mspTop > imxrt1062.DTCMStart && mspTop <= imxrt1062.DTCMEnd &&
		sAddr >= imxrt1062.OCRAM2Start && sAddr < imxrt1062.OCRAM2End,
		fmt.Sprintf("msp_top=0x%08x g_sp=0x%08x", uint32(mspTop), uint32(sAddr)))

	// ITCM .fastcode execution.
	got := fastAdd(100, 37)
	check("mem.itcm.fastcode", got == 337, fmt.Sprintf("fastAdd(100,37)=%d", got))

	// OCRAM2 Go heap + GC stress.
	buf := make([]uint32, 16384) // 64 KB
	hAddr := uintptr(unsafe.Pointer(&buf[0]))
	inOCRAM2 := hAddr >= imxrt1062.OCRAM2Start && hAddr < imxrt1062.OCRAM2End
	patternOK := true
	for i := range buf {
		buf[i] = uint32(i) ^ 0xCAFE_BABE
	}
	runtime.GC()
	for i := range buf {
		if buf[i] != (uint32(i) ^ 0xCAFE_BABE) {
			patternOK = false
			break
		}
	}
	check("mem.ocram2.heap", inOCRAM2 && patternOK, fmt.Sprintf("heap=0x%08x (64 KB + GC)", uint32(hAddr)))

	// FlexSPI2 optional PSRAM probe (0 bytes when unsoldered, 8/16 MB when populated).
	psramBytes := imxrt1062.InitPSRAM()
	psramOK := psramBytes == 0 || psramBytes == 8<<20 || psramBytes == 16<<20
	if psramBytes > 0 {
		p := unsafe.Slice((*uint32)(unsafe.Pointer(imxrt1062.PSRAMStart)), 1024)
		for i := range p {
			p[i] = uint32(i) ^ 0x55AA_F00F
		}
		for i := range p {
			if p[i] != (uint32(i) ^ 0x55AA_F00F) {
				psramOK = false
				break
			}
		}
	}
	check("mem.flexspi2.psram", psramOK, fmt.Sprintf("detected=%d B", psramBytes))
}

func testTimers() {
	// GPT2 Micros vs time.Sleep(10 ms).
	t0 := imxrt1062.Micros64()
	time.Sleep(10 * time.Millisecond)
	dt := imxrt1062.Micros64() - t0
	check("timer.systick_gpt2", dt >= 8_500 && dt <= 14_000, fmt.Sprintf("sleep(10ms)=%d us", dt))

	// GPT1 OneShot 2500 us alarm.
	var firedAt atomic.Uint64
	start := timer.GPT1.Tick()
	timer.GPT1.SetOneShot(start+2500, func(tick uint64) {
		firedAt.Store(tick)
	})
	deadline := imxrt1062.Micros() + 20_000
	for firedAt.Load() == 0 && int32(deadline-imxrt1062.Micros()) > 0 {
		runtime.Gosched()
	}
	elapsed := firedAt.Load() - start
	check("timer.gpt1.oneshot", firedAt.Load() != 0 && elapsed >= 2400 && elapsed <= 4000,
		fmt.Sprintf("delta=%d us", elapsed))

	// PIT0 periodic 1 ms callback.
	var pitCount atomic.Uint32
	err := timer.PIT0.StartPeriodic(time.Millisecond, func() {
		pitCount.Add(1)
	})
	time.Sleep(8 * time.Millisecond)
	timer.PIT0.Stop()
	c := pitCount.Load()
	check("timer.pit0.periodic", err == nil && c >= 5 && c <= 12, fmt.Sprintf("count=%d in 8ms", c))
}

func testGPIOAndIRQ() {
	// Self-test GPIO output + SION readback + rising-edge IRQ on D2 (no external wire needed because SION=1!).
	p := teensy41.D2
	p.SetMode(pin.Output)
	p.Low()
	imxrt1062.DelayMicros(5)
	lowOK := !p.Get()

	var edges atomic.Uint32
	p.SetInterrupt(pin.RisingEdge, func(_ pin.Pin) {
		edges.Add(1)
	})
	p.High()
	imxrt1062.DelayMicros(20)
	highOK := p.Get()
	p.Low()
	imxrt1062.DelayMicros(10)
	p.High()
	imxrt1062.DelayMicros(20)
	p.ClearInterrupt()
	p.SetMode(pin.Input)

	cnt := edges.Load()
	check("gpio.fast_io_sion", lowOK && highOK, fmt.Sprintf("low=%v high=%v", !lowOK, highOK))
	check("gpio.irq.rising", cnt == 2, fmt.Sprintf("edges=%d", cnt))
}

func testPWM() {
	// Configure FlexPWM4 Submodule 2A on D2 at 20 kHz, 25% duty, and sample live waveform via SION GPIO PSR!
	ch, err := pwm.ConfigurePin(teensy41.D2, pwm.PinConfig{Frequency: 20_000})
	if err != nil {
		check("pwm.flexpwm", false, err.Error())
		return
	}
	_ = ch.SetDuty(1, 4)
	ch.Enable(true)
	// Enable SION on D2's ALT1 mux so FlexPWM4 SM2OCTRL.PWMA_IN observes the live pad waveform!
	teensy41.D2.SetAltMux(1, true)
	imxrt1062.DelayMicros(200)

	highs := 0
	const samples = 2000
	for i := 0; i < samples; i++ {
		if ch.Input() {
			highs++
		}
		imxrt1062.DelayMicros(1)
	}
	ch.Enable(false)
	teensy41.D2.SetMode(pin.Input)

	pct := (highs * 100) / samples
	check("pwm.flexpwm.25pct", ch.Frequency() == 20_000 && pct >= 15 && pct <= 35,
		fmt.Sprintf("freq=%d Hz max=%d measured_duty=%d%%", ch.Frequency(), ch.Max(), pct))
}

func testADC() {
	err1 := adc.ADC1.Configure(adc.Config{Averaging: adc.Avg16})
	err2 := adc.ADC2.Configure(adc.Config{Averaging: adc.Avg16})
	check("adc.calibrate", err1 == nil && err2 == nil, fmt.Sprintf("adc1=%v adc2=%v", err1, err2))

	// Use internal pull-up vs pull-down on A0 (GPIO_AD_B1_02, shared by ADC1 & ADC2 ch 7) to verify rail readings!
	ch1, err := adc.ADC1.ConfigurePin(teensy41.A0)
	if err != nil {
		check("adc1.pulls", false, err.Error())
		return
	}
	teensy41.A0.SetPullMode(pin.PullUp)
	imxrt1062.DelayMicros(200)
	hi1, _ := adc.ADC1.ReadRaw(ch1)
	hi2, _ := adc.ADC2.ReadRaw(ch1)

	teensy41.A0.SetPullMode(pin.PullDown)
	imxrt1062.DelayMicros(200)
	lo1, _ := adc.ADC1.ReadRaw(ch1)
	lo2, _ := adc.ADC2.ReadRaw(ch1)

	teensy41.A0.SetMode(pin.Analog)
	check("adc1.pulls", hi1 > 3700 && lo1 < 350, fmt.Sprintf("pullup=%d pulldown=%d", hi1, lo1))
	check("adc2.pulls", hi2 > 3700 && lo2 < 350, fmt.Sprintf("pullup=%d pulldown=%d", hi2, lo2))
}

func testTRNG() {
	var b1, b2 [32]byte
	_, err1 := rng.TRNG.Read(b1[:])
	_, err2 := rng.TRNG.Read(b2[:])
	same := true
	ones := 0
	for i := range b1 {
		if b1[i] != b2[i] {
			same = false
		}
		for bit := 0; bit < 8; bit++ {
			if (b1[i]>>uint(bit))&1 != 0 {
				ones++
			}
		}
	}
	check("trng.entropy", err1 == nil && err2 == nil && !same && ones >= 80 && ones <= 176,
		fmt.Sprintf("ones=%d/256 w0=0x%08x", ones, rng.TRNG.Uint32()))
}

func testBusesAndUSB() {
	// LPUART6 configure & TX flush on D0/D1.
	uErr := teensy41.UART1.Configure(uart.Config{
		TX:   teensy41.TX1,
		RX:   teensy41.RX1,
		Baud: 115_200,
	})
	if uErr == nil {
		_, uErr = teensy41.UART1.WriteString("OK\r\n")
		_ = teensy41.UART1.Flush()
	}
	check("uart.lpuart6", uErr == nil, "115200 8N1 TX+Flush")

	// LPSPI4 configure & 4 MHz full-duplex transfer (with SDI internal pull-up -> reads 0xFF when unconnected).
	sErr := teensy41.SPI.Configure(spi.Config{
		SCK:    teensy41.SPISCK,
		SDO:    teensy41.SPIMOSI,
		SDI:    teensy41.SPIMISO,
		BaudHz: 4_000_000,
		Mode:   spi.Mode0,
	})
	var rx [4]byte
	if sErr == nil {
		sErr = teensy41.SPI.Transfer([]byte{0xA5, 0x5A, 0x00, 0xFF}, rx[:])
	}
	// Restore LED pin mode on D13 after LPSPI4 SCK check.
	teensy41.LED.SetMode(pin.Output)
	check("spi.lpspi4", sErr == nil, fmt.Sprintf("rx=%02x %02x %02x %02x", rx[0], rx[1], rx[2], rx[3]))

	// LPI2C1 configure at 400 kHz & probe unused address 0x7E -> must return ErrNACK cleanly without hanging.
	iErr := teensy41.I2C.Configure(i2c.Config{
		SCL:       teensy41.I2CSCL,
		SDA:       teensy41.I2CSDA,
		Frequency: 400_000,
	})
	var probeErr error
	if iErr == nil {
		probeErr = teensy41.I2C.Tx(0x7E, nil, nil)
	}
	check("i2c.lpi2c1.nack", iErr == nil && probeErr == i2c.ErrNACK,
		fmt.Sprintf("freq=%d Hz probe(0x7E)=%v", teensy41.I2C.Frequency(), probeErr))

	// High-Speed USB1 + Dual Serial CDC check.
	hs := teensy41.USB.Speed() == usb.HighSpeed
	cfg := teensy41.USBPorts.Configured()
	println("[debug] haltest stderr check on USB CDC port 2")
	check("usb.highspeed.dualcdc", hs && cfg && teensy41.USBPorts.Len() == 2,
		fmt.Sprintf("highSpeed=%v configured=%v uid=%016X", hs, cfg, imxrt1062.UniqueID()))
}

func main() {
	teensy41.LED.SetMode(pin.Output)
	teensy41.LED.High()

	// Wait up to 3 seconds for a host terminal to open USBSerial so test output is captured live.
	deadline := imxrt1062.Micros() + 3_000_000
	for !teensy41.USBSerial.Connected() && int32(deadline-imxrt1062.Micros()) > 0 {
		time.Sleep(10 * time.Millisecond)
	}
	time.Sleep(50 * time.Millisecond)

	fmt.Printf("\r\n=== Teensy 4.1 (i.MX RT1062) SiGo HAL Self-Test ===\r\n")
	println("[debug] === Teensy 4.1 HAL Self-Test starting ===")

	passed, failed = 0, 0
	testClocksAndMemory()
	testTimers()
	testGPIOAndIRQ()
	testPWM()
	testADC()
	testTRNG()
	testBusesAndUSB()

	fmt.Printf("=== RESULT: %d passed, %d failed ===\r\n", passed, failed)
	println("[debug] RESULT: passed=", passed, "failed=", failed)

	for {
		teensy41.LED.Toggle()
		if failed == 0 {
			for range 5 {
				teensy41.LED.Toggle()
				time.Sleep(100 * time.Millisecond)
			}
			time.Sleep(500 * time.Millisecond)
		} else {
			time.Sleep(100 * time.Millisecond)
		}
	}
}
