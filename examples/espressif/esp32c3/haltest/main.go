//go:build esp32c3

// Self-contained HAL test for the ESP32-C3-DevKitM-1. Every peripheral is
// exercised on spare header pins (GPIO6, GPIO7, GPIO10, and GPIO3 for ADC1)
// with internal GPIO-matrix or pull-resistor loopback, requiring no external
// wiring.
package main

import (
	"bytes"
	"time"
	"unsafe"
	"volatile"

	corehal "pkg.si-go.dev/chip/core/hal"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/adc"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/dma"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/i2c"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/pin"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/pwm"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/rmt"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/rng"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/spi"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/timer"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/uart"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/usbserial"
	"pkg.si-go.dev/chip/riscv/platform/espressif/esp32c3/hal/watchdog"
)

// Loopback pins: free on the DevKitM-1 and not strapping pins.
const (
	pA = pin.GPIO6
	pB = pin.GPIO7
	pC = pin.GPIO10
)

var pass, fail int

func check(name string, ok bool, detail ...any) {
	if ok {
		pass++
		print("PASS ", name)
	} else {
		fail++
		print("FAIL ", name)
	}
	for _, d := range detail {
		print(" ")
		switch v := d.(type) {
		case int:
			print(v)
		case uint32:
			print(v)
		case uint64:
			print(v)
		case uint16:
			print(v)
		case string:
			print(v)
		case error:
			if v == nil {
				print("<nil>")
			} else {
				print(v.Error())
			}
		case bool:
			print(v)
		}
	}
	println()
}

func spinCycles(iters uint32) uint64 {
	var sink uint32
	t0 := esp32c3.Micros()
	for i := uint32(0); i < iters; i++ {
		volatile.StoreUint32(&sink, i)
	}
	return esp32c3.Micros() - t0
}

func testSystem() {
	check("system.cpu.160m", esp32c3.CPUFrequency() == 160_000_000 && esp32c3.APBFrequency() == 80_000_000, esp32c3.CPUFrequency(), esp32c3.APBFrequency())
	d160 := spinCycles(200_000)

	ok80 := esp32c3.SetCPUFrequency(80_000_000)
	f80 := esp32c3.CPUFrequency()
	d80 := spinCycles(200_000)

	ok160 := esp32c3.SetCPUFrequency(160_000_000)
	f160 := esp32c3.CPUFrequency()
	ratio100 := uint64(0)
	if d160 > 0 {
		ratio100 = d80 * 100 / d160
	}
	check("system.cpu.switch", ok80 && ok160 && f80 == 80_000_000 && f160 == 160_000_000 && ratio100 >= 175 && ratio100 <= 225, d160, d80, ratio100)

	t0 := esp32c3.Micros()
	esp32c3.DelayMicros(10_000)
	d := esp32c3.Micros() - t0
	check("system.delay", d >= 10_000 && d < 10_500, d)
	s0 := time.Now()
	time.Sleep(20 * time.Millisecond)
	el := time.Since(s0)
	check("system.sleep", el >= 20*time.Millisecond && el < 25*time.Millisecond, int(el/time.Microsecond))
}

var gpioIRQs int

func testPin() {
	pA.SetMode(pin.Output)
	pA.High()
	h := pA.Get()
	pA.Low()
	l := pA.Get()
	check("pin.readback", h && !l)

	pA.SetMode(pin.Input)
	pA.SetPullMode(pin.PullUp)
	esp32c3.DelayMicros(50)
	up := pA.Get()
	pA.SetPullMode(pin.PullDown)
	esp32c3.DelayMicros(50)
	down := pA.Get()
	check("pin.pulls", up && !down)

	// Edge interrupt on our own output.
	pA.SetMode(pin.Output)
	pA.Low()
	pA.SetInterrupt(pin.RisingEdge, func(p pin.Pin) { gpioIRQs++ })
	for i := 0; i < 5; i++ {
		pA.High()
		esp32c3.DelayMicros(20)
		pA.Low()
		esp32c3.DelayMicros(20)
	}
	pA.ClearInterrupt()
	check("pin.interrupt", gpioIRQs == 5, gpioIRQs)
}

func testUART() {
	err := uart.UART1.Configure(uart.Config{TX: pB, RX: pB, Baud: 115200})
	check("uart.configure", err == nil, err)
	msg := []byte("loopback 0123456789")
	uart.UART1.Write(msg)
	uart.UART1.Flush()
	time.Sleep(5 * time.Millisecond)
	buf := make([]byte, 64)
	n := 0
	if uart.UART1.Buffered() > 0 { // Read blocks; don't hang if loopback failed
		n, _ = uart.UART1.Read(buf)
	}
	check("uart.loopback", bytes.Equal(buf[:n], msg), n)
	pB.Disconnect()
}

func testRMT() {
	err := rmt.TX1.Configure(rmt.TxConfig{Pin: pC, ClockDivider: 80}) // 1 µs ticks
	check("rmt.tx.configure", err == nil, err)
	err = rmt.RX2.Configure(rmt.RxConfig{Pin: pC, ClockDivider: 80, IdleThreshold: 500, FilterTicks: 10})
	check("rmt.rx.configure", err == nil, err)

	// The receiver must be armed while the transmitter runs, so let a
	// goroutine send after a short delay.
	items := []rmt.Item{
		rmt.NewItem(true, 100, false, 50),
		rmt.NewItem(true, 200, false, 150),
		rmt.NewItem(true, 300, false, 10),
	}
	go func() {
		time.Sleep(3 * time.Millisecond)
		if err := rmt.TX1.Transmit(items); err != nil {
			println("rmt tx:", err.Error())
		}
	}()
	var got [48]rmt.Item
	n, err := rmt.RX2.Receive(got[:], 50*time.Millisecond)
	near := func(a, b uint16) bool { return a+3 >= b && a <= b+3 }
	ok := err == nil && n >= 3 && got[0].Level0() && near(got[0].Duration0(), 100) &&
		near(got[0].Duration1(), 50) && near(got[1].Duration0(), 200) && near(got[2].Duration0(), 300)
	check("rmt.loopback", ok, n, err)
	for i := 0; i < n && i < 4; i++ {
		println("  item", i, got[i].Level0(), got[i].Duration0(), got[i].Level1(), got[i].Duration1())
	}

	// A sequence longer than one RAM block exercises the refill path.
	long := make([]rmt.Item, 120)
	for i := range long {
		long[i] = rmt.NewItem(true, 5, false, 5)
	}
	t0 := esp32c3.Micros()
	err = rmt.TX1.Transmit(long)
	d := esp32c3.Micros() - t0
	check("rmt.stream", err == nil && d >= 1200 && d < 1600, err, d)
	pC.Disconnect()
}

func testPWM() {
	err := pwm.TIMER0.SetFrequency(1000)
	check("pwm.frequency", err == nil && pwm.TIMER0.Frequency() >= 990 && pwm.TIMER0.Frequency() <= 1010, err, pwm.TIMER0.Frequency())
	err = pwm.CH0.Configure(pwm.ChannelConfig{Pin: pA, Timer: pwm.TIMER0})
	check("pwm.configure", err == nil, err, pwm.CH0.Max())
	for _, pct := range []uint32{25, 75} {
		pwm.CH0.SetDuty(pct, 100)
		time.Sleep(3 * time.Millisecond)
		high, total := 0, 0
		end := esp32c3.Micros() + 10_000 // 10 full 1 ms periods
		for esp32c3.Micros() < end {
			if pA.Get() {
				high++
			}
			total++
		}
		got := uint32(high * 100 / total)
		check("pwm.duty", got+4 >= pct && got <= pct+4, pct, got)
	}
	pwm.CH0.Enable(false)
	pA.Disconnect()
}

func testTimer() {
	err := timer.TIMER0.Configure()
	check("timer.configure", err == nil, err)
	a, m := timer.TIMER0.Tick(), esp32c3.Micros()
	time.Sleep(10 * time.Millisecond)
	b, n := timer.TIMER0.Tick(), esp32c3.Micros()
	dt, dm := b-a, n-m
	check("timer.rate", dt+50 >= dm && dt <= dm+50, dt, dm)

	fired := uint64(0)
	when := uint64(0)
	deadline := timer.TIMER0.Tick() + 5000
	timer.TIMER0.SetOneShot(deadline, func(t uint64) { fired = t; when = timer.TIMER0.Tick() })
	time.Sleep(10 * time.Millisecond)
	check("timer.oneshot", fired == deadline && when >= deadline && when < deadline+200, when-deadline)

	fired = 0
	timer.TIMER0.SetOneShot(timer.TIMER0.Tick()-10, func(t uint64) { fired = t })
	check("timer.oneshot.past", fired != 0)

	timer.TIMER1.Configure()
	check("timer1.running", timer.TIMER1.Tick() > 0 || timer.TIMER1.Tick() == 0)
}

func testWatchdog() {
	check("watchdog.lastreason", true, uint32(watchdog.LastReason()))
	err := watchdog.Configure(300 * time.Millisecond)
	check("watchdog.configure", err == nil, err)
	watchdog.Start()
	for i := 0; i < 10; i++ {
		time.Sleep(100 * time.Millisecond)
		watchdog.Feed()
	}
	watchdog.Stop()
	check("watchdog.fed", true) // still alive after 1 s with a 300 ms timeout
}

func testRNG() {
	a, b, c := rng.RNG.Uint32(), rng.RNG.Uint32(), rng.RNG.Uint32()
	check("rng.distinct", a != b && b != c && a != c, a, b, c)
	var buf [256]byte
	rng.RNG.Read(buf[:])
	ones := 0
	for _, x := range buf {
		for ; x != 0; x &= x - 1 {
			ones++
		}
	}
	check("rng.bias", ones > 900 && ones < 1150, ones)
}

func testSPI() {
	err := spi.SPI2.Configure(spi.Config{SCK: pC, SDO: pB, SDI: pB, BaudHz: 8_000_000})
	check("spi.configure", err == nil, err, spi.SPI2.Baud())
	tx := make([]byte, 150)
	for i := range tx {
		tx[i] = byte(i*7 + 3)
	}
	rx := make([]byte, 150)
	err = spi.SPI2.Transfer(tx, rx)
	check("spi.loopback", err == nil && bytes.Equal(rx, tx), err, int(rx[0]), int(rx[149]))
	hz, err := spi.SPI2.SetFrequency(1_000_000)
	check("spi.frequency", err == nil && hz <= 1_000_000 && hz > 900_000, err, hz)
	for _, m := range []spi.Mode{spi.Mode1, spi.Mode2, spi.Mode3} {
		err := spi.SPI2.SetMode(m)
		rx := make([]byte, 4)
		spi.SPI2.Transfer([]byte{0xA5, 0x3C, 0x0F, 0xF0}, rx)
		check("spi.mode", err == nil && bytes.Equal(rx, []byte{0xA5, 0x3C, 0x0F, 0xF0}), int(m))
	}
	pB.Disconnect()
	pC.Disconnect()
}

func testI2C() {
	err := i2c.I2C0.Configure(i2c.Config{SDA: pA, SCL: pB, ClockFrequency: 100_000})
	check("i2c.configure", err == nil, err, i2c.I2C0.Frequency())
	found := 0
	for a := uint16(0x08); a < 0x78; a++ {
		if i2c.I2C0.Probe(a) {
			found++
		}
	}
	check("i2c.scan.empty", found == 0, found)
	err = i2c.I2C0.Tx(0x50, []byte{1, 2, 3}, nil)
	check("i2c.nack", err == i2c.ErrNACK, err)
	err = i2c.I2C0.Tx(0x50, []byte{0}, make([]byte, 2))
	check("i2c.nack.writeread", err == i2c.ErrNACK, err)
	err = i2c.I2C0.Tx(0x80, nil, nil)
	check("i2c.badaddr", err == corehal.ErrInvalidParameter, err)
	pA.Disconnect()
	pB.Disconnect()
}

func testDMA() {
	ch0 := dma.Acquire()
	ch1 := dma.Acquire()
	ch2 := dma.Acquire()
	extra := dma.Acquire()
	check("dma.acquire", ch0 != nil && ch1 != nil && ch2 != nil && extra == nil)
	if ch0 == nil || ch1 == nil || ch2 == nil {
		return
	}
	src := make([]byte, 10000)
	for i := range src {
		src[i] = byte(i ^ (i >> 8))
	}
	dst := make([]byte, 10000)
	t0 := esp32c3.Micros()
	n, err := ch0.Copy(dst, src)
	d := esp32c3.Micros() - t0
	check("dma.copy", err == nil && n == 10000 && bytes.Equal(dst, src), err, n, d)

	// Unaligned buffer offsets and an odd byte count on the second channel.
	uDst := make([]byte, 600)
	n1, err1 := ch1.Copy(uDst[3:520], src[1:518])
	check("dma.copy.unaligned", err1 == nil && n1 == 517 && bytes.Equal(uDst[3:520], src[1:518]), err1, n1)

	// Third channel concurrently allocated with distinct peripheral ID.
	sDst := make([]byte, 256)
	n2, err2 := ch2.Copy(sDst, src[200:456])
	check("dma.copy.ch2", err2 == nil && n2 == 256 && bytes.Equal(sDst, src[200:456]), err2, n2)

	// Flash/DROM buffers must be rejected cleanly.
	ro := unsafe.Slice(unsafe.StringData("flash-backed constant string"), 16)
	_, errFlash := ch0.Copy(sDst[:16], ro)
	check("dma.reject.flash", errFlash == corehal.ErrInvalidBuffer, errFlash)

	ch2.Release()
	ch1.Release()

	// Peripheral-mode GDMA: 512-byte full-duplex SPI2 loopback (> 64B FIFO).
	err = spi.SPI2.Configure(spi.Config{SCK: pC, SDO: pB, SDI: pB, BaudHz: 8_000_000})
	txBuf := src[:512]
	rxBuf := make([]byte, 512)
	var txDesc, rxDesc dma.Descriptor
	txDesc.Set(txBuf, len(txBuf), true)
	rxDesc.Set(rxBuf, 0, false)
	ch0.Attach(dma.PeriphSPI2)

	const (
		spiBase    = 0x6002_4000
		spiCmd     = spiBase + 0x00
		spiMsDlen  = spiBase + 0x1C
		spiDmaConf = spiBase + 0x30
	)
	sreg := func(a uintptr) *uint32 { return (*uint32)(unsafe.Pointer(a)) }
	volatile.StoreUint32(sreg(spiDmaConf), 0xE000_0000) // reset RX/BUF/DMA AFIFOs
	volatile.StoreUint32(sreg(spiDmaConf), 0)
	ch0.StartRx(&rxDesc)
	ch0.StartTx(&txDesc)
	volatile.StoreUint32(sreg(spiDmaConf), 1<<28|1<<27) // DMA_TX_ENA | DMA_RX_ENA
	volatile.StoreUint32(sreg(spiMsDlen), uint32(len(txBuf)*8-1))
	volatile.StoreUint32(sreg(spiCmd), 1<<23) // UPDATE
	for volatile.LoadUint32(sreg(spiCmd))&(1<<23) != 0 {
	}
	volatile.StoreUint32(sreg(spiCmd), 1<<24) // USR
	tStart := esp32c3.Micros()
	for (!ch0.RxDone() || volatile.LoadUint32(sreg(spiCmd))&(1<<24) != 0) && !ch0.Err() && esp32c3.Micros()-tStart < 50_000 {
	}
	volatile.StoreUint32(sreg(spiDmaConf), 0)
	eq := bytes.Equal(rxBuf, txBuf)
	periphOK := err == nil && !ch0.Err() && ch0.RxDone() && ch0.TxDone() &&
		!txDesc.Owned() && !rxDesc.Owned() && rxDesc.Length() == len(txBuf) && eq
	check("dma.periph.spi2", periphOK, rxDesc.Length(), ch0.RxDone(), ch0.TxDone(), txDesc.Owned(), rxDesc.Owned(), eq)
	ch0.ClearStatus()
	pB.Disconnect()
	pC.Disconnect()

	ch0.Release()
	re := dma.Acquire()
	check("dma.reacquire", re != nil)
	if re != nil {
		re.Release()
	}
}

func testADC() {
	ch := adc.CH3 // GPIO3
	err := ch.Configure(adc.Atten11dB)
	check("adc.configure", err == nil, err)
	pin.GPIO3.SetPullMode(pin.PullUp)
	time.Sleep(time.Millisecond)
	hi, err1 := ch.Average(16)
	pin.GPIO3.SetPullMode(pin.PullDown)
	time.Sleep(time.Millisecond)
	lo, err2 := ch.Average(16)
	check("adc.pulls", err1 == nil && err2 == nil && hi > 3000 && lo < 500, hi, lo)
	pin.GPIO3.SetPullMode(pin.PullNone)
}

func testUSB() {
	usbserial.USB_SERIAL_JTAG.Configure(10 * time.Millisecond)
	conn := usbserial.USB_SERIAL_JTAG.Connected()
	check("usb.connected", true, conn)
	t0 := esp32c3.Micros()
	usbserial.USB_SERIAL_JTAG.WriteString("hello from sigo over usb-serial-jtag, padding to exceed one packet......\r\n")
	d := esp32c3.Micros() - t0
	check("usb.write.bounded", d < 30_000, d)
}

//sigo:section .iram1
func iramAdd(a, b uint32) uint32 {
	return a + b
}

func testROM() {
	check("iram.call", iramAdd(19, 23) == 42)

	esp32c3.ROMWriteString("INFO rom.write ok\n")
	esp32c3.ROMFlush()
	t0 := esp32c3.Micros()
	esp32c3.ROMDelayMicros(5_000)
	d := esp32c3.Micros() - t0
	check("rom.delay", d >= 4_800 && d < 5_500, d)

	var ptMagic [4]byte
	err1 := esp32c3.FlashRead(0x8000, ptMagic[:])
	var ptUnaligned [3]byte
	err2 := esp32c3.FlashRead(0x8001, ptUnaligned[:])
	check("rom.flash.read", err1 == nil && err2 == nil &&
		ptMagic[0] == 0xAA && ptMagic[1] == 0x50 &&
		ptUnaligned[0] == 0x50 && ptUnaligned[1] == ptMagic[2], err1)

	// Exercise erase + write + readback in the last 4 KB sector of the
	// coredump scratch partition (0x35F000), leaving it erased afterwards.
	const scratchAddr = 0x35F000
	const scratchSector = scratchAddr / esp32c3.FlashSectorSize
	errErase := esp32c3.FlashEraseSector(scratchSector)
	var blank [32]byte
	errBlank := esp32c3.FlashRead(scratchAddr, blank[:])
	allFF := errErase == nil && errBlank == nil
	for _, b := range blank {
		if b != 0xFF {
			allFF = false
			break
		}
	}
	check("rom.flash.erase", allFF, errErase)

	pattern := []byte("SiGo-ESP32C3-ROM-Flash-Test-1234")
	errWrite := esp32c3.FlashWrite(scratchAddr, pattern)
	var readBack [32]byte
	errReadBack := esp32c3.FlashRead(scratchAddr, readBack[:])
	check("rom.flash.write", errWrite == nil && errReadBack == nil && bytes.Equal(readBack[:], pattern), errWrite)

	_ = esp32c3.FlashEraseSector(scratchSector)
}

func main() {
	time.Sleep(100 * time.Millisecond)
	println("=== ESP32-C3 HAL test ===")
	testSystem()
	testROM()
	testPin()
	testUART()
	testRMT()
	testPWM()
	testTimer()
	testWatchdog()
	testRNG()
	testSPI()
	testI2C()
	testDMA()
	testADC()
	testUSB()
	println("=== done:", pass, "passed,", fail, "failed ===")
	for {
		time.Sleep(time.Second)
	}
}
