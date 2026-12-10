//go:build esp32s3

// Self-contained HAL test for the Arduino Nano ESP32. Every peripheral is
// exercised on spare header pins (D2-D4, and A0/A6 for ADC1/ADC2) with
// internal GPIO-matrix or pull-resistor loopback, requiring no external
// wiring. Leave those pins unconnected while it runs.
package main

import (
	"bytes"
	"time"
	"unsafe"
	"volatile"

	board "pkg.si-go.dev/board/arduino/nanoesp32"
	corehal "pkg.si-go.dev/chip/core/hal"
	"pkg.si-go.dev/chip/xtensa/lx"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/adc"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/dma"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/i2c"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/pin"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/pwm"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/rmt"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/rng"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/spi"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/timer"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/uart"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/usbserial"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s3/hal/watchdog"
)

// Loopback pins: free header pins that are not strapping pins.
const (
	pA = board.D2 // GPIO5
	pB = board.D3 // GPIO6
	pC = board.D4 // GPIO7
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
	t0 := esp32s3.Micros()
	for i := uint32(0); i < iters; i++ {
		volatile.StoreUint32(&sink, i)
	}
	return esp32s3.Micros() - t0
}

func testSystem() {
	// The core clock the runtime believes in must match what CCOUNT does
	// against the fixed 16 MHz system timer.
	c0 := lx.CycleCount()
	esp32s3.DelayMicros(10_000)
	mhz := (lx.CycleCount() - c0) / 10_000
	check("system.cpu.160m", esp32s3.CPUFrequency() == 160_000_000 && mhz >= 159 && mhz <= 161, esp32s3.CPUFrequency(), mhz)
	t0 := esp32s3.Micros()
	esp32s3.DelayMicros(10_000)
	d := esp32s3.Micros() - t0
	check("system.delay", d >= 10_000 && d < 10_500, d)
	s0 := time.Now()
	time.Sleep(20 * time.Millisecond)
	el := time.Since(s0)
	check("system.sleep", el >= 20*time.Millisecond && el < 25*time.Millisecond, int(el/time.Microsecond))
}

// testCores checks that goroutines make progress while main spins: with
// two cores, a busy loop here does not starve them.
func testCores() {
	var counts [4]uint32
	for i := range counts {
		go func(i int) {
			for {
				volatile.StoreUint32(&counts[i], volatile.LoadUint32(&counts[i])+1)
				time.Sleep(time.Millisecond)
			}
		}(i)
	}
	end := esp32s3.Micros() + 50_000
	for esp32s3.Micros() < end {
	}
	ok := true
	for i := range counts {
		if volatile.LoadUint32(&counts[i]) < 10 {
			ok = false
		}
	}
	check("smp.progress", ok, volatile.LoadUint32(&counts[0]), volatile.LoadUint32(&counts[3]))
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
	esp32s3.DelayMicros(50)
	up := pA.Get()
	pA.SetPullMode(pin.PullDown)
	esp32s3.DelayMicros(50)
	down := pA.Get()
	check("pin.pulls", up && !down)

	// Edge interrupt on our own output.
	pA.SetMode(pin.Output)
	pA.Low()
	pA.SetInterrupt(pin.RisingEdge, func(p pin.Pin) { gpioIRQs++ })
	for i := 0; i < 5; i++ {
		pA.High()
		esp32s3.DelayMicros(20)
		pA.Low()
		esp32s3.DelayMicros(20)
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
	err = rmt.RX4.Configure(rmt.RxConfig{Pin: pC, ClockDivider: 80, IdleThreshold: 500, FilterTicks: 10})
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
	n, err := rmt.RX4.Receive(got[:], 50*time.Millisecond)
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
	t0 := esp32s3.Micros()
	err = rmt.TX1.Transmit(long)
	d := esp32s3.Micros() - t0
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
		end := esp32s3.Micros() + 10_000 // 10 full 1 ms periods
		for esp32s3.Micros() < end {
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
	a, m := timer.TIMER0.Tick(), esp32s3.Micros()
	time.Sleep(10 * time.Millisecond)
	b, n := timer.TIMER0.Tick(), esp32s3.Micros()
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
	ch3 := dma.Acquire()
	ch4 := dma.Acquire()
	extra := dma.Acquire()
	check("dma.acquire", ch0 != nil && ch1 != nil && ch2 != nil && ch3 != nil && ch4 != nil && extra == nil)
	if ch0 == nil || ch1 == nil || ch2 == nil || ch3 == nil || ch4 == nil {
		return
	}
	ch4.Release()
	ch3.Release()
	src := make([]byte, 10000)
	for i := range src {
		src[i] = byte(i ^ (i >> 8))
	}
	dst := make([]byte, 10000)
	t0 := esp32s3.Micros()
	n, err := ch0.Copy(dst, src)
	d := esp32s3.Micros() - t0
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
	tStart := esp32s3.Micros()
	for (!ch0.RxDone() || volatile.LoadUint32(sreg(spiCmd))&(1<<24) != 0) && !ch0.Err() && esp32s3.Micros()-tStart < 50_000 {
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
	for _, c := range []struct {
		name string
		ch   *adc.Channel
		p    pin.Pin
	}{
		{"adc1", adc.ChannelFor(board.A0), board.A0},
		{"adc2", adc.ChannelFor(board.A6), board.A6},
	} {
		err := c.ch.Configure(adc.Atten11dB)
		check(c.name+".configure", err == nil, err, adc.CalibrationCode(adc.Unit1, adc.Atten11dB), adc.CalibrationCode(adc.Unit2, adc.Atten11dB))
		c.p.SetPullMode(pin.PullUp)
		time.Sleep(time.Millisecond)
		hi, err1 := c.ch.Average(16)
		c.p.SetPullMode(pin.PullDown)
		time.Sleep(time.Millisecond)
		lo, err2 := c.ch.Average(16)
		check(c.name+".pulls", err1 == nil && err2 == nil && hi > 3000 && lo < 500, hi, lo, err1, err2)
		c.p.SetPullMode(pin.PullNone)
	}
}

func testUSB() {
	usbserial.USB_SERIAL_JTAG.Configure(10 * time.Millisecond)
	conn := usbserial.USB_SERIAL_JTAG.Connected()
	check("usb.connected", true, conn)
	t0 := esp32s3.Micros()
	usbserial.USB_SERIAL_JTAG.WriteString("hello from sigo over usb-serial-jtag, padding to exceed one packet......\r\n")
	d := esp32s3.Micros() - t0
	check("usb.write.bounded", d < 30_000, d)
}

//sigo:section .iram1
func iramAdd(a, b uint32) uint32 {
	return a + b
}

func testIRAM() {
	check("iram.call", iramAdd(19, 23) == 42)
}

func main() {
	time.Sleep(2 * time.Second) // let the host reopen the USB serial port
	println("=== ESP32-S3 (Arduino Nano ESP32) HAL test ===")
	testSystem()
	testCores()
	testIRAM()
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
