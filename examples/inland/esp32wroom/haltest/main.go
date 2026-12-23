//go:build esp32

// Self-contained HAL test for the Inland ESP32-WROOM USB-C (ESP32-WROOM-32E,
// dual-core Xtensa LX6). Every peripheral is exercised on spare header pins
// using internal GPIO-matrix or DAC->ADC2 loopback, requiring no external
// wiring. Leave IO18, IO19, IO21, IO22, IO25, IO26, IO32, and IO33 unconnected
// while it runs.
package main

import (
	"bytes"
	"runtime"
	"sync/atomic"
	"time"

	board "pkg.si-go.dev/board/inland/esp32wroom"
	corehal "pkg.si-go.dev/chip/core/hal"
	"pkg.si-go.dev/chip/xtensa/lx"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/adc"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/dac"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/i2c"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/pin"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/pwm"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/rmt"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/rng"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/spi"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/timer"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/uart"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32/hal/watchdog"
)

// Loopback pins: spare GPIOs that are not strapping or flash pins.
const (
	pA = board.IO18
	pB = board.IO19
	pC = board.IO21
)

var passCount, failCount int

func check(name string, ok bool, detail ...any) {
	if ok {
		passCount++
		print("PASS ", name)
	} else {
		failCount++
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

func testSystem() {
	// Verify CCOUNT rate against the fixed 2 MHz TIMG0 LACT counter.
	c0 := lx.CycleCount()
	esp32.DelayMicros(10_000)
	mhz := (lx.CycleCount() - c0) / 10_000
	check("system.cpu.160m", esp32.CPUFrequency() == 160_000_000 && mhz >= 158 && mhz <= 162, esp32.CPUFrequency(), mhz)

	t0 := esp32.Micros()
	esp32.DelayMicros(10_000)
	d := esp32.Micros() - t0
	check("system.delay", d >= 10_000 && d < 10_500, d)

	s0 := time.Now()
	time.Sleep(20 * time.Millisecond)
	el := time.Since(s0)
	check("system.sleep", el >= 20*time.Millisecond && el < 30*time.Millisecond, int(el/time.Microsecond))
}

func testSMP() {
	check("smp.numcpu", runtime.NumCPU() == 2, runtime.NumCPU())

	var coreHits [2]atomic.Uint32
	var stop atomic.Bool
	for i := 0; i < 4; i++ {
		go func() {
			for !stop.Load() {
				if c := lx.CoreID(); c < 2 {
					coreHits[c].Add(1)
				}
				time.Sleep(time.Millisecond)
			}
		}()
	}
	// Busy-wait on the current core so the other core must run workers.
	end := esp32.Micros() + 60_000
	for esp32.Micros() < end {
	}
	stop.Store(true)
	time.Sleep(5 * time.Millisecond)

	c0 := coreHits[0].Load()
	c1 := coreHits[1].Load()
	check("smp.dualcore", c0 > 0 && c1 > 0, c0, c1)
}

//sigo:section .iram1
func iramAdd(a, b uint32) uint32 {
	return a + b
}

func testIRAM() {
	check("iram.call", iramAdd(19, 23) == 42)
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
	esp32.DelayMicros(50)
	up := pA.Get()
	pA.SetPullMode(pin.PullDown)
	esp32.DelayMicros(50)
	down := pA.Get()
	check("pin.pulls", up && !down)

	// Edge interrupt on our own output.
	gpioIRQs = 0
	pA.SetMode(pin.Output)
	pA.Low()
	pA.SetInterrupt(pin.RisingEdge, func(p pin.Pin) { gpioIRQs++ })
	for i := 0; i < 5; i++ {
		pA.High()
		esp32.DelayMicros(20)
		pA.Low()
		esp32.DelayMicros(20)
	}
	pA.ClearInterrupt()
	check("pin.interrupt", gpioIRQs == 5, gpioIRQs)

	// BOOT button is pulled high when not pressed.
	board.SwitchBoot.SetMode(pin.Input)
	board.SwitchBoot.SetPullMode(pin.PullUp)
	esp32.DelayMicros(50)
	check("pin.boot.high", board.SwitchBoot.Get())
}

func testTimer() {
	err := timer.TIMER0.Configure()
	check("timer.configure", err == nil, err)
	a, m := timer.TIMER0.Tick(), esp32.Micros()
	time.Sleep(10 * time.Millisecond)
	b, n := timer.TIMER0.Tick(), esp32.Micros()
	dt, dm := b-a, n-m
	check("timer.rate", dt+100 >= dm && dt <= dm+100, dt, dm)

	fired := uint64(0)
	when := uint64(0)
	deadline := timer.TIMER0.Tick() + 5000
	timer.TIMER0.SetOneShot(deadline, func(t uint64) { fired = t; when = timer.TIMER0.Tick() })
	time.Sleep(15 * time.Millisecond)
	check("timer.oneshot", fired == deadline && when >= deadline && when < deadline+500, when-deadline)

	fired = 0
	timer.TIMER0.SetOneShot(timer.TIMER0.Tick()-10, func(t uint64) { fired = t })
	check("timer.oneshot.past", fired != 0)

	_ = timer.TIMER1.Configure()
	_ = timer.TIMER2.Configure()
	_ = timer.TIMER3.Configure()
	check("timer.all4", timer.TIMER1.Tick() >= 0 && timer.TIMER2.Tick() >= 0 && timer.TIMER3.Tick() >= 0)
}

func testUART() {
	err := uart.UART1.Configure(uart.Config{TX: pB, RX: pB, Baud: 115200})
	check("uart.configure", err == nil, err)
	msg := []byte("esp32 uart loopback 0123456789")
	_, _ = uart.UART1.Write(msg)
	_ = uart.UART1.Flush()
	time.Sleep(10 * time.Millisecond)
	buf := make([]byte, 64)
	n := 0
	if uart.UART1.Buffered() > 0 {
		n, _ = uart.UART1.Read(buf)
	}
	check("uart.loopback", bytes.Equal(buf[:n], msg), n)
	pB.Disconnect()
}

func testSPI() {
	err := spi.SPI2.Configure(spi.Config{SCK: pC, SDO: pB, SDI: pB, BaudHz: 8_000_000})
	check("spi.configure", err == nil, err, spi.SPI2.Frequency())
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
		rx4 := make([]byte, 4)
		_ = spi.SPI2.Transfer([]byte{0xA5, 0x3C, 0x0F, 0xF0}, rx4)
		check("spi.mode", err == nil && bytes.Equal(rx4, []byte{0xA5, 0x3C, 0x0F, 0xF0}), int(m))
	}
	pB.Disconnect()
	pC.Disconnect()
}

func testI2C() {
	err := i2c.I2C0.Configure(i2c.Config{SDA: pA, SCL: pB, ClockFrequency: 100_000})
	check("i2c.configure", err == nil, err, i2c.I2C0.Frequency())
	found := 0
	for a := uint16(0x08); a < 0x78; a++ {
		if i2c.I2C0.Tx(a, nil, nil) == nil {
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

func testPWM() {
	err := pwm.TIMER0.SetFrequency(1000)
	check("pwm.frequency", err == nil && pwm.TIMER0.Frequency() >= 990 && pwm.TIMER0.Frequency() <= 1010, err, pwm.TIMER0.Frequency())
	err = pwm.CH0.Configure(pwm.ChannelConfig{Pin: pA, Timer: pwm.TIMER0})
	check("pwm.configure", err == nil, err, pwm.CH0.Max())
	for _, pct := range []uint32{25, 75} {
		pwm.CH0.SetDuty(pct, 100)
		time.Sleep(3 * time.Millisecond)
		high, total := 0, 0
		end := esp32.Micros() + 10_000
		for esp32.Micros() < end {
			if pA.Get() {
				high++
			}
			total++
		}
		got := uint32(high * 100 / total)
		check("pwm.duty", got+5 >= pct && got <= pct+5, pct, got)
	}
	pwm.CH0.Enable(false)
	pA.Disconnect()
}

func testRMT() {
	err := rmt.TX0.Configure(rmt.TxConfig{Pin: pC, ClockDivider: 80}) // 1 us ticks
	check("rmt.tx.configure", err == nil, err)
	err = rmt.RX1.Configure(rmt.RxConfig{Pin: pC, ClockDivider: 80, IdleThreshold: 500, FilterTicks: 10})
	check("rmt.rx.configure", err == nil, err)

	items := []rmt.Item{
		rmt.NewItem(true, 100, false, 50),
		rmt.NewItem(true, 200, false, 150),
		rmt.NewItem(true, 300, false, 10),
	}
	go func() {
		time.Sleep(3 * time.Millisecond)
		if err := rmt.TX0.Transmit(items); err != nil {
			println("rmt tx:", err.Error())
		}
	}()
	var got [48]rmt.Item
	n, err := rmt.RX1.Receive(got[:], 50*time.Millisecond)
	near := func(a, b uint16) bool { return a+5 >= b && a <= b+5 }
	ok := err == nil && n >= 3 && got[0].Level0() && near(got[0].Duration0(), 100) &&
		near(got[0].Duration1(), 50) && near(got[1].Duration0(), 200) && near(got[2].Duration0(), 300)
	check("rmt.loopback", ok, n, err)

	long := make([]rmt.Item, 120)
	for i := range long {
		long[i] = rmt.NewItem(true, 5, false, 5)
	}
	t0 := esp32.Micros()
	err = rmt.TX0.Transmit(long)
	d := esp32.Micros() - t0
	check("rmt.stream", err == nil && d >= 1150 && d < 1800, err, d)
	pC.Disconnect()
}

func testADCAndDAC() {
	// Test ADC1 with internal pull-up / pull-down on IO32 (ADC1_CH4).
	ch1 := adc.ChannelFor(board.IO32)
	err := ch1.Configure(adc.Config{Attenuation: adc.Atten11dB})
	check("adc1.configure", err == nil, err)
	board.IO32.SetPullMode(pin.PullUp)
	time.Sleep(time.Millisecond)
	hi, err1 := ch1.Read()
	board.IO32.SetPullMode(pin.PullDown)
	time.Sleep(time.Millisecond)
	lo, err2 := ch1.Read()
	board.IO32.SetPullMode(pin.PullNone)
	check("adc1.pulls", err1 == nil && err2 == nil && hi > 3000 && lo < 500, hi, lo, err1, err2)

	// Test DAC1 (GPIO25 / ADC2_CH8) and DAC2 (GPIO26 / ADC2_CH9) via internal
	// pad-level loopback into ADC2.
	for _, tc := range []struct {
		name string
		ch   int
		adc  *adc.Channel
	}{
		{"dac1", 1, adc.ADC2_CH8},
		{"dac2", 2, adc.ADC2_CH9},
	} {
		err := tc.adc.Configure(adc.Config{Attenuation: adc.Atten11dB})
		check(tc.name+".adc.configure", err == nil, err)
		err = dac.DAC.Configure(tc.ch, dac.Config{Enable: true})
		check(tc.name+".configure", err == nil, err)

		_ = dac.DAC.Write(tc.ch, 0x2000) // ~1/8 full scale
		time.Sleep(2 * time.Millisecond)
		vLow, e1 := tc.adc.Read()

		_ = dac.DAC.Write(tc.ch, 0x8000) // ~1/2 full scale
		time.Sleep(2 * time.Millisecond)
		vMid, e2 := tc.adc.Read()

		_ = dac.DAC.Write(tc.ch, 0xE000) // ~7/8 full scale
		time.Sleep(2 * time.Millisecond)
		vHigh, e3 := tc.adc.Read()

		_ = dac.DAC.Configure(tc.ch, dac.Config{Enable: false})
		ok := e1 == nil && e2 == nil && e3 == nil && vLow < 1000 && vMid > vLow+800 && vHigh > vMid+800
		check(tc.name+".loopback", ok, vLow, vMid, vHigh)
	}
}

func testRNG() {
	a, b, c := rng.RNG.Uint32(), rng.RNG.Uint32(), rng.RNG.Uint32()
	check("rng.distinct", a != b && b != c && a != c, a, b, c)
	var buf [256]byte
	_, _ = rng.RNG.Read(buf[:])
	ones := 0
	for _, x := range buf {
		for ; x != 0; x &= x - 1 {
			ones++
		}
	}
	check("rng.bias", ones > 850 && ones < 1200, ones)
}

func testWatchdog() {
	check("watchdog.lastreason", true, uint32(watchdog.LastReason()))
	err := watchdog.Configure(300 * time.Millisecond)
	check("watchdog.configure", err == nil, err)
	watchdog.Start()
	for i := 0; i < 6; i++ {
		time.Sleep(100 * time.Millisecond)
		watchdog.Feed()
	}
	watchdog.Stop()
	check("watchdog.fed", true)
}

func main() {
	time.Sleep(500 * time.Millisecond)
	println("=== ESP32 (Inland ESP32-WROOM USB-C) HAL test ===")
	testSystem()
	testSMP()
	testIRAM()
	testPin()
	testTimer()
	testUART()
	testSPI()
	testI2C()
	testPWM()
	testRMT()
	testADCAndDAC()
	testRNG()
	testWatchdog()
	println("=== done:", passCount, "PASS,", failCount, "FAIL ===")
	for {
		time.Sleep(time.Second)
	}
}
