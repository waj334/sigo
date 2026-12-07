//go:build nrf52840

//sigo:textoffset 0x27000

// Package main validates the nRF52840 platform startup, clocks, USB CDC ACM
// (with 1200-bps UF2 bootloader auto-reset), GPIO/GPIOTE, TIMER, RTC, RNG,
// TEMP, SAADC, PWM, PPI, hardware AES ECB/CMAC/CCM/AAR, QSPI P25Q16H flash,
// internal TWIM I2C (LSM6DS3TR-C), and PDM digital microphone on the Seeed
// Studio XIAO nRF52840 Sense.
package main

import (
	"bytes"
	"fmt"
	"sync/atomic"
	"time"
	"unsafe"

	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/adc"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/crypto"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/i2c"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/nfct"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/pdm"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/ppi"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/pwm"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/qspi"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/radio"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/rng"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/rtc"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/spi"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/temp"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/timer"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/uart"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/usb"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/watchdog"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/reg/timer0"
	corepwm "pkg.si-go.dev/chip/core/hal/pwm"
	"pkg.si-go.dev/drivers/arduino/bootloader"
	"pkg.si-go.dev/drivers/usb/cdc"
)

var (
	usbSerial cdc.Device[*usb.Usbd]
	usbRxBuf  [256]byte
	usbTxBuf  [1024]byte
)

var (
	gpioteHits uint32
	alarmFired uint32
	pdmBuf     [256]int16
)

func onGPIOTEEdge(_ pin.Pin) {
	atomic.AddUint32(&gpioteHits, 1)
}

func onTimerAlarm(_ uint64) {
	atomic.StoreUint32(&alarmFired, 1)
}

func main() {
	// Ensure compile-time coverage of spi, uart, watchdog, radio, nfct imports too.
	_ = spi.SPIM0
	_ = uart.UARTE0
	_ = watchdog.LastReason()
	_ = radio.Owner()
	_ = nfct.FactoryUID7()

	// Active-low RGB LED pins on XIAO nRF52840 Sense.
	ledR := pin.P0_26
	ledG := pin.P0_30
	ledB := pin.P0_06
	for _, l := range []pin.Pin{ledR, ledG, ledB} {
		l.High()
		l.SetMode(pin.Output)
	}
	ledB.Low() // Blue while waiting for USB CDC terminal

	_ = bootloader.InitAutoReset(&usbSerial, usb.USBD, bootloader.Config{
		VendorID:     0x2886,
		ProductID:    0x8045,
		Manufacturer: "SiGo",
		Product:      "Seeed XIAO nRF52840 Sense",
		RXBuffer:     usbRxBuf[:],
		TXBuffer:     usbTxBuf[:],
	})

	// Wait up to 6 seconds for host terminal DTR connection.
	deadline := nrf52840.Micros() + 6_000_000
	for !usbSerial.Connected() && int32(deadline-nrf52840.Micros()) > 0 {
		time.Sleep(25 * time.Millisecond)
	}
	time.Sleep(150 * time.Millisecond)

	passed := 0
	failed := 0
	check := func(name string, ok bool, detail string) {
		if ok {
			passed++
			fmt.Fprintf(&usbSerial, "PASS %-24s %s\r\n", name, detail)
		} else {
			failed++
			fmt.Fprintf(&usbSerial, "FAIL %-24s %s\r\n", name, detail)
		}
	}

	fmt.Fprintf(&usbSerial, "\r\n=== SiGo nRF52840 Bring-Up & HAL Suite (XIAO nRF52840 Sense) ===\r\n")

	// 1. Clocks & Device Identity
	hfxo := nrf52840.HFCLKRunningOnCrystal()
	devID := nrf52840.DeviceID()
	bdAddr, rnd := nrf52840.DeviceAddr()
	nfcUID := nfct.FactoryUID7()
	check("HFXO_64MHz", hfxo && devID != 0,
		fmt.Sprintf("hfxo=%v id=%016x bdaddr=%02x:%02x:%02x:%02x:%02x:%02x(rnd=%v) nfc=%x",
			hfxo, devID, bdAddr[5], bdAddr[4], bdAddr[3], bdAddr[2], bdAddr[1], bdAddr[0], rnd, nfcUID[:]))

	// 2. WFE-safe Sleep & Micros Timing
	t0 := nrf52840.Micros()
	time.Sleep(50 * time.Millisecond)
	dt := nrf52840.Micros() - t0
	check("Sleep_Micros", dt >= 45_000 && dt <= 65_000, fmt.Sprintf("50ms sleep measured %d us", dt))

	// 3. GPIO OutputReadback + GPIOTE Edge Interrupt (on spare P1.01)
	testPin := pin.P1_01
	testPin.SetMode(pin.Output)
	testPin.High()
	nrf52840.DelayMicros(20)
	readHi := testPin.Get()
	testPin.Low()
	nrf52840.DelayMicros(20)
	readLo := !testPin.Get()

	// GPIOTE Event mode places its pin in input mode; pull down then pull up to generate a clean rising edge.
	testPin.SetPullMode(pin.PullDown)
	testPin.SetMode(pin.Input)
	nrf52840.DelayMicros(50)
	atomic.StoreUint32(&gpioteHits, 0)
	testPin.SetInterrupt(pin.RisingEdge, onGPIOTEEdge)
	nrf52840.DelayMicros(20)
	testPin.SetPullMode(pin.PullUp)
	nrf52840.DelayMicros(100)
	hits := atomic.LoadUint32(&gpioteHits)
	testPin.Disconnect()
	check("GPIO_GPIOTE", readHi && readLo && hits == 1, fmt.Sprintf("hi=%v lo=%v edges=%d", readHi, readLo, hits))

	// 4. TIMER1 OneShot Alarm
	atomic.StoreUint32(&alarmFired, 0)
	_ = timer.TIMER1.Configure()
	timer.TIMER1.SetOneShot(timer.TIMER1.Tick()+5_000, onTimerAlarm)
	time.Sleep(15 * time.Millisecond)
	check("TIMER1_OneShot", atomic.LoadUint32(&alarmFired) == 1, "5ms alarm fired")

	// 5. PPI Hardware Event->Task Chaining (TIMER2 COMPARE0 -> TIMER3 COUNT)
	_ = timer.TIMER2.Configure()
	t3 := timer0.Timer3
	t3.Tasksstop.Store(1)
	t3.Tasksclear.Store(1)
	t3.Mode.Store(1) // Counter mode
	t3.Bitmode.Store(3)
	t3.Tasksstart.Store(1)
	ppiCh, ppiErr := ppi.Alloc()
	if ppiErr == nil {
		_ = ppiCh.Bind(unsafe.Pointer(&timer0.Timer2.Eventscompare[1]), unsafe.Pointer(&t3.Taskscount))
		ppiCh.Enable()
		timer0.Timer2.Taskscapture[4].Store(1)
		base := timer0.Timer2.Cc[4].Load()
		timer0.Timer2.Eventscompare[1].Store(0)
		timer0.Timer2.Cc[1].Store(base + 200)
		nrf52840.DelayMicros(500)
		t3.Taskscapture[0].Store(1)
		cnt := t3.Cc[0].Load()
		ppiCh.Free()
		t3.Tasksstop.Store(1)
		check("PPI_Chain", cnt == 1, fmt.Sprintf("TIMER3 count=%d", cnt))
	} else {
		check("PPI_Chain", false, ppiErr.Error())
	}

	// 6. RTC1 32.768 kHz Calendar
	refTime := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)
	_ = rtc.RTC1.Set(refTime)
	time.Sleep(40 * time.Millisecond)
	nowRTC, rtcErr := rtc.RTC1.Now()
	rtcDelta := nowRTC.Sub(refTime)
	check("RTC1_32kHz", rtcErr == nil && rtcDelta >= 30*time.Millisecond && rtcDelta <= 80*time.Millisecond,
		fmt.Sprintf("delta=%v", rtcDelta))

	// 7. Hardware TRNG & Die Temperature
	r1 := rng.RNG.Uint64()
	r2 := rng.RNG.Uint64()
	mC, tempErr := temp.ReadMilliCelsius()
	check("RNG_TRNG", r1 != 0 && r2 != 0 && r1 != r2, fmt.Sprintf("r1=%016x r2=%016x", r1, r2))
	check("TEMP_Die", tempErr == nil && mC >= 5_000 && mC <= 85_000, fmt.Sprintf("%d.%02d C", mC/1000, (mC%1000)/10))

	// 8. SAADC 12-bit VDD Measurement
	vddMv, adcErr := adc.SAADC.ReadMillivolts(adc.ChannelVDD)
	check("SAADC_VDD", adcErr == nil && vddMv >= 2700 && vddMv <= 3600, fmt.Sprintf("VDD=%d mV", vddMv))

	// 9. PWM0 on Green LED (ActiveLow)
	_ = pwm.PWM0.Configure(pwm.Config{Frequency: 2000})
	chG, pwmErr := pwm.PWM0.ConfigureChannel(0, pwm.ChannelConfig{Pin: ledG, Polarity: corepwm.ActiveLow})
	if pwmErr == nil {
		_ = chG.SetDuty(25, 100)
		chG.Enable(true)
		time.Sleep(10 * time.Millisecond)
		chG.Enable(false)
	}
	check("PWM0", pwmErr == nil && pwm.PWM0.Frequency() == 2000, fmt.Sprintf("freq=%d Hz max=%d", pwm.PWM0.Frequency(), pwm.PWM0.Max()))

	// 10. Hardware Crypto: ECB (FIPS-197), CMAC (RFC-4493), CCM*, BLE CCM, and AAR
	nistKey := [16]byte{0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c}
	nistPt := [16]byte{0x6b, 0xc1, 0xbe, 0xe2, 0x2e, 0x40, 0x9f, 0x96, 0xe9, 0x3d, 0x7e, 0x11, 0x73, 0x93, 0x17, 0x2a}
	nistCtWant := [16]byte{0x3a, 0xd7, 0x7b, 0xb4, 0x0d, 0x7a, 0x36, 0x60, 0xa8, 0x9e, 0xca, 0xf3, 0x24, 0x66, 0xef, 0x97}
	gotCt, ecbErr := crypto.EncryptBlock(nistKey, nistPt)
	cmacWant := [16]byte{0x07, 0x0a, 0x16, 0xb4, 0x6b, 0x4d, 0x41, 0x44, 0xf7, 0x9b, 0xdd, 0x9d, 0xd0, 0x4a, 0x28, 0x7c}
	gotCMAC, cmacErr := crypto.AESCMAC(nistKey, nistPt[:])

	var ccmCipher [32]byte
	var ccmPlain [24]byte
	nonce := [13]byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}
	aad := []byte{0xAA, 0xBB, 0xCC}
	msg := []byte("SiGo-nRF52840-CCM")
	encOut, encErr := crypto.CCMEncrypt(nistKey, nonce[:], aad, msg, 4, ccmCipher[:])
	decOut, decErr := crypto.CCMDecrypt(nistKey, nonce[:], aad, encOut, 4, ccmPlain[:])

	// RPA generation & hardware AAR resolution.
	irk := [16]byte{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10}
	prand := [3]byte{0x11, 0x22, 0x73} // prand[2] bits 7:6 == 01b -> RPA
	hash, _ := crypto.BLEAH(irk, prand)
	rpa := [6]byte{hash[0], hash[1], hash[2], prand[0], prand[1], prand[2]}
	irkList := [2][16]byte{nistKey, irk}
	aarIdx, aarOK := crypto.ResolveRPA(rpa, irkList[:])

	cryptoOK := ecbErr == nil && gotCt == nistCtWant &&
		cmacErr == nil && gotCMAC == cmacWant &&
		encErr == nil && decErr == nil && bytes.Equal(decOut, msg) &&
		aarOK && aarIdx == 1
	check("CRYPTO_ECB_CMAC_CCM_AAR", cryptoOK,
		fmt.Sprintf("ecb=%v cmac=%v ccm=%v aar=(%v,idx=%d)", gotCt == nistCtWant, gotCMAC == cmacWant, bytes.Equal(decOut, msg), aarOK, aarIdx))

	// 11. On-Board QSPI Flash (P25Q16H: SCK=P0.21, CSN=P0.25, IO0=P0.20, IO1=P0.24, IO2=P0.22, IO3=P0.23)
	qspiErr := qspi.QSPI.Configure(qspi.Config{
		SCK:         pin.P0_21,
		CSN:         pin.P0_25,
		IO0:         pin.P0_20,
		IO1:         pin.P0_24,
		IO2:         pin.P0_22,
		IO3:         pin.P0_23,
		FrequencyHz: 16_000_000,
	})
	var jedec [3]byte
	if qspiErr == nil {
		jedec, qspiErr = qspi.QSPI.ReadJEDECID()
	}
	check("QSPI_P25Q16H", qspiErr == nil && jedec[0] != 0x00 && jedec[0] != 0xFF,
		fmt.Sprintf("JEDEC=%02x:%02x:%02x", jedec[0], jedec[1], jedec[2]))

	// 12. Sense On-Board IMU I2C Probe (IMUPower=P1.08, SDA=P0.07, SCL=P0.27, addr 0x6A, WHO_AM_I 0x0F == 0x69 or 0x6A)
	imuPwr := pin.P1_08
	imuPwr.High()
	imuPwr.SetSpeedMode(pin.SpeedHigh)
	imuPwr.SetMode(pin.Output)
	time.Sleep(25 * time.Millisecond)
	i2cErr := i2c.TWIM0.Configure(i2c.Config{
		SDA:       pin.P0_07,
		SCL:       pin.P0_27,
		Frequency: 400_000,
	})
	var whoAmI [1]byte
	if i2cErr == nil {
		regAddr := [1]byte{0x0F}
		i2cErr = i2c.TWIM0.Tx(0x6A, regAddr[:], whoAmI[:])
	}
	check("TWIM0_LSM6DS3", i2cErr == nil && (whoAmI[0] == 0x69 || whoAmI[0] == 0x6A),
		fmt.Sprintf("WHO_AM_I=0x%02x err=%v", whoAmI[0], i2cErr))

	// 13. Sense On-Board PDM Digital Microphone (MicPower=P1.10, CLK=P1.00, DIN=P0.16)
	micPwr := pin.P1_10
	micPwr.High()
	micPwr.SetSpeedMode(pin.SpeedHigh)
	micPwr.SetMode(pin.Output)
	time.Sleep(20 * time.Millisecond)
	pdmErr := pdm.PDM.Configure(pdm.Config{
		CLK:        pin.P1_00,
		DIN:        pin.P0_16,
		SampleRate: 16_000,
	})
	if pdmErr == nil {
		// Discard initial filter settling frame, then sample live audio.
		_ = pdm.PDM.ReadSamples(pdmBuf[:])
		pdmErr = pdm.PDM.ReadSamples(pdmBuf[:])
	}
	var minS, maxS int16 = 32767, -32768
	for _, s := range pdmBuf {
		if s < minS {
			minS = s
		}
		if s > maxS {
			maxS = s
		}
	}
	micPwr.Low()
	check("PDM_Microphone", pdmErr == nil && maxS > minS, fmt.Sprintf("min=%d max=%d span=%d", minS, maxS, int(maxS)-int(minS)))

	// 14. SPIM2 Single-Pad Internal Loopback (MOSI=MISO=P1.02, SCK=P1.04 @ 8 MHz)
	spiErr := spi.SPIM2.Configure(spi.Config{
		SCK:    pin.P1_04,
		SDO:    pin.P1_02,
		SDI:    pin.P1_02,
		BaudHz: 8_000_000,
		Mode:   spi.Mode0,
	})
	spiTx := []byte{0xA5, 0x5A, 0x3C, 0xC3, 0x01, 0x80, 0x7F, 0xFE}
	var spiRx [8]byte
	if spiErr == nil {
		spiErr = spi.SPIM2.Transfer(spiTx, spiRx[:])
	}
	pin.P1_02.Disconnect()
	pin.P1_04.Disconnect()
	check("SPIM2_8MHz_Loopback", spiErr == nil && bytes.Equal(spiRx[:], spiTx),
		fmt.Sprintf("rx=%x err=%v", spiRx[:], spiErr))

	// 15. UARTE0 Single-Pad Internal Loopback (TX=RX=P1.03 @ 115200 8N1)
	uartErr := uart.UARTE0.Configure(uart.Config{
		TX:   pin.P1_03,
		RX:   pin.P1_03,
		Baud: 115200,
	})
	uartMsg := "SiGo-UARTE0!"
	var uartGot [12]byte
	uartReadN := 0
	if uartErr == nil {
		_, uartErr = uart.UARTE0.WriteString(uartMsg)
		time.Sleep(15 * time.Millisecond)
		for uartReadN < len(uartGot) {
			b, ok := uart.UARTE0.ReadByte()
			if !ok {
				break
			}
			uartGot[uartReadN] = b
			uartReadN++
		}
	}
	check("UARTE0_EasyDMA_Loopback", uartErr == nil && string(uartGot[:uartReadN]) == uartMsg,
		fmt.Sprintf("got=%q err=%v", string(uartGot[:uartReadN]), uartErr))

	ledB.High()
	summary := ""
	if failed == 0 {
		ledG.Low()
		summary = fmt.Sprintf("=== ALL %d/%d NRF52840 HAL CHECKS PASSED ===", passed, passed+failed)
	} else {
		ledR.Low()
		summary = fmt.Sprintf("=== NRF52840 HAL SUMMARY: %d/%d PASSED (%d FAILED) ===", passed, passed+failed, failed)
	}
	fmt.Fprintf(&usbSerial, "%s\r\n", summary)

	wasConn := usbSerial.Connected()
	for {
		time.Sleep(250 * time.Millisecond)
		nowConn := usbSerial.Connected()
		if nowConn && !wasConn {
			time.Sleep(100 * time.Millisecond)
			fmt.Fprintf(&usbSerial, "\r\n%s\r\n", summary)
		}
		wasConn = nowConn
	}
}
