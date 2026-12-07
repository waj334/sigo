// Waveshare RP2040-LCD-0.96 board demo: drives the on-board 0.96" 160x80
// ST7735S IPS display over SPI1 with 50 kHz PWM backlight control, monitors
// VSYS battery/supply rail voltage (GP29 / ADC3), USB VBUS sense (GP24), and
// RP2040 die temperature, toggles temperature units between Celsius and
// Fahrenheit when the on-board BOOT button is pressed, and reports telemetry
// over native USB CDC serial.
package main

import (
	"fmt"
	"os"
	"time"

	"pkg.si-go.dev/board/waveshare/rp2040lcd096"
	"pkg.si-go.dev/chip/arm/cortexm/platform/raspberrypi/rp2040"
	"pkg.si-go.dev/chip/arm/cortexm/platform/raspberrypi/rp2040/hal/usb"
	"pkg.si-go.dev/drivers/core/display"
	"pkg.si-go.dev/drivers/usb/cdc"
)

const (
	screenW = rp2040lcd096.DisplayWidth  // 160
	screenH = rp2040lcd096.DisplayHeight // 80
)

var (
	usbRxBuf  [256]byte
	usbTxBuf  [512]byte
	usbSerial cdc.Device[*usb.UsbCtrl]

	// Full 160x80 RGB565 (little-endian uint16) software framebuffer (25 KiB).
	framebuf [screenW * screenH * 2]byte
)

// RGB565 color constants.
const (
	colBlack   uint16 = 0x0000
	colWhite   uint16 = 0xFFFF
	colNavy    uint16 = 0x0843
	colPanel   uint16 = 0x10A5
	colRed     uint16 = 0xF800
	colGreen   uint16 = 0x07E0
	colBlue    uint16 = 0x001F
	colCyan    uint16 = 0x07FF
	colMagenta uint16 = 0xF81F
	colYellow  uint16 = 0xFFE0
	colOrange  uint16 = 0xFD20
	colSlate   uint16 = 0x4A69
)

func init() {
	if err := rp2040lcd096.ConfigureUSBSerial(&usbSerial, usbRxBuf[:], usbTxBuf[:]); err != nil {
		panic(err)
	}
	os.Stdin = &usbSerial
	os.Stdout = &usbSerial
	os.Stderr = &usbSerial
}

func putPixel(x, y int, c uint16) {
	if x < 0 || y < 0 || x >= screenW || y >= screenH {
		return
	}
	off := (y*screenW + x) * 2
	framebuf[off] = byte(c)
	framebuf[off+1] = byte(c >> 8)
}

func fillRectFB(x, y, w, h int, c uint16) {
	x0, y0 := x, y
	x1, y1 := x+w, y+h
	if x0 < 0 {
		x0 = 0
	}
	if y0 < 0 {
		y0 = 0
	}
	if x1 > screenW {
		x1 = screenW
	}
	if y1 > screenH {
		y1 = screenH
	}
	lo, hi := byte(c), byte(c>>8)
	for py := y0; py < y1; py++ {
		base := py * screenW * 2
		for px := x0; px < x1; px++ {
			i := base + px*2
			framebuf[i] = lo
			framebuf[i+1] = hi
		}
	}
}

func drawBorderFB(x, y, w, h int, c uint16) {
	fillRectFB(x, y, w, 1, c)
	fillRectFB(x, y+h-1, w, 1, c)
	fillRectFB(x, y, 1, h, c)
	fillRectFB(x+w-1, y, 1, h, c)
}

// Compact 5x7 uppercase/digit/symbol font (columns encoded LSB-top).
func glyph5x7(ch byte) [5]byte {
	switch ch {
	case '0':
		return [5]byte{0x3E, 0x51, 0x49, 0x45, 0x3E}
	case '1':
		return [5]byte{0x00, 0x42, 0x7F, 0x40, 0x00}
	case '2':
		return [5]byte{0x42, 0x61, 0x51, 0x49, 0x46}
	case '3':
		return [5]byte{0x21, 0x41, 0x45, 0x4B, 0x31}
	case '4':
		return [5]byte{0x18, 0x14, 0x12, 0x7F, 0x10}
	case '5':
		return [5]byte{0x27, 0x45, 0x45, 0x45, 0x39}
	case '6':
		return [5]byte{0x3C, 0x4A, 0x49, 0x49, 0x30}
	case '7':
		return [5]byte{0x01, 0x71, 0x09, 0x05, 0x03}
	case '8':
		return [5]byte{0x36, 0x49, 0x49, 0x49, 0x36}
	case '9':
		return [5]byte{0x06, 0x49, 0x49, 0x29, 0x1E}
	case 'A':
		return [5]byte{0x7E, 0x11, 0x11, 0x11, 0x7E}
	case 'B':
		return [5]byte{0x7F, 0x49, 0x49, 0x49, 0x36}
	case 'C':
		return [5]byte{0x3E, 0x41, 0x41, 0x41, 0x22}
	case 'D':
		return [5]byte{0x7F, 0x41, 0x41, 0x22, 0x1C}
	case 'E':
		return [5]byte{0x7F, 0x49, 0x49, 0x49, 0x41}
	case 'F':
		return [5]byte{0x7F, 0x09, 0x09, 0x09, 0x01}
	case 'G':
		return [5]byte{0x3E, 0x41, 0x49, 0x49, 0x7A}
	case 'H':
		return [5]byte{0x7F, 0x08, 0x08, 0x08, 0x7F}
	case 'I':
		return [5]byte{0x00, 0x41, 0x7F, 0x41, 0x00}
	case 'J':
		return [5]byte{0x20, 0x40, 0x41, 0x3F, 0x01}
	case 'K':
		return [5]byte{0x7F, 0x08, 0x14, 0x22, 0x41}
	case 'L':
		return [5]byte{0x7F, 0x40, 0x40, 0x40, 0x40}
	case 'M':
		return [5]byte{0x7F, 0x02, 0x0C, 0x02, 0x7F}
	case 'N':
		return [5]byte{0x7F, 0x04, 0x08, 0x10, 0x7F}
	case 'O':
		return [5]byte{0x3E, 0x41, 0x41, 0x41, 0x3E}
	case 'P':
		return [5]byte{0x7F, 0x09, 0x09, 0x09, 0x06}
	case 'Q':
		return [5]byte{0x3E, 0x41, 0x51, 0x21, 0x5E}
	case 'R':
		return [5]byte{0x7F, 0x09, 0x19, 0x29, 0x46}
	case 'S':
		return [5]byte{0x46, 0x49, 0x49, 0x49, 0x31}
	case 'T':
		return [5]byte{0x01, 0x01, 0x7F, 0x01, 0x01}
	case 'U':
		return [5]byte{0x3F, 0x40, 0x40, 0x40, 0x3F}
	case 'V':
		return [5]byte{0x1F, 0x20, 0x40, 0x20, 0x1F}
	case 'W':
		return [5]byte{0x3F, 0x40, 0x38, 0x40, 0x3F}
	case 'X':
		return [5]byte{0x63, 0x14, 0x08, 0x14, 0x63}
	case 'Y':
		return [5]byte{0x07, 0x08, 0x70, 0x08, 0x07}
	case 'Z':
		return [5]byte{0x61, 0x51, 0x49, 0x45, 0x43}
	case '.':
		return [5]byte{0x00, 0x60, 0x60, 0x00, 0x00}
	case ':':
		return [5]byte{0x00, 0x36, 0x36, 0x00, 0x00}
	case '-':
		return [5]byte{0x08, 0x08, 0x08, 0x08, 0x08}
	case '/':
		return [5]byte{0x20, 0x10, 0x08, 0x04, 0x02}
	case '%':
		return [5]byte{0x23, 0x13, 0x08, 0x64, 0x62}
	case '°':
		return [5]byte{0x06, 0x09, 0x09, 0x06, 0x00}
	default:
		return [5]byte{}
	}
}

func drawTextFB(x, y int, s string, fg uint16) {
	cx := x
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 'a' && c <= 'z' {
			c -= 'a' - 'A'
		}
		g := glyph5x7(c)
		for col := 0; col < 5; col++ {
			bits := g[col]
			for row := 0; row < 7; row++ {
				if (bits>>uint(row))&1 != 0 {
					putPixel(cx+col, y+row, fg)
				}
			}
		}
		cx += 6
	}
}

func appendUint(dst []byte, v uint32) []byte {
	var tmp [10]byte
	i := len(tmp)
	if v == 0 {
		return append(dst, '0')
	}
	for v > 0 {
		i--
		tmp[i] = byte('0' + v%10)
		v /= 10
	}
	return append(dst, tmp[i:]...)
}

func celsiusToFahrenheitMilli(tempMilliC int32) int32 {
	return tempMilliC*9/5 + 32_000
}

func renderHUD(frame uint32, vsysMV uint32, tempMilliC int32, useFahrenheit bool, vbus bool) {
	fillRectFB(0, 0, screenW, screenH, colNavy)
	// 1-pixel outer border verifies exact (26, 1) GRAM alignment on all 4 edges.
	drawBorderFB(0, 0, screenW, screenH, colWhite)

	// Header banner.
	fillRectFB(2, 2, screenW-4, 13, colPanel)
	drawTextFB(6, 5, "SIGO RP2040-LCD-0.96", colCyan)

	// 6 RGB565 color reference swatches across y = 17..28.
	bars := [6]uint16{colRed, colOrange, colYellow, colGreen, colCyan, colMagenta}
	barW := (screenW - 8) / len(bars)
	for i, c := range bars {
		fillRectFB(4+i*barW, 17, barW-1, 10, c)
	}

	// Telemetry line 1: VSYS & VBUS.
	var line [32]byte
	b := append(line[:0], "VSYS:"...)
	b = appendUint(b, vsysMV/1000)
	b = append(b, '.')
	rem := (vsysMV % 1000) / 10
	if rem < 10 {
		b = append(b, '0')
	}
	b = appendUint(b, rem)
	b = append(b, "V  USB:"...)
	if vbus {
		b = append(b, "ON"...)
	} else {
		b = append(b, "BAT"...)
	}
	drawTextFB(6, 33, string(b), colWhite)

	// Telemetry line 2: Die temperature (°C or °F, toggled by BOOT button).
	dispTemp := tempMilliC
	unit := byte('C')
	tempColor := colYellow
	if useFahrenheit {
		dispTemp = celsiusToFahrenheitMilli(tempMilliC)
		unit = 'F'
		tempColor = colOrange
	}

	b = append(line[:0], "TEMP:"...)
	if dispTemp < 0 {
		b = append(b, '-')
		dispTemp = -dispTemp
	}
	b = appendUint(b, uint32(dispTemp)/1000)
	b = append(b, '.')
	b = appendUint(b, (uint32(dispTemp)%1000)/100)
	b = append(b, unit)
	b = append(b, "  BOOT:C/F"...)
	drawTextFB(6, 46, string(b), tempColor)

	// Animated progress bar across bottom (y = 60..73).
	drawBorderFB(6, 60, screenW-12, 13, colSlate)
	innerW := screenW - 16
	pos := int((frame * 4) % uint32(innerW))
	barLen := 28
	if pos+barLen <= innerW {
		fillRectFB(8+pos, 62, barLen, 9, colGreen)
	} else {
		first := innerW - pos
		fillRectFB(8+pos, 62, first, 9, colGreen)
		fillRectFB(8, 62, barLen-first, 9, colGreen)
	}
}

type telemetryEvent struct {
	isToggle      bool
	frame         uint32
	w             int
	h             int
	flushUs       uint32
	vbus          bool
	vsysMV        uint32
	vsysErr       error
	tempVal       int32
	useFahrenheit bool
	tempErr       error
	flushErr      error
}

func main() {
	// Force low-ripple PWM mode on the TPS63000 buck-boost regulator.
	rp2040lcd096.SetSMPSPWMMode(true)

	disp, err := rp2040lcd096.ConfigureDefaultDisplay()
	if err != nil {
		fmt.Printf("ERR display init: %v\n", err)
		for {
			time.Sleep(time.Second)
		}
	}

	// Quick PWM backlight ramp (25% -> 60% -> 100%) to verify Slice 4B dimming.
	_ = disp.SetBacklight(25)
	time.Sleep(40 * time.Millisecond)
	_ = disp.SetBacklight(60)
	time.Sleep(40 * time.Millisecond)
	_ = disp.SetBacklight(100)

	// Decouple USB CDC logging from the display/button loop so a connected host
	// that asserts DTR without draining Bulk IN never stalls LCD rendering.
	logCh := make(chan telemetryEvent, 4)
	go func() {
		for ev := range logCh {
			unit := "C"
			if ev.useFahrenheit {
				unit = "F"
			}
			if ev.isToggle {
				fmt.Printf("BOOT button pressed -> temperature unit=%s\n", unit)
				continue
			}
			fmt.Printf("RP2040-LCD-0.96 frame=%d bounds=%dx%d flush_us=%d vbus=%v vsys_mv=%d (err=%v) temp=%d m%s (err=%v) flush_err=%v\n",
				ev.frame, ev.w, ev.h, ev.flushUs, ev.vbus, ev.vsysMV, ev.vsysErr, ev.tempVal, unit, ev.tempErr, ev.flushErr)
		}
	}()

	var (
		frame         uint32
		useFahrenheit bool
		bootLatched   bool
		stableCount   uint8
	)
	fullRect := display.Rect{X: 0, Y: 0, W: screenW, H: screenH}

	// Ignore an already-held BOOT button from power-up until released once.
	if rp2040lcd096.BootButtonPressed() {
		bootLatched = true
	}

	for {
		vbus := rp2040lcd096.VBUSPresent()
		vsysMV, vsysErr := rp2040lcd096.ReadVSysMillivolts()
		tempMC, tempErr := rp2040lcd096.ADC.ReadTemperature()

		renderHUD(frame, vsysMV, tempMC, useFahrenheit, vbus)

		t0 := rp2040.Micros()
		flushErr := disp.Flush(fullRect, framebuf[:], screenW*2, display.RGB565)
		flushUs := rp2040.Micros() - t0

		if frame%10 == 0 {
			bounds := disp.Bounds()
			dispVal := tempMC
			if useFahrenheit {
				dispVal = celsiusToFahrenheitMilli(tempMC)
			}
			select {
			case logCh <- telemetryEvent{
				frame:         frame,
				w:             bounds.W,
				h:             bounds.H,
				flushUs:       flushUs,
				vbus:          vbus,
				vsysMV:        vsysMV,
				vsysErr:       vsysErr,
				tempVal:       dispVal,
				useFahrenheit: useFahrenheit,
				tempErr:       tempErr,
				flushErr:      flushErr,
			}:
			default:
			}
		}

		frame++

		// Poll BOOT button every 20 ms across the 100 ms frame interval with
		// 2-sample debounce; break out immediately on press so the C/F toggle
		// redraws without delay.
		for tick := 0; tick < 5; tick++ {
			time.Sleep(20 * time.Millisecond)
			pressed := rp2040lcd096.BootButtonPressed()
			if pressed != bootLatched {
				stableCount++
				if stableCount >= 2 {
					stableCount = 0
					bootLatched = pressed
					if pressed {
						useFahrenheit = !useFahrenheit
						select {
						case logCh <- telemetryEvent{
							isToggle:      true,
							useFahrenheit: useFahrenheit,
						}:
						default:
						}
						break
					}
				}
			} else {
				stableCount = 0
			}
		}
	}
}
