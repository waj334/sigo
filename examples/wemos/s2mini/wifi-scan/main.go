//go:build esp32s2

// Scans 2.4 GHz Wi-Fi access points on the Wemos S2 Mini, blinking the LED per
// scan pass and printing the results and free internal RAM over USB serial.
package main

import (
	"context"
	"fmt"
	"runtime"
	"time"

	board "pkg.si-go.dev/board/wemos/s2mini"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s2"
	"pkg.si-go.dev/chip/xtensa/platform/espressif/esp32s2/hal/pin"
	"pkg.si-go.dev/drivers/espressif/esp32/wifi"
)

func init() {
	runtime.MainStackSize = 16384
}

func formatMAC(m [6]byte) string {
	return fmt.Sprintf("%02x:%02x:%02x:%02x:%02x:%02x", m[0], m[1], m[2], m[3], m[4], m[5])
}

func main() {
	board.LED.SetMode(pin.Output)
	for !board.USBSerial.Connected() {
		time.Sleep(10 * time.Millisecond)
	}

	fmt.Printf("=== ESP32-S2 Wi-Fi Scan (PSRAM %d KB, free internal RAM %d B) ===\n",
		esp32s2.PSRAMSize()/1024, wifi.FreeInternalRAM())

	drv := board.NewWiFi(board.WiFiConfig{
		CountryCode: "US",
	})
	staMAC, _ := drv.MACAddress()
	apMAC, _ := drv.APMACAddress()
	fmt.Printf("STA MAC: %s\n", formatMAC(staMAC))
	fmt.Printf("AP  MAC: %s\n", formatMAC(apMAC))

	t0 := time.Now()
	if err := drv.Init(); err != nil {
		fmt.Printf("FAIL Init: %v\n", err)
		return
	}
	fmt.Printf("PASS Init (%v, free internal RAM %d B)\n", time.Since(t0), wifi.FreeInternalRAM())

	for pass := 1; ; pass++ {
		board.LED.High()
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		tScan := time.Now()
		aps, err := drv.Scan(ctx, nil)
		cancel()
		board.LED.Low()

		if err != nil {
			fmt.Printf("Scan #%d error: %v\n", pass, err)
		} else {
			fmt.Printf("Scan #%d: %d AP(s) in %v (free internal RAM %d B)\n",
				pass, len(aps), time.Since(tScan), wifi.FreeInternalRAM())
			for i, ap := range aps {
				if i < 20 {
					fmt.Printf("  [%2d] ch=%2d rssi=%4d dBm auth=%-12s bssid=%s ssid=%q\n",
						i+1, ap.Channel, ap.RSSI, ap.AuthMode.String(), formatMAC(ap.BSSID), ap.SSID)
				}
			}
		}
		time.Sleep(5 * time.Second)
	}
}
