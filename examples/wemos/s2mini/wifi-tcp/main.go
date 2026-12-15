//go:build esp32s2

// Wi-Fi station association, lwIP DHCP, and outbound TCP connection example
// for the Wemos S2 Mini, with the Go heap placed in the 2 MB PSRAM and Wi-Fi
// DMA buffers in internal SRAM.
package main

import (
	"context"
	"fmt"
	"net"
	"net/backend/lwip"
	_ "net/backend/lwip/bind"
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

// Set wifiSSID (and wifiPassword for WPA2/WPA3 networks) to join an access
// point, acquire a DHCP lease, and perform a TCP HTTP HEAD request against
// tcpProbeAddr.
var (
	wifiSSID     = ""
	wifiPassword = ""
	tcpProbeAddr = "1.1.1.1:80"
)

func formatMAC(m [6]byte) string {
	return fmt.Sprintf("%02x:%02x:%02x:%02x:%02x:%02x", m[0], m[1], m[2], m[3], m[4], m[5])
}

func main() {
	board.LED.SetMode(pin.Output)
	for !board.USBSerial.Connected() {
		time.Sleep(10 * time.Millisecond)
	}

	fmt.Printf("=== ESP32-S2 Wi-Fi TCP (PSRAM %d KB, free internal RAM %d B) ===\n",
		esp32s2.PSRAMSize()/1024, wifi.FreeInternalRAM())

	drv := board.NewWiFi(board.WiFiConfig{
		CountryCode: "US",
	})

	staMAC, _ := drv.MACAddress()
	fmt.Printf("STA MAC: %s\n", formatMAC(staMAC))

	t0 := time.Now()
	if err := drv.Init(); err != nil {
		fmt.Printf("FAIL Init: %v\n", err)
		return
	}
	fmt.Printf("PASS Init (%v, free internal RAM %d B)\n", time.Since(t0), wifi.FreeInternalRAM())

	if wifiSSID == "" {
		_ = lwip.RegisterNetDevice(drv)
		fmt.Printf("PASS RegisterNetDevice (set wifiSSID to connect; free internal RAM %d B)\n",
			wifi.FreeInternalRAM())
	} else {
		fmt.Printf("Connecting to %q...\n", wifiSSID)
		connCtx, cancelConn := context.WithTimeout(context.Background(), 20*time.Second)
		info, err := drv.Connect(connCtx, wifi.StationConfig{
			SSID:       wifiSSID,
			Passphrase: wifiPassword,
		})
		cancelConn()
		if err != nil {
			fmt.Printf("FAIL Connect: %v\n", err)
			return
		}
		rssi, _ := drv.RSSI()
		fmt.Printf("PASS Connect: ssid=%q bssid=%s ch=%d auth=%s aid=%d rssi=%d dBm (free internal RAM %d B)\n",
			info.SSID, formatMAC(info.BSSID), info.Channel, info.AuthMode.String(), info.AID, rssi, wifi.FreeInternalRAM())

		ni := lwip.RegisterNetDevice(drv)
		var ip [4]byte
		deadline := time.Now().Add(20 * time.Second)
		for time.Now().Before(deadline) {
			ip = ni.IPAddress()
			if ip != ([4]byte{}) {
				break
			}
			time.Sleep(100 * time.Millisecond)
		}
		if ip == ([4]byte{}) {
			fmt.Println("FAIL DHCP: timed out waiting for IPv4 address")
			return
		}
		fmt.Printf("PASS DHCP: ip=%d.%d.%d.%d\n", ip[0], ip[1], ip[2], ip[3])

		fmt.Printf("Dialing TCP %s...\n", tcpProbeAddr)
		dialer := net.Dialer{Timeout: 10 * time.Second}
		conn, err := dialer.Dial("tcp", tcpProbeAddr)
		if err != nil {
			fmt.Printf("FAIL TCP Dial: %v\n", err)
			return
		}
		_ = conn.SetDeadline(time.Now().Add(10 * time.Second))
		if _, err := conn.Write([]byte("HEAD / HTTP/1.1\r\nHost: 1.1.1.1\r\nConnection: close\r\n\r\n")); err != nil {
			_ = conn.Close()
			fmt.Printf("FAIL TCP Write: %v\n", err)
			return
		}
		var resp [128]byte
		n, _ := conn.Read(resp[:])
		_ = conn.Close()
		end := 0
		for end < n && resp[end] != '\r' && resp[end] != '\n' {
			end++
		}
		board.LED.High()
		fmt.Printf("PASS TCP response (%d bytes): %q (free internal RAM %d B)\n",
			n, string(resp[:end]), wifi.FreeInternalRAM())
	}

	fmt.Println("=== DONE ===")
	for {
		time.Sleep(time.Second)
	}
}
