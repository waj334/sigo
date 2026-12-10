//go:build esp32s3

// Wi-Fi bring-up, 2.4 GHz scan, SoftAP, and lwIP station networking test for
// the Arduino Nano ESP32.
package main

import (
	"context"
	"fmt"
	"net"
	"net/backend/lwip"
	_ "net/backend/lwip/bind"
	"runtime"
	"time"

	"pkg.si-go.dev/board/arduino/nanoesp32"
	"pkg.si-go.dev/drivers/espressif/esp32/wifi"
)

func init() {
	runtime.MainStackSize = 16384
}

// Set wifiSSID (and wifiPassword for WPA2/WPA3 networks) to also run the live
// station join, lwIP DHCP and TCP connection check against tcpProbeAddr.
var (
	wifiSSID     = ""
	wifiPassword = ""
	tcpProbeAddr = "1.1.1.1:80"
)

func formatMAC(m [6]byte) string {
	return fmt.Sprintf("%02x:%02x:%02x:%02x:%02x:%02x", m[0], m[1], m[2], m[3], m[4], m[5])
}

func main() {
	time.Sleep(2 * time.Second) // let the host reopen the USB serial port
	fmt.Println("=== ESP32-S3 Wi-Fi Driver Test ===")

	drv := nanoesp32.NewWiFi(nanoesp32.WiFiConfig{
		CountryCode: "US",
		Debug:       true,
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
	fmt.Printf("PASS Init (%v)\n", time.Since(t0))

	// Active 2.4 GHz scan; the first start runs the full RF calibration.
	scanCtx, cancelScan := context.WithTimeout(context.Background(), 15*time.Second)
	tScan := time.Now()
	aps, err := drv.Scan(scanCtx, nil)
	cancelScan()
	if err != nil {
		fmt.Printf("FAIL Scan: %v\n", err)
		return
	}
	fmt.Printf("PASS Scan: found %d AP(s) in %v\n", len(aps), time.Since(tScan))
	for i, ap := range aps {
		if i < 15 {
			fmt.Printf("  [%2d] ch=%2d rssi=%4d dBm auth=%-12s bssid=%s ssid=%q\n",
				i+1, ap.Channel, ap.RSSI, ap.AuthMode.String(), formatMAC(ap.BSSID), ap.SSID)
		}
	}

	fmt.Println("Starting SoftAP...")
	if err := drv.StartAP(wifi.APConfig{
		SSID:       "SiGo-ESP32S3",
		Passphrase: "sigo-esp32s3-test",
		Channel:    6,
	}); err != nil {
		fmt.Printf("FAIL StartAP: %v\n", err)
		return
	}
	fmt.Printf("PASS StartAP (up=%v)\n", drv.IsAPUp())
	time.Sleep(500 * time.Millisecond)
	if err := drv.StopAP(); err != nil {
		fmt.Printf("FAIL StopAP: %v\n", err)
		return
	}
	fmt.Printf("PASS StopAP (up=%v)\n", drv.IsAPUp())

	if wifiSSID == "" {
		_ = lwip.RegisterNetDevice(drv)
		fmt.Println("PASS RegisterNetDevice (lwIP netif ready)")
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
		fmt.Printf("PASS Connect: ssid=%q bssid=%s ch=%d auth=%s aid=%d rssi=%d dBm\n",
			info.SSID, formatMAC(info.BSSID), info.Channel, info.AuthMode.String(), info.AID, rssi)

		ni := lwip.RegisterNetDevice(drv)
		fmt.Println("PASS RegisterNetDevice (lwIP DHCP started)")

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
		fmt.Printf("PASS TCP response (%d bytes): %q\n", n, string(resp[:end]))
	}

	fmt.Println("=== DONE ===")
	for {
		time.Sleep(time.Second)
	}
}
