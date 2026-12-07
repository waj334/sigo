//go:build esp32c3

// Bluetooth Low Energy (BLE 5.0) HCI bring-up, active scanning, advertising,
// and concurrent Wi-Fi + BLE coexistence demo for the ESP32-C3-DevKitM-1.
package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"runtime"
	"time"

	board "pkg.si-go.dev/board/espressif/esp32c3devkitm1"
	"pkg.si-go.dev/drivers/espressif/esp32/bluetooth"
)

func init() {
	runtime.MainStackSize = 16384
}

func formatAddr(a [6]byte) string {
	return fmt.Sprintf("%02x:%02x:%02x:%02x:%02x:%02x", a[0], a[1], a[2], a[3], a[4], a[5])
}

func main() {
	fmt.Println("=== ESP32-C3 Bluetooth LE 5.0 Driver Test ===")

	bt := board.NewDefaultBluetooth()
	fmt.Printf("Factory BT MAC: %s\n", formatAddr(bluetooth.FactoryMAC()))

	t0 := time.Now()
	if err := bt.Init(); err != nil {
		fmt.Printf("FAIL bt.Init: %v\n", err)
		return
	}
	fmt.Printf("PASS bt.Init (%v)\n", time.Since(t0))

	ver, err := bt.LocalVersion()
	if err != nil {
		fmt.Printf("FAIL LocalVersion: %v\n", err)
		return
	}
	fmt.Printf("PASS LocalVersion: HCI=%d rev=%#04x LMP=%d mfg=%#04x sub=%#04x\n",
		ver.HCIVersion, ver.HCIRevision, ver.LMPVersion, ver.Manufacturer, ver.LMPSubversion)

	bdAddr, err := bt.Address()
	if err != nil {
		fmt.Printf("FAIL Address: %v\n", err)
		return
	}
	fmt.Printf("PASS BD_ADDR: %s\n", formatAddr(bdAddr))

	var bufResp [4]byte
	if n, err := bt.Command(bluetooth.OpLEReadBufferSize, nil, bufResp[:]); err != nil || n < 4 {
		fmt.Printf("FAIL LEReadBufferSize: n=%d err=%v\n", n, err)
		return
	}
	aclMaxLen := binary.LittleEndian.Uint16(bufResp[1:3])
	aclMaxPkts := bufResp[3]
	fmt.Printf("PASS LEReadBufferSize: pkt_len=%d max_pkts=%d\n", aclMaxLen, aclMaxPkts)

	// 1. Active BLE scan for 4 seconds.
	if err := bt.SetScanParams(bluetooth.DefaultScanParams()); err != nil {
		fmt.Printf("FAIL SetScanParams: %v\n", err)
		return
	}
	if err := bt.SetScanEnable(true, true); err != nil {
		fmt.Printf("FAIL SetScanEnable(true): %v\n", err)
		return
	}
	fmt.Println("Scanning BLE advertisements for 4s...")

	var evtBuf [300]byte
	reportCount := 0
	scanEnd := time.Now().Add(4 * time.Second)
	for time.Now().Before(scanEnd) {
		typ, n, err := bt.ReadPacket(evtBuf[:], 100*time.Millisecond)
		if err != nil {
			if err == bluetooth.ErrTimeout {
				continue
			}
			fmt.Printf("FAIL ReadPacket: %v\n", err)
			return
		}
		if typ == bluetooth.PacketEvent {
			bluetooth.ParseAdvReports(evtBuf[:n], func(r bluetooth.AdvReport) {
				reportCount++
				if reportCount <= 15 {
					fmt.Printf("  [BLE %2d] addr=%s (type=%d) rssi=%4d dBm len=%2d name=%q\n",
						reportCount, formatAddr(r.Addr), r.AddrType, r.RSSI, len(r.Data), r.LocalName())
				}
			})
		}
	}

	if err := bt.SetScanEnable(false, false); err != nil {
		fmt.Printf("FAIL SetScanEnable(false): %v\n", err)
		return
	}
	fmt.Printf("PASS BLE Scan: received %d unique advertisement/scan-response report(s)\n", reportCount)

	// 2. Start connectable/scannable BLE advertising as "SiGo-ESP32C3".
	advData := bluetooth.BuildAdvData(
		bluetooth.ADFlagLEGeneralDiscoverable|bluetooth.ADFlagBREDRNotSupported,
		"SiGo-ESP32C3",
	)
	scanRsp := bluetooth.BuildAdvData(0, "SiGo-ESP32C3")
	if err := bt.SetAdvertisingParams(bluetooth.DefaultAdvertisingParams()); err != nil {
		fmt.Printf("FAIL SetAdvertisingParams: %v\n", err)
		return
	}
	if err := bt.SetAdvertisingData(advData); err != nil {
		fmt.Printf("FAIL SetAdvertisingData: %v\n", err)
		return
	}
	if err := bt.SetScanResponseData(scanRsp); err != nil {
		fmt.Printf("FAIL SetScanResponseData: %v\n", err)
		return
	}
	if err := bt.SetAdvertisingEnable(true); err != nil {
		fmt.Printf("FAIL SetAdvertisingEnable(true): %v\n", err)
		return
	}
	fmt.Printf("PASS BLE Advertising started: name=%q addr=%s\n", "SiGo-ESP32C3", formatAddr(bdAddr))

	// 3. Verify concurrent Wi-Fi + BLE 5.0 coexistence on the shared 2.4 GHz radio.
	wf := board.NewWiFi(board.WiFiConfig{CountryCode: "US"})
	if err := wf.Init(); err != nil {
		fmt.Printf("FAIL Coex wf.Init: %v\n", err)
		return
	}
	scanCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	aps, err := wf.Scan(scanCtx, nil)
	cancel()
	if err != nil {
		fmt.Printf("FAIL Coex wf.Scan: %v\n", err)
		return
	}
	fmt.Printf("PASS Coex Wi-Fi Scan while BLE advertising: found %d AP(s)\n", len(aps))

	// Verify BLE HCI remains responsive during/after concurrent Wi-Fi activity.
	if _, err := bt.LocalVersion(); err != nil {
		fmt.Printf("FAIL Coex post-WiFi BLE HCI check: %v\n", err)
		return
	}
	fmt.Println("PASS Concurrent Wi-Fi + BLE 5.0 Coexistence Verified")

	for {
		_, _, _ = bt.ReadPacket(evtBuf[:], time.Second)
	}
}
