//go:build nrf52840

// Package main validates the Seeed Studio XIAO nRF52840 Sense board package,
// on-board LSM6DS3TR-C 6-axis IMU, PDM digital microphone, 2 MB P25Q16H QSPI
// flash, LiPo battery monitor, and all 8 native wireless & NFC-A protocol
// stacks (BLE 5.4, Bluetooth Mesh, IEEE 802.15.4, Thread 1.3, Zigbee PRO/3.0,
// ANT, Enhanced ShockBurst + 2.4 GHz proprietary, and NFC-A Type 2 NDEF Tag).
package main

import (
	"fmt"
	"math"
	"strings"
	"time"

	board "pkg.si-go.dev/board/seeed/xiaonrf52840sense"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/crypto"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/pin"
	"pkg.si-go.dev/chip/arm/cortexm/platform/nordic/nrf52840/hal/usb"
	"pkg.si-go.dev/drivers/nordic/nrf52840/ant"
	"pkg.si-go.dev/drivers/nordic/nrf52840/bluetooth"
	"pkg.si-go.dev/drivers/nordic/nrf52840/esb"
	"pkg.si-go.dev/drivers/nordic/nrf52840/nfca"
	"pkg.si-go.dev/drivers/protocol/bluetooth/mesh"
	"pkg.si-go.dev/drivers/protocol/ieee802154"
	"pkg.si-go.dev/drivers/protocol/nfc/ndef"
	"pkg.si-go.dev/drivers/protocol/thread"
	"pkg.si-go.dev/drivers/protocol/zigbee"
	"pkg.si-go.dev/drivers/usb/cdc"
)

var (
	usbSerial cdc.Device[*usb.Usbd]
	usbRxBuf  [256]byte
	usbTxBuf  [2048]byte
	pcmBuf    [512]int16
)

func writeLine(s string) {
	_, _ = usbSerial.Write([]byte(s + "\r\n"))
}

func main() {
	for _, led := range []pin.Pin{board.LEDRed, board.LEDGreen, board.LEDBlue} {
		led.High()
		led.SetMode(pin.Output)
	}
	board.LEDBlue.Low()

	_ = board.ConfigureUSBSerial(&usbSerial, usbRxBuf[:], usbTxBuf[:])

	deadline := nrf52840.Micros() + 6_000_000
	for !usbSerial.Connected() && int32(deadline-nrf52840.Micros()) > 0 {
		time.Sleep(25 * time.Millisecond)
	}
	time.Sleep(150 * time.Millisecond)

	passed := 0
	total := 0
	check := func(name string, ok bool, detail string) {
		total++
		tag := "FAIL"
		if ok {
			tag = "PASS"
			passed++
		}
		writeLine(fmt.Sprintf("[%s] %-26s %s", tag, name, detail))
	}

	writeLine("=== SiGo Seeed XIAO nRF52840 Sense Board + 8-Stack Wireless/NFC Suite ===")

	// 1. On-Board LSM6DS3TR-C 6-Axis IMU (board.ConfigureDefaultIMU).
	var imuTempCentiC int16 = 2500
	imu, imuErr := board.ConfigureDefaultIMU()
	var sample board.IMUSample
	if imuErr == nil {
		time.Sleep(20 * time.Millisecond)
		sample, imuErr = imu.ReadSample()
	}
	magMg := int32(math.Sqrt(float64(sample.AccelXMilliG*sample.AccelXMilliG +
		sample.AccelYMilliG*sample.AccelYMilliG +
		sample.AccelZMilliG*sample.AccelZMilliG)))
	if imuErr == nil {
		imuTempCentiC = int16(sample.TempMilliC / 10)
	}
	check("BOARD_IMU_LSM6DS3TRC",
		imuErr == nil && magMg >= 750 && magMg <= 1250 && sample.TempMilliC >= 10_000 && sample.TempMilliC <= 55_000,
		fmt.Sprintf("trc=%v accel=(%d,%d,%d)mg |g|=%dmg gyro=(%d,%d,%d)mdps temp=%d.%02dC err=%v",
			imu != nil && imu.IsTRC(),
			sample.AccelXMilliG, sample.AccelYMilliG, sample.AccelZMilliG, magMg,
			sample.GyroXMilliDPS, sample.GyroYMilliDPS, sample.GyroZMilliDPS,
			sample.TempMilliC/1000, (sample.TempMilliC%1000)/10, imuErr))

	// 2. On-Board PDM Digital MEMS Microphone (board.ConfigureMicrophone).
	micErr := board.ConfigureMicrophone(16_000)
	var minPCM, maxPCM int16 = 32767, -32768
	if micErr == nil {
		micErr = board.Microphone.ReadSamples(pcmBuf[:])
		for _, v := range pcmBuf {
			if v < minPCM {
				minPCM = v
			}
			if v > maxPCM {
				maxPCM = v
			}
		}
	}
	span := int32(maxPCM) - int32(minPCM)
	check("BOARD_PDM_MICROPHONE", micErr == nil && span > 20,
		fmt.Sprintf("samples=%d min=%d max=%d span=%d err=%v", len(pcmBuf), minPCM, maxPCM, span, micErr))

	// 3. On-Board 2 MB P25Q16H QSPI Flash & Battery ADC Monitor.
	qspiErr := board.ConfigureQSPI()
	var jedec [3]byte
	if qspiErr == nil {
		jedec, qspiErr = board.QSPI.ReadJEDECID()
	}
	batMv, batErr := board.ReadBatteryMillivolts()
	check("BOARD_QSPI_AND_BATTERY",
		qspiErr == nil && jedec == [3]byte{0x85, 0x60, 0x15} && batErr == nil,
		fmt.Sprintf("JEDEC=%02x:%02x:%02x vbat_adc=%dmV err=(%v,%v)",
			jedec[0], jedec[1], jedec[2], batMv, qspiErr, batErr))

	// 4. Stack 1: NFC-A 13.56 MHz Type 2 Tag + NDEF (stays active concurrently on NRF_NFCT!).
	nfcDev := board.NewNFCA(board.NFCAConfig{
		Mode:     nfca.ModeType2,
		Writable: true,
	})
	nfcErr := nfcDev.Start([]ndef.Record{
		ndef.NewURIRecord("https://si-go.dev/xiao-nrf52840-sense"),
		ndef.NewTextRecord("en", fmt.Sprintf("SiGo XIAO Sense IMU %d.%02dC", sample.TempMilliC/1000, (sample.TempMilliC%1000)/10)),
	})
	uid := nfcDev.UID()
	check("STACK1_NFCA_TYPE2_NDEF",
		nfcErr == nil && len(uid) == 7 && uid[0] == 0x5F,
		fmt.Sprintf("UID=%02x:%02x:%02x:%02x:%02x:%02x:%02x field=%v err=%v",
			uid[0], uid[1], uid[2], uid[3], uid[4], uid[5], uid[6], nfcDev.FieldPresent(), nfcErr))

	// 5. Stack 2: Bluetooth Mesh 1.0/1.1 (Encrypted Generic OnOff Set + Secure Network Beacon on ch 37/38/39).
	meshBearer := board.NewDefaultMeshBearer()
	meshNode := board.NewMeshNode(meshBearer)
	netKey := [16]byte{0x7D, 0xD7, 0x36, 0x4C, 0xD8, 0x42, 0xAD, 0x18, 0xC1, 0x7C, 0x2B, 0x82, 0x0C, 0x84, 0xC3, 0xD6}
	devKey := [16]byte{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10}
	appKey := [16]byte{0x63, 0x96, 0x47, 0x71, 0x73, 0x4F, 0xBD, 0x76, 0xE3, 0xB4, 0x05, 0x19, 0xD1, 0xD9, 0x4A, 0x48}
	meshErr := meshBearer.Open()
	if meshErr == nil {
		meshErr = meshNode.Provision(netKey, devKey, 0x00000001, 0x1201)
	}
	if meshErr == nil {
		meshErr = meshNode.AddAppKey(0, appKey)
	}
	if meshErr == nil {
		meshErr = meshNode.SendGenericOnOff(0, mesh.AddrAllNodes, true, 1, false)
	}
	var beaconBuf [22]byte
	if meshErr == nil {
		nk := meshNode.NetworkKeys()
		bBytes, bErr := mesh.BuildSecureNetworkBeacon(crypto.ECB{}, &nk, false, false, 1, beaconBuf[:])
		if bErr != nil {
			meshErr = bErr
		} else {
			meshErr = meshBearer.SendAD(mesh.ADTypeMeshBeacon, bBytes)
		}
	}
	nk := meshNode.NetworkKeys()
	meshBearer.Close()
	check("STACK2_BLUETOOTH_MESH",
		meshErr == nil,
		fmt.Sprintf("NID=0x%02x NetID=%02x%02x%02x%02x err=%v",
			nk.NID, nk.NetworkID[0], nk.NetworkID[1], nk.NetworkID[2], nk.NetworkID[3], meshErr))

	// 6. Stack 3: IEEE 802.15.4 250 kbps O-QPSK (16-Channel Energy Scan + CCA + Secured CCM* Data TX).
	mac154, err154 := board.NewDefaultIEEE802154()
	var edLevels [16]uint8
	var ccaBusy bool
	if err154 == nil {
		err154 = mac154.Open()
	}
	if err154 == nil {
		edLevels, err154 = mac154.EnergyScan(ieee802154.AllChannelsMask, 1*time.Millisecond)
	}
	if err154 == nil {
		ccaBusy, err154 = mac154.PerformCCA()
	}
	if err154 == nil {
		// Broadcast CCM*-secured IEEE 802.15.4 data frame on channel 15 (2425 MHz).
		var rawSec [ieee802154.MaxMACFrameLen]byte
		secKey := [16]byte{0xC0, 0xC1, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xCB, 0xCC, 0xCD, 0xCE, 0xCF}
		f := ieee802154.Frame{
			Type:            ieee802154.FrameData,
			SecurityEnabled: true,
			Version:         1,
			Seq:             mac154.NextSeq(),
			DstMode:         ieee802154.AddrShort,
			DstPANID:        0x1234,
			DstShort:        ieee802154.BroadcastShortAddr,
			SrcMode:         ieee802154.AddrExtended,
			SrcPANID:        0x1234,
			SrcExt:          mac154.ExtendedAddr(),
			AuxSec: ieee802154.AuxSecurityHeader{
				Level:        ieee802154.SecEncMIC32,
				KeyIDMode:    ieee802154.KeyIDIndex,
				FrameCounter: 1,
				KeyIndex:     1,
			},
			Payload: []byte("SiGo-802154-XIAO"),
		}
		nSec, encErr := ieee802154.EncodeSecuredFrame(crypto.ECB{}, &f, secKey, mac154.ExtendedAddr(), rawSec[:])
		if encErr != nil {
			err154 = encErr
		} else {
			err154 = mac154.TransmitRawPSDU(rawSec[:nSec], false, f.Seq)
		}
	}
	if mac154 != nil {
		mac154.Close()
	}
	check("STACK3_IEEE_802154",
		err154 == nil,
		fmt.Sprintf("ch11_ed=%d ch15_ed=%d ch26_ed=%d cca_busy=%v err=%v",
			edLevels[0], edLevels[4], edLevels[15], ccaBusy, err154))

	// 7. Stack 4: Thread 1.3 (6LoWPAN IPHC/NHC-UDP + AES-CCM* MLE Advertisement over 802.15.4).
	thDev, thErr := board.NewDefaultThread()
	var rlocIP [16]byte
	if thErr == nil {
		thErr = thDev.Open()
	}
	if thErr == nil {
		rlocIP = thDev.Node.MeshLocalRLOCIPv6()
		thErr = thDev.Node.SendMLEAdvertisement()
	}
	if thErr == nil {
		thErr = thDev.Node.SendUDP(thread.UDPDatagram{
			SrcIP:    rlocIP,
			DstIP:    thread.LinkLocalAllNodes,
			HopLimit: 64,
			SrcPort:  thread.ThreadManagementPort,
			DstPort:  thread.ThreadManagementPort,
			Payload:  []byte("SiGo-Thread-1.3-XIAO"),
		}, ieee802154.BroadcastShortAddr, nil)
	}
	if thDev != nil {
		thDev.Close()
	}
	check("STACK4_THREAD_1_3",
		thErr == nil,
		fmt.Sprintf("RLOC=%02x%02x:%02x%02x::%02x%02x:%02x%02x err=%v",
			rlocIP[0], rlocIP[1], rlocIP[2], rlocIP[3], rlocIP[12], rlocIP[13], rlocIP[14], rlocIP[15], thErr))

	// 8. Stack 5: Zigbee PRO / 3.0 (NWK Security Level 5 CCM* + APS + ZCL Live IMU Temp & On/Off).
	zbDev, zbErr := board.NewDefaultZigbee()
	if zbErr == nil {
		zbErr = zbDev.Open()
	}
	if zbErr == nil {
		zbErr = zbDev.Node.ReportTemperatureCentiC(zigbee.BroadcastRxOnWhenIdle, 1, imuTempCentiC)
	}
	if zbErr == nil {
		zbErr = zbDev.Node.SendOnOff(zigbee.BroadcastRxOnWhenIdle, 1, zigbee.ZCLCmdOnOffToggle)
	}
	if zbDev != nil {
		zbDev.Close()
	}
	check("STACK5_ZIGBEE_PRO_3_0",
		zbErr == nil,
		fmt.Sprintf("PAN=0x1a62 ZCL_Temp=%d.%02dC err=%v", imuTempCentiC/100, imuTempCentiC%100, zbErr))

	// 9. Stack 6: ANT 2.4 GHz (Master Channel 0 on ANT+ 2457 MHz Broadcast TX).
	antDev := board.NewDefaultANT()
	antErr := antDev.Open()
	if antErr == nil {
		_ = antDev.AssignChannel(0, ant.ChannelMaster, 0)
		_ = antDev.SetChannelID(0, ant.ChannelID{
			DeviceNumber:     52840,
			DeviceType:       120,
			TransmissionType: 1,
		})
		_ = antDev.SetChannelRFFreq(0, ant.ANTPlusRFChannel)
		_ = antDev.SetChannelPeriod(0, ant.DefaultPeriod)
		antErr = antDev.OpenChannel(0)
	}
	if antErr == nil {
		antErr = antDev.SendBroadcast(0, [8]byte{0x53, 0x69, 0x47, 0x6F, byte(imuTempCentiC >> 8), byte(imuTempCentiC), 0x52, 0x84})
	}
	antDev.Close()
	check("STACK6_ANT_2457MHZ", antErr == nil, fmt.Sprintf("ch=57 dev=52840 err=%v", antErr))

	// 10. Stack 7: Enhanced ShockBurst (2 Mbps GFSK) & Raw 2.4 GHz Proprietary (2380 MHz low-band).
	esbCfg := esb.DefaultConfig(esb.RolePTX)
	esbDev, esbErr := board.NewESB(esbCfg)
	if esbErr == nil {
		esbErr = esbDev.Open()
	}
	if esbErr == nil {
		_, esbErr = esbDev.Send(0, []byte("SiGo-ESB-2Mbps-XIAO"), true)
	}
	if esbDev != nil {
		esbDev.Close()
	}
	rawProp, propErr := esb.NewRawTransceiver(esb.RawProprietaryConfig{
		FrequencyMHz:  2380,
		Bitrate:       esb.Bitrate2Mbps,
		TxPowerdBm:    4,
		Base0:         0x5369476F,
		Prefix0:       0x52,
		BaseLenBytes:  4,
		MaxPayloadLen: 32,
		BigEndian:     true,
		Whitening:     true,
		WhiteIV:       0x25,
		CRC:           esb.CRC16Bit,
		CRCPoly:       0x11021,
		CRCInit:       0xFFFF,
	})
	if propErr == nil {
		propErr = rawProp.Open()
	}
	if propErr == nil {
		propErr = rawProp.Transmit([]byte("SiGo-2380MHz-Prop"))
	}
	if rawProp != nil {
		rawProp.Close()
	}
	check("STACK7_ESB_AND_2G4_PROP",
		esbErr == nil && propErr == nil,
		fmt.Sprintf("esb_2M=%v prop_2380MHz=%v", esbErr, propErr))

	// 11. Stack 8a: BLE 5.4 Controller Init, Local Version, and Over-The-Air Scan (discovering ESP32-C3!).
	ble := board.NewDefaultBluetooth()
	bleErr := ble.Init()
	var ver bluetooth.LocalVersion
	var myAddr [6]byte
	if bleErr == nil {
		ver, bleErr = ble.LocalVersion()
	}
	if bleErr == nil {
		myAddr, bleErr = ble.Address()
	}

	seenReports := 0
	foundESP32 := false
	var esp32Addr string
	var esp32RSSI int8
	if bleErr == nil {
		_ = ble.SetScanParams(bluetooth.DefaultScanParams())
		bleErr = ble.SetScanEnable(true, false)
	}
	if bleErr == nil {
		var hciPkt [264]byte
		scanEnd := time.Now().Add(3200 * time.Millisecond)
		for time.Now().Before(scanEnd) && !foundESP32 {
			pt, n, rErr := ble.ReadPacket(hciPkt[:], 150*time.Millisecond)
			if rErr != nil || pt != bluetooth.PacketEvent {
				continue
			}
			bluetooth.ParseAdvReports(hciPkt[:n], func(r bluetooth.AdvReport) {
				seenReports++
				name := r.LocalName()
				if strings.Contains(name, "SiGo-ESP32") || (r.Addr[0] == 0x58 && r.Addr[1] == 0xCF && r.Addr[2] == 0x79) {
					foundESP32 = true
					esp32Addr = fmt.Sprintf("%02x:%02x:%02x:%02x:%02x:%02x",
						r.Addr[0], r.Addr[1], r.Addr[2], r.Addr[3], r.Addr[4], r.Addr[5])
					esp32RSSI = r.RSSI
				}
			})
		}
		_ = ble.SetScanEnable(false, false)
	}
	check("STACK8A_BLE54_OTA_SCAN",
		bleErr == nil && ver.HCIVersion == bluetooth.CoreSpecVersion5_4 && seenReports > 0,
		fmt.Sprintf("hci=0x%02x mfg=0x%04x addr=%02x:%02x:%02x:%02x:%02x:%02x reports=%d esp32=(%v,%s,%ddBm)",
			ver.HCIVersion, ver.Manufacturer,
			myAddr[0], myAddr[1], myAddr[2], myAddr[3], myAddr[4], myAddr[5],
			seenReports, foundESP32, esp32Addr, esp32RSSI))

	// 12. Stack 8b: BLE 5.4 Extended Advertising (2M Secondary PHY + Coded S=8 Long-Range) & Live Advertising!
	extPayload := []byte{
		0x02, bluetooth.ADTypeFlags, bluetooth.ADFlagLEGeneralDiscoverable | bluetooth.ADFlagBREDRNotSupported,
		0x14, bluetooth.ADTypeCompleteLocalName,
		'S', 'i', 'G', 'o', '-', 'X', 'I', 'A', 'O', '-', 'B', 'L', 'E', '5', '4', '-', 'E', 'X', 'T',
	}
	extErr := ble.ConfigureExtendedAdvertising(bluetooth.ExtendedAdvertisingParams{
		Interval:       0x0050,
		PrimaryPHY:     bluetooth.PHY1M,
		SecondaryPHY:   bluetooth.PHY2M,
		SID:            1,
		AuxDataChannel: 9,
		OwnAddrType:    bluetooth.AddrRandom,
	}, extPayload)
	if extErr == nil {
		extErr = ble.SetExtendedAdvertisingEnable(true)
		time.Sleep(180 * time.Millisecond)
		_ = ble.SetExtendedAdvertisingEnable(false)
	}
	if extErr == nil {
		// Also transmit BLE 5.4 Long-Range Coded PHY S=8 (125 kbps) extended advertisements!
		extErr = ble.ConfigureExtendedAdvertising(bluetooth.ExtendedAdvertisingParams{
			Interval:       0x0050,
			PrimaryPHY:     bluetooth.PHYCodedS8,
			SecondaryPHY:   bluetooth.PHYCodedS8,
			SID:            2,
			AuxDataChannel: 18,
			OwnAddrType:    bluetooth.AddrRandom,
		}, extPayload)
		if extErr == nil {
			extErr = ble.SetExtendedAdvertisingEnable(true)
			time.Sleep(180 * time.Millisecond)
			_ = ble.SetExtendedAdvertisingEnable(false)
		}
	}

	advErr := ble.StartAdvertisingName("SiGo-XIAO-52840")
	check("STACK8B_BLE54_EXT_AND_ADV",
		extErr == nil && advErr == nil,
		fmt.Sprintf("ext_2M_CodedS8=%v legacy_adv=\"SiGo-XIAO-52840\" err=%v", extErr == nil, advErr))

	writeLine(fmt.Sprintf("=== SUMMARY: %d/%d checks PASSED ===", passed, total))

	board.LEDBlue.High()
	if passed == total {
		board.LEDGreen.Low()
	} else {
		board.LEDRed.Low()
	}

	// Keep advertising "SiGo-XIAO-52840" over BLE 5.4 and serving NFC-A Type 2 NDEF Tag
	// while reporting live status every 3 seconds.
	tick := 0
	for {
		time.Sleep(3 * time.Second)
		tick++
		if passed == total {
			board.LEDGreen.Toggle()
		}
		if s, err := imu.ReadSample(); err == nil {
			writeLine(fmt.Sprintf("[LIVE #%d] BLE=\"SiGo-XIAO-52840\" NFC_Field=%v IMU=(%d,%d,%d)mg Temp=%d.%02dC",
				tick, nfcDev.FieldPresent(), s.AccelXMilliG, s.AccelYMilliG, s.AccelZMilliG,
				s.TempMilliC/1000, (s.TempMilliC%1000)/10))
		}
	}
}
