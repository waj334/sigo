//go:build windows

package programmer

import (
	"encoding/binary"
	"errors"
	"fmt"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	modSetupAPI = windows.NewLazySystemDLL("setupapi.dll")
	modCfgMgr32 = windows.NewLazySystemDLL("cfgmgr32.dll")
	modWinUSB   = windows.NewLazySystemDLL("winusb.dll")

	procSetupDiGetClassDevsW             = modSetupAPI.NewProc("SetupDiGetClassDevsW")
	procSetupDiDestroyDeviceInfoList     = modSetupAPI.NewProc("SetupDiDestroyDeviceInfoList")
	procSetupDiEnumDeviceInfo            = modSetupAPI.NewProc("SetupDiEnumDeviceInfo")
	procSetupDiGetDeviceInstanceIdW      = modSetupAPI.NewProc("SetupDiGetDeviceInstanceIdW")
	procSetupDiGetDeviceRegistryProperty = modSetupAPI.NewProc("SetupDiGetDeviceRegistryPropertyW")
	procSetupDiOpenDevRegKey             = modSetupAPI.NewProc("SetupDiOpenDevRegKey")
	procSetupDiEnumDeviceInterfaces      = modSetupAPI.NewProc("SetupDiEnumDeviceInterfaces")
	procSetupDiGetDeviceInterfaceDetailW = modSetupAPI.NewProc("SetupDiGetDeviceInterfaceDetailW")

	procCMGetDevNodeStatus = modCfgMgr32.NewProc("CM_Get_DevNode_Status")

	procWinUsbInitialize                 = modWinUSB.NewProc("WinUsb_Initialize")
	procWinUsbFree                       = modWinUSB.NewProc("WinUsb_Free")
	procWinUsbGetAssociatedInterface     = modWinUSB.NewProc("WinUsb_GetAssociatedInterface")
	procWinUsbGetDescriptor              = modWinUSB.NewProc("WinUsb_GetDescriptor")
	procWinUsbSetCurrentAlternateSetting = modWinUSB.NewProc("WinUsb_SetCurrentAlternateSetting")
	procWinUsbSetPipePolicy              = modWinUSB.NewProc("WinUsb_SetPipePolicy")
	procWinUsbControlTransfer            = modWinUSB.NewProc("WinUsb_ControlTransfer")
)

const (
	winDIGCFDefault         = 0x00000001
	winDIGCFPresent         = 0x00000002
	winDIGCFAllClasses      = 0x00000004
	winDIGCFDeviceInterface = 0x00000010

	winSPDRPDeviceDesc   = 0x00000000
	winSPDRPService      = 0x00000004
	winSPDRPFriendlyName = 0x0000000C

	winDICSFlagGlobal = 0x00000001
	winDIRegDev       = 0x00000001

	winCMProbFailedInstall = 28 // CM_PROB_FAILED_INSTALL (Code 28: driver not installed)

	winUSBPipeTransferTimeout = 0x03
)

type winSPDevInfoData struct {
	cbSize    uint32
	classGUID windows.GUID
	devInst   uint32
	reserved  uintptr
}

type winSPDeviceInterfaceData struct {
	cbSize             uint32
	interfaceClassGUID windows.GUID
	flags              uint32
	reserved           uintptr
}

func nativeDFUSupported() bool { return true }

type winPnPUSBNode struct {
	vid        uint16
	pid        uint16
	serial     string
	desc       string
	service    string
	problemNum uint32
	hasProblem bool
}

func parseWinUSBInstanceVIDPIDSerial(instanceID string) (vid, pid uint16, serial string, isChildIface bool, ok bool) {
	up := strings.ToUpper(strings.TrimSpace(instanceID))
	if !strings.HasPrefix(up, `USB\`) {
		return 0, 0, "", false, false
	}
	parts := strings.Split(instanceID, `\`)
	if len(parts) < 3 {
		return 0, 0, "", false, false
	}
	hwPart := strings.ToUpper(parts[1])
	isChildIface = strings.Contains(hwPart, "&MI_")

	for _, tok := range strings.Split(hwPart, "&") {
		if strings.HasPrefix(tok, "VID_") && len(tok) == 8 {
			if v, err := strconv.ParseUint(tok[4:], 16, 16); err == nil {
				vid = uint16(v)
			}
		} else if strings.HasPrefix(tok, "PID_") && len(tok) == 8 {
			if v, err := strconv.ParseUint(tok[4:], 16, 16); err == nil {
				pid = uint16(v)
			}
		}
	}
	if vid == 0 && pid == 0 {
		return 0, 0, "", false, false
	}

	instTail := strings.TrimSpace(parts[2])
	// Windows generates synthetic parent-ID prefixes containing '&' (such as
	// "8&21A69CC4&0&0000") when a device or composite child has no iSerialNumber.
	if !isChildIface && !strings.Contains(instTail, "&") {
		serial = instTail
	}
	return vid, pid, serial, isChildIface, true
}

func isKnownDFUBootloaderUSBNode(n winPnPUSBNode) bool {
	if strings.Contains(strings.ToUpper(n.desc), "DFU") {
		return true
	}
	switch {
	case n.vid == 0x0483 && n.pid == 0xDF11: // STM32 ROM DFU
		return true
	case n.vid == 0x28E9 && n.pid == 0x0189: // GD32 ROM DFU
		return true
	case n.vid == 0x1EAF && n.pid == 0x0003: // Maple / STM32duino DFU
		return true
	case n.vid == 0x2341 && (n.pid == 0x0366 || n.pid == 0x035B || n.pid == 0x0364 || n.pid == 0x035F):
		// Arduino GIGA R1 / Portenta H7 / Opta / Nicla Vision DFU bootloader
		return true
	case n.vid == 0x2341 && n.pid == 0x0070 && !strings.EqualFold(n.service, "usbser") && !strings.EqualFold(n.service, "usbccgp"):
		// Arduino Nano ESP32 in DFU bootloader mode
		return true
	default:
		return false
	}
}

func readSetupDiStringProperty(devInfoSet uintptr, devInfo *winSPDevInfoData, prop uint32) string {
	var buf [512]uint16
	var regType, reqSize uint32
	r1, _, _ := procSetupDiGetDeviceRegistryProperty.Call(
		devInfoSet,
		uintptr(unsafe.Pointer(devInfo)),
		uintptr(prop),
		uintptr(unsafe.Pointer(&regType)),
		uintptr(unsafe.Pointer(&buf[0])),
		uintptr(len(buf)*2),
		uintptr(unsafe.Pointer(&reqSize)),
	)
	if r1 == 0 {
		return ""
	}
	return strings.TrimSpace(windows.UTF16ToString(buf[:]))
}

func readRegGUIDStrings(regKey windows.Handle, valueName string) []string {
	namePtr, err := windows.UTF16PtrFromString(valueName)
	if err != nil {
		return nil
	}
	var valType, bufLen uint32
	if err := windows.RegQueryValueEx(regKey, namePtr, nil, &valType, nil, &bufLen); err != nil || bufLen < 4 {
		return nil
	}
	raw := make([]uint16, (bufLen+1)/2)
	if err := windows.RegQueryValueEx(regKey, namePtr, nil, &valType, (*byte)(unsafe.Pointer(&raw[0])), &bufLen); err != nil {
		return nil
	}

	var out []string
	switch valType {
	case windows.REG_SZ, windows.REG_EXPAND_SZ:
		if s := strings.TrimSpace(windows.UTF16ToString(raw)); s != "" {
			out = append(out, s)
		}
	case windows.REG_MULTI_SZ:
		start := 0
		for i, ch := range raw {
			if ch == 0 {
				if i > start {
					if s := strings.TrimSpace(windows.UTF16ToString(raw[start:i])); s != "" {
						out = append(out, s)
					}
				}
				start = i + 1
			}
		}
	}
	return out
}

func scanWinPnPUSBNodesAndGUIDs() ([]winPnPUSBNode, []windows.GUID) {
	guidSet := map[windows.GUID]bool{}
	addGUIDStr := func(s string) {
		s = strings.TrimSpace(s)
		if !strings.HasPrefix(s, "{") || !strings.HasSuffix(s, "}") {
			return
		}
		if g, err := windows.GUIDFromString(s); err == nil {
			guidSet[g] = true
		}
	}

	// Standard USB Device & STMicroelectronics WinUSB DFU interface GUIDs.
	addGUIDStr("{A5DCBF10-6530-11D2-901F-00C04FB951ED}")
	addGUIDStr("{DEE824EF-729B-4A0E-9C14-B7117D33A817}")

	usbEnumPtr, _ := windows.UTF16PtrFromString("USB")
	setHandle, _, _ := procSetupDiGetClassDevsW.Call(
		0,
		uintptr(unsafe.Pointer(usbEnumPtr)),
		0,
		winDIGCFAllClasses|winDIGCFPresent,
	)
	if setHandle == 0 || setHandle == ^uintptr(0) {
		var guids []windows.GUID
		for g := range guidSet {
			guids = append(guids, g)
		}
		return nil, guids
	}
	defer procSetupDiDestroyDeviceInfoList.Call(setHandle)

	var nodes []winPnPUSBNode
	serialByVIDPID := map[uint32]string{}

	for idx := uint32(0); ; idx++ {
		var devData winSPDevInfoData
		devData.cbSize = uint32(unsafe.Sizeof(devData))
		r1, _, _ := procSetupDiEnumDeviceInfo.Call(setHandle, uintptr(idx), uintptr(unsafe.Pointer(&devData)))
		if r1 == 0 {
			break
		}

		var instBuf [512]uint16
		var reqChars uint32
		rID, _, _ := procSetupDiGetDeviceInstanceIdW.Call(
			setHandle,
			uintptr(unsafe.Pointer(&devData)),
			uintptr(unsafe.Pointer(&instBuf[0])),
			uintptr(len(instBuf)),
			uintptr(unsafe.Pointer(&reqChars)),
		)
		if rID == 0 {
			continue
		}
		instID := windows.UTF16ToString(instBuf[:])
		vid, pid, serial, isChild, ok := parseWinUSBInstanceVIDPIDSerial(instID)
		if !ok {
			continue
		}
		vpKey := uint32(vid)<<16 | uint32(pid)
		if serial != "" {
			serialByVIDPID[vpKey] = serial
		}

		// Collect custom Zadig / MSOS / INF WinUSB DeviceInterfaceGUID(s) from the device's registry key.
		regKeyRaw, _, _ := procSetupDiOpenDevRegKey.Call(
			setHandle,
			uintptr(unsafe.Pointer(&devData)),
			winDICSFlagGlobal,
			0,
			winDIRegDev,
			windows.KEY_READ,
		)
		if regKeyRaw != 0 && regKeyRaw != ^uintptr(0) {
			rk := windows.Handle(regKeyRaw)
			for _, gs := range readRegGUIDStrings(rk, "DeviceInterfaceGUIDs") {
				addGUIDStr(gs)
			}
			for _, gs := range readRegGUIDStrings(rk, "DeviceInterfaceGUID") {
				addGUIDStr(gs)
			}
			_ = windows.RegCloseKey(rk)
		}

		if isChild {
			continue
		}

		desc := readSetupDiStringProperty(setHandle, &devData, winSPDRPFriendlyName)
		if desc == "" {
			desc = readSetupDiStringProperty(setHandle, &devData, winSPDRPDeviceDesc)
		}
		service := readSetupDiStringProperty(setHandle, &devData, winSPDRPService)

		var devStatus, problemNum uint32
		cmRet, _, _ := procCMGetDevNodeStatus.Call(
			uintptr(unsafe.Pointer(&devStatus)),
			uintptr(unsafe.Pointer(&problemNum)),
			uintptr(devData.devInst),
			0,
		)
		const dnHasProblem = 0x00000400
		hasProb := cmRet == 0 && (devStatus&dnHasProblem != 0 || problemNum != 0)

		nodes = append(nodes, winPnPUSBNode{
			vid:        vid,
			pid:        pid,
			serial:     serial,
			desc:       desc,
			service:    service,
			problemNum: problemNum,
			hasProblem: hasProb,
		})
	}

	for i := range nodes {
		if nodes[i].serial == "" {
			vpKey := uint32(nodes[i].vid)<<16 | uint32(nodes[i].pid)
			nodes[i].serial = serialByVIDPID[vpKey]
		}
	}

	guids := make([]windows.GUID, 0, len(guidSet))
	for g := range guidSet {
		guids = append(guids, g)
	}
	return nodes, guids
}

func enumerateWinUSBInterfacePaths(guids []windows.GUID) []string {
	seen := map[string]bool{}
	var paths []string

	// On 64-bit Windows SP_DEVICE_INTERFACE_DETAIL_DATA_W has cbSize == 8; on 32-bit cbSize == 6.
	detailCbSize := uint32(8)
	if unsafe.Sizeof(uintptr(0)) == 4 {
		detailCbSize = 6
	}

	for i := range guids {
		g := guids[i]
		setHandle, _, _ := procSetupDiGetClassDevsW.Call(
			uintptr(unsafe.Pointer(&g)),
			0,
			0,
			winDIGCFPresent|winDIGCFDeviceInterface,
		)
		if setHandle == 0 || setHandle == ^uintptr(0) {
			continue
		}

		for idx := uint32(0); ; idx++ {
			var ifData winSPDeviceInterfaceData
			ifData.cbSize = uint32(unsafe.Sizeof(ifData))
			r1, _, _ := procSetupDiEnumDeviceInterfaces.Call(
				setHandle,
				0,
				uintptr(unsafe.Pointer(&g)),
				uintptr(idx),
				uintptr(unsafe.Pointer(&ifData)),
			)
			if r1 == 0 {
				break
			}

			var reqSize uint32
			_, _, _ = procSetupDiGetDeviceInterfaceDetailW.Call(
				setHandle,
				uintptr(unsafe.Pointer(&ifData)),
				0,
				0,
				uintptr(unsafe.Pointer(&reqSize)),
				0,
			)
			if reqSize < detailCbSize+2 || reqSize > 4096 {
				continue
			}

			raw := make([]byte, reqSize)
			binary.LittleEndian.PutUint32(raw[0:4], detailCbSize)
			rDet, _, _ := procSetupDiGetDeviceInterfaceDetailW.Call(
				setHandle,
				uintptr(unsafe.Pointer(&ifData)),
				uintptr(unsafe.Pointer(&raw[0])),
				uintptr(reqSize),
				0,
				0,
			)
			if rDet == 0 {
				continue
			}

			// DevicePath starts at byte offset 4 (WCHAR DevicePath[ANYSIZE_ARRAY]).
			u16Slice := unsafe.Slice((*uint16)(unsafe.Pointer(&raw[4])), (len(raw)-4)/2)
			devPath := strings.TrimSpace(windows.UTF16ToString(u16Slice))
			if devPath == "" {
				continue
			}
			key := strings.ToLower(devPath)
			if !seen[key] {
				seen[key] = true
				paths = append(paths, devPath)
			}
		}

		procSetupDiDestroyDeviceInfoList.Call(setHandle)
	}
	return paths
}

func winusbGetDescriptor(winusbHandle windows.Handle, descType, index uint8, langID uint16, buf []byte) (int, error) {
	if len(buf) == 0 {
		return 0, nil
	}
	var transferred uint32
	r1, _, err := procWinUsbGetDescriptor.Call(
		uintptr(winusbHandle),
		uintptr(descType),
		uintptr(index),
		uintptr(langID),
		uintptr(unsafe.Pointer(&buf[0])),
		uintptr(len(buf)),
		uintptr(unsafe.Pointer(&transferred)),
	)
	runtime.KeepAlive(buf)
	if r1 == 0 {
		return 0, err
	}
	return int(transferred), nil
}

func winusbReadStringDesc(winusbHandle windows.Handle, idx uint8) string {
	if idx == 0 {
		return ""
	}
	var buf [255]byte
	n, err := winusbGetDescriptor(winusbHandle, usbDescTypeString, idx, 0x0409, buf[:])
	if err != nil || n < 2 {
		return ""
	}
	return decodeUSBUTF16StringDescriptor(buf[:n])
}

func probeWinUSBDFUPath(devPath string) (dfuDeviceInfo, bool) {
	pathPtr, err := windows.UTF16PtrFromString(devPath)
	if err != nil {
		return dfuDeviceInfo{}, false
	}
	fileHandle, err := windows.CreateFile(
		pathPtr,
		windows.GENERIC_READ|windows.GENERIC_WRITE,
		windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE,
		nil,
		windows.OPEN_EXISTING,
		windows.FILE_FLAG_OVERLAPPED,
		0,
	)
	if err != nil {
		return dfuDeviceInfo{}, false
	}
	defer windows.CloseHandle(fileHandle)

	var winusbHandle windows.Handle
	r1, _, _ := procWinUsbInitialize.Call(uintptr(fileHandle), uintptr(unsafe.Pointer(&winusbHandle)))
	if r1 == 0 || winusbHandle == 0 {
		return dfuDeviceInfo{}, false
	}
	defer procWinUsbFree.Call(uintptr(winusbHandle))

	var devDesc [18]byte
	n, err := winusbGetDescriptor(winusbHandle, 0x01 /* USB_DEVICE_DESCRIPTOR_TYPE */, 0, 0, devDesc[:])
	if err != nil || n < 18 {
		return dfuDeviceInfo{}, false
	}

	var cfgHdr [9]byte
	n, err = winusbGetDescriptor(winusbHandle, usbDescTypeConfig, 0, 0, cfgHdr[:])
	if err != nil || n < 9 {
		return dfuDeviceInfo{}, false
	}
	totalCfgLen := int(binary.LittleEndian.Uint16(cfgHdr[2:4]))
	if totalCfgLen < 9 || totalCfgLen > 4096 {
		return dfuDeviceInfo{}, false
	}
	cfgRaw := make([]byte, totalCfgLen)
	n, err = winusbGetDescriptor(winusbHandle, usbDescTypeConfig, 0, 0, cfgRaw)
	if err != nil || n < 9 {
		return dfuDeviceInfo{}, false
	}

	alts := parseUSBConfigDFUInterfaces(cfgRaw[:n])
	if len(alts) == 0 {
		return dfuDeviceInfo{}, false
	}

	vid := binary.LittleEndian.Uint16(devDesc[8:10])
	pid := binary.LittleEndian.Uint16(devDesc[10:12])
	bcdDev := binary.LittleEndian.Uint16(devDesc[12:14])
	iMfg := devDesc[14]
	iProd := devDesc[15]
	iSer := devDesc[16]

	return dfuDeviceInfo{
		VID:          vid,
		PID:          pid,
		BCDDevice:    bcdDev,
		Manufacturer: winusbReadStringDesc(winusbHandle, iMfg),
		Product:      winusbReadStringDesc(winusbHandle, iProd),
		Serial:       winusbReadStringDesc(winusbHandle, iSer),
		Path:         devPath,
		AltSettings:  alts,
	}, true
}

func enumeratePlatformDFUDevices() []dfuDeviceInfo {
	nodes, guids := scanWinPnPUSBNodesAndGUIDs()
	paths := enumerateWinUSBInterfacePaths(guids)

	var out []dfuDeviceInfo
	coveredVIDPID := map[uint32]bool{}
	seenPhysical := map[string]bool{}
	seenSerial := map[string]bool{}

	for _, p := range paths {
		physKey := winUSBPhysicalDeviceKey(p)
		if seenPhysical[physKey] {
			continue
		}
		if info, ok := probeWinUSBDFUPath(p); ok {
			vpKey := uint32(info.VID)<<16 | uint32(info.PID)
			if info.Serial == "" {
				for _, n := range nodes {
					if n.vid == info.VID && n.pid == info.PID && n.serial != "" {
						info.Serial = n.serial
						break
					}
				}
			}
			seenPhysical[physKey] = true
			if info.Serial != "" {
				serKey := info.VIDPID() + ":" + strings.ToUpper(info.Serial)
				if seenSerial[serKey] {
					continue
				}
				seenSerial[serKey] = true
			}
			coveredVIDPID[vpKey] = true
			out = append(out, info)
		}
	}

	// Surface attached USB DFU bootloaders that Windows PnP sees but cannot open
	// via WinUSB (e.g. Device Manager Code 28 missing driver, or legacy STTub30).
	for _, n := range nodes {
		vpKey := uint32(n.vid)<<16 | uint32(n.pid)
		if coveredVIDPID[vpKey] || !isKnownDFUBootloaderUSBNode(n) {
			continue
		}
		note := "WinUSB driver is not bound to this device"
		switch {
		case n.problemNum == winCMProbFailedInstall:
			note = "Windows has no WinUSB driver installed for it (Device Manager Code 28)"
		case n.hasProblem && n.problemNum != 0:
			note = fmt.Sprintf("Windows Device Manager reported error Code %d", n.problemNum)
		case n.service != "" && !strings.EqualFold(n.service, "WINUSB"):
			note = fmt.Sprintf("Windows bound driver %q instead of WinUSB", n.service)
		}
		coveredVIDPID[vpKey] = true
		out = append(out, dfuDeviceInfo{
			VID:           n.vid,
			PID:           n.pid,
			Serial:        n.serial,
			Product:       n.desc,
			DriverMissing: true,
			DriverNote:    note,
		})
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].DriverMissing != out[j].DriverMissing {
			return !out[i].DriverMissing
		}
		return out[i].VIDPID()+out[i].Serial < out[j].VIDPID()+out[j].Serial
	})
	return out
}

type windowsDFUUSBHandle struct {
	fileHandle   windows.Handle
	winusbHandle windows.Handle
	assocHandles map[uint8]windows.Handle
	baseIfaceNum uint8
	info         dfuDeviceInfo
}

func openPlatformDFUDevice(info dfuDeviceInfo) (dfuUSBHandle, error) {
	if info.DriverMissing || info.Path == "" {
		return nil, fmt.Errorf("USB DFU device %s has no active WinUSB driver (%s)", info.VIDPID(), info.DriverNote)
	}
	pathPtr, err := windows.UTF16PtrFromString(info.Path)
	if err != nil {
		return nil, err
	}
	fileHandle, err := windows.CreateFile(
		pathPtr,
		windows.GENERIC_READ|windows.GENERIC_WRITE,
		windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE,
		nil,
		windows.OPEN_EXISTING,
		windows.FILE_FLAG_OVERLAPPED,
		0,
	)
	if err != nil {
		return nil, fmt.Errorf("opening WinUSB DFU device %s: %w", info.VIDPID(), err)
	}

	var winusbHandle windows.Handle
	r1, _, wErr := procWinUsbInitialize.Call(uintptr(fileHandle), uintptr(unsafe.Pointer(&winusbHandle)))
	if r1 == 0 || winusbHandle == 0 {
		_ = windows.CloseHandle(fileHandle)
		return nil, fmt.Errorf("WinUsb_Initialize(%s) failed: %w", info.VIDPID(), wErr)
	}

	baseIface := uint8(0)
	if len(info.AltSettings) > 0 {
		baseIface = info.AltSettings[0].InterfaceNumber
	}
	return &windowsDFUUSBHandle{
		fileHandle:   fileHandle,
		winusbHandle: winusbHandle,
		assocHandles: map[uint8]windows.Handle{baseIface: winusbHandle},
		baseIfaceNum: baseIface,
		info:         info,
	}, nil
}

func (h *windowsDFUUSBHandle) Info() dfuDeviceInfo { return h.info }

func (h *windowsDFUUSBHandle) interfaceHandleFor(ifaceNum uint8) windows.Handle {
	if ih, ok := h.assocHandles[ifaceNum]; ok {
		return ih
	}
	if ifaceNum > h.baseIfaceNum {
		assocIdx := ifaceNum - h.baseIfaceNum - 1
		var assoc windows.Handle
		r1, _, _ := procWinUsbGetAssociatedInterface.Call(
			uintptr(h.winusbHandle),
			uintptr(assocIdx),
			uintptr(unsafe.Pointer(&assoc)),
		)
		if r1 != 0 && assoc != 0 {
			h.assocHandles[ifaceNum] = assoc
			return assoc
		}
	}
	return h.winusbHandle
}

func (h *windowsDFUUSBHandle) ClaimAndSetAlt(interfaceNum, altSetting uint8) error {
	ih := h.interfaceHandleFor(interfaceNum)
	r1, _, err := procWinUsbSetCurrentAlternateSetting.Call(uintptr(ih), uintptr(altSetting))
	if r1 == 0 {
		// Fall back to a direct standard SET_INTERFACE (bRequest=0x0B) EP0 transfer
		// if WinUsb_SetCurrentAlternateSetting rejected a composite interface handle.
		cErr := h.ControlOut(
			usbReqDirOut|usbReqTypeStandard|usbReqRecipIface,
			0x0B, // SET_INTERFACE
			uint16(altSetting),
			uint16(interfaceNum),
			nil,
			2*time.Second,
		)
		if cErr != nil && altSetting != 0 {
			return fmt.Errorf("WinUsb_SetCurrentAlternateSetting(iface=%d, alt=%d): %w", interfaceNum, altSetting, err)
		}
	}
	return nil
}

func packWinUSBSetupPacket(bmRequestType, bRequest uint8, wValue, wIndex, wLength uint16) uintptr {
	// WINUSB_SETUP_PACKET is an 8-byte packed struct passed by value in a single
	// 64-bit register on windows/amd64 and windows/arm64.
	v := uint64(bmRequestType) |
		uint64(bRequest)<<8 |
		uint64(wValue)<<16 |
		uint64(wIndex)<<32 |
		uint64(wLength)<<48
	return uintptr(v)
}

func (h *windowsDFUUSBHandle) setControlTimeout(timeout time.Duration) {
	ms := uint32(max(timeout.Milliseconds(), 100))
	_, _, _ = procWinUsbSetPipePolicy.Call(
		uintptr(h.winusbHandle),
		0x00, // Default control pipe EP0
		winUSBPipeTransferTimeout,
		4,
		uintptr(unsafe.Pointer(&ms)),
	)
}

func (h *windowsDFUUSBHandle) control(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	h.setControlTimeout(timeout)
	setup := packWinUSBSetupPacket(bmRequestType, bRequest, wValue, wIndex, uint16(len(buf)))

	var bufPtr uintptr
	var pinner runtime.Pinner
	if len(buf) > 0 {
		pinner.Pin(&buf[0])
		defer pinner.Unpin()
		bufPtr = uintptr(unsafe.Pointer(&buf[0]))
	}

	var transferred uint32
	r1, _, err := procWinUsbControlTransfer.Call(
		uintptr(h.winusbHandle),
		setup,
		bufPtr,
		uintptr(len(buf)),
		uintptr(unsafe.Pointer(&transferred)),
		0,
	)
	runtime.KeepAlive(buf)
	if r1 == 0 {
		if err != nil && err != syscall.Errno(0) {
			return 0, err
		}
		return 0, errors.New("WinUsb_ControlTransfer failed")
	}
	return int(transferred), nil
}

func (h *windowsDFUUSBHandle) ControlOut(bmRequestType, bRequest uint8, wValue, wIndex uint16, data []byte, timeout time.Duration) error {
	_, err := h.control(bmRequestType, bRequest, wValue, wIndex, data, timeout)
	return err
}

func (h *windowsDFUUSBHandle) ControlIn(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	return h.control(bmRequestType, bRequest, wValue, wIndex, buf, timeout)
}

func (h *windowsDFUUSBHandle) ResetUSB() error {
	return nil
}

func (h *windowsDFUUSBHandle) Close() error {
	for iface, ih := range h.assocHandles {
		if iface != h.baseIfaceNum && ih != 0 && ih != h.winusbHandle {
			procWinUsbFree.Call(uintptr(ih))
		}
	}
	h.assocHandles = nil
	if h.winusbHandle != 0 {
		procWinUsbFree.Call(uintptr(h.winusbHandle))
		h.winusbHandle = 0
	}
	if h.fileHandle != 0 && h.fileHandle != windows.InvalidHandle {
		err := windows.CloseHandle(h.fileHandle)
		h.fileHandle = 0
		return err
	}
	return nil
}
