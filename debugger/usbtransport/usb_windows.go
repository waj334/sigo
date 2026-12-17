//go:build windows

package usbtransport

import (
	"encoding/binary"
	"errors"
	"fmt"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	modSetupAPI = windows.NewLazySystemDLL("setupapi.dll")
	modWinUSB   = windows.NewLazySystemDLL("winusb.dll")

	procSetupDiGetClassDevsW             = modSetupAPI.NewProc("SetupDiGetClassDevsW")
	procSetupDiDestroyDeviceInfoList     = modSetupAPI.NewProc("SetupDiDestroyDeviceInfoList")
	procSetupDiEnumDeviceInfo            = modSetupAPI.NewProc("SetupDiEnumDeviceInfo")
	procSetupDiGetDeviceInstanceIdW      = modSetupAPI.NewProc("SetupDiGetDeviceInstanceIdW")
	procSetupDiOpenDevRegKey             = modSetupAPI.NewProc("SetupDiOpenDevRegKey")
	procSetupDiEnumDeviceInterfaces      = modSetupAPI.NewProc("SetupDiEnumDeviceInterfaces")
	procSetupDiGetDeviceInterfaceDetailW = modSetupAPI.NewProc("SetupDiGetDeviceInterfaceDetailW")

	procWinUsbInitialize             = modWinUSB.NewProc("WinUsb_Initialize")
	procWinUsbFree                   = modWinUSB.NewProc("WinUsb_Free")
	procWinUsbGetAssociatedInterface = modWinUSB.NewProc("WinUsb_GetAssociatedInterface")
	procWinUsbGetDescriptor          = modWinUSB.NewProc("WinUsb_GetDescriptor")
	procWinUsbSetCurrentAltSetting   = modWinUSB.NewProc("WinUsb_SetCurrentAlternateSetting")
	procWinUsbSetPipePolicy          = modWinUSB.NewProc("WinUsb_SetPipePolicy")
	procWinUsbReadPipe               = modWinUSB.NewProc("WinUsb_ReadPipe")
	procWinUsbWritePipe              = modWinUSB.NewProc("WinUsb_WritePipe")
	procWinUsbControlTransfer        = modWinUSB.NewProc("WinUsb_ControlTransfer")
)

const (
	winDIGCFPresent         = 0x00000002
	winDIGCFAllClasses      = 0x00000004
	winDIGCFDeviceInterface = 0x00000010
	winDICSFlagGlobal       = 0x00000001
	winDIRegDev             = 0x00000001

	winUSBPipeTransferTimeout = 0x03

	winErrGenFailure         syscall.Errno = 31
	winErrBadCommand         syscall.Errno = 22
	winErrSemTimeout         syscall.Errno = 121
	winErrOperationAborted   syscall.Errno = 995
	winErrDeviceNotConnected syscall.Errno = 1167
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

func collectWinUSBGUIDs(extra []string) []windows.GUID {
	guidSet := map[windows.GUID]bool{}
	addStr := func(s string) {
		s = strings.TrimSpace(s)
		if !strings.HasPrefix(s, "{") || !strings.HasSuffix(s, "}") {
			return
		}
		if g, err := windows.GUIDFromString(s); err == nil {
			guidSet[g] = true
		}
	}

	// Standard USB Device GUID, SiGo GDB / CMSIS-DAP v2 WinUSB GUID, and DFU GUID.
	addStr("{A5DCBF10-6530-11D2-901F-00C04FB951ED}")
	addStr("{CDB3B5AD-293B-4663-AA36-1AAE46463776}")
	addStr("{DEE824EF-729B-4A0E-9C14-B7117D33A817}")
	for _, s := range extra {
		addStr(s)
	}

	// Also harvest any DeviceInterfaceGUIDs registered under HKLM\...\USB\...
	usbEnumPtr, _ := windows.UTF16PtrFromString("USB")
	setHandle, _, _ := procSetupDiGetClassDevsW.Call(
		0,
		uintptr(unsafe.Pointer(usbEnumPtr)),
		0,
		winDIGCFAllClasses|winDIGCFPresent,
	)
	if setHandle != 0 && setHandle != ^uintptr(0) {
		defer procSetupDiDestroyDeviceInfoList.Call(setHandle)
		for idx := uint32(0); ; idx++ {
			var devData winSPDevInfoData
			devData.cbSize = uint32(unsafe.Sizeof(devData))
			r1, _, _ := procSetupDiEnumDeviceInfo.Call(setHandle, uintptr(idx), uintptr(unsafe.Pointer(&devData)))
			if r1 == 0 {
				break
			}
			keyRaw, _, _ := procSetupDiOpenDevRegKey.Call(
				setHandle,
				uintptr(unsafe.Pointer(&devData)),
				winDICSFlagGlobal,
				0,
				winDIRegDev,
				windows.KEY_READ,
			)
			if keyRaw != 0 && keyRaw != ^uintptr(0) {
				regKey := windows.Handle(keyRaw)
				for _, gs := range readWinRegGUIDs(regKey, "DeviceInterfaceGUIDs") {
					addStr(gs)
				}
				for _, gs := range readWinRegGUIDs(regKey, "DeviceInterfaceGUID") {
					addStr(gs)
				}
				_ = windows.RegCloseKey(regKey)
			}
		}
	}

	out := make([]windows.GUID, 0, len(guidSet))
	for g := range guidSet {
		out = append(out, g)
	}
	return out
}

func readWinRegGUIDs(regKey windows.Handle, valueName string) []string {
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

func listWinUSBPaths(guids []windows.GUID) []string {
	detailCbSize := uint32(8)
	if unsafe.Sizeof(uintptr(0)) == 4 {
		detailCbSize = 6
	}
	seen := map[string]bool{}
	var paths []string

	for _, g := range guids {
		gCopy := g
		setHandle, _, _ := procSetupDiGetClassDevsW.Call(
			uintptr(unsafe.Pointer(&gCopy)),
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
				uintptr(unsafe.Pointer(&gCopy)),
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
			u16 := unsafe.Slice((*uint16)(unsafe.Pointer(&raw[4])), (len(raw)-4)/2)
			devPath := strings.TrimSpace(windows.UTF16ToString(u16))
			if devPath == "" {
				continue
			}
			k := strings.ToLower(devPath)
			if !seen[k] {
				seen[k] = true
				paths = append(paths, devPath)
			}
		}
		procSetupDiDestroyDeviceInfoList.Call(setHandle)
	}
	return paths
}

func winusbGetDesc(wh windows.Handle, descType, idx uint8, langID uint16, buf []byte) (int, error) {
	if len(buf) == 0 {
		return 0, nil
	}
	var transferred uint32
	r1, _, err := procWinUsbGetDescriptor.Call(
		uintptr(wh),
		uintptr(descType),
		uintptr(idx),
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

func winusbStringDesc(wh windows.Handle, idx uint8) string {
	if idx == 0 {
		return ""
	}
	var buf [255]byte
	n, err := winusbGetDesc(wh, 0x03, idx, 0x0409, buf[:])
	if err != nil || n < 2 {
		return ""
	}
	return DecodeUTF16LEStringDescriptor(buf[:n])
}

// parseWinPathMI extracts `&mi_XX` composite interface number from a WinUSB symbolic link path.
func parseWinPathMI(devPath string) (uint8, bool) {
	low := strings.ToLower(devPath)
	idx := strings.Index(low, "&mi_")
	if idx < 0 || idx+6 > len(low) {
		return 0, false
	}
	v, err := strconv.ParseUint(low[idx+4:idx+6], 16, 8)
	if err != nil {
		return 0, false
	}
	return uint8(v), true
}

func probeWinUSBDevice(devPath string) (DeviceInfo, bool) {
	pathPtr, err := windows.UTF16PtrFromString(devPath)
	if err != nil {
		return DeviceInfo{}, false
	}
	fh, err := windows.CreateFile(
		pathPtr,
		windows.GENERIC_READ|windows.GENERIC_WRITE,
		windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE,
		nil,
		windows.OPEN_EXISTING,
		windows.FILE_FLAG_OVERLAPPED,
		0,
	)
	if err != nil {
		return DeviceInfo{}, false
	}
	defer windows.CloseHandle(fh)

	var wh windows.Handle
	r1, _, _ := procWinUsbInitialize.Call(uintptr(fh), uintptr(unsafe.Pointer(&wh)))
	if r1 == 0 || wh == 0 {
		return DeviceInfo{}, false
	}
	defer procWinUsbFree.Call(uintptr(wh))

	var devDesc [18]byte
	if n, err := winusbGetDesc(wh, 0x01, 0, 0, devDesc[:]); err != nil || n < 18 {
		return DeviceInfo{}, false
	}

	var cfgHdr [9]byte
	if n, err := winusbGetDesc(wh, 0x02, 0, 0, cfgHdr[:]); err != nil || n < 9 {
		return DeviceInfo{}, false
	}
	totalLen := int(binary.LittleEndian.Uint16(cfgHdr[2:4]))
	if totalLen < 9 || totalLen > 4096 {
		return DeviceInfo{}, false
	}
	cfgRaw := make([]byte, totalLen)
	n, err := winusbGetDesc(wh, 0x02, 0, 0, cfgRaw)
	if err != nil || n < 9 {
		return DeviceInfo{}, false
	}

	allIfaces := ParseConfigDescriptor(cfgRaw[:n])
	// If this WinUSB symbolic link points specifically to composite child `&mi_XX`,
	// restrict Interfaces to that child interface (and any associated interfaces)
	// so Open picks the exact WinUSB child path that owns those endpoints.
	if mi, hasMI := parseWinPathMI(devPath); hasMI {
		var filtered []InterfaceInfo
		for _, ifc := range allIfaces {
			if ifc.Number == mi {
				filtered = append(filtered, ifc)
			}
		}
		if len(filtered) > 0 {
			allIfaces = filtered
		}
	}
	for i := range allIfaces {
		if allIfaces[i].StringIndex != 0 {
			allIfaces[i].Name = winusbStringDesc(wh, allIfaces[i].StringIndex)
		}
	}

	return DeviceInfo{
		VID:          binary.LittleEndian.Uint16(devDesc[8:10]),
		PID:          binary.LittleEndian.Uint16(devDesc[10:12]),
		BCDDevice:    binary.LittleEndian.Uint16(devDesc[12:14]),
		Manufacturer: winusbStringDesc(wh, devDesc[14]),
		Product:      winusbStringDesc(wh, devDesc[15]),
		Serial:       winusbStringDesc(wh, devDesc[16]),
		Path:         devPath,
		Interfaces:   allIfaces,
	}, true
}

func enumeratePlatformDevices(filter Filter) ([]DeviceInfo, error) {
	guids := collectWinUSBGUIDs(filter.WinUSBGUIDs)
	paths := listWinUSBPaths(guids)

	var out []DeviceInfo
	for _, p := range paths {
		if dev, ok := probeWinUSBDevice(p); ok {
			out = append(out, dev)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Path < out[j].Path
	})
	return out, nil
}

type windowsHandle struct {
	mu           sync.RWMutex
	fileHandle   windows.Handle
	winusbHandle windows.Handle
	ifaceHandle  windows.Handle
	dev          DeviceInfo
	ifc          InterfaceInfo
	lastReadTO   uint32
	lastWriteTO  uint32
	closed       bool
}

func openPlatformDevice(dev DeviceInfo, interfaceNum uint8) (Handle, error) {
	if dev.Path == "" {
		return nil, errors.New("empty WinUSB device path")
	}
	var selected InterfaceInfo
	found := false
	for _, ifc := range dev.Interfaces {
		if ifc.Number == interfaceNum {
			selected = ifc
			found = true
			if ifc.HasBulkPair() {
				break
			}
		}
	}
	if !found {
		return nil, fmt.Errorf("WinUSB device %s has no interface %d", dev.VIDPID(), interfaceNum)
	}

	pathPtr, err := windows.UTF16PtrFromString(dev.Path)
	if err != nil {
		return nil, err
	}
	fh, err := windows.CreateFile(
		pathPtr,
		windows.GENERIC_READ|windows.GENERIC_WRITE,
		windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE,
		nil,
		windows.OPEN_EXISTING,
		windows.FILE_FLAG_OVERLAPPED,
		0,
	)
	if err != nil {
		return nil, fmt.Errorf("opening WinUSB device %s: %w", dev.VIDPID(), err)
	}

	var wh windows.Handle
	r1, _, wErr := procWinUsbInitialize.Call(uintptr(fh), uintptr(unsafe.Pointer(&wh)))
	if r1 == 0 || wh == 0 {
		_ = windows.CloseHandle(fh)
		return nil, fmt.Errorf("WinUsb_Initialize(%s) failed: %w", dev.VIDPID(), wErr)
	}

	ih := wh
	baseIface := uint8(0)
	if mi, hasMI := parseWinPathMI(dev.Path); hasMI {
		baseIface = mi
	} else if len(dev.Interfaces) > 0 {
		baseIface = dev.Interfaces[0].Number
	}
	if interfaceNum > baseIface {
		assocIdx := interfaceNum - baseIface - 1
		var assoc windows.Handle
		rAssoc, _, _ := procWinUsbGetAssociatedInterface.Call(
			uintptr(wh),
			uintptr(assocIdx),
			uintptr(unsafe.Pointer(&assoc)),
		)
		if rAssoc != 0 && assoc != 0 {
			ih = assoc
		}
	}

	if selected.AltSetting != 0 {
		_, _, _ = procWinUsbSetCurrentAltSetting.Call(uintptr(ih), uintptr(selected.AltSetting))
	}

	return &windowsHandle{
		fileHandle:   fh,
		winusbHandle: wh,
		ifaceHandle:  ih,
		dev:          dev,
		ifc:          selected,
	}, nil
}

func (h *windowsHandle) Device() DeviceInfo       { return h.dev }
func (h *windowsHandle) Interface() InterfaceInfo { return h.ifc }

func mapWinErr(err error) error {
	var errno syscall.Errno
	if errors.As(err, &errno) {
		switch errno {
		case winErrSemTimeout, winErrOperationAborted:
			return ErrTimeout
		case winErrDeviceNotConnected, winErrGenFailure, winErrBadCommand, syscall.ERROR_FILE_NOT_FOUND:
			return fmt.Errorf("%w: %v", ErrDisconnected, errno)
		}
	}
	return err
}

func (h *windowsHandle) setPipeTimeout(pipeID uint8, ms uint32) {
	_, _, _ = procWinUsbSetPipePolicy.Call(
		uintptr(h.ifaceHandle),
		uintptr(pipeID),
		winUSBPipeTransferTimeout,
		4,
		uintptr(unsafe.Pointer(&ms)),
	)
}

func (h *windowsHandle) BulkRead(buf []byte, timeout time.Duration) (int, error) {
	if h.ifc.BulkIn == 0 {
		return 0, errors.New("WinUSB interface has no Bulk IN pipe")
	}
	if len(buf) == 0 {
		return 0, nil
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return 0, ErrDisconnected
	}

	ms := uint32(100)
	if timeout > 0 {
		ms = uint32(max(timeout.Milliseconds(), 1))
	}
	if ms != h.lastReadTO {
		h.setPipeTimeout(h.ifc.BulkIn, ms)
		h.lastReadTO = ms
	}

	var pinner runtime.Pinner
	pinner.Pin(&buf[0])
	defer pinner.Unpin()
	var transferred uint32
	r1, _, err := procWinUsbReadPipe.Call(
		uintptr(h.ifaceHandle),
		uintptr(h.ifc.BulkIn),
		uintptr(unsafe.Pointer(&buf[0])),
		uintptr(len(buf)),
		uintptr(unsafe.Pointer(&transferred)),
		0,
	)
	runtime.KeepAlive(buf)
	if r1 == 0 {
		return 0, mapWinErr(err)
	}
	return int(transferred), nil
}

func (h *windowsHandle) BulkWrite(data []byte, timeout time.Duration) (int, error) {
	if h.ifc.BulkOut == 0 {
		return 0, errors.New("WinUSB interface has no Bulk OUT pipe")
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return 0, ErrDisconnected
	}

	ms := uint32(1000)
	if timeout > 0 {
		ms = uint32(max(timeout.Milliseconds(), 1))
	}
	if ms != h.lastWriteTO {
		h.setPipeTimeout(h.ifc.BulkOut, ms)
		h.lastWriteTO = ms
	}

	var ptr uintptr
	var pinner runtime.Pinner
	if len(data) > 0 {
		pinner.Pin(&data[0])
		defer pinner.Unpin()
		ptr = uintptr(unsafe.Pointer(&data[0]))
	}
	var transferred uint32
	r1, _, err := procWinUsbWritePipe.Call(
		uintptr(h.ifaceHandle),
		uintptr(h.ifc.BulkOut),
		ptr,
		uintptr(len(data)),
		uintptr(unsafe.Pointer(&transferred)),
		0,
	)
	runtime.KeepAlive(data)
	if r1 == 0 {
		return 0, mapWinErr(err)
	}
	return int(transferred), nil
}

func packWinSetupPacket(bmRequestType, bRequest uint8, wValue, wIndex, wLength uint16) uintptr {
	v := uint64(bmRequestType) |
		uint64(bRequest)<<8 |
		uint64(wValue)<<16 |
		uint64(wIndex)<<32 |
		uint64(wLength)<<48
	return uintptr(v)
}

func (h *windowsHandle) control(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return 0, ErrDisconnected
	}
	ms := uint32(1000)
	if timeout > 0 {
		ms = uint32(max(timeout.Milliseconds(), 10))
	}
	_, _, _ = procWinUsbSetPipePolicy.Call(
		uintptr(h.winusbHandle),
		0x00,
		winUSBPipeTransferTimeout,
		4,
		uintptr(unsafe.Pointer(&ms)),
	)

	var ptr uintptr
	var pinner runtime.Pinner
	if len(buf) > 0 {
		pinner.Pin(&buf[0])
		defer pinner.Unpin()
		ptr = uintptr(unsafe.Pointer(&buf[0]))
	}
	setup := packWinSetupPacket(bmRequestType, bRequest, wValue, wIndex, uint16(len(buf)))
	var transferred uint32
	r1, _, err := procWinUsbControlTransfer.Call(
		uintptr(h.winusbHandle),
		setup,
		ptr,
		uintptr(len(buf)),
		uintptr(unsafe.Pointer(&transferred)),
		0,
	)
	runtime.KeepAlive(buf)
	if r1 == 0 {
		return 0, mapWinErr(err)
	}
	return int(transferred), nil
}

func (h *windowsHandle) ControlIn(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	return h.control(bmRequestType, bRequest, wValue, wIndex, buf, timeout)
}

func (h *windowsHandle) ControlOut(bmRequestType, bRequest uint8, wValue, wIndex uint16, data []byte, timeout time.Duration) error {
	_, err := h.control(bmRequestType, bRequest, wValue, wIndex, data, timeout)
	return err
}

func (h *windowsHandle) ResetDevice() error {
	return nil
}

func (h *windowsHandle) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return nil
	}
	h.closed = true
	if h.ifaceHandle != 0 && h.ifaceHandle != h.winusbHandle {
		procWinUsbFree.Call(uintptr(h.ifaceHandle))
		h.ifaceHandle = 0
	}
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
