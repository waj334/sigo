//go:build windows

package programmer

import (
	"fmt"
	"runtime"
	"sort"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

var (
	modHID      = syscall.NewLazyDLL("hid.dll")
	modSetupAPI = syscall.NewLazyDLL("setupapi.dll")
	modKernel32 = syscall.NewLazyDLL("kernel32.dll")
	modAdvapi32 = syscall.NewLazyDLL("advapi32.dll")

	procHidDGetHidGuid               = modHID.NewProc("HidD_GetHidGuid")
	procHidDGetAttributes            = modHID.NewProc("HidD_GetAttributes")
	procHidDGetPreparsedData         = modHID.NewProc("HidD_GetPreparsedData")
	procHidDFreePreparsedData        = modHID.NewProc("HidD_FreePreparsedData")
	procHidPGetCaps                  = modHID.NewProc("HidP_GetCaps")
	procSetupDiGetClassDevsW         = modSetupAPI.NewProc("SetupDiGetClassDevsW")
	procSetupDiEnumDeviceInterfaces  = modSetupAPI.NewProc("SetupDiEnumDeviceInterfaces")
	procSetupDiGetDeviceInterfaceDet = modSetupAPI.NewProc("SetupDiGetDeviceInterfaceDetailW")
	procSetupDiEnumDeviceInfo        = modSetupAPI.NewProc("SetupDiEnumDeviceInfo")
	procSetupDiGetDeviceInstanceIdW  = modSetupAPI.NewProc("SetupDiGetDeviceInstanceIdW")
	procSetupDiOpenDevRegKey         = modSetupAPI.NewProc("SetupDiOpenDevRegKey")
	procSetupDiDestroyDeviceInfoList = modSetupAPI.NewProc("SetupDiDestroyDeviceInfoList")

	procCreateEventW        = modKernel32.NewProc("CreateEventW")
	procResetEvent          = modKernel32.NewProc("ResetEvent")
	procWriteFile           = modKernel32.NewProc("WriteFile")
	procWaitForSingleObject = modKernel32.NewProc("WaitForSingleObject")
	procCancelIoEx          = modKernel32.NewProc("CancelIoEx")
	procGetOverlappedResult = modKernel32.NewProc("GetOverlappedResult")

	procRegQueryValueExW = modAdvapi32.NewProc("RegQueryValueExW")
	procRegCloseKey      = modAdvapi32.NewProc("RegCloseKey")
)

const (
	digcfPresent         = 0x00000002
	digcfDeviceInterface = 0x00000010

	fileFlagOverlapped = 0x40000000

	dicsFlagGlobal = 0x00000001
	diregDev       = 0x00000001

	waitObject0 = 0x00000000
	waitTimeout = 0x00000102

	hidpStatusSuccess = 0x00110000

	errDeviceNotConnected syscall.Errno = 1167
)

type windowsGUID struct {
	Data1 uint32
	Data2 uint16
	Data3 uint16
	Data4 [8]byte
}

// GUID_DEVINTERFACE_COMPORT ({86E0D1E0-8089-11D0-9CE4-08003E301F73}).
var guidDevInterfaceComPort = windowsGUID{
	Data1: 0x86E0D1E0,
	Data2: 0x8089,
	Data3: 0x11D0,
	Data4: [8]byte{0x9C, 0xE4, 0x08, 0x00, 0x3E, 0x30, 0x1F, 0x73},
}

type spDeviceInterfaceData struct {
	cbSize             uint32
	interfaceClassGuid windowsGUID
	flags              uint32
	reserved           uintptr
}

type spDevinfoData struct {
	cbSize    uint32
	classGuid windowsGUID
	devInst   uint32
	reserved  uintptr
}

type hiddAttributes struct {
	size          uint32
	vendorID      uint16
	productID     uint16
	versionNumber uint16
}

type hidpCaps struct {
	usage                     uint16
	usagePage                 uint16
	inputReportByteLength     uint16
	outputReportByteLength    uint16
	featureReportByteLength   uint16
	reserved                  [17]uint16
	numberLinkCollectionNodes uint16
	numberInputButtonCaps     uint16
	numberInputValueCaps      uint16
	numberInputDataIndices    uint16
	numberOutputButtonCaps    uint16
	numberOutputValueCaps     uint16
	numberOutputDataIndices   uint16
	numberFeatureButtonCaps   uint16
	numberFeatureValueCaps    uint16
	numberFeatureDataIndices  uint16
}

type windowsHalfKay struct {
	handle syscall.Handle
	event  syscall.Handle
}

func halfKaySupported() bool { return true }

// detailDataCbSize returns sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W): 8 bytes
// under 64-bit Windows packing, 6 bytes under 32-bit Windows packing.
func detailDataCbSize() uint32 {
	if unsafe.Sizeof(uintptr(0)) == 8 {
		return 8
	}
	return 6
}

// openHalfKay enumerates Windows HID interfaces via SetupAPI and opens the
// first PJRC HalfKay bootloader device (16C0:0478).
func openHalfKay() (halfKayDevice, error) {
	var hidGUID windowsGUID
	procHidDGetHidGuid.Call(uintptr(unsafe.Pointer(&hidGUID)))

	rInfo, _, e1 := procSetupDiGetClassDevsW.Call(
		uintptr(unsafe.Pointer(&hidGUID)),
		0,
		0,
		digcfPresent|digcfDeviceInterface,
	)
	if syscall.Handle(rInfo) == syscall.InvalidHandle {
		return nil, fmt.Errorf("SetupDiGetClassDevsW: %w", e1)
	}
	defer procSetupDiDestroyDeviceInfoList.Call(rInfo)

	for index := uint32(0); ; index++ {
		var iface spDeviceInterfaceData
		iface.cbSize = uint32(unsafe.Sizeof(iface))
		rEnum, _, _ := procSetupDiEnumDeviceInterfaces.Call(
			rInfo,
			0,
			uintptr(unsafe.Pointer(&hidGUID)),
			uintptr(index),
			uintptr(unsafe.Pointer(&iface)),
		)
		if rEnum == 0 {
			break
		}

		var reqSize uint32
		procSetupDiGetDeviceInterfaceDet.Call(
			rInfo,
			uintptr(unsafe.Pointer(&iface)),
			0,
			0,
			uintptr(unsafe.Pointer(&reqSize)),
			0,
		)
		if reqSize < 8 {
			continue
		}

		detailBuf := make([]byte, reqSize)
		*(*uint32)(unsafe.Pointer(&detailBuf[0])) = detailDataCbSize()
		rDet, _, _ := procSetupDiGetDeviceInterfaceDet.Call(
			rInfo,
			uintptr(unsafe.Pointer(&iface)),
			uintptr(unsafe.Pointer(&detailBuf[0])),
			uintptr(reqSize),
			0,
			0,
		)
		if rDet == 0 {
			continue
		}

		// DevicePath starts at byte offset 4 (immediately after DWORD cbSize).
		pathChars := int(reqSize-4) / 2
		if pathChars <= 0 {
			continue
		}
		pathUTF16 := unsafe.Slice((*uint16)(unsafe.Pointer(&detailBuf[4])), pathChars)

		h, err := syscall.CreateFile(
			&pathUTF16[0],
			syscall.GENERIC_READ|syscall.GENERIC_WRITE,
			syscall.FILE_SHARE_READ|syscall.FILE_SHARE_WRITE,
			nil,
			syscall.OPEN_EXISTING,
			fileFlagOverlapped,
			0,
		)
		if err != nil {
			continue
		}

		var attr hiddAttributes
		attr.size = uint32(unsafe.Sizeof(attr))
		rAttr, _, _ := procHidDGetAttributes.Call(uintptr(h), uintptr(unsafe.Pointer(&attr)))
		if byte(rAttr) == 0 || attr.vendorID != halfKayVID || attr.productID != halfKayPID {
			_ = syscall.CloseHandle(h)
			continue
		}

		// Lockable Teensy 4.x bootloaders can expose a secondary HID collection
		// (e.g. UsagePage 0xFF00 for HAB); match HalfKay's 0xFF9C collection.
		var preparsed uintptr
		rPP, _, _ := procHidDGetPreparsedData.Call(uintptr(h), uintptr(unsafe.Pointer(&preparsed)))
		if byte(rPP) != 0 && preparsed != 0 {
			var caps hidpCaps
			rCaps, _, _ := procHidPGetCaps.Call(preparsed, uintptr(unsafe.Pointer(&caps)))
			procHidDFreePreparsedData.Call(preparsed)
			if uint32(rCaps) == hidpStatusSuccess && caps.usagePage != halfKayUsagePage {
				_ = syscall.CloseHandle(h)
				continue
			}
		}

		rEv, _, evErr := procCreateEventW.Call(0, 1, 0, 0)
		if rEv == 0 {
			_ = syscall.CloseHandle(h)
			return nil, fmt.Errorf("CreateEventW: %w", evErr)
		}
		return &windowsHalfKay{handle: h, event: syscall.Handle(rEv)}, nil
	}

	return nil, errNoHalfKay
}

func (h *windowsHalfKay) WriteReport(report []byte, timeout time.Duration) error {
	// Pin the goroutine to one OS thread so Win32 overlapped IRPs issued via
	// WriteFile are never orphaned or cancelled by Go thread migration.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	buf := make([]byte, 1+len(report)) // report ID 0 prefix + report
	copy(buf[1:], report)
	isReboot := len(report) >= 3 && report[0] == 0xFF && report[1] == 0xFF && report[2] == 0xFF

	deadline := time.Now().Add(timeout)
	var lastErr error
	for attempt := 0; ; attempt++ {
		remMs := time.Until(deadline).Milliseconds()
		if remMs < 1 {
			remMs = 1
		}
		if remMs > 0x7FFFFFFF {
			remMs = 0x7FFFFFFF
		}

		procResetEvent.Call(uintptr(h.event))
		var ov syscall.Overlapped
		ov.HEvent = h.event
		var written uint32

		r1, _, e1 := procWriteFile.Call(
			uintptr(h.handle),
			uintptr(unsafe.Pointer(&buf[0])),
			uintptr(len(buf)),
			uintptr(unsafe.Pointer(&written)),
			uintptr(unsafe.Pointer(&ov)),
		)
		if r1 == 0 {
			if e1 != syscall.ERROR_IO_PENDING {
				// NOTE: Do NOT treat ERROR_GEN_FAILURE (31) as reboot success:
				// hidclass.sys returns ERROR_GEN_FAILURE whenever HalfKay
				// STALLs while finishing the previous flash block write! Only
				// ERROR_DEVICE_NOT_CONNECTED (1167) indicates USB detach.
				if isReboot && attempt > 0 && e1 == errDeviceNotConnected {
					return nil
				}
				lastErr = e1
				if time.Now().After(deadline) {
					return lastErr
				}
				time.Sleep(15 * time.Millisecond)
				continue
			}

			waitRes, _, waitErr := procWaitForSingleObject.Call(uintptr(h.event), uintptr(remMs))
			if waitRes == waitTimeout {
				procCancelIoEx.Call(uintptr(h.handle), uintptr(unsafe.Pointer(&ov)))
				// Drain the cancelled IRP before ov leaves scope.
				procGetOverlappedResult.Call(
					uintptr(h.handle),
					uintptr(unsafe.Pointer(&ov)),
					uintptr(unsafe.Pointer(&written)),
					1,
				)
				return fmt.Errorf("HalfKay write timed out after %s", timeout)
			}
			if waitRes != waitObject0 {
				procCancelIoEx.Call(uintptr(h.handle), uintptr(unsafe.Pointer(&ov)))
				procGetOverlappedResult.Call(
					uintptr(h.handle),
					uintptr(unsafe.Pointer(&ov)),
					uintptr(unsafe.Pointer(&written)),
					1,
				)
				return fmt.Errorf("WaitForSingleObject: %w", waitErr)
			}
		}

		r2, _, e2 := procGetOverlappedResult.Call(
			uintptr(h.handle),
			uintptr(unsafe.Pointer(&ov)),
			uintptr(unsafe.Pointer(&written)),
			0,
		)
		if r2 != 0 && int(written) == len(buf) {
			return nil
		}
		if isReboot && e2 == errDeviceNotConnected {
			return nil
		}
		lastErr = e2
		if time.Now().After(deadline) {
			if lastErr == nil || lastErr == syscall.Errno(0) {
				lastErr = fmt.Errorf("short write (%d of %d bytes)", written, len(buf))
			}
			return lastErr
		}
		time.Sleep(15 * time.Millisecond)
	}
}

func (h *windowsHalfKay) Close() error {
	if h.event != 0 && h.event != syscall.InvalidHandle {
		_ = syscall.CloseHandle(h.event)
		h.event = 0
	}
	if h.handle != 0 && h.handle != syscall.InvalidHandle {
		err := syscall.CloseHandle(h.handle)
		h.handle = 0
		return err
	}
	return nil
}

// findTeensySerialPort returns the first COM port belonging to a running PJRC
// Teensy USB device (VID_16C0), or "".
func findTeensySerialPort() string {
	rInfo, _, _ := procSetupDiGetClassDevsW.Call(
		uintptr(unsafe.Pointer(&guidDevInterfaceComPort)),
		0,
		0,
		digcfPresent|digcfDeviceInterface,
	)
	if syscall.Handle(rInfo) == syscall.InvalidHandle {
		return ""
	}
	defer procSetupDiDestroyDeviceInfoList.Call(rInfo)

	portNameKey, _ := syscall.UTF16PtrFromString("PortName")
	var ports []string

	for index := uint32(0); ; index++ {
		var devInfo spDevinfoData
		devInfo.cbSize = uint32(unsafe.Sizeof(devInfo))
		rEnum, _, _ := procSetupDiEnumDeviceInfo.Call(
			rInfo,
			uintptr(index),
			uintptr(unsafe.Pointer(&devInfo)),
		)
		if rEnum == 0 {
			break
		}

		var instBuf [256]uint16
		var reqChars uint32
		rID, _, _ := procSetupDiGetDeviceInstanceIdW.Call(
			rInfo,
			uintptr(unsafe.Pointer(&devInfo)),
			uintptr(unsafe.Pointer(&instBuf[0])),
			uintptr(len(instBuf)),
			uintptr(unsafe.Pointer(&reqChars)),
		)
		if rID == 0 || !isTeensyUSBInstanceID(syscall.UTF16ToString(instBuf[:])) {
			continue
		}

		hKey, _, _ := procSetupDiOpenDevRegKey.Call(
			rInfo,
			uintptr(unsafe.Pointer(&devInfo)),
			dicsFlagGlobal,
			0,
			diregDev,
			syscall.KEY_READ,
		)
		if hKey == 0 || syscall.Handle(hKey) == syscall.InvalidHandle {
			continue
		}

		var valBuf [64]uint16
		valBytes := uint32(len(valBuf) * 2)
		var valType uint32
		rReg, _, _ := procRegQueryValueExW.Call(
			hKey,
			uintptr(unsafe.Pointer(portNameKey)),
			0,
			uintptr(unsafe.Pointer(&valType)),
			uintptr(unsafe.Pointer(&valBuf[0])),
			uintptr(unsafe.Pointer(&valBytes)),
		)
		procRegCloseKey.Call(hKey)
		if rReg == 0 {
			name := strings.TrimSpace(syscall.UTF16ToString(valBuf[:]))
			if strings.HasPrefix(strings.ToUpper(name), "COM") {
				ports = append(ports, name)
			}
		}
	}

	if len(ports) == 0 {
		return ""
	}
	sort.Strings(ports)
	return ports[0]
}
