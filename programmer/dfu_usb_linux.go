//go:build linux

package programmer

import (
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
	"unsafe"

	"golang.org/x/sys/unix"
)

const (
	linuxUSBDevFSReset            = 0x00005514
	linuxUSBDevFSSetInterface     = 0x80085504
	linuxUSBDevFSClaimInterface   = 0x8004550F
	linuxUSBDevFSReleaseInterface = 0x80045510
	linuxUSBDevFSDisconnectClaim  = 0x8108551B
)

type linuxUSBDevFSCtrlTransfer struct {
	bRequestType uint8
	bRequest     uint8
	wValue       uint16
	wIndex       uint16
	wLength      uint16
	timeout      uint32
	data         unsafe.Pointer
}

type linuxUSBDevFSSetIface struct {
	iface      uint32
	altSetting uint32
}

type linuxUSBDevFSDisconnectClaimReq struct {
	iface  uint32
	flags  uint32
	driver [256]byte
}

func linuxUSBDevFSControlIoctl() uintptr {
	// _IOWR('U', 0, struct usbdevfs_ctrltransfer)
	return (uintptr(3) << 30) | (unsafe.Sizeof(linuxUSBDevFSCtrlTransfer{}) << 16) | (uintptr('U') << 8) | 0
}

func nativeDFUSupported() bool { return true }

func readTrimmedSysfsFile(path string) string {
	raw, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(raw))
}

func enumeratePlatformDFUDevices() []dfuDeviceInfo {
	const sysRoot = "/sys/bus/usb/devices"
	entries, err := os.ReadDir(sysRoot)
	if err != nil {
		return nil
	}

	var out []dfuDeviceInfo
	for _, entry := range entries {
		name := entry.Name()
		// Skip USB interface sub-nodes such as "3-2:1.0".
		if strings.Contains(name, ":") {
			continue
		}
		devDir := filepath.Join(sysRoot, name)
		rawDesc, err := os.ReadFile(filepath.Join(devDir, "descriptors"))
		if err != nil || len(rawDesc) < 18 || rawDesc[1] != 0x01 {
			continue
		}

		alts := parseUSBConfigDFUInterfaces(rawDesc[18:])
		if len(alts) == 0 {
			continue
		}

		busNum, errBus := strconv.Atoi(readTrimmedSysfsFile(filepath.Join(devDir, "busnum")))
		devNum, errDev := strconv.Atoi(readTrimmedSysfsFile(filepath.Join(devDir, "devnum")))
		if errBus != nil || errDev != nil || busNum <= 0 || devNum <= 0 {
			continue
		}

		vid := binary.LittleEndian.Uint16(rawDesc[8:10])
		pid := binary.LittleEndian.Uint16(rawDesc[10:12])
		bcdDev := binary.LittleEndian.Uint16(rawDesc[12:14])

		out = append(out, dfuDeviceInfo{
			VID:          vid,
			PID:          pid,
			BCDDevice:    bcdDev,
			Serial:       readTrimmedSysfsFile(filepath.Join(devDir, "serial")),
			Product:      readTrimmedSysfsFile(filepath.Join(devDir, "product")),
			Manufacturer: readTrimmedSysfsFile(filepath.Join(devDir, "manufacturer")),
			Path:         fmt.Sprintf("/dev/bus/usb/%03d/%03d", busNum, devNum),
			AltSettings:  alts,
		})
	}

	sort.Slice(out, func(i, j int) bool {
		return out[i].Path < out[j].Path
	})
	return out
}

type linuxDFUUSBHandle struct {
	fd      int
	info    dfuDeviceInfo
	claimed map[uint8]bool
}

func openPlatformDFUDevice(info dfuDeviceInfo) (dfuUSBHandle, error) {
	if info.Path == "" {
		return nil, errors.New("empty Linux USB device path")
	}
	// A device that has just enumerated (a board that was reset into its
	// bootloader a moment ago) can exist before udev has applied the rules
	// that grant access to it: retry a permission error for a little while.
	fd, err := unix.Open(info.Path, unix.O_RDWR|unix.O_CLOEXEC, 0)
	for deadline := time.Now().Add(dfuPermissionWait); err != nil && isPermissionError(err) && time.Now().Before(deadline); {
		time.Sleep(50 * time.Millisecond)
		fd, err = unix.Open(info.Path, unix.O_RDWR|unix.O_CLOEXEC, 0)
	}
	if err != nil {
		if isPermissionError(err) {
			return nil, fmt.Errorf(
				"opening USB DFU device %s (%s): %w (install udev rules granting access to %04x:%04x)",
				info.Path, info.VIDPID(), err, info.VID, info.PID,
			)
		}
		return nil, fmt.Errorf("opening USB DFU device %s (%s): %w", info.Path, info.VIDPID(), err)
	}
	return &linuxDFUUSBHandle{
		fd:      fd,
		info:    info,
		claimed: map[uint8]bool{},
	}, nil
}

// dfuPermissionWait bounds how long openPlatformDFUDevice waits for udev
// to grant access to a newly enumerated device.
const dfuPermissionWait = 3 * time.Second

func isPermissionError(err error) bool {
	return errors.Is(err, unix.EACCES) || os.IsPermission(err)
}

func (h *linuxDFUUSBHandle) Info() dfuDeviceInfo { return h.info }

func (h *linuxDFUUSBHandle) ClaimAndSetAlt(interfaceNum, altSetting uint8) error {
	if !h.claimed[interfaceNum] {
		dc := linuxUSBDevFSDisconnectClaimReq{iface: uint32(interfaceNum)}
		_, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(h.fd), linuxUSBDevFSDisconnectClaim, uintptr(unsafe.Pointer(&dc)))
		if errno != 0 {
			ifNum := uint32(interfaceNum)
			if _, _, cErrno := unix.Syscall(unix.SYS_IOCTL, uintptr(h.fd), linuxUSBDevFSClaimInterface, uintptr(unsafe.Pointer(&ifNum))); cErrno != 0 {
				return fmt.Errorf("claiming USB DFU interface %d: %w", interfaceNum, cErrno)
			}
		}
		h.claimed[interfaceNum] = true
	}

	si := linuxUSBDevFSSetIface{
		iface:      uint32(interfaceNum),
		altSetting: uint32(altSetting),
	}
	if _, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(h.fd), linuxUSBDevFSSetInterface, uintptr(unsafe.Pointer(&si))); errno != 0 {
		// Single-alt DFU devices sometimes STALL SET_INTERFACE(alt=0); ignore when alt==0.
		if altSetting != 0 {
			return fmt.Errorf("setting USB DFU interface %d alternate setting %d: %w", interfaceNum, altSetting, errno)
		}
	}
	return nil
}

func (h *linuxDFUUSBHandle) control(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	ms := uint32(max(timeout.Milliseconds(), 100))
	var ptr unsafe.Pointer
	var pinner runtime.Pinner
	if len(buf) > 0 {
		pinner.Pin(&buf[0])
		defer pinner.Unpin()
		ptr = unsafe.Pointer(&buf[0])
	}
	req := linuxUSBDevFSCtrlTransfer{
		bRequestType: bmRequestType,
		bRequest:     bRequest,
		wValue:       wValue,
		wIndex:       wIndex,
		wLength:      uint16(len(buf)),
		timeout:      ms,
		data:         ptr,
	}
	r1, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(h.fd), linuxUSBDevFSControlIoctl(), uintptr(unsafe.Pointer(&req)))
	runtime.KeepAlive(buf)
	if errno != 0 {
		return 0, errno
	}
	return int(r1), nil
}

func (h *linuxDFUUSBHandle) ControlOut(bmRequestType, bRequest uint8, wValue, wIndex uint16, data []byte, timeout time.Duration) error {
	_, err := h.control(bmRequestType, bRequest, wValue, wIndex, data, timeout)
	return err
}

func (h *linuxDFUUSBHandle) ControlIn(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	return h.control(bmRequestType, bRequest, wValue, wIndex, buf, timeout)
}

func (h *linuxDFUUSBHandle) ResetUSB() error {
	_, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(h.fd), linuxUSBDevFSReset, 0)
	if errno != 0 {
		return errno
	}
	return nil
}

func (h *linuxDFUUSBHandle) Close() error {
	if h.fd < 0 {
		return nil
	}
	for iface := range h.claimed {
		ifNum := uint32(iface)
		_, _, _ = unix.Syscall(unix.SYS_IOCTL, uintptr(h.fd), linuxUSBDevFSReleaseInterface, uintptr(unsafe.Pointer(&ifNum)))
	}
	err := unix.Close(h.fd)
	h.fd = -1
	return err
}
