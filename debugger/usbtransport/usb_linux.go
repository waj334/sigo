//go:build linux

package usbtransport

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
	"sync/atomic"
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
	linuxMaxBulkChunk             = 16384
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

type linuxUSBDevFSBulkTransfer struct {
	ep      uint32
	length  uint32
	timeout uint32
	data    unsafe.Pointer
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

func linuxUSBDevFSBulkIoctl() uintptr {
	// _IOWR('U', 2, struct usbdevfs_bulktransfer)
	return (uintptr(3) << 30) | (unsafe.Sizeof(linuxUSBDevFSBulkTransfer{}) << 16) | (uintptr('U') << 8) | 2
}

func readTrimmedSysfs(path string) string {
	raw, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(raw))
}

func enumeratePlatformDevices(_ Filter) ([]DeviceInfo, error) {
	const sysRoot = "/sys/bus/usb/devices"
	entries, err := os.ReadDir(sysRoot)
	if err != nil {
		return nil, nil
	}

	var out []DeviceInfo
	for _, entry := range entries {
		name := entry.Name()
		if strings.Contains(name, ":") {
			continue
		}
		devDir := filepath.Join(sysRoot, name)
		rawDesc, err := os.ReadFile(filepath.Join(devDir, "descriptors"))
		if err != nil || len(rawDesc) < 18 || rawDesc[1] != 0x01 {
			continue
		}

		busNum, errBus := strconv.Atoi(readTrimmedSysfs(filepath.Join(devDir, "busnum")))
		devNum, errDev := strconv.Atoi(readTrimmedSysfs(filepath.Join(devDir, "devnum")))
		if errBus != nil || errDev != nil || busNum <= 0 || devNum <= 0 {
			continue
		}

		cfgVal := readTrimmedSysfs(filepath.Join(devDir, "bConfigurationValue"))
		if cfgVal == "" {
			cfgVal = "1"
		}

		ifaces := ParseConfigDescriptor(rawDesc[18:])
		for idx := range ifaces {
			ifSubDir := fmt.Sprintf("%s:%s.%d", name, cfgVal, ifaces[idx].Number)
			ifName := readTrimmedSysfs(filepath.Join(sysRoot, ifSubDir, "interface"))
			if ifName != "" {
				ifaces[idx].Name = ifName
			}
		}

		out = append(out, DeviceInfo{
			VID:          binary.LittleEndian.Uint16(rawDesc[8:10]),
			PID:          binary.LittleEndian.Uint16(rawDesc[10:12]),
			BCDDevice:    binary.LittleEndian.Uint16(rawDesc[12:14]),
			Serial:       readTrimmedSysfs(filepath.Join(devDir, "serial")),
			Product:      readTrimmedSysfs(filepath.Join(devDir, "product")),
			Manufacturer: readTrimmedSysfs(filepath.Join(devDir, "manufacturer")),
			Path:         fmt.Sprintf("/dev/bus/usb/%03d/%03d", busNum, devNum),
			Interfaces:   ifaces,
		})
	}

	sort.Slice(out, func(i, j int) bool {
		return out[i].Path < out[j].Path
	})
	return out, nil
}

type linuxHandle struct {
	fd     atomic.Int32
	dev    DeviceInfo
	ifc    InterfaceInfo
	closed atomic.Bool
}

func openPlatformDevice(dev DeviceInfo, interfaceNum uint8) (Handle, error) {
	if dev.Path == "" {
		return nil, errors.New("empty Linux USB device path")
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
		return nil, fmt.Errorf("USB device %s (%s) has no interface %d", dev.VIDPID(), dev.Path, interfaceNum)
	}

	fd, err := unix.Open(dev.Path, unix.O_RDWR|unix.O_CLOEXEC, 0)
	if err != nil {
		if errors.Is(err, unix.EACCES) || os.IsPermission(err) {
			return nil, fmt.Errorf(
				"opening USB device %s (%s): %w (check udev permissions for %04x:%04x)",
				dev.Path, dev.VIDPID(), err, dev.VID, dev.PID,
			)
		}
		return nil, fmt.Errorf("opening USB device %s (%s): %w", dev.Path, dev.VIDPID(), err)
	}

	dc := linuxUSBDevFSDisconnectClaimReq{iface: uint32(interfaceNum)}
	if _, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(fd), linuxUSBDevFSDisconnectClaim, uintptr(unsafe.Pointer(&dc))); errno != 0 {
		ifNum := uint32(interfaceNum)
		if _, _, cErrno := unix.Syscall(unix.SYS_IOCTL, uintptr(fd), linuxUSBDevFSClaimInterface, uintptr(unsafe.Pointer(&ifNum))); cErrno != 0 {
			_ = unix.Close(fd)
			return nil, fmt.Errorf("claiming USB interface %d on %s: %w", interfaceNum, dev.VIDPID(), cErrno)
		}
	}

	if selected.AltSetting != 0 {
		si := linuxUSBDevFSSetIface{
			iface:      uint32(interfaceNum),
			altSetting: uint32(selected.AltSetting),
		}
		if _, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(fd), linuxUSBDevFSSetInterface, uintptr(unsafe.Pointer(&si))); errno != 0 {
			ifNum := uint32(interfaceNum)
			_, _, _ = unix.Syscall(unix.SYS_IOCTL, uintptr(fd), linuxUSBDevFSReleaseInterface, uintptr(unsafe.Pointer(&ifNum)))
			_ = unix.Close(fd)
			return nil, fmt.Errorf("selecting USB interface %d alt %d: %w", interfaceNum, selected.AltSetting, errno)
		}
	}

	h := &linuxHandle{
		dev: dev,
		ifc: selected,
	}
	h.fd.Store(int32(fd))
	return h, nil
}

func (h *linuxHandle) Device() DeviceInfo       { return h.dev }
func (h *linuxHandle) Interface() InterfaceInfo { return h.ifc }

func mapLinuxErrno(errno unix.Errno) error {
	switch errno {
	case unix.ETIMEDOUT:
		return ErrTimeout
	case unix.ENODEV, unix.ESHUTDOWN, unix.EPROTO, unix.EILSEQ, unix.ETIME, unix.ECONNRESET, unix.EBADF:
		return fmt.Errorf("%w: %v", ErrDisconnected, errno)
	default:
		return errno
	}
}

func (h *linuxHandle) bulkOnce(ep uint8, buf []byte, timeout time.Duration) (int, error) {
	if h.closed.Load() {
		return 0, ErrDisconnected
	}
	fd := int(h.fd.Load())
	if fd < 0 {
		return 0, ErrDisconnected
	}
	ms := uint32(100)
	if timeout > 0 {
		ms = uint32(max(timeout.Milliseconds(), 1))
	}

	var ptr unsafe.Pointer
	var pinner runtime.Pinner
	if len(buf) > 0 {
		pinner.Pin(&buf[0])
		defer pinner.Unpin()
		ptr = unsafe.Pointer(&buf[0])
	}

	req := linuxUSBDevFSBulkTransfer{
		ep:      uint32(ep),
		length:  uint32(len(buf)),
		timeout: ms,
		data:    ptr,
	}
	r1, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(fd), linuxUSBDevFSBulkIoctl(), uintptr(unsafe.Pointer(&req)))
	runtime.KeepAlive(buf)
	if errno != 0 {
		return 0, mapLinuxErrno(errno)
	}
	return int(r1), nil
}

func (h *linuxHandle) BulkRead(buf []byte, timeout time.Duration) (int, error) {
	if h.ifc.BulkIn == 0 {
		return 0, errors.New("USB interface has no Bulk IN endpoint")
	}
	if len(buf) == 0 {
		return 0, nil
	}
	if len(buf) > linuxMaxBulkChunk {
		buf = buf[:linuxMaxBulkChunk]
	}
	return h.bulkOnce(h.ifc.BulkIn, buf, timeout)
}

func (h *linuxHandle) BulkWrite(data []byte, timeout time.Duration) (int, error) {
	if h.ifc.BulkOut == 0 {
		return 0, errors.New("USB interface has no Bulk OUT endpoint")
	}
	total := 0
	for off := 0; off < len(data); {
		chunk := data[off:]
		if len(chunk) > linuxMaxBulkChunk {
			chunk = chunk[:linuxMaxBulkChunk]
		}
		n, err := h.bulkOnce(h.ifc.BulkOut, chunk, timeout)
		total += n
		if err != nil {
			return total, err
		}
		if n == 0 {
			break
		}
		off += n
	}
	// If data is empty, allow callers to explicitly send a ZLP via BulkWrite(nil, ...).
	if len(data) == 0 {
		return h.bulkOnce(h.ifc.BulkOut, nil, timeout)
	}
	return total, nil
}

func (h *linuxHandle) control(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	if h.closed.Load() {
		return 0, ErrDisconnected
	}
	fd := int(h.fd.Load())
	if fd < 0 {
		return 0, ErrDisconnected
	}
	ms := uint32(1000)
	if timeout > 0 {
		ms = uint32(max(timeout.Milliseconds(), 10))
	}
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
	r1, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(fd), linuxUSBDevFSControlIoctl(), uintptr(unsafe.Pointer(&req)))
	runtime.KeepAlive(buf)
	if errno != 0 {
		return 0, mapLinuxErrno(errno)
	}
	return int(r1), nil
}

func (h *linuxHandle) ControlIn(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error) {
	return h.control(bmRequestType, bRequest, wValue, wIndex, buf, timeout)
}

func (h *linuxHandle) ControlOut(bmRequestType, bRequest uint8, wValue, wIndex uint16, data []byte, timeout time.Duration) error {
	_, err := h.control(bmRequestType, bRequest, wValue, wIndex, data, timeout)
	return err
}

func (h *linuxHandle) ResetDevice() error {
	fd := int(h.fd.Load())
	if fd < 0 {
		return ErrDisconnected
	}
	_, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(fd), linuxUSBDevFSReset, 0)
	if errno != 0 {
		return mapLinuxErrno(errno)
	}
	return nil
}

func (h *linuxHandle) Close() error {
	if !h.closed.CompareAndSwap(false, true) {
		return nil
	}
	fd := int(h.fd.Swap(-1))
	if fd < 0 {
		return nil
	}
	ifNum := uint32(h.ifc.Number)
	_, _, _ = unix.Syscall(unix.SYS_IOCTL, uintptr(fd), linuxUSBDevFSReleaseInterface, uintptr(unsafe.Pointer(&ifNum)))
	return unix.Close(fd)
}
