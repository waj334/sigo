// Package usbtransport provides zero-libusb cross-platform USB Bulk and Control
// device enumeration and I/O (Linux usbdevfs, macOS IOKit, Windows WinUSB) for
// SiGo's native USB debug backends (usbstub, esp-usb-jtag, and cmsis-dap v2).
package usbtransport

import (
	"encoding/binary"
	"errors"
	"fmt"
	"strings"
	"time"
	"unicode/utf16"
)

// ErrTimeout is returned by BulkRead or BulkWrite when a transfer deadline
// expires before any bus error or disconnect occurs.
var ErrTimeout = errors.New("usb transfer timed out")

// ErrDisconnected is returned when the target USB device detaches or resets.
var ErrDisconnected = errors.New("usb device disconnected")

// Endpoint transfer attribute masks (bmAttributes & 0x03).
const (
	EndpointAttrControl     uint8 = 0x00
	EndpointAttrIsochronous uint8 = 0x01
	EndpointAttrBulk        uint8 = 0x02
	EndpointAttrInterrupt   uint8 = 0x03
)

// EndpointInfo describes a single USB endpoint parsed from a configuration descriptor.
type EndpointInfo struct {
	Address       uint8
	Attributes    uint8
	MaxPacketSize uint16
}

// IsIn reports whether the endpoint direction is device-to-host (IN).
func (e EndpointInfo) IsIn() bool { return (e.Address & 0x80) != 0 }

// IsBulk reports whether the endpoint uses Bulk transfers.
func (e EndpointInfo) IsBulk() bool { return (e.Attributes & 0x03) == EndpointAttrBulk }

// InterfaceInfo describes a single USB interface (alternate setting) and its
// first Bulk IN and Bulk OUT endpoints.
type InterfaceInfo struct {
	Number       uint8
	AltSetting   uint8
	Class        uint8
	SubClass     uint8
	Protocol     uint8
	StringIndex  uint8
	Name         string
	BulkIn       uint8
	BulkOut      uint8
	MaxPacketIn  uint16
	MaxPacketOut uint16
	Endpoints    []EndpointInfo
}

// HasBulkPair reports whether the interface exposes both a Bulk IN and a Bulk OUT endpoint.
func (i InterfaceInfo) HasBulkPair() bool {
	return i.BulkIn != 0 && i.BulkOut != 0
}

// DeviceInfo describes an attached USB device and its parsed interfaces.
type DeviceInfo struct {
	VID          uint16
	PID          uint16
	BCDDevice    uint16
	Serial       string
	Product      string
	Manufacturer string
	Path         string
	Interfaces   []InterfaceInfo
}

// VIDPID formats VID:PID as lowercase 4-digit hex (e.g. "0483:5740").
func (d DeviceInfo) VIDPID() string {
	return fmt.Sprintf("%04x:%04x", d.VID, d.PID)
}

// Filter constrains USB device and interface discovery. Zero-valued fields match any device.
type Filter struct {
	VID                   uint16
	PID                   uint16
	Serial                string
	InterfaceClass        *uint8
	InterfaceSubClass     *uint8
	InterfaceProtocol     *uint8
	InterfaceNameContains string
	RequireBulkPair       bool
	WinUSBGUIDs           []string
}

// Uint8Ptr returns a pointer to v for populating optional Filter class/subclass/protocol fields.
func Uint8Ptr(v uint8) *uint8 { return &v }

// MatchInterface reports whether ifc satisfies the interface-level predicates of f.
func (f Filter) MatchInterface(ifc InterfaceInfo) bool {
	if f.InterfaceClass != nil && ifc.Class != *f.InterfaceClass {
		return false
	}
	if f.InterfaceSubClass != nil && ifc.SubClass != *f.InterfaceSubClass {
		return false
	}
	if f.InterfaceProtocol != nil && ifc.Protocol != *f.InterfaceProtocol {
		return false
	}
	if f.RequireBulkPair && !ifc.HasBulkPair() {
		return false
	}
	if f.InterfaceNameContains != "" {
		if !strings.Contains(strings.ToLower(ifc.Name), strings.ToLower(f.InterfaceNameContains)) {
			return false
		}
	}
	return true
}

// MatchDevice reports whether dev satisfies device-level predicates AND at least
// one interface on dev satisfies f.MatchInterface.
func (f Filter) MatchDevice(dev DeviceInfo) (InterfaceInfo, bool) {
	if f.VID != 0 && dev.VID != f.VID {
		return InterfaceInfo{}, false
	}
	if f.PID != 0 && dev.PID != f.PID {
		return InterfaceInfo{}, false
	}
	if f.Serial != "" && !strings.EqualFold(strings.TrimSpace(dev.Serial), strings.TrimSpace(f.Serial)) {
		return InterfaceInfo{}, false
	}
	for _, ifc := range dev.Interfaces {
		if f.MatchInterface(ifc) {
			return ifc, true
		}
	}
	return InterfaceInfo{}, false
}

// Handle represents an open, claimed USB interface supporting Bulk and Control transfers.
type Handle interface {
	Device() DeviceInfo
	Interface() InterfaceInfo
	BulkRead(buf []byte, timeout time.Duration) (int, error)
	BulkWrite(data []byte, timeout time.Duration) (int, error)
	ControlIn(bmRequestType, bRequest uint8, wValue, wIndex uint16, buf []byte, timeout time.Duration) (int, error)
	ControlOut(bmRequestType, bRequest uint8, wValue, wIndex uint16, data []byte, timeout time.Duration) error
	ResetDevice() error
	Close() error
}

// IsTimeout reports whether err represents a USB transfer timeout.
func IsTimeout(err error) bool {
	return errors.Is(err, ErrTimeout)
}

// IsDisconnected reports whether err indicates the USB device disconnected or reset.
func IsDisconnected(err error) bool {
	return errors.Is(err, ErrDisconnected)
}

// Enumerate lists attached USB devices matching filter.
func Enumerate(filter Filter) ([]DeviceInfo, error) {
	all, err := enumeratePlatformDevices(filter)
	if err != nil {
		return nil, err
	}
	var matched []DeviceInfo
	for _, d := range all {
		if _, ok := filter.MatchDevice(d); ok {
			matched = append(matched, d)
		}
	}
	return matched, nil
}

// Open opens dev and claims interfaceNum (selecting alternate setting 0 or the
// matching alternate setting from dev.Interfaces).
func Open(dev DeviceInfo, interfaceNum uint8) (Handle, error) {
	return openPlatformDevice(dev, interfaceNum)
}

// ParseConfigDescriptor extracts all interface alternate settings and their
// endpoints from one or more concatenated USB configuration descriptors.
func ParseConfigDescriptor(raw []byte) []InterfaceInfo {
	var out []InterfaceInfo
	curIdx := -1

	for off := 0; off+2 <= len(raw); {
		bLen := int(raw[off])
		bType := raw[off+1]
		if bLen < 2 || off+bLen > len(raw) {
			break
		}
		desc := raw[off : off+bLen]
		switch bType {
		case 0x04: // Interface Descriptor
			if bLen >= 9 {
				out = append(out, InterfaceInfo{
					Number:      desc[2],
					AltSetting:  desc[3],
					Class:       desc[5],
					SubClass:    desc[6],
					Protocol:    desc[7],
					StringIndex: desc[8],
				})
				curIdx = len(out) - 1
			}
		case 0x05: // Endpoint Descriptor
			if bLen >= 7 && curIdx >= 0 {
				ep := EndpointInfo{
					Address:       desc[2],
					Attributes:    desc[3],
					MaxPacketSize: binary.LittleEndian.Uint16(desc[4:6]) & 0x07FF,
				}
				ifc := &out[curIdx]
				ifc.Endpoints = append(ifc.Endpoints, ep)
				if ep.IsBulk() {
					if ep.IsIn() && ifc.BulkIn == 0 {
						ifc.BulkIn = ep.Address
						ifc.MaxPacketIn = ep.MaxPacketSize
					} else if !ep.IsIn() && ifc.BulkOut == 0 {
						ifc.BulkOut = ep.Address
						ifc.MaxPacketOut = ep.MaxPacketSize
					}
				}
			}
		}
		off += bLen
	}
	return out
}

// DecodeUTF16LEStringDescriptor decodes a raw USB string descriptor (bDescriptorType == 0x03).
func DecodeUTF16LEStringDescriptor(raw []byte) string {
	if len(raw) < 2 || raw[1] != 0x03 {
		return ""
	}
	n := int(raw[0])
	if n > len(raw) {
		n = len(raw)
	}
	if n <= 2 {
		return ""
	}
	body := raw[2:n]
	u16 := make([]uint16, len(body)/2)
	for i := range u16 {
		u16[i] = binary.LittleEndian.Uint16(body[i*2 : i*2+2])
	}
	return strings.TrimRight(string(utf16.Decode(u16)), "\x00")
}
