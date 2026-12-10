// Package device defines the interface between network drivers and a network
// stack. Drivers implement NetDevice and deliver received frames as RxFrame.
//
// The package has no dependencies on a network stack, so a driver that imports
// it does not link one into the firmware.
package device

import "unsafe"

// RxFrame is a received Ethernet frame. Data points into a driver-owned
// buffer; the receiver must call Release once it no longer needs Data.
type RxFrame struct {
	Data         []byte
	ReleaseFn    func(owner, slot unsafe.Pointer, gen uint32)
	ReleaseOwner unsafe.Pointer
	ReleaseSlot  unsafe.Pointer
	ReleaseGen   uint32
}

// Release returns the underlying receive buffer to the driver. A zero RxFrame
// is valid and Release is a no-op on it.
func (f RxFrame) Release() {
	if f.ReleaseFn != nil {
		f.ReleaseFn(f.ReleaseOwner, f.ReleaseSlot, f.ReleaseGen)
	}
}

// NetDevice is an Ethernet device a network stack sends and receives raw
// frames through.
type NetDevice interface {
	// SendEthernet transmits a raw Ethernet frame (dest MAC | src MAC | ethertype | payload).
	// The frame is borrowed for the duration of the call. Implementations must
	// consume or copy it before returning, including when queuing asynchronous TX.
	SendEthernet(frame []byte) error

	// MACAddress returns the 6-byte hardware address of the device.
	MACAddress() ([6]byte, error)

	// SetRxCallback registers a function the driver must call when an Ethernet
	// frame is received on the data channel.
	SetRxCallback(fn func(frame RxFrame))
}
