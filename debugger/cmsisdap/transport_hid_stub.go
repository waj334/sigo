//go:build !((linux || darwin || windows) && cgo)

package cmsisdap

import "errors"

func enumerateHIDProbes() []probeCandidate {
	return nil
}

func openHIDTransport(_ probeCandidate) (wireTransport, error) {
	return nil, errors.New("CMSIS-DAP v1 USB HID requires cgo")
}
