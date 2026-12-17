//go:build !darwin || cgo

package usbstub

import "go.bug.st/serial/enumerator"

func listDetailedSerialPorts() ([]*enumerator.PortDetails, error) {
	return enumerator.GetDetailedPortsList()
}
