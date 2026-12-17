//go:build !darwin || cgo

package programmer

import "go.bug.st/serial/enumerator"

func enumerateDetailedSerialPorts() ([]*enumerator.PortDetails, error) {
	return enumerator.GetDetailedPortsList()
}
