//go:build darwin && !cgo

package usbstub

type portDetailsStub struct {
	Name         string
	IsUSB        bool
	VID          string
	PID          string
	SerialNumber string
	Product      string
}

func listDetailedSerialPorts() ([]*portDetailsStub, error) {
	return nil, nil
}
