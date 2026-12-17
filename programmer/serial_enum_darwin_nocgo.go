//go:build darwin && !cgo

package programmer

type fallbackPortDetails struct {
	Name         string
	IsUSB        bool
	VID          string
	PID          string
	SerialNumber string
	Product      string
}

func enumerateDetailedSerialPorts() ([]*fallbackPortDetails, error) {
	return nil, nil
}
