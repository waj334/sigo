//go:build !linux

package programmer

import "errors"

func halfKaySupported() bool { return false }

func openHalfKay() (halfKayDevice, error) {
	return nil, errors.New("teensy: HalfKay programming is only supported on Linux")
}

func findTeensySerialPort() string { return "" }

// touchSerialBaud supports only the 1200-baud touch off Linux.
func touchSerialBaud(devPath string, baud int) error {
	if baud == 1200 {
		return touchSerial1200bps(devPath)
	}
	return errors.New("serial touch at this baud rate is only supported on Linux")
}
