//go:build !linux && !darwin && !windows

package programmer

import (
	"errors"
	"fmt"
	"runtime"
)

func halfKaySupported() bool { return false }

func openHalfKay() (halfKayDevice, error) {
	return nil, fmt.Errorf("HalfKay programming is not supported on %s", runtime.GOOS)
}

func findTeensySerialPort() string { return "" }

func touchSerialBaud(devPath string, baud int) error {
	if baud == 1200 {
		return touchSerial1200bps(devPath)
	}
	return errors.New("serial touch at this baud rate is not supported on this OS")
}
