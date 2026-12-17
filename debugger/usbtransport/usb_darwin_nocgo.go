//go:build darwin && !cgo

package usbtransport

import "errors"

func enumeratePlatformDevices(_ Filter) ([]DeviceInfo, error) {
	return nil, errors.New("macOS IOKit USB transport requires cgo")
}

func openPlatformDevice(_ DeviceInfo, _ uint8) (Handle, error) {
	return nil, errors.New("macOS IOKit USB transport requires cgo")
}
