//go:build !linux && !darwin && !windows

package usbtransport

import "errors"

func enumeratePlatformDevices(_ Filter) ([]DeviceInfo, error) {
	return nil, errors.New("native USB transport is not supported on this operating system")
}

func openPlatformDevice(_ DeviceInfo, _ uint8) (Handle, error) {
	return nil, errors.New("native USB transport is not supported on this operating system")
}
