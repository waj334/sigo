//go:build !linux && !windows && !(darwin && cgo)

package programmer

import (
	"fmt"
	"runtime"
)

func nativeDFUSupported() bool { return false }

func enumeratePlatformDFUDevices() []dfuDeviceInfo { return nil }

func openPlatformDFUDevice(_ dfuDeviceInfo) (dfuUSBHandle, error) {
	return nil, fmt.Errorf("native USB DFU is not supported on %s (set DFU_UTIL to use an external dfu-util binary)", runtime.GOOS)
}
