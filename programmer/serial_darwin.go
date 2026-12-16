//go:build darwin

package programmer

import (
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"
	"unsafe"

	"pkg.si-go.dev/sigo/programmer/elfimg"
)

func findNRFSerialDFUPort() string { return "" }

func listCandidateSerialPortsForTarget(_ *elfimg.TargetMetadata) []string {
	return listCandidateBossacPorts()
}

func listCandidateBossacPorts() []string {
	matches, _ := filepath.Glob("/dev/cu.usbmodem*")
	sort.Strings(matches)
	return matches
}

func touchSerial1200bps(devPath string) error {
	return touchSerialBaud(devPath, 1200)
}

func touchSerialBaud(devPath string, baud int) error {
	if !strings.HasPrefix(devPath, "/dev/") {
		devPath = "/dev/" + devPath
	}
	fd, err := syscall.Open(devPath, syscall.O_RDWR|syscall.O_NOCTTY|syscall.O_NONBLOCK, 0o666)
	if err != nil {
		return err
	}
	defer syscall.Close(fd)

	var tio syscall.Termios
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(fd), uintptr(syscall.TIOCGETA), uintptr(unsafe.Pointer(&tio)), 0, 0, 0); errno != 0 {
		return errno
	}

	tio.Cflag &^= syscall.PARENB | syscall.CSTOPB | syscall.CSIZE
	tio.Cflag |= syscall.CS8 | syscall.CREAD | syscall.CLOCAL | syscall.HUPCL
	tio.Ispeed = uint64(baud)
	tio.Ospeed = uint64(baud)

	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(fd), uintptr(syscall.TIOCSETA), uintptr(unsafe.Pointer(&tio)), 0, 0, 0); errno != 0 {
		spd := uintptr(baud)
		if _, _, errno2 := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(fd), darwinIOSSIOSPEED, uintptr(unsafe.Pointer(&spd)), 0, 0, 0); errno2 != 0 {
			return errno
		}
	}

	dtrBit := int32(syscall.TIOCM_DTR)
	_, _, _ = syscall.Syscall6(syscall.SYS_IOCTL, uintptr(fd), uintptr(syscall.TIOCMBIC), uintptr(unsafe.Pointer(&dtrBit)), 0, 0, 0)

	time.Sleep(60 * time.Millisecond)
	return nil
}
