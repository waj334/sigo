//go:build linux

package programmer

import (
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

func listCandidateBossacPorts() []string {
	matches, _ := filepath.Glob("/dev/ttyACM*")
	if len(matches) <= 1 {
		return matches
	}
	// Prefer known SAM-BA / Arduino / Adafruit USB VIDs (239a Adafruit, 2341 Arduino, 03eb Atmel) first.
	sort.SliceStable(matches, func(i, j int) bool {
		pi := usbPortVendorPriority(matches[i])
		pj := usbPortVendorPriority(matches[j])
		if pi != pj {
			return pi < pj
		}
		return matches[i] < matches[j]
	})
	return matches
}

func usbPortVendorPriority(devPath string) int {
	name := filepath.Base(devPath)
	sysDev, err := filepath.EvalSymlinks(filepath.Join("/sys/class/tty", name, "device"))
	if err != nil {
		return 3
	}
	// Walk up to 2 parent directories looking for idVendor.
	dir := sysDev
	for depth := 0; depth < 3; depth++ {
		if b, rErr := os.ReadFile(filepath.Join(dir, "idVendor")); rErr == nil {
			vid := strings.ToLower(strings.TrimSpace(string(b)))
			switch vid {
			case "2e8a", "239a", "2341", "03eb", "1b4f", "2886":
				return 0
			default:
				return 2
			}
		}
		dir = filepath.Dir(dir)
	}
	return 3
}

// touchSerial1200bps opens devPath at 1200 baud with DTR cleared and closes it
// to trigger the Arduino/Adafruit USB CDC 1200-bps bootloader auto-reset.
func touchSerial1200bps(devPath string) error {
	if !strings.HasPrefix(devPath, "/dev/") {
		devPath = "/dev/" + devPath
	}
	fd, err := syscall.Open(devPath, syscall.O_RDWR|syscall.O_NOCTTY|syscall.O_NONBLOCK, 0o666)
	if err != nil {
		return err
	}
	defer syscall.Close(fd)

	var tio syscall.Termios
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(fd), uintptr(syscall.TCGETS), uintptr(unsafe.Pointer(&tio)), 0, 0, 0); errno != 0 {
		return errno
	}

	const cbaudMask = 0x100f
	tio.Cflag &^= cbaudMask | syscall.PARENB | syscall.CSTOPB | syscall.CSIZE
	tio.Cflag |= syscall.B1200 | syscall.CS8 | syscall.CREAD | syscall.CLOCAL | syscall.HUPCL
	tio.Ispeed = syscall.B1200
	tio.Ospeed = syscall.B1200

	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(fd), uintptr(syscall.TCSETS), uintptr(unsafe.Pointer(&tio)), 0, 0, 0); errno != 0 {
		return errno
	}

	// Explicitly drop DTR so CDC SET_CONTROL_LINE_STATE(DTR=0) is sent while at 1200 bps.
	dtrBit := int32(syscall.TIOCM_DTR)
	_, _, _ = syscall.Syscall6(syscall.SYS_IOCTL, uintptr(fd), uintptr(syscall.TIOCMBIC), uintptr(unsafe.Pointer(&dtrBit)), 0, 0, 0)

	time.Sleep(60 * time.Millisecond)
	return nil
}
