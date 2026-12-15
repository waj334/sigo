//go:build linux

package programmer

import (
	"os"
	"path/filepath"
	"pkg.si-go.dev/sigo/programmer/elfimg"
	"sort"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

func listCandidateBossacPorts() []string {
	return listCandidateSerialPortsForTarget(nil)
}

func usbPortVIDPID(devPath string) (string, string) {
	name := filepath.Base(devPath)
	sysDev, err := filepath.EvalSymlinks(filepath.Join("/sys/class/tty", name, "device"))
	if err != nil {
		return "", ""
	}
	dir := sysDev
	for depth := 0; depth < 3; depth++ {
		if b, rErr := os.ReadFile(filepath.Join(dir, "idVendor")); rErr == nil {
			vid := strings.ToLower(strings.TrimSpace(string(b)))
			pidBytes, _ := os.ReadFile(filepath.Join(dir, "idProduct"))
			pid := strings.ToLower(strings.TrimSpace(string(pidBytes)))
			return vid, pid
		}
		dir = filepath.Dir(dir)
	}
	return "", ""
}

// findNRFSerialDFUPort returns an attached USB CDC port already running an
// Adafruit/Nordic nRF52 Serial DFU bootloader (e.g. Seeed XIAO 2886:0045/0044
// or Adafruit 239a:0029/002a/0051), or "" if none is detected.
func findNRFSerialDFUPort() string {
	matches, _ := filepath.Glob("/dev/ttyACM*")
	sort.Strings(matches)
	for _, devPath := range matches {
		vid, pid := usbPortVIDPID(devPath)
		switch vid {
		case "2886":
			if pid == "0045" || pid == "0044" {
				return devPath
			}
		case "239a":
			if strings.HasPrefix(pid, "00") {
				return devPath
			}
		case "1915":
			if pid == "521f" {
				return devPath
			}
		}
	}
	return ""
}

func listCandidateSerialPortsForTarget(meta *elfimg.TargetMetadata) []string {
	matches, _ := filepath.Glob("/dev/ttyACM*")
	if len(matches) == 0 {
		return nil
	}
	wantNRF := isNRF52Target(meta)
	wantRP := false
	if meta != nil {
		cpu := strings.ToLower(meta.CPU)
		wantRP = strings.HasPrefix(cpu, "rp2040") || strings.HasPrefix(cpu, "rp2350")
	}

	prio := func(devPath string) int {
		vid, _ := usbPortVIDPID(devPath)
		if wantNRF {
			switch vid {
			case "2886", "239a", "1915", "2341":
				return 0
			case "2e8a":
				return 4 // Never prefer an attached RP2040/RP2350 when targeting nRF52.
			default:
				return 2
			}
		}
		if wantRP {
			switch vid {
			case "2e8a":
				return 0
			default:
				return 3
			}
		}
		return usbPortVendorPriority(devPath)
	}

	sort.SliceStable(matches, func(i, j int) bool {
		pi := prio(matches[i])
		pj := prio(matches[j])
		if pi != pj {
			return pi < pj
		}
		return matches[i] < matches[j]
	})

	if wantNRF {
		var filtered []string
		for _, m := range matches {
			if vid, _ := usbPortVIDPID(m); vid != "2e8a" {
				filtered = append(filtered, m)
			}
		}
		if len(filtered) > 0 {
			return filtered
		}
	}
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
	return touchSerialBaud(devPath, 1200)
}

// touchSerialBaud opens devPath at baud with DTR cleared and closes it: the
// "touch" USB CDC programs watch for to reboot into their bootloader (1200
// baud on Arduino-style boards, 134 baud on Teensy).
func touchSerialBaud(devPath string, baud int) error {
	if !strings.HasPrefix(devPath, "/dev/") {
		devPath = "/dev/" + devPath
	}
	speed, err := linuxBaudConstant(baud)
	if err != nil {
		return err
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
	tio.Cflag |= speed | syscall.CS8 | syscall.CREAD | syscall.CLOCAL | syscall.HUPCL
	tio.Ispeed = speed
	tio.Ospeed = speed

	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, uintptr(fd), uintptr(syscall.TCSETS), uintptr(unsafe.Pointer(&tio)), 0, 0, 0); errno != 0 {
		return errno
	}

	// Explicitly drop DTR so CDC SET_CONTROL_LINE_STATE(DTR=0) is sent at the touch rate.
	dtrBit := int32(syscall.TIOCM_DTR)
	_, _, _ = syscall.Syscall6(syscall.SYS_IOCTL, uintptr(fd), uintptr(syscall.TIOCMBIC), uintptr(unsafe.Pointer(&dtrBit)), 0, 0, 0)

	time.Sleep(60 * time.Millisecond)
	return nil
}
