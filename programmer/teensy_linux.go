//go:build linux

package programmer

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"
)

func halfKaySupported() bool { return true }

// hidrawIDs returns the USB vendor and product IDs of /dev/hidrawN from
// sysfs (HID_ID=0003:0000VVVV:0000PPPP in the HID device's uevent).
func hidrawIDs(name string) (vid, pid uint32, ok bool) {
	b, err := os.ReadFile(filepath.Join("/sys/class/hidraw", name, "device", "uevent"))
	if err != nil {
		return 0, 0, false
	}
	for _, line := range strings.Split(string(b), "\n") {
		id, found := strings.CutPrefix(line, "HID_ID=")
		if !found {
			continue
		}
		var bus uint32
		if _, err := fmt.Sscanf(id, "%x:%x:%x", &bus, &vid, &pid); err != nil {
			return 0, 0, false
		}
		return vid, pid, true
	}
	return 0, 0, false
}

type linuxHalfKay struct {
	fd int
}

// openHalfKay opens the first HalfKay HID device (16C0:0478).
func openHalfKay() (halfKayDevice, error) {
	matches, _ := filepath.Glob("/sys/class/hidraw/hidraw*")
	sort.Strings(matches)
	for _, m := range matches {
		name := filepath.Base(m)
		vid, pid, ok := hidrawIDs(name)
		if !ok || vid != halfKayVID || pid != halfKayPID {
			continue
		}
		fd, err := syscall.Open("/dev/"+name, syscall.O_RDWR|syscall.O_CLOEXEC, 0)
		if err != nil {
			return nil, fmt.Errorf("opening /dev/%s: %w (check the Teensy udev rules)", name, err)
		}
		return &linuxHalfKay{fd: fd}, nil
	}
	return nil, errors.New("no HalfKay bootloader (16c0:0478) attached")
}

// WriteReport writes report as HID output report 0. HalfKay NAKs while it
// erases or writes flash, which hidraw reports as an error, so the write is
// retried until timeout.
func (h *linuxHalfKay) WriteReport(report []byte, timeout time.Duration) error {
	buf := make([]byte, 1+len(report)) // report ID 0, then the report
	copy(buf[1:], report)
	deadline := time.Now().Add(timeout)
	for {
		n, err := syscall.Write(h.fd, buf)
		if err == nil && n == len(buf) {
			return nil
		}
		if time.Now().After(deadline) {
			if err == nil {
				err = fmt.Errorf("short write (%d of %d bytes)", n, len(buf))
			}
			return err
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func (h *linuxHalfKay) Close() error {
	return syscall.Close(h.fd)
}

// findTeensySerialPort returns the first USB CDC serial port of a running
// Teensy program (vendor 16C0), or "".
func findTeensySerialPort() string {
	matches, _ := filepath.Glob("/dev/ttyACM*")
	sort.Strings(matches)
	for _, devPath := range matches {
		vid, _ := usbPortVIDPID(devPath)
		if vid == fmt.Sprintf("%04x", pjrcVID) {
			return devPath
		}
	}
	return ""
}
