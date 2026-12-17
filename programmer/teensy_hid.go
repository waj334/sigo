//go:build (linux || darwin || windows) && cgo

package programmer

import (
	"fmt"
	"runtime"
	"sync"
	"time"

	"github.com/sstallion/go-hid"
)

var (
	halfKayHIDOnce    sync.Once
	halfKayHIDInitErr error
)

func halfKaySupported() bool { return true }

func initHalfKayHID() error {
	halfKayHIDOnce.Do(func() {
		halfKayHIDInitErr = hid.Init()
		if halfKayHIDInitErr == nil {
			configureHalfKayHID()
		}
	})
	return halfKayHIDInitErr
}

type goHIDHalfKay struct {
	dev    *hid.Device
	buf    []byte
	pinner runtime.Pinner
}

func listHalfKayHIDCandidates() []CandidateDevice {
	if err := initHalfKayHID(); err != nil {
		return nil
	}
	var exact, fallback []CandidateDevice
	_ = hid.Enumerate(halfKayVID, halfKayPID, func(info *hid.DeviceInfo) error {
		if info == nil || info.Path == "" {
			return nil
		}
		c := CandidateDevice{
			ID:          info.Path,
			Port:        info.Path,
			VID:         fmt.Sprintf("%04x", halfKayVID),
			PID:         fmt.Sprintf("%04x", halfKayPID),
			Serial:      info.SerialNbr,
			Product:     "PJRC Teensy HalfKay Bootloader",
			Kind:        "halfkay",
			Recommended: true,
		}
		if info.SerialNbr != "" {
			c.ID = info.SerialNbr
		}
		switch info.UsagePage {
		case halfKayUsagePage:
			exact = append(exact, c)
		case 0:
			fallback = append(fallback, c)
		}
		return nil
	})
	if len(exact) > 0 {
		return exact
	}
	return fallback
}

// openHalfKay enumerates attached USB HID devices via hidapi (go-hid) and opens
// the first PJRC HalfKay bootloader interface (16C0:0478, UsagePage 0xFF9C).
func openHalfKay() (halfKayDevice, error) {
	return openHalfKayFiltered("", nil)
}

func openHalfKayFiltered(preferredPath string, excludePaths map[string]bool) (halfKayDevice, error) {
	if err := initHalfKayHID(); err != nil {
		return nil, fmt.Errorf("initializing HID subsystem: %w", err)
	}

	var exactPath, fallbackPath string
	err := hid.Enumerate(halfKayVID, halfKayPID, func(info *hid.DeviceInfo) error {
		if info == nil || info.Path == "" {
			return nil
		}
		if len(excludePaths) > 0 && excludePaths[info.Path] {
			return nil
		}
		if preferredPath != "" && info.Path != preferredPath && info.SerialNbr != preferredPath {
			return nil
		}
		switch info.UsagePage {
		case halfKayUsagePage:
			if exactPath == "" {
				exactPath = info.Path
			}
		case 0:
			// Some Linux setups may not expose a readable sysfs report_descriptor
			// during enumeration, leaving UsagePage == 0. Keep as a fallback while
			// ignoring non-HalfKay collections (such as 0xFF00 on lockable Teensy).
			if fallbackPath == "" {
				fallbackPath = info.Path
			}
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("enumerating HalfKay HID devices: %w", err)
	}

	chosenPath := exactPath
	if chosenPath == "" {
		chosenPath = fallbackPath
	}
	if chosenPath == "" {
		return nil, errNoHalfKay
	}

	dev, err := hid.OpenPath(chosenPath)
	if err != nil {
		if runtime.GOOS == "linux" {
			return nil, fmt.Errorf("opening %s: %w (check the Teensy udev rules)", chosenPath, err)
		}
		return nil, fmt.Errorf("opening HalfKay HID device (%s): %w", chosenPath, err)
	}

	h := &goHIDHalfKay{
		dev: dev,
		buf: make([]byte, 1+halfKayHeaderSize+teensy41.blockSize),
	}
	h.pinner.Pin(&h.buf[0])
	return h, nil
}

func (h *goHIDHalfKay) WriteReport(report []byte, timeout time.Duration) error {
	if h.dev == nil {
		return fmt.Errorf("HalfKay device is closed")
	}

	writeLen := 1 + len(report)
	if writeLen > len(h.buf) {
		h.pinner.Unpin()
		h.buf = make([]byte, writeLen)
		h.pinner.Pin(&h.buf[0])
	}
	clear(h.buf)
	h.buf[0] = 0 // Report ID 0
	copy(h.buf[1:], report)

	isReboot := len(report) >= 3 && report[0] == 0xFF && report[1] == 0xFF && report[2] == 0xFF
	deadline := time.Now().Add(timeout)
	var lastErr error

	for {
		rem := time.Until(deadline)
		if rem < 50*time.Millisecond {
			rem = 50 * time.Millisecond
		}
		setHalfKayWriteTimeout(h.dev, rem)

		n, err := h.dev.Write(h.buf[:writeLen])
		if err == nil && n >= writeLen {
			return nil
		}
		if isReboot && isHalfKayDisconnectErr(err) {
			return nil
		}
		lastErr = err
		if time.Now().After(deadline) {
			if lastErr == nil {
				lastErr = fmt.Errorf("short HID write (%d of %d bytes)", n, writeLen)
			}
			return lastErr
		}
		time.Sleep(25 * time.Millisecond)
	}
}

func (h *goHIDHalfKay) Close() error {
	var err error
	if h.dev != nil {
		err = h.dev.Close()
		h.dev = nil
	}
	runtime.KeepAlive(h.buf)
	h.pinner.Unpin()
	return err
}
