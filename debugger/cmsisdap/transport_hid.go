//go:build (linux || darwin || windows) && cgo

package cmsisdap

import (
	"fmt"
	"runtime"
	"sync"
	"time"

	"github.com/sstallion/go-hid"
)

var (
	cmsisHIDOnce    sync.Once
	cmsisHIDInitErr error
)

func initCMSISHID() error {
	cmsisHIDOnce.Do(func() {
		cmsisHIDInitErr = hid.Init()
		if cmsisHIDInitErr == nil {
			configureCMSISHIDPlatform()
		}
	})
	return cmsisHIDInitErr
}

func enumerateHIDProbes() []probeCandidate {
	if err := initCMSISHID(); err != nil {
		return nil
	}
	var out []probeCandidate
	seenPaths := make(map[string]bool)

	_ = hid.Enumerate(0, 0, func(info *hid.DeviceInfo) error {
		if info == nil || info.Path == "" || seenPaths[info.Path] {
			return nil
		}
		// Match CMSIS-DAP v1 HID interfaces by product/manufacturer string or
		// known CMSIS-DAP VID:PID on vendor HID UsagePage (0xFF00 or 0 when sysfs hides report descriptor).
		matched := isCMSISDAPString(info.ProductStr) || isCMSISDAPString(info.MfrStr)
		if !matched && isKnownCMSISDAPVIDPID(info.VendorID, info.ProductID) && (info.UsagePage == 0xFF00 || info.UsagePage == 0) {
			matched = true
		}
		if !matched {
			return nil
		}
		seenPaths[info.Path] = true
		id := firstNonEmpty(info.SerialNbr, info.Path)
		out = append(out, probeCandidate{
			id:      id,
			serial:  info.SerialNbr,
			vid:     info.VendorID,
			pid:     info.ProductID,
			product: firstNonEmpty(info.ProductStr, "CMSIS-DAP v1 HID Probe"),
			path:    info.Path,
			isV2:    false,
			hidPath: info.Path,
		})
		return nil
	})
	return out
}

type hidV1Transport struct {
	dev        *hid.Device
	cand       probeCandidate
	packetSize int
	txBuf      []byte
	rxBuf      []byte
	pinner     runtime.Pinner
}

func openHIDTransport(cand probeCandidate) (wireTransport, error) {
	if err := initCMSISHID(); err != nil {
		return nil, fmt.Errorf("initializing HID subsystem: %w", err)
	}
	dev, err := hid.OpenPath(cand.hidPath)
	if err != nil {
		return nil, fmt.Errorf("opening CMSIS-DAP v1 HID probe %s (%s): %w", cand.vidpid(), cand.hidPath, err)
	}
	t := &hidV1Transport{
		dev:        dev,
		cand:       cand,
		packetSize: 64,
		txBuf:      make([]byte, 1+64),
		rxBuf:      make([]byte, 64),
	}
	t.pinner.Pin(&t.txBuf[0])
	t.pinner.Pin(&t.rxBuf[0])
	return t, nil
}

func (t *hidV1Transport) MaxPacketSize() int { return t.packetSize }

func (t *hidV1Transport) SetPacketSize(n int) {
	if n <= 0 || n == t.packetSize {
		return
	}
	t.pinner.Unpin()
	t.packetSize = n
	t.txBuf = make([]byte, 1+n)
	t.rxBuf = make([]byte, n)
	t.pinner.Pin(&t.txBuf[0])
	t.pinner.Pin(&t.rxBuf[0])
}

func (t *hidV1Transport) Label() string {
	if t.cand.serial != "" {
		return fmt.Sprintf("%s %s [SN:%s]", t.cand.product, t.cand.vidpid(), t.cand.serial)
	}
	return fmt.Sprintf("%s %s (%s)", t.cand.product, t.cand.vidpid(), t.cand.path)
}

func (t *hidV1Transport) Exchange(req []byte, timeout time.Duration) ([]byte, error) {
	if t.dev == nil {
		return nil, fmt.Errorf("CMSIS-DAP HID device is closed")
	}
	if len(req) > t.packetSize {
		return nil, fmt.Errorf("CMSIS-DAP command (%d bytes) exceeds HID report size (%d bytes)", len(req), t.packetSize)
	}
	clear(t.txBuf)
	t.txBuf[0] = 0x00 // Report ID 0
	copy(t.txBuf[1:], req)

	if _, err := t.dev.Write(t.txBuf); err != nil {
		return nil, fmt.Errorf("CMSIS-DAP HID write: %w", err)
	}
	clear(t.rxBuf)
	n, err := t.dev.ReadWithTimeout(t.rxBuf, timeout)
	if err != nil {
		return nil, fmt.Errorf("CMSIS-DAP HID read: %w", err)
	}
	if n == 0 {
		return nil, fmt.Errorf("CMSIS-DAP HID read timed out after %s", timeout)
	}
	out := make([]byte, n)
	copy(out, t.rxBuf[:n])
	return out, nil
}

func (t *hidV1Transport) Close() error {
	var err error
	if t.dev != nil {
		err = t.dev.Close()
		t.dev = nil
	}
	runtime.KeepAlive(t.txBuf)
	runtime.KeepAlive(t.rxBuf)
	t.pinner.Unpin()
	return err
}
