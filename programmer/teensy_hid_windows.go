//go:build windows && cgo

package programmer

import (
	"time"

	"github.com/sstallion/go-hid"
)

func configureHalfKayHID() {}

func setHalfKayWriteTimeout(dev *hid.Device, timeout time.Duration) {
	ms := int(timeout.Milliseconds())
	if ms < 50 {
		ms = 50
	}
	dev.SetWriteTimeout(ms)
}
