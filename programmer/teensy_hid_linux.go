//go:build linux && cgo

package programmer

import (
	"time"

	"github.com/sstallion/go-hid"
)

func configureHalfKayHID() {}

func setHalfKayWriteTimeout(_ *hid.Device, _ time.Duration) {}
