//go:build darwin && cgo

package programmer

import (
	"time"

	"github.com/sstallion/go-hid"
)

func configureHalfKayHID() {
	// Open IOHIDDevice handles with kIOHIDOptionsTypeNone rather than seizing
	// exclusive ownership, matching teensy_loader_cli and avoiding macOS TCC
	// root/privilege prompts.
	hid.SetOpenExclusive(false)
}

func setHalfKayWriteTimeout(_ *hid.Device, _ time.Duration) {}
